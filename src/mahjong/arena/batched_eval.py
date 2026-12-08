"""Concurrent multi-table & multi-process Arena evaluation with batched GPU prefix-KV inference."""
from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import multiprocessing
import os
import queue
import threading
import time
import traceback
from typing import Any, Callable, Sequence

import torch

from mahjong.contracts import MahjongError
from mahjong.inference.policy import (
    DecodeOptions,
    GeneratedDecision,
    PolicyInference,
    PreparedDecision,
    WindowKey,
    DecisionKey,
    legal_digest,
)
from mahjong.inference.prefix_cache import PrefixCache
from mahjong.inference.sampling import DEFAULT_INFERENCE_TEMPERATURE, DEFAULT_INFERENCE_TOP_P
from ._worker_proc import _env_worker_main, _format_exception


_STOP = object()


_CACHE_STAT_KEYS = ('hits', 'reused_tokens', 'prefill_tokens', 'evictions')

def _zero_stats() -> dict[str, int]:
    return {k: 0 for k in _CACHE_STAT_KEYS}


def _add_stats(dst: dict[str, int], src: dict[str, int]) -> None:
    for key in _CACHE_STAT_KEYS:
        dst[key] += int(src[key])


@dataclass
class InferenceWorkItem:
    table_id: int
    seat: int
    actor_index: int
    policy: PolicyInference
    request: PreparedDecision
    options: DecodeOptions
    generator: torch.Generator
    deadline_monotonic: float | None = None


class InferenceBackend:
    """Pluggable inference execution seam invoked strictly on the single owner thread."""

    def infer_batch(self, items: Sequence[InferenceWorkItem]) -> list[GeneratedDecision]:
        raise NotImplementedError

    def release_table(self, table_id: int) -> dict[str, Any]:
        return dict(enabled=False, **_zero_stats())

    def clear_all(self) -> None:
        return None

    def stats(self) -> dict[str, Any]:
        return dict(enabled=False, **_zero_stats())


class PrefixCachedInferenceBackend(InferenceBackend):
    """Sequential PrefixCache-backed inference backend with bounded per-table LRU eviction."""

    def __init__(self, *, use_prefix_cache: bool = True, max_cached_tables: int | None = None) -> None:
        if max_cached_tables is not None and (type(max_cached_tables) is not int or max_cached_tables < 1):
            raise MahjongError('CONTRACT_MISMATCH', 'max_cached_tables must be >= 1 or None')
        self.use_prefix_cache = bool(use_prefix_cache)
        self.max_cached_tables = max_cached_tables
        self._lock = threading.RLock()
        self._active_tables: OrderedDict[int, dict[int, PrefixCache]] = OrderedDict()
        self._evicted_table_stats: dict[int, dict[str, int]] = {}
        self._evicted_seat_stats: dict[int, dict[int, dict[str, int]]] = {}
        self._released_stats: dict[str, int] = _zero_stats()

    def _get_or_create_cache(self, table_id: int, seat: int) -> PrefixCache:
        with self._lock:
            seats = self._active_tables.get(table_id)
            if seats is not None:
                self._active_tables.move_to_end(table_id)
            else:
                if self.max_cached_tables is not None:
                    while len(self._active_tables) >= self.max_cached_tables:
                        evict_tid, evict_seats = self._active_tables.popitem(last=False)
                        evict_acc = self._evicted_table_stats.setdefault(evict_tid, _zero_stats())
                        evict_seat_map = self._evicted_seat_stats.setdefault(evict_tid, {})
                        for evict_seat, cache in evict_seats.items():
                            cache.clear(evicted=True)
                            snap = cache.snapshot()
                            _add_stats(evict_acc, snap)
                            seat_acc = evict_seat_map.setdefault(evict_seat, _zero_stats())
                            _add_stats(seat_acc, snap)
                seats = {}
                self._active_tables[table_id] = seats
            cache = seats.get(seat)
            if cache is None:
                cache = PrefixCache()
                seats[seat] = cache
            return cache

    def _run_item(self, item: InferenceWorkItem) -> GeneratedDecision:
        cache = self._get_or_create_cache(item.table_id, item.seat) if self.use_prefix_cache else None
        return item.policy.generate(
            item.request,
            options=item.options,
            generator=item.generator,
            deadline_monotonic=item.deadline_monotonic,
            prefix_cache=cache,
        )

    def infer_batch(self, items: Sequence[InferenceWorkItem]) -> list[GeneratedDecision]:
        if not items:
            return []
        if len(items) == 1:
            return [self._run_item(items[0])]

        outcomes: list[tuple[bool, Any]] = []
        first_exc: Exception | None = None
        for item in items:
            try:
                outcomes.append((True, self._run_item(item)))
            except Exception as exc:
                outcomes.append((False, exc))
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            # Attach per-item outcomes so the owner loop can still deliver valid
            # results to unaffected tables in the same batch without re-running them.
            try:
                setattr(first_exc, '_per_item_outcomes', outcomes)
            except Exception:
                pass
            raise first_exc
        return [val for _, val in outcomes]

    def release_table_seats(self, table_id: int) -> dict[int, dict[str, int]]:
        with self._lock:
            table_acc = self._evicted_table_stats.pop(table_id, _zero_stats())
            seat_map = self._evicted_seat_stats.pop(table_id, {})
            seats = self._active_tables.pop(table_id, None)
            if seats is not None:
                for seat, cache in seats.items():
                    cache.clear()
                    snap = cache.snapshot()
                    _add_stats(table_acc, snap)
                    seat_acc = seat_map.setdefault(seat, _zero_stats())
                    _add_stats(seat_acc, snap)
            _add_stats(self._released_stats, table_acc)
            return {seat: dict(stats) for seat, stats in seat_map.items()}

    def release_table(self, table_id: int) -> dict[str, Any]:
        with self._lock:
            table_acc = self._evicted_table_stats.pop(table_id, _zero_stats())
            self._evicted_seat_stats.pop(table_id, None)
            seats = self._active_tables.pop(table_id, None)
            if seats is not None:
                for cache in seats.values():
                    cache.clear()
                    _add_stats(table_acc, cache.snapshot())
            _add_stats(self._released_stats, table_acc)
            return dict(enabled=self.use_prefix_cache, **table_acc)

    def clear_all(self) -> None:
        with self._lock:
            for tid in list(self._active_tables.keys()):
                seats = self._active_tables.pop(tid)
                table_acc = self._evicted_table_stats.pop(tid, _zero_stats())
                self._evicted_seat_stats.pop(tid, None)
                for cache in seats.values():
                    cache.clear()
                    _add_stats(table_acc, cache.snapshot())
                _add_stats(self._released_stats, table_acc)
            for tid in list(self._evicted_table_stats.keys()):
                _add_stats(self._released_stats, self._evicted_table_stats.pop(tid))
            self._evicted_seat_stats.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = dict(self._released_stats)
            for table_acc in self._evicted_table_stats.values():
                _add_stats(total, table_acc)
            for seats in self._active_tables.values():
                for cache in seats.values():
                    _add_stats(total, cache.snapshot())
            return dict(enabled=self.use_prefix_cache, **total)


@dataclass(frozen=True)
class MatchSpec:
    match_id: int
    seed: int
    rotation: int
    order: tuple[int, int, int, int]
    player_specs: tuple[str, ...]
    seed_order: int


class _AsyncGroup:
    __slots__ = ('outcomes', 'remaining', 'on_complete')

    def __init__(self, count: int, on_complete: Callable[[list[tuple[bool, Any]]], None]) -> None:
        self.outcomes: list[tuple[bool, Any]] = [(False, None)] * count
        self.remaining: int = count
        self.on_complete = on_complete


class _Future:
    __slots__ = ('_event', '_value', '_error')

    def __init__(self) -> None:
        self._event = threading.Event()
        self._value: Any = None
        self._error: BaseException | None = None

    def set_result(self, value: Any) -> None:
        if not self._event.is_set():
            self._value = value
            self._event.set()

    def set_exception(self, exc: BaseException) -> None:
        if not self._event.is_set():
            self._error = exc
            self._event.set()

    def result(self, owner_dead: threading.Event, owner_error: list[BaseException]) -> Any:
        while not self._event.wait(timeout=0.05):
            if owner_dead.is_set() and not self._event.is_set():
                if owner_error:
                    raise owner_error[0]
                raise MahjongError('MODEL_EXECUTION_FAILED', 'arena inference owner stopped unexpectedly')
        if self._error is not None:
            raise self._error
        return self._value


@dataclass(frozen=True)
class _InferTask:
    item: InferenceWorkItem
    future: _Future | None = None
    group: _AsyncGroup | None = None
    group_idx: int = 0


@dataclass(frozen=True)
class _ReleaseSeatsTask:
    table_id: int
    future: _Future


@dataclass(frozen=True)
class _RefreshBudgetTask:
    future: _Future


def _create_backend(
    *,
    use_prefix_cache: bool,
    num_tables: int,
    device: str,
    memory_budget: Any = None,
) -> InferenceBackend:
    del device, memory_budget
    return PrefixCachedInferenceBackend(
        use_prefix_cache=use_prefix_cache,
        max_cached_tables=max(1, num_tables),
    )


class _ArenaInferenceServer:
    """Single owner thread coalescing GPU inference across concurrent Arena tables."""

    def __init__(
        self,
        *,
        device: str,
        memory_budget: Any,
        num_tables: int,
        max_batch_size: int,
        batch_wait_ms: float,
        use_prefix_cache: bool = True,
        cancel: Callable[[], bool] | None = None,
    ) -> None:
        self.device = device
        self.memory_budget = memory_budget
        self.num_tables = max(1, int(num_tables))
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_ms = max(0.0, float(batch_wait_ms))
        self.cancel = cancel
        if self.memory_budget is not None:
            self.memory_budget.refresh()
        self.backend = _create_backend(
            use_prefix_cache=use_prefix_cache,
            num_tables=self.num_tables,
            device=device,
            memory_budget=self.memory_budget,
        )
        self._use_model_coalescing = False

        self._work_queue: queue.Queue[Any] = queue.Queue()
        self._owner_dead = threading.Event()
        self._owner_error: list[BaseException] = []
        self._abort = threading.Event()
        self._active_lock = threading.Lock()
        self._active_tables = 0
        self._owner_thread = threading.Thread(
            target=self._owner_loop,
            name='arena-infer-owner',
            daemon=True,
        )

    def start(self) -> None:
        if self.memory_budget is not None:
            self.memory_budget.refresh()
        self._owner_thread.start()

    def set_active_tables(self, delta: int) -> None:
        with self._active_lock:
            self._active_tables = max(0, self._active_tables + delta)

    def _effective_cancel(self) -> bool:
        return self._abort.is_set() or (self.cancel is not None and bool(self.cancel()))

    @staticmethod
    def _complete_task(task: _InferTask, ok: bool, val: Any) -> None:
        if task.future is not None:
            if ok:
                task.future.set_result(val)
            else:
                task.future.set_exception(val)
        if task.group is not None:
            grp = task.group
            grp.outcomes[task.group_idx] = (ok, val)
            grp.remaining -= 1
            if grp.remaining == 0:
                grp.on_complete(grp.outcomes)

    def _fail_task(self, task: Any, exc: BaseException) -> None:
        if isinstance(task, (_ReleaseSeatsTask, _RefreshBudgetTask)):
            task.future.set_exception(exc)
        elif isinstance(task, _InferTask):
            self._complete_task(task, False, exc)
        elif isinstance(task, tuple):
            for sub in task:
                if isinstance(sub, _InferTask):
                    self._complete_task(sub, False, exc)

    def _dispatch_batch(self, batch_tasks: list[_InferTask]) -> None:
        if self._effective_cancel():
            err = MahjongError('CANCELLED', '评估已取消')
            for t in batch_tasks:
                self._complete_task(t, False, err)
            return
        batch_items = [t.item for t in batch_tasks]
        try:
            batch_outputs = self.backend.infer_batch(batch_items)
        except Exception as exc:
            outcomes = getattr(exc, '_per_item_outcomes', None)
            if isinstance(outcomes, list) and len(outcomes) == len(batch_tasks):
                for t, (ok, val) in zip(batch_tasks, outcomes):
                    self._complete_task(t, ok, val)
            else:
                for t in batch_tasks:
                    self._complete_task(t, False, exc)
        else:
            if len(batch_outputs) != len(batch_tasks):
                mismatch = MahjongError(
                    'CONTRACT_MISMATCH',
                    f'InferenceBackend.infer_batch returned {len(batch_outputs)} results '
                    f'for {len(batch_tasks)} items',
                )
                for t in batch_tasks:
                    self._complete_task(t, False, mismatch)
            else:
                for t, out in zip(batch_tasks, batch_outputs):
                    self._complete_task(t, True, out)

    def _handle_control(self, task: Any) -> bool:
        if isinstance(task, _ReleaseSeatsTask):
            try:
                res = self.backend.release_table_seats(task.table_id)
                if self.memory_budget is not None:
                    self.memory_budget.refresh()
                task.future.set_result(res)
            except Exception as exc:
                task.future.set_exception(exc)
            return True
        if isinstance(task, _RefreshBudgetTask):
            try:
                if self.memory_budget is not None:
                    self.memory_budget.refresh()
                task.future.set_result(None)
            except Exception as exc:
                task.future.set_exception(exc)
            return True
        return False

    def _owner_loop(self) -> None:
        local_pending: deque[Any] = deque()
        in_flight: list[_InferTask] = []
        pending_by_group: OrderedDict[tuple[int, bool, bool], list[tuple[_InferTask, float]]] = OrderedDict()

        def _fail_pending_groups(exc: BaseException) -> None:
            for grp in pending_by_group.values():
                for t, _ in grp:
                    self._fail_task(t, exc)
            pending_by_group.clear()

        try:
            if not self._use_model_coalescing:
                while True:
                    task = local_pending.popleft() if local_pending else self._work_queue.get()
                    if task is _STOP:
                        return
                    if self._handle_control(task):
                        continue
                    batch_tasks: list[_InferTask] = list(task) if isinstance(task, tuple) else [task]
                    hit_control = False
                    while len(batch_tasks) < self.max_batch_size:
                        try:
                            nxt = self._work_queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is _STOP or isinstance(nxt, (_ReleaseSeatsTask, _RefreshBudgetTask)):
                            local_pending.append(nxt)
                            hit_control = True
                            break
                        if isinstance(nxt, tuple):
                            batch_tasks.extend(nxt)
                        else:
                            batch_tasks.append(nxt)
                    if (
                        self.batch_wait_ms > 0.0
                        and not hit_control
                        and len(batch_tasks) < self.max_batch_size
                        and not self._effective_cancel()
                    ):
                        wait_deadline = time.monotonic() + self.batch_wait_ms / 1000.0
                        for bt in batch_tasks:
                            if bt.item.deadline_monotonic is not None:
                                wait_deadline = min(wait_deadline, bt.item.deadline_monotonic)
                        while len(batch_tasks) < self.max_batch_size and not self._effective_cancel():
                            remaining = wait_deadline - time.monotonic()
                            if remaining <= 0.0:
                                break
                            try:
                                nxt = self._work_queue.get(timeout=min(remaining, 0.01))
                            except queue.Empty:
                                continue
                            if nxt is _STOP or isinstance(nxt, (_ReleaseSeatsTask, _RefreshBudgetTask)):
                                local_pending.append(nxt)
                                break
                            if isinstance(nxt, tuple):
                                batch_tasks.extend(nxt)
                            else:
                                batch_tasks.append(nxt)
                    in_flight = batch_tasks
                    try:
                        self._dispatch_batch(batch_tasks)
                    finally:
                        in_flight = []
                return

            batch_wait_s = self.batch_wait_ms / 1000.0
            max_hold_s = min(max(batch_wait_s * 4.0, 0.005), 0.020) if batch_wait_s > 0.0 else 0.0
            post_dispatch_grace_s = min(batch_wait_s * 0.5, 0.002) if batch_wait_s > 0.0 else 0.0
            last_dispatch_done = 0.0
            stop_seen = False

            def _ingest_item(raw_item: Any, now: float) -> bool:
                nonlocal stop_seen
                if raw_item is _STOP:
                    stop_seen = True
                    return True
                if self._handle_control(raw_item):
                    return False
                sub_tasks = raw_item if isinstance(raw_item, tuple) else (raw_item,)
                forced_batch: list[_InferTask] = []
                for t in sub_tasks:
                    opt = t.item.options
                    if opt.skip_deterministic_tail and len(t.item.request.legal_suffixes) == 1:
                        forced_batch.append(t)
                    else:
                        gkey = (id(t.item.policy.model), opt.use_kv_cache, opt.skip_deterministic_tail)
                        pending_by_group.setdefault(gkey, []).append((t, now))
                if forced_batch:
                    self._dispatch_batch(forced_batch)
                return False

            while True:
                if not pending_by_group:
                    if stop_seen:
                        return
                    first = self._work_queue.get()
                    _ingest_item(first, time.monotonic())
                    if not pending_by_group:
                        continue

                while True:
                    try:
                        nxt = self._work_queue.get_nowait()
                    except queue.Empty:
                        break
                    _ingest_item(nxt, time.monotonic())

                if not pending_by_group:
                    if stop_seen:
                        return
                    continue

                if batch_wait_s > 0.0 and not stop_seen and not self._effective_cancel():
                    while True:
                        now = time.monotonic()
                        if any(len(g) >= self.max_batch_size for g in pending_by_group.values()):
                            break
                        in_owner_tables = len({t.item.table_id for grp in pending_by_group.values() for t, _ in grp})
                        with self._active_lock:
                            cur_active = self._active_tables
                        if cur_active > 0 and in_owner_tables >= cur_active:
                            break
                        post_floor = (last_dispatch_done + post_dispatch_grace_s) if last_dispatch_done > 0.0 else 0.0
                        earliest_deadline: float | None = None
                        for grp in pending_by_group.values():
                            t0, enq0 = grp[0]
                            d = min(max(enq0 + batch_wait_s, post_floor), enq0 + max_hold_s)
                            if t0.item.deadline_monotonic is not None:
                                d = min(d, t0.item.deadline_monotonic)
                            if earliest_deadline is None or d < earliest_deadline:
                                earliest_deadline = d
                        remaining = 0.0 if earliest_deadline is None else (earliest_deadline - now)
                        if remaining <= 0.0 or self._effective_cancel():
                            break
                        try:
                            nxt = self._work_queue.get(timeout=min(remaining, 0.01))
                        except queue.Empty:
                            continue
                        _ingest_item(nxt, time.monotonic())
                        while True:
                            try:
                                nxt2 = self._work_queue.get_nowait()
                            except queue.Empty:
                                break
                            _ingest_item(nxt2, time.monotonic())
                        if not pending_by_group:
                            break

                if not pending_by_group:
                    if stop_seen:
                        return
                    continue

                now = time.monotonic()
                chosen_key = None
                if not stop_seen and max_hold_s > 0.0:
                    oldest_expired_ts: float | None = None
                    for gkey, grp in pending_by_group.items():
                        t0, enq0 = grp[0]
                        expired = (now - enq0 >= max_hold_s) or (
                            t0.item.deadline_monotonic is not None and now >= t0.item.deadline_monotonic - 0.05
                        )
                        if expired and (oldest_expired_ts is None or enq0 < oldest_expired_ts):
                            oldest_expired_ts = enq0
                            chosen_key = gkey
                if chosen_key is None:
                    chosen_key = max(
                        pending_by_group,
                        key=lambda gk: (len(pending_by_group[gk]), -pending_by_group[gk][0][1]),
                    )

                grp_list = pending_by_group[chosen_key]
                take_n = min(len(grp_list), self.max_batch_size)
                batch_tasks = [t for t, _ in grp_list[:take_n]]
                del grp_list[:take_n]
                if not grp_list:
                    pending_by_group.pop(chosen_key, None)

                in_flight = batch_tasks
                try:
                    self._dispatch_batch(batch_tasks)
                finally:
                    in_flight = []
                    last_dispatch_done = time.monotonic()

        except BaseException as exc:
            self._owner_error.append(exc)
            _fail_pending_groups(exc)
            for t in in_flight:
                self._fail_task(t, exc)
            in_flight = []
            while local_pending:
                self._fail_task(local_pending.popleft(), exc)
            while True:
                try:
                    self._fail_task(self._work_queue.get_nowait(), exc)
                except queue.Empty:
                    break
        finally:
            self._owner_dead.set()
            fallback = self._owner_error[0] if self._owner_error else MahjongError(
                'MODEL_EXECUTION_FAILED', 'arena inference owner stopped unexpectedly',
            )
            _fail_pending_groups(fallback)
            for t in in_flight:
                self._fail_task(t, fallback)
            while local_pending:
                self._fail_task(local_pending.popleft(), fallback)
            while True:
                try:
                    self._fail_task(self._work_queue.get_nowait(), fallback)
                except queue.Empty:
                    break

    def submit_infer_many(self, items: Sequence[InferenceWorkItem]) -> list[GeneratedDecision]:
        if not items:
            return []
        if self._owner_dead.is_set():
            raise self._owner_error[0] if self._owner_error else MahjongError(
                'MODEL_EXECUTION_FAILED', 'arena inference owner stopped unexpectedly',
            )
        tasks = tuple(_InferTask(item=item, future=_Future()) for item in items)
        self._work_queue.put(tasks[0] if len(tasks) == 1 else tasks)
        outputs: list[GeneratedDecision] = []
        first_exc: BaseException | None = None
        for t in tasks:
            try:
                assert t.future is not None
                outputs.append(t.future.result(self._owner_dead, self._owner_error))
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
        return outputs

    def enqueue_async(
        self,
        items: Sequence[InferenceWorkItem],
        on_complete: Callable[[list[tuple[bool, Any]]], None],
    ) -> None:
        if not items:
            on_complete([])
            return
        if self._owner_dead.is_set():
            err = self._owner_error[0] if self._owner_error else MahjongError(
                'MODEL_EXECUTION_FAILED', 'arena inference owner stopped unexpectedly',
            )
            on_complete([(False, err) for _ in items])
            return
        grp = _AsyncGroup(len(items), on_complete)
        tasks = tuple(_InferTask(item=item, group=grp, group_idx=idx) for idx, item in enumerate(items))
        self._work_queue.put(tasks[0] if len(tasks) == 1 else tasks)

    def release_table_seats(self, table_id: int) -> dict[int, dict[str, int]]:
        if self._owner_dead.is_set():
            return self.backend.release_table_seats(table_id)
        fut = _Future()
        self._work_queue.put(_ReleaseSeatsTask(table_id=table_id, future=fut))
        try:
            return fut.result(self._owner_dead, self._owner_error)
        except Exception:
            if self._owner_dead.is_set():
                return self.backend.release_table_seats(table_id)
            raise

    def close(self) -> None:
        self._abort.set()
        if self._owner_thread.is_alive():
            self._work_queue.put(_STOP)
            self._owner_thread.join(timeout=10.0)
        self.backend.clear_all()
        close_fn = getattr(self.backend, 'close', None)
        if callable(close_fn):
            close_fn()


def _format_error_tuple(exc: BaseException) -> tuple[str, str, str | None, dict[str, Any]]:
    if isinstance(exc, MahjongError):
        return (exc.code, exc.message, exc.phase, deepcopy(exc.details))
    return ('EVALUATION_FAILED', f'评估执行失败（{type(exc).__name__}）', 'inference', {})


def _run_multiprocess_arena(
    match_specs: list[MatchSpec],
    *,
    player_specs: Sequence[str],
    policy_list: list[PolicyInference],
    policy_key_to_idx: dict[str, int],
    identities: list[dict[str, Any]],
    mode: str,
    decision_timeout: float,
    max_windows: int,
    num_tables: int,
    max_batch_size: int,
    batch_wait_ms: float,
    env_workers: int,
    memory_budget: Any,
    temperature: float = DEFAULT_INFERENCE_TEMPERATURE,
    top_p: float = DEFAULT_INFERENCE_TOP_P,
    cancel: Callable[[], bool] | None,
    on_match: Callable[[dict[str, Any], list[dict[str, Any]]], None] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    server = _ArenaInferenceServer(
        device=str(policy_list[0].device) if policy_list else 'cpu',
        memory_budget=memory_budget,
        num_tables=num_tables,
        max_batch_size=max_batch_size,
        batch_wait_ms=batch_wait_ms,
        use_prefix_cache=True,
        cancel=cancel,
    )
    server.start()

    policy_metas = [
        dict(
            binding_digest=p.binding_digest,
            input_schema=p.input_schema,
            actor_ref=(p.source.get('actor_ref') if isinstance(p.source, dict) else None),
        )
        for p in policy_list
    ]
    ctx = multiprocessing.get_context('spawn')
    num_workers = max(1, min(env_workers, len(match_specs), num_tables))
    total_inflight = min(num_tables, len(match_specs))
    base_cap, rem = divmod(total_inflight, num_workers)
    worker_caps = [base_cap + (1 if i < rem else 0) for i in range(num_workers)]

    pending_queue: deque[MatchSpec] = deque(match_specs)
    pending_lock = threading.Lock()
    done_queue: queue.Queue[Any] = queue.Queue()
    abort_event = threading.Event()
    worker_errors: list[BaseException] = []

    conns: list[Any] = []
    send_locks: list[threading.Lock] = []
    procs: list[Any] = []
    reader_threads: list[threading.Thread] = []

    # Main-process state per active match_id (accessed only on its worker's reader thread)
    table_contexts: dict[int, tuple[dict[int, PolicyInference], list[torch.Generator | None], dict[int, tuple[int, ...]]]] = {}
    ctx_lock = threading.Lock()

    def _safe_send(w_idx: int, msg: Any) -> None:
        with send_locks[w_idx]:
            conns[w_idx].send(msg)

    def _prepare_match_context(spec: MatchSpec) -> list[int | None]:
        seat_kinds: list[int | None] = []
        used_pidx: set[int] = set()
        gens: list[torch.Generator | None] = [None, None, None, None]
        for seat, p_idx_in_players in enumerate(spec.order):
            pspec = player_specs[p_idx_in_players]
            if pspec == 'random':
                seat_kinds.append(None)
            else:
                pidx = policy_key_to_idx[pspec]
                seat_kinds.append(pidx)
                used_pidx.add(pidx)
                derived = int.from_bytes(
                    hashlib.sha256(f'arena/model-sampling/v1:{spec.seed}:{seat}'.encode()).digest()[:8],
                    'big',
                )
                gens[seat] = torch.Generator(device='cpu').manual_seed(derived)
        t_policies = {
            pidx: PolicyInference(policy_list[pidx].model, source=policy_list[pidx].source)
            for pidx in used_pidx
        }
        with ctx_lock:
            table_contexts[spec.match_id] = (t_policies, gens, {})
        return seat_kinds

    def _pop_and_send(w_idx: int) -> bool:
        if abort_event.is_set() or (cancel is not None and cancel()):
            return False
        with pending_lock:
            if not pending_queue:
                return False
            spec = pending_queue.popleft()
        seat_kinds = _prepare_match_context(spec)
        server.set_active_tables(1)
        _safe_send(w_idx, ('start_match', spec.match_id, spec.seed, spec.rotation, spec.order, seat_kinds))
        return True

    def _reader_loop(w_idx: int) -> None:
        conn = conns[w_idx]
        try:
            while not abort_event.is_set():
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    break
                tag = msg[0]
                if tag == 'infer_window':
                    _, match_id, model_reqs = msg
                    with ctx_lock:
                        t_policies, gens, last_prefix = table_contexts[match_id]
                    items: list[InferenceWorkItem] = []
                    for (
                        seat,
                        pidx,
                        w_tuple,
                        rules_digest,
                        common_len,
                        delta_ids,
                        suffixes,
                        leg_digest,
                        rem_timeout,
                    ) in model_reqs:
                        pol = t_policies[pidx]
                        prev = last_prefix.get(seat, ())
                        prefix_ids = prev[:common_len] + delta_ids
                        last_prefix[seat] = prefix_ids
                        wkey = WindowKey(*w_tuple)
                        dkey = DecisionKey(wkey, seat)
                        req = PreparedDecision(dkey, prefix_ids, suffixes, pol.binding_digest, leg_digest)
                        pol._prepared = {k: v for k, v in pol._prepared.items() if k.window == wkey}
                        pol._prepared[dkey] = req
                        gen = gens[seat]
                        assert gen is not None
                        items.append(
                            InferenceWorkItem(
                                table_id=match_id,
                                seat=seat,
                                actor_index=pidx,
                                policy=pol,
                                request=req,
                                options=DecodeOptions(strategy='categorical', temperature=temperature, top_p=top_p),
                                generator=gen,
                                deadline_monotonic=time.monotonic() + rem_timeout,
                            )
                        )

                    def _make_cb(mid: int, worker_idx: int):
                        def _on_done(outcomes_list: list[tuple[bool, Any]]) -> None:
                            if abort_event.is_set():
                                return
                            if all(ok for ok, _ in outcomes_list):
                                packed = [
                                    (
                                        g.candidate_index,
                                        g.suffix_ids,
                                        g.token_logprobs,
                                        g.model_action_logprob,
                                        g.model_binding_digest,
                                        g.behavior_action_logprob,
                                        g.actor_ref,
                                    )
                                    for _, g in outcomes_list
                                ]
                                try:
                                    _safe_send(worker_idx, ('infer_result', mid, True, packed))
                                except (BrokenPipeError, EOFError, OSError):
                                    pass
                            else:
                                first_err = next(val for ok, val in outcomes_list if not ok)
                                try:
                                    _safe_send(worker_idx, ('infer_result', mid, False, _format_error_tuple(first_err)))
                                except (BrokenPipeError, EOFError, OSError):
                                    pass

                        return _on_done

                    server.enqueue_async(items, _make_cb(match_id, w_idx))

                elif tag == 'match_done':
                    _, match_id, outcome = msg
                    server.set_active_tables(-1)
                    seat_stats = server.release_table_seats(match_id)
                    with ctx_lock:
                        t_ctx = table_contexts.pop(match_id, None)
                    gens = t_ctx[1] if t_ctx is not None else [None] * 4
                    p_caches = []
                    m_seeds = []
                    for s in range(4):
                        if gens[s] is not None:
                            st = seat_stats.get(s, dict(hits=0, reused_tokens=0, prefill_tokens=0, evictions=0))
                            p_caches.append(dict(st))
                            m_seeds.append(gens[s].initial_seed())
                        else:
                            p_caches.append(None)
                            m_seeds.append(None)
                    outcome['prefix_cache'] = p_caches
                    outcome['model_sampling_seeds'] = m_seeds
                    done_queue.put((match_id, outcome))
                    _pop_and_send(w_idx)
        except BaseException as exc:
            if not abort_event.is_set():
                worker_errors.append(exc)
                done_queue.put((-1, exc))

    spec_by_id = {s.match_id: s for s in match_specs}
    results_by_id: dict[int, dict[str, Any]] = {}

    try:
        env_keys = ('CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES')
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            for k in env_keys:
                os.environ[k] = ''
            for i in range(num_workers):
                parent_conn, child_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_env_worker_main,
                    args=(child_conn, policy_metas, mode, decision_timeout, max_windows),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                conns.append(parent_conn)
                send_locks.append(threading.Lock())
                procs.append(proc)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        for i in range(num_workers):
            t = threading.Thread(target=_reader_loop, args=(i,), name=f'arena-ipc-reader-{i}', daemon=True)
            t.start()
            reader_threads.append(t)

        for i in range(num_workers):
            for _ in range(worker_caps[i]):
                if not _pop_and_send(i):
                    break

        total_expected = len(match_specs)
        while len(results_by_id) < total_expected:
            if cancel is not None and cancel():
                raise MahjongError('CANCELLED', '评估已取消')
            if worker_errors:
                raise worker_errors[0]
            try:
                mid, payload = done_queue.get(timeout=0.05)
            except queue.Empty:
                if any(not p.is_alive() and p.exitcode not in (0, None) for p in procs):
                    raise MahjongError('EVALUATION_FAILED', '评估环境子进程异常退出')
                continue
            if mid < 0:
                raise payload
            results_by_id[mid] = payload
            if on_match is not None:
                on_match(deepcopy(payload), deepcopy(identities))
    except MahjongError as exc:
        if exc.code == 'CANCELLED':
            abort_event.set()
            # Synthesize cancelled outcomes for unfinished matches (exact sequential cancel semantics)
            for spec in match_specs:
                if spec.match_id not in results_by_id:
                    out = dict(
                        status='cancelled',
                        error=_format_exception(exc),
                        seed=spec.seed,
                        rotation=spec.rotation,
                        player_indices=list(spec.order),
                        rounds=0,
                        windows=0,
                        seconds=0.0,
                        scores=None,
                        ranks=None,
                        unclaimed_kyotaku=None,
                        decisions=[0, 0, 0, 0],
                        llm_stats=[None, None, None, None],
                        prefix_cache=[None, None, None, None],
                        model_sampling_seeds=[None, None, None, None],
                    )
                    results_by_id[spec.match_id] = out
                    if on_match is not None:
                        on_match(deepcopy(out), deepcopy(identities))
        else:
            raise
    finally:
        abort_event.set()
        for i in range(len(conns)):
            try:
                _safe_send(i, ('stop',))
            except Exception:
                pass
        server.close()
        for p in procs:
            p.join(timeout=1.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
            if p.is_alive():
                p.kill()
                p.join(timeout=1.0)
            p.close()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        for t in reader_threads:
            t.join(timeout=1.0)

    ordered = [results_by_id[s.match_id] for s in sorted(match_specs, key=lambda m: (m.seed_order, m.rotation))]
    return ordered, server.backend.stats()


def _run_threaded_arena(
    match_specs: list[MatchSpec],
    *,
    player_specs: Sequence[str],
    llm_configs: dict[str, Any],
    mjai_configs: dict[str, Any] | None = None,
    policies: dict[str, PolicyInference],
    policy_key_to_idx: dict[str, int],
    identities: list[dict[str, Any]],
    mode: str,
    device: str,
    decision_timeout: float,
    max_windows: int,
    num_tables: int,
    max_batch_size: int,
    batch_wait_ms: float,
    memory_budget: Any,
    temperature: float = DEFAULT_INFERENCE_TEMPERATURE,
    top_p: float = DEFAULT_INFERENCE_TOP_P,
    export_mjai_dir: Any = None,
    cancel: Callable[[], bool] | None,
    on_match: Callable[[dict[str, Any], list[dict[str, Any]]], None] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from pathlib import Path
    from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
    from mahjong.arena.evaluation import run_match
    from mahjong.arena.llm import LLMPlayer
    from mahjong.arena.mjai_bot import MjaiBotPlayer
    from mahjong.arena.players import ModelPlayer, RandomPlayer

    mjai_configs = mjai_configs or {}
    export_dir_path = None if export_mjai_dir is None else Path(export_mjai_dir)

    server = _ArenaInferenceServer(
        device=device,
        memory_budget=memory_budget,
        num_tables=num_tables,
        max_batch_size=max_batch_size,
        batch_wait_ms=batch_wait_ms,
        use_prefix_cache=True,
        cancel=cancel,
    )
    server.start()

    job_queue: queue.Queue[MatchSpec] = queue.Queue()
    for spec in match_specs:
        job_queue.put(spec)
    done_queue: queue.Queue[tuple[int, dict[str, Any]]] = queue.Queue()
    worker_errors: list[BaseException] = []
    abort_event = threading.Event()
    profile = profile_for(mode)

    def _effective_cancel() -> bool:
        return abort_event.is_set() or (cancel is not None and bool(cancel()))

    def _worker() -> None:
        try:
            while not _effective_cancel():
                try:
                    spec = job_queue.get_nowait()
                except queue.Empty:
                    return
                server.set_active_tables(1)
                try:
                    bridge = ArenaDecisionBridge(profile, model_binding_digest='arena-non-model')
                    table_policies: dict[str, PolicyInference] = {}
                    players: list[Any] = []
                    controllers: list[tuple[str, Any]] = []
                    for seat, index in enumerate(spec.order):
                        pspec = player_specs[index]
                        if pspec == 'random':
                            derived = int.from_bytes(
                                hashlib.sha256(f'arena/random/v1:{spec.seed}:{seat}'.encode()).digest(), 'big'
                            )
                            players.append(RandomPlayer(derived))
                            controllers.append(('random', None))
                        elif pspec in llm_configs:
                            players.append(LLMPlayer(llm_configs[pspec]))
                            controllers.append(('llm', None))
                        elif pspec in mjai_configs:
                            players.append(MjaiBotPlayer(mjai_configs[pspec], bridge=bridge, seat=seat))
                            controllers.append(('mjai_bot', None))
                        else:
                            if pspec not in table_policies:
                                orig = policies[pspec]
                                table_policies[pspec] = PolicyInference(orig.model, source=orig.source)
                            t_pol = table_policies[pspec]
                            derived = int.from_bytes(
                                hashlib.sha256(f'arena/model-sampling/v1:{spec.seed}:{seat}'.encode()).digest()[:8],
                                'big',
                            )
                            mp_player = ModelPlayer(
                                t_pol,
                                seed=derived,
                                memory_budget=None,
                                submit_infer=server.submit_infer_many,
                                table_id=spec.match_id,
                                seat=seat,
                                actor_index=policy_key_to_idx[pspec],
                                temperature=temperature,
                                top_p=top_p,
                            )
                            players.append(mp_player)
                            controllers.append(('model', t_pol))

                    bridge.bind_controllers(controllers)
                    mjai_path = (
                        None
                        if export_dir_path is None
                        else export_dir_path / f'seed-{spec.seed}-rot-{spec.rotation}.jsonl'
                    )
                    outcome = run_match(
                        bridge,
                        players,
                        seed=spec.seed,
                        single_round=mode == 'single',
                        decision_timeout=decision_timeout,
                        max_windows=max_windows,
                        cancel=_effective_cancel,
                        export_mjai_path=mjai_path,
                    )
                    seat_stats = server.release_table_seats(spec.match_id)
                    p_caches = []
                    m_seeds = []
                    for s, p in enumerate(players):
                        if isinstance(p, ModelPlayer):
                            st = seat_stats.get(s, dict(hits=0, reused_tokens=0, prefill_tokens=0, evictions=0))
                            p_caches.append(dict(st))
                            m_seeds.append(p.generator.initial_seed())
                        else:
                            p_caches.append(None)
                            m_seeds.append(None)
                    outcome.update(
                        match_id=spec.match_id,
                        rotation=spec.rotation,
                        player_indices=list(spec.order),
                        prefix_cache=p_caches,
                        model_sampling_seeds=m_seeds,
                    )
                    done_queue.put((spec.match_id, outcome))
                finally:
                    server.set_active_tables(-1)
        except BaseException as exc:
            worker_errors.append(exc)

    concurrency = max(1, min(num_tables, len(match_specs)))
    threads = [
        threading.Thread(target=_worker, name=f'arena-table-{i}', daemon=True)
        for i in range(concurrency)
    ]
    results_by_id: dict[int, dict[str, Any]] = {}
    try:
        for t in threads:
            t.start()
        while len(results_by_id) < len(match_specs):
            if cancel is not None and cancel():
                abort_event.set()
                break
            if worker_errors:
                raise worker_errors[0]
            try:
                mid, outcome = done_queue.get(timeout=0.05)
            except queue.Empty:
                if all(not t.is_alive() for t in threads) and done_queue.empty():
                    break
                continue
            results_by_id[mid] = outcome
            if on_match is not None:
                on_match(deepcopy(outcome), deepcopy(identities))
    finally:
        abort_event.set()
        for t in threads:
            t.join(timeout=5.0)
        server.close()

    if cancel is not None and cancel():
        try:
            raise MahjongError('CANCELLED', '评估已取消')
        except MahjongError as cancel_exc:
            cancel_err = _format_exception(cancel_exc)
        for spec in match_specs:
            if spec.match_id not in results_by_id:
                out = dict(
                    status='cancelled',
                    error=deepcopy(cancel_err),
                    seed=spec.seed,
                    rotation=spec.rotation,
                    player_indices=list(spec.order),
                    rounds=0,
                    windows=0,
                    seconds=0.0,
                    scores=None,
                    ranks=None,
                    unclaimed_kyotaku=None,
                    decisions=[0, 0, 0, 0],
                    llm_stats=[None, None, None, None],
                    prefix_cache=[None, None, None, None],
                    model_sampling_seeds=[None, None, None, None],
                )
                results_by_id[spec.match_id] = out
                if on_match is not None:
                    on_match(deepcopy(out), deepcopy(identities))

    ordered = [results_by_id[s.match_id] for s in sorted(match_specs, key=lambda m: (m.seed_order, m.rotation)) if s.match_id in results_by_id]
    return ordered, server.backend.stats()


def run_arena_matches(
    *,
    seeds: Sequence[int],
    rotate: bool,
    player_specs: Sequence[str],
    llm_configs: dict[str, Any],
    mjai_configs: dict[str, Any] | None = None,
    policies: dict[str, PolicyInference],
    identities: list[dict[str, Any]],
    mode: str,
    device: str,
    decision_timeout: float,
    max_windows: int,
    num_tables: int,
    max_batch_size: int,
    batch_wait_ms: float,
    env_workers: int,
    memory_budget: Any,
    temperature: float = DEFAULT_INFERENCE_TEMPERATURE,
    top_p: float = DEFAULT_INFERENCE_TOP_P,
    export_mjai_dir: Any = None,
    match_specs: Sequence[MatchSpec] | None = None,
    cancel: Callable[[], bool] | None = None,
    on_match: Callable[[dict[str, Any], list[dict[str, Any]]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all Arena matches concurrently with shared batched GPU prefix-KV inference."""
    if match_specs is None:
        built_specs: list[MatchSpec] = []
        match_id = 0
        for seed_order, seed in enumerate(seeds):
            for rotation in range(4 if rotate else 1):
                order = tuple((seat - rotation) % 4 for seat in range(4))
                built_specs.append(
                    MatchSpec(
                        match_id=match_id,
                        seed=int(seed),
                        rotation=rotation,
                        order=(order[0], order[1], order[2], order[3]),
                        player_specs=tuple(player_specs),
                        seed_order=seed_order,
                    )
                )
                match_id += 1
        active_specs = built_specs
    else:
        active_specs = list(match_specs)

    if not active_specs:
        return [], {}

    policy_list: list[PolicyInference] = []
    policy_key_to_idx: dict[str, int] = {}
    seen_ids: dict[int, int] = {}
    for spec in player_specs:
        if spec in policies and spec not in policy_key_to_idx:
            pol = policies[spec]
            pid = id(pol)
            if pid not in seen_ids:
                seen_ids[pid] = len(policy_list)
                policy_list.append(pol)
            policy_key_to_idx[spec] = seen_ids[pid]

    mjai_configs = mjai_configs or {}
    has_llm = any(spec in llm_configs for spec in player_specs)
    has_mjai = any(spec in mjai_configs for spec in player_specs)
    use_mp = env_workers >= 1 and not has_llm and not has_mjai and export_mjai_dir is None and bool(policy_list)

    if use_mp:
        return _run_multiprocess_arena(
            active_specs,
            player_specs=player_specs,
            policy_list=policy_list,
            policy_key_to_idx=policy_key_to_idx,
            identities=identities,
            mode=mode,
            decision_timeout=decision_timeout,
            max_windows=max_windows,
            num_tables=num_tables,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            env_workers=env_workers,
            memory_budget=memory_budget,
            temperature=temperature,
            top_p=top_p,
            cancel=cancel,
            on_match=on_match,
        )

    return _run_threaded_arena(
        active_specs,
        player_specs=player_specs,
        llm_configs=llm_configs,
        mjai_configs=mjai_configs,
        policies=policies,
        policy_key_to_idx=policy_key_to_idx,
        identities=identities,
        mode=mode,
        device=device,
        decision_timeout=decision_timeout,
        max_windows=max_windows,
        num_tables=num_tables,
        max_batch_size=max_batch_size,
        batch_wait_ms=batch_wait_ms,
        memory_budget=memory_budget,
        temperature=temperature,
        top_p=top_p,
        export_mjai_dir=export_mjai_dir,
        cancel=cancel,
        on_match=on_match,
    )
