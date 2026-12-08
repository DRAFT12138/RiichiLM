"""Pure-CPU spawned worker process for concurrent ArenaDecisionBridge execution.

This module intentionally avoids importing torch at top level and masks GPU
devices before importing any inference modules so spawned CPU workers never
initialize CUDA/ROCm drivers alongside the parent GPU process.
"""
from __future__ import annotations

import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['ROCR_VISIBLE_DEVICES'] = ''
os.environ['HIP_VISIBLE_DEVICES'] = ''

from collections import deque
from copy import deepcopy
import hashlib
import time
import traceback
from typing import Any

from mahjong.contracts import MahjongError


def _format_exception(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, MahjongError):
        return dict(
            code=exc.code,
            message=exc.message,
            phase=exc.phase,
            details=deepcopy(exc.details),
            traceback=traceback.format_exc(),
        )
    return dict(
        code='EVALUATION_FAILED',
        message=f'评估执行失败（{type(exc).__name__}）',
        exception_type=type(exc).__name__,
        traceback=traceback.format_exc(),
    )


def _longest_common_prefix(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    hi = min(len(a), len(b))
    if hi <= 0:
        return 0
    if a[:hi] == b[:hi]:
        return hi
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class _WorkerPolicyStub:
    """Minimal controller stub for ArenaDecisionBridge.bind_controllers inside CPU workers."""

    __slots__ = ('binding_digest', 'input_schema', 'source')

    def __init__(self, binding_digest: str, input_schema: str, actor_ref: Any = None) -> None:
        self.binding_digest = binding_digest
        self.input_schema = input_schema
        self.source = {'actor_ref': actor_ref} if actor_ref is not None else None


class _WorkerTableState:
    __slots__ = (
        'match_id', 'seed', 'rotation', 'order', 'bridge', 'random_players',
        'policy_indices', 'decisions', 'rounds', 'windows', 'started',
        'single_round', 'decision_timeout', 'max_windows',
        'last_prefix', 'pending_views', 'pending_response', 'pending_decisions',
        'pending_model_seats', 'pending_legal_digests', 'pending_deadline', 'waiting_infer',
    )

    def __init__(
        self,
        *,
        match_id: int,
        seed: int,
        rotation: int,
        order: tuple[int, int, int, int],
        bridge: Any,
        random_players: dict[int, Any],
        policy_indices: dict[int, int],
        single_round: bool,
        decision_timeout: float,
        max_windows: int,
    ) -> None:
        self.match_id = match_id
        self.seed = seed
        self.rotation = rotation
        self.order = order
        self.bridge = bridge
        self.random_players = random_players
        self.policy_indices = policy_indices
        self.decisions = [0, 0, 0, 0]
        self.rounds = 0
        self.windows = 0
        self.started = time.monotonic()
        self.single_round = single_round
        self.decision_timeout = decision_timeout
        self.max_windows = max_windows
        self.last_prefix: dict[int, tuple[int, ...]] = {}
        self.pending_views: tuple[Any, ...] = ()
        self.pending_response = False
        self.pending_decisions: dict[int, Any] = {}
        self.pending_model_seats: list[int] = []
        self.pending_legal_digests: dict[int, str] = {}
        self.pending_deadline = 0.0
        self.waiting_infer = False


def _env_worker_main(
    conn: Any,
    policy_metas: list[dict[str, str]],
    mode: str,
    decision_timeout: float,
    max_windows: int,
) -> None:
    """Spawned pure-CPU worker multiplexing concurrent ArenaDecisionBridge matches."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['ROCR_VISIBLE_DEVICES'] = ''
    os.environ['HIP_VISIBLE_DEVICES'] = ''

    from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
    from mahjong.arena.players import RandomPlayer, check_deadline
    from mahjong.inference.policy import GeneratedDecision, legal_digest

    profile = profile_for(mode)
    stubs = [_WorkerPolicyStub(m['binding_digest'], m['input_schema'], m.get('actor_ref')) for m in policy_metas]
    single_round = mode == 'single'
    tables: dict[int, _WorkerTableState] = {}
    ready: deque[int] = deque()
    stopped = False

    def _finish_table(
        tbl: _WorkerTableState,
        *,
        status: str,
        error: dict[str, Any] | None = None,
        scores: list[int] | None = None,
        ranks: list[int] | None = None,
        pool: int | None = None,
    ) -> None:
        tables.pop(tbl.match_id, None)
        style_stats = None
        if status == 'complete':
            try:
                from mahjong.bench.metrics import extract_match_style_stats

                style_stats = extract_match_style_stats(tbl.bridge.export_mjai_log())
            except Exception:
                style_stats = None
        outcome = dict(
            match_id=tbl.match_id,
            status=status,
            error=error,
            seed=tbl.seed,
            rotation=tbl.rotation,
            player_indices=list(tbl.order),
            rounds=tbl.rounds,
            windows=tbl.windows,
            seconds=time.monotonic() - tbl.started,
            scores=scores,
            ranks=ranks,
            unclaimed_kyotaku=pool,
            decisions=tbl.decisions,
            llm_stats=[None, None, None, None],
            style_stats=style_stats,
        )
        conn.send(('match_done', tbl.match_id, outcome))

    def _start_match(msg: tuple[Any, ...]) -> None:
        _, match_id, seed, rotation, order, seat_kinds = msg
        bridge = ArenaDecisionBridge(profile, model_binding_digest='arena-non-model')
        controllers = []
        random_players: dict[int, RandomPlayer] = {}
        policy_indices: dict[int, int] = {}
        for seat, kind_info in enumerate(seat_kinds):
            if kind_info is None:
                derived = int.from_bytes(hashlib.sha256(f'arena/random/v1:{seed}:{seat}'.encode()).digest(), 'big')
                random_players[seat] = RandomPlayer(derived)
                controllers.append(('random', None))
            else:
                pidx = int(kind_info)
                policy_indices[seat] = pidx
                controllers.append(('model', stubs[pidx]))
        bridge.bind_controllers(controllers)
        tbl = _WorkerTableState(
            match_id=match_id,
            seed=seed,
            rotation=rotation,
            order=order,
            bridge=bridge,
            random_players=random_players,
            policy_indices=policy_indices,
            single_round=single_round,
            decision_timeout=decision_timeout,
            max_windows=max_windows,
        )
        try:
            bridge.reset(seed=seed)
        except Exception as exc:
            _finish_table(tbl, status='failed', error=_format_exception(exc))
            return
        tables[match_id] = tbl
        ready.append(match_id)

    def _step_table(match_id: int) -> None:
        tbl = tables.get(match_id)
        if tbl is None or tbl.waiting_infer:
            return
        bridge = tbl.bridge
        try:
            while True:
                views = bridge.decision_views()
                if not views:
                    tbl.rounds += 1
                    result = bridge.round_result()
                    if tbl.single_round:
                        _finish_table(
                            tbl,
                            status='complete',
                            scores=result['scores'],
                            pool=result['kyotaku'],
                        )
                        return
                    if bridge.next_round().status == 'game_ended':
                        final = bridge.public_table(0)['final']
                        _finish_table(
                            tbl,
                            status='complete',
                            scores=final['scores'],
                            ranks=final['ranks'],
                            pool=0,
                        )
                        return
                    continue

                if tbl.windows >= tbl.max_windows:
                    raise MahjongError('EVALUATION_FAILED', '对局超过窗口预算')

                response = bridge.is_response_window()
                decisions: dict[int, Any] = {}
                model_reqs: list[tuple[Any, ...]] = []
                model_seats: list[int] = []
                legal_digests: dict[int, str] = {}
                deadline = time.monotonic() + tbl.decision_timeout

                for view in views:
                    seat = view.key.viewer
                    if response and len(view.legal_moves) == 1 and view.legal_moves[0].action.kind == 'A_PASS':
                        continue
                    rp = tbl.random_players.get(seat)
                    if rp is not None:
                        choice = rp.choose(view, deadline=deadline)
                        check_deadline(deadline)
                        decisions[seat] = bridge.select_legal(view.key, choice.execution_ref)
                        tbl.decisions[seat] += 1
                    else:
                        prefix_ids = view.prefix_ids
                        prev = tbl.last_prefix.get(seat, ())
                        common_len = _longest_common_prefix(prev, prefix_ids)
                        delta_ids = prefix_ids[common_len:]
                        tbl.last_prefix[seat] = prefix_ids

                        meta = bridge._view_legal_meta.get(seat)
                        if meta is not None and meta[0] is view:
                            suffixes, leg_digest = meta[1], meta[2]
                        else:
                            suffixes = tuple(
                                sorted(bridge._codec._encode_action_suffix_tuple(m.action) for m in view.legal_moves)
                            )
                            leg_digest = legal_digest(view, suffixes)
                        w = view.key.window
                        w_tuple = (w.env_instance_id, w.game_id, w.round_id, w.window_id, w.state_revision)
                        rem_timeout = max(0.0, deadline - time.monotonic())
                        model_reqs.append((
                            seat,
                            tbl.policy_indices[seat],
                            w_tuple,
                            view.rules_digest,
                            common_len,
                            delta_ids,
                            suffixes,
                            leg_digest,
                            rem_timeout,
                        ))
                        model_seats.append(seat)
                        legal_digests[seat] = leg_digest

                if not model_reqs:
                    if response:
                        bridge.apply_responses(views[0].key.window, decisions)
                    else:
                        bridge.apply(decisions[views[0].key.viewer])
                    tbl.windows += 1
                    continue

                tbl.pending_views = views
                tbl.pending_response = response
                tbl.pending_decisions = decisions
                tbl.pending_model_seats = model_seats
                tbl.pending_legal_digests = legal_digests
                tbl.pending_deadline = deadline
                tbl.waiting_infer = True
                conn.send(('infer_window', match_id, model_reqs))
                return
        except MahjongError as exc:
            status = 'cancelled' if exc.code == 'CANCELLED' else 'failed'
            _finish_table(tbl, status=status, error=_format_exception(exc))
        except Exception as exc:
            _finish_table(tbl, status='failed', error=_format_exception(exc))

    def _apply_infer_result(msg: tuple[Any, ...]) -> None:
        _, match_id, ok, payload = msg
        tbl = tables.get(match_id)
        if tbl is None:
            return
        tbl.waiting_infer = False
        if not ok:
            code, message, phase, details = payload
            status = 'cancelled' if code == 'CANCELLED' else 'failed'
            _finish_table(
                tbl,
                status=status,
                error=dict(code=code, message=message, phase=phase, details=details, traceback=''),
            )
            return

        bridge = tbl.bridge
        try:
            check_deadline(tbl.pending_deadline)
            view_by_seat = {v.key.viewer: v for v in tbl.pending_views}
            decisions = tbl.pending_decisions
            for seat, res_tuple in zip(tbl.pending_model_seats, payload):
                (
                    cand_idx,
                    suffix_ids,
                    token_logprobs,
                    model_action_lp,
                    binding_digest,
                    behavior_action_lp,
                    actor_ref,
                ) = res_tuple
                view = view_by_seat[seat]
                gen = GeneratedDecision(
                    key=view.key,
                    legal_set_digest=tbl.pending_legal_digests[seat],
                    candidate_index=cand_idx,
                    suffix_ids=suffix_ids,
                    token_logprobs=token_logprobs,
                    model_action_logprob=model_action_lp,
                    finish_reason='end_decision',
                    model_binding_digest=binding_digest,
                    sampling='categorical',
                    behavior_action_logprob=behavior_action_lp,
                    actor_ref=actor_ref,
                )
                decisions[seat] = bridge.bind_result(view, gen)
                tbl.decisions[seat] += 1

            if tbl.pending_response:
                bridge.apply_responses(tbl.pending_views[0].key.window, decisions)
            else:
                bridge.apply(decisions[tbl.pending_views[0].key.viewer])
            tbl.windows += 1
            tbl.pending_views = ()
            tbl.pending_decisions = {}
            tbl.pending_model_seats = []
            tbl.pending_legal_digests = {}
            ready.append(match_id)
        except MahjongError as exc:
            status = 'cancelled' if exc.code == 'CANCELLED' else 'failed'
            _finish_table(tbl, status=status, error=_format_exception(exc))
        except Exception as exc:
            _finish_table(tbl, status='failed', error=_format_exception(exc))

    def _ingest(msg: Any) -> None:
        nonlocal stopped
        tag = msg[0]
        if tag == 'stop':
            stopped = True
        elif tag == 'start_match':
            _start_match(msg)
        elif tag == 'infer_result':
            _apply_infer_result(msg)

    try:
        while not stopped:
            while conn.poll(0):
                _ingest(conn.recv())
                if stopped:
                    return
            if ready:
                mid = ready.popleft()
                _step_table(mid)
            else:
                _ingest(conn.recv())
    except EOFError:
        return
    finally:
        try:
            conn.close()
        except Exception:
            pass
