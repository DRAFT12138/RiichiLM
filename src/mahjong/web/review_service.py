"""Ephemeral subprocess manager for Web MJAI paipu review jobs."""
from __future__ import annotations

from copy import deepcopy
import multiprocessing
from pathlib import Path
import threading
import uuid
from typing import Any

from mahjong.contracts import MahjongError


def _review_worker_main(conn: Any, payload: dict[str, Any]) -> None:
    try:
        import gc
        import torch
        from mahjong.arena.players import load_model_policy
        from mahjong.arena.memory import ModelMemoryBudget
        from mahjong.review import ReviewOptions, parse_mjai_jsonl, replay_mjai_game
        from mahjong.review.analyzer import (
            assemble_review_report,
            compare_review_reports,
            evaluate_selected_decisions,
            select_review_decisions,
        )
        from mahjong.arena.bridge import profile_for

        if payload['device'] == 'cpu':
            torch.set_num_threads(1)

        events = parse_mjai_jsonl(payload['mjai_jsonl'])
        seats = (0, 1, 2, 3) if payload['seat'] == 'all' else (int(payload['seat']),)
        replayed = replay_mjai_game(events, mode=payload['mode'], seats=seats)

        rev_opts = ReviewOptions(seats=seats, top_k=payload['top_k'])
        selected = select_review_decisions(replayed, rev_opts)
        compare_item = payload.get('compare_model_item')
        total_steps = len(selected) * (2 if compare_item is not None else 1)

        def on_progress(done: int, total: int) -> None:
            conn.send(dict(type='progress', done=int(done), total=int(total)))

        on_progress(0, total_steps)

        item_a = payload['model_item']
        kind_a = 'weights' if item_a.get('kind') == 'weights' else 'checkpoint'
        memory_budget = ModelMemoryBudget(payload['device'], payload['gpu_memory_gib'])
        policy_a = load_model_policy(
            item_a['path'],
            kind=kind_a,
            device=payload['device'],
            memory_budget=memory_budget,
        )
        if kind_a == 'checkpoint':
            policy_a.verify_training_profile(profile_for('hanchan'))

        decs_a, probs_a = evaluate_selected_decisions(
            replayed,
            policy_a,
            selected,
            options=rev_opts,
            progress_cb=on_progress,
            progress_offset=0,
            progress_total=total_steps,
        )
        report_a = assemble_review_report(replayed, decs_a, options=rev_opts)

        if compare_item is not None:
            del policy_a
            gc.collect()
            if payload['device'] == 'cuda:0' and torch.cuda.is_available():
                torch.cuda.empty_cache()

            kind_b = 'weights' if compare_item.get('kind') == 'weights' else 'checkpoint'
            budget_b = ModelMemoryBudget(payload['device'], payload['gpu_memory_gib'])
            policy_b = load_model_policy(
                compare_item['path'],
                kind=kind_b,
                device=payload['device'],
                memory_budget=budget_b,
            )
            if kind_b == 'checkpoint':
                policy_b.verify_training_profile(profile_for('hanchan'))

            decs_b, probs_b = evaluate_selected_decisions(
                replayed,
                policy_b,
                selected,
                options=rev_opts,
                progress_cb=on_progress,
                progress_offset=len(selected),
                progress_total=total_steps,
            )
            report_b = assemble_review_report(replayed, decs_b, options=rev_opts)
            report = compare_review_reports(
                report_a,
                probs_a,
                report_b,
                probs_b,
                label_a=str(item_a.get('checkpoint_id') or item_a.get('id') or 'Model A'),
                label_b=str(compare_item.get('checkpoint_id') or compare_item.get('id') or 'Model B'),
            )
        else:
            report = report_a

        conn.send(dict(type='done', report=report))
    except EOFError:
        pass
    except Exception as exc:
        conn.send(dict(type='error', error=str(exc)))
    finally:
        try:
            conn.close()
        except Exception:
            pass


class ReviewManager:
    """Single-active-job in-memory review orchestrator scoped to the current Web page."""

    def __init__(self, session: Any, *, worker_target: Any = _review_worker_main) -> None:
        self._session = session
        self._worker_target = worker_target
        self._lock = threading.RLock()
        self._job: dict[str, Any] | None = None
        self._proc: multiprocessing.Process | None = None
        self._conn: Any = None
        self._reader: threading.Thread | None = None

    def _stop_locked(self) -> None:
        proc = self._proc
        conn = self._conn
        reader = self._reader
        self._proc = None
        self._conn = None
        self._reader = None
        if proc is not None:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2)
            proc.close()
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=1)

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()
            self._job = None

    def start(
        self,
        *,
        page_id: str | None,
        mjai_jsonl: Any,
        model_id: Any,
        compare_model_id: Any = None,
        seat: Any = 'all',
        mode: Any = 'hanchan',
        top_k: Any = 5,
    ) -> dict[str, Any]:
        with self._lock:
            with self._session.lock:
                self._session._owner(page_id)
                if not isinstance(mjai_jsonl, str) or not mjai_jsonl.strip():
                    raise MahjongError('CONFIG_INVALID', '请提供非空的 MJAI JSONL 牌谱内容')
                if len(mjai_jsonl.encode('utf-8')) > 4 * 1024 * 1024:
                    raise MahjongError('CONFIG_INVALID', 'MJAI 牌谱大小不能超过 4 MiB')
                if not isinstance(model_id, str) or not model_id.strip():
                    raise MahjongError('CONFIG_INVALID', '请选择用于复盘的本地模型')
                if compare_model_id is not None and (not isinstance(compare_model_id, str)):
                    raise MahjongError('CONFIG_INVALID', '对比模型 ID 格式无效')
                if seat not in ('0', '1', '2', '3', 'all'):
                    raise MahjongError('CONFIG_INVALID', '复盘席位必须为 0..3 或 all')
                if mode not in ('single', 'tonpuu', 'hanchan'):
                    raise MahjongError('CONFIG_INVALID', '复盘赛制必须为 single、tonpuu 或 hanchan')
                if type(top_k) is not int or not 1 <= top_k <= 20:
                    raise MahjongError('CONFIG_INVALID', 'top_k 必须为 1–20 的整数')
                model_item = self._session.catalog.resolve(model_id)
                compare_model_item = (
                    self._session.catalog.resolve(compare_model_id)
                    if isinstance(compare_model_id, str) and compare_model_id.strip()
                    else None
                )
                device = self._session.device
                gpu_memory_gib = self._session.gpu_memory_gib

            self._stop_locked()
            job_id = uuid.uuid4().hex
            job = dict(
                job_id=job_id,
                page_id=page_id,
                status='running',
                progress_done=0,
                progress_total=0,
                error=None,
                report=None,
            )
            self._job = job

            ctx = multiprocessing.get_context('spawn')
            parent, child = ctx.Pipe()
            payload = dict(
                mjai_jsonl=mjai_jsonl,
                model_item=model_item,
                compare_model_item=compare_model_item,
                seat=seat,
                mode=mode,
                top_k=top_k,
                device=device,
                gpu_memory_gib=gpu_memory_gib,
            )
            proc = ctx.Process(target=self._worker_target, args=(child, payload), daemon=True)
            self._proc = proc
            self._conn = parent
            try:
                proc.start()
            except Exception:
                parent.close()
                self._proc = None
                self._conn = None
                self._job = None
                raise
            finally:
                child.close()

            def _pump() -> None:
                while True:
                    try:
                        if not parent.poll(0.05):
                            with self._lock:
                                if self._job is not job or self._proc is None:
                                    return
                                if not self._proc.is_alive():
                                    if job['status'] == 'running':
                                        job['status'] = 'failed'
                                        job['error'] = '复盘进程意外退出，请重试'
                                    return
                            continue
                        msg = parent.recv()
                    except (EOFError, BrokenPipeError, OSError):
                        with self._lock:
                            if self._job is job and job['status'] == 'running':
                                job['status'] = 'failed'
                                job['error'] = '复盘进程连接中断，请重试'
                        return
                    with self._lock:
                        if self._job is not job:
                            return
                        kind = msg.get('type')
                        if kind == 'progress':
                            job['progress_done'] = msg['done']
                            job['progress_total'] = msg['total']
                        elif kind == 'done':
                            job['status'] = 'done'
                            job['report'] = msg['report']
                            return
                        elif kind == 'error':
                            job['status'] = 'failed'
                            job['error'] = msg.get('error') or '复盘分析失败'
                            return

            reader = threading.Thread(target=_pump, name='web-review-pump', daemon=True)
            self._reader = reader
            reader.start()
            return dict(job_id=job_id, status='running')

    def status(self, *, page_id: str | None, job_id: str | None) -> dict[str, Any]:
        with self._lock:
            with self._session.lock:
                self._session._owner(page_id)
            if self._job is None or self._job['job_id'] != job_id or self._job['page_id'] != page_id:
                raise MahjongError('STALE_DECISION', '复盘任务不存在或已过期')
            return deepcopy(
                dict(
                    job_id=self._job['job_id'],
                    status=self._job['status'],
                    progress_done=self._job['progress_done'],
                    progress_total=self._job['progress_total'],
                    error=self._job['error'],
                    report=self._job['report'],
                )
            )

    def cancel(self, *, page_id: str | None, job_id: str | None) -> dict[str, Any]:
        with self._lock:
            with self._session.lock:
                self._session._owner(page_id)
            if self._job is None or self._job['job_id'] != job_id or self._job['page_id'] != page_id:
                raise MahjongError('STALE_DECISION', '复盘任务不存在或已过期')
            self._stop_locked()
            self._job['status'] = 'cancelled'
            return dict(job_id=job_id, status='cancelled')
