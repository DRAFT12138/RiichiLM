"""Read-only filesystem scanner and validator for `mahjong bench` report artifacts."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

from mahjong.contracts import MahjongError

BENCH_SCHEMAS: dict[str, str] = {
    'mahjong-bench-card/1': 'card',
    'mahjong-bench-nanikiru/1': 'nanikiru',
    'mahjong-bench-efficiency/1': 'efficiency',
    'mahjong-bench-offline/1': 'offline',
    'mahjong-bench-paired/1': 'paired',
    'mahjong-bench-ladder/1': 'ladder',
}


def _safe_within_root(path: Path, root_resolved: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if resolved == root_resolved or root_resolved in resolved.parents:
        return resolved
    return None


def _extract_models_and_highlights(kind: str, report: dict[str, Any]) -> tuple[list[str], bool | None, dict[str, Any]]:
    models: list[str] = []
    strength_claim: bool | None = None
    highlights: dict[str, Any] = {}

    if kind == 'nanikiru':
        rows = report.get('models') or []
        models = [str((r.get('identity') or {}).get('label', '?')) for r in rows]
        if rows:
            best = max(rows, key=lambda r: ((r.get('metrics') or {}).get('overall') or {}).get('top1') or -1.0)
            ov = (best.get('metrics') or {}).get('overall') or {}
            highlights = {'top1': ov.get('top1'), 'nll': ov.get('nll'), 'total_questions': report.get('total_questions')}
    elif kind == 'efficiency':
        rows = report.get('models') or []
        models = [str((r.get('identity') or {}).get('label', '?')) for r in rows]
        if rows:
            best = max(rows, key=lambda r: ((r.get('efficiency') or {}).get('overall') or {}).get('max_ukeire_rate') or -1.0)
            ov = (best.get('efficiency') or {}).get('overall') or {}
            highlights = {'max_ukeire_rate': ov.get('max_ukeire_rate'), 'shanten_regression_rate': ov.get('shanten_regression_rate')}
    elif kind == 'offline':
        rows = report.get('models') or []
        models = [str((r.get('identity') or {}).get('label', '?')) for r in rows]
        if rows:
            best = max(rows, key=lambda r: ((r.get('metrics') or {}).get('overall') or {}).get('top1') or -1.0)
            ov = (best.get('metrics') or {}).get('overall') or {}
            highlights = {'top1': ov.get('top1'), 'nll': ov.get('nll')}
    elif kind == 'paired':
        cand = str((report.get('candidate') or {}).get('label', 'candidate'))
        base = str((report.get('baseline') or {}).get('label', 'baseline'))
        models = [cand, base]
        strength_claim = bool(report.get('strength_claim', False))
        du = ((report.get('paired_statistics') or {}).get('rank_utility_delta') or {})
        highlights = {
            'delta_u_mean': du.get('mean'),
            'pvalue': (report.get('paired_statistics') or {}).get('rank_utility_pvalue'),
            'completed_groups': report.get('completed_groups'),
            'target_groups': report.get('target_groups'),
        }
    elif kind == 'ladder':
        board = report.get('leaderboard') or []
        models = [str(r.get('label', '?')) for r in board]
        if board:
            highlights = {
                'top_label': board[0].get('label'),
                'top_elo': board[0].get('pl_elo'),
                'counted_matches': report.get('counted_matches'),
            }
    elif kind == 'card':
        secs = report.get('sections') or {}
        highlights = {'sections': list(secs.keys())}
        seen: list[str] = []
        for sec_name in ('nanikiru', 'efficiency', 'offline'):
            if sec_name in secs:
                for r in secs[sec_name].get('models') or []:
                    lbl = str((r.get('identity') or {}).get('label', '?'))
                    if lbl not in seen:
                        seen.append(lbl)
        if 'paired' in secs:
            p = secs['paired']
            strength_claim = bool(p.get('strength_claim', False))
            for k in ('candidate', 'baseline'):
                lbl = str((p.get(k) or {}).get('label', ''))
                if lbl and lbl not in seen:
                    seen.append(lbl)
        if 'ladder' in secs:
            for r in secs['ladder'].get('leaderboard') or []:
                lbl = str(r.get('label', '?'))
                if lbl not in seen:
                    seen.append(lbl)
        models = seen

    return models, strength_claim, highlights


def _resolve_report_files(target_dir: Path, root_resolved: Path) -> tuple[Path | None, Path | None]:
    for json_name, md_names in (
        ('eval-report.json', ('eval-report.md', 'summary.md')),
        ('report.json', ('summary.md', 'eval-report.md')),
    ):
        cand = target_dir / json_name
        resolved = _safe_within_root(cand, root_resolved)
        if resolved is not None and resolved.is_file():
            md_path = None
            for md_name in md_names:
                md_cand = _safe_within_root(target_dir / md_name, root_resolved)
                if md_cand is not None and md_cand.is_file():
                    md_path = md_cand
                    break
            return resolved, md_path
    return None, None


class BenchCatalog:
    """Discover and serve read-only `mahjong bench` reports under a local root directory."""

    def __init__(self, bench_root: str | Path = 'outputs/bench') -> None:
        self.bench_root = Path(bench_root)

    def _scan_dir(
        self,
        directory: Path,
        root_resolved: Path,
        *,
        depth: int,
        max_depth: int,
        runs: list[dict[str, Any]],
        errors: list[str],
    ) -> None:
        resolved_dir = _safe_within_root(directory, root_resolved)
        if resolved_dir is None or not resolved_dir.is_dir():
            return
        if resolved_dir != root_resolved:
            report_path, md_path = _resolve_report_files(resolved_dir, root_resolved)
            if report_path is not None:
                try:
                    obj = json.loads(report_path.read_text(encoding='utf-8'))
                    schema = obj.get('schema') if isinstance(obj, dict) else None
                    kind = BENCH_SCHEMAS.get(schema) if isinstance(schema, str) else None
                    if kind is not None:
                        rel_id = resolved_dir.relative_to(root_resolved).as_posix()
                        models, strength_claim, highlights = _extract_models_and_highlights(kind, obj)
                        runs.append(
                            dict(
                                run_id=rel_id,
                                kind=kind,
                                schema=schema,
                                title=rel_id,
                                mtime=float(report_path.stat().st_mtime),
                                models=models,
                                strength_claim=strength_claim,
                                highlights=highlights,
                                has_markdown=md_path is not None,
                            )
                        )
                except (OSError, ValueError, TypeError) as exc:
                    errors.append(f'{resolved_dir.name}: {exc}')

        if depth >= max_depth:
            return
        try:
            children = sorted(resolved_dir.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            errors.append(f'{resolved_dir.name}: {exc}')
            return
        for child in children:
            if child.is_dir() and not child.is_symlink():
                self._scan_dir(
                    child,
                    root_resolved,
                    depth=depth + 1,
                    max_depth=max_depth,
                    runs=runs,
                    errors=errors,
                )

    def list_runs(self, *, max_depth: int = 4) -> dict[str, Any]:
        if not self.bench_root.exists() or not self.bench_root.is_dir():
            return dict(bench_root=str(self.bench_root), exists=False, runs=[], errors=[])
        root_resolved = self.bench_root.resolve()
        runs: list[dict[str, Any]] = []
        errors: list[str] = []
        self._scan_dir(root_resolved, root_resolved, depth=0, max_depth=max_depth, runs=runs, errors=errors)
        runs.sort(key=lambda item: (-item['mtime'], item['run_id']))
        return dict(bench_root=str(self.bench_root), exists=True, runs=runs, errors=errors)

    def get_run(self, run_id: str) -> dict[str, Any]:
        if (
            not isinstance(run_id, str)
            or not run_id.strip()
            or '\x00' in run_id
            or '\\' in run_id
            or run_id.startswith('/')
        ):
            raise MahjongError('CONFIG_INVALID', '无效的评估 run_id')
        posix = PurePosixPath(run_id)
        if posix.is_absolute() or any(part in ('', '.', '..') for part in posix.parts):
            raise MahjongError('CONFIG_INVALID', '非法的评估目录路径')

        if not self.bench_root.exists() or not self.bench_root.is_dir():
            raise MahjongError('CONFIG_INVALID', '评估结果根目录不存在')
        root_resolved = self.bench_root.resolve()
        target = self.bench_root.joinpath(*posix.parts)
        resolved_dir = _safe_within_root(target, root_resolved)
        if resolved_dir is None or resolved_dir == root_resolved or not resolved_dir.is_dir():
            raise MahjongError('CONFIG_INVALID', f'未找到评估结果目录: {run_id}')

        report_path, md_path = _resolve_report_files(resolved_dir, root_resolved)
        if report_path is None:
            raise MahjongError('CONFIG_INVALID', f'评估目录缺少报告 JSON: {run_id}')
        try:
            obj = json.loads(report_path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise MahjongError('CONTRACT_MISMATCH', f'读取评估报告失败: {exc}') from exc
        schema = obj.get('schema') if isinstance(obj, dict) else None
        kind = BENCH_SCHEMAS.get(schema) if isinstance(schema, str) else None
        if kind is None:
            raise MahjongError('CONTRACT_MISMATCH', f'不支持的评估报告 schema: {schema!r}')
        md_text = md_path.read_text(encoding='utf-8') if md_path is not None else None
        return dict(
            run_id=resolved_dir.relative_to(root_resolved).as_posix(),
            kind=kind,
            schema=schema,
            mtime=float(report_path.stat().st_mtime),
            report=obj,
            markdown=md_text,
        )
