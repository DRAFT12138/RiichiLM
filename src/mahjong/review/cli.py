"""CLI entry point for offline MJAI paipu replay and policy review."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mahjong.arena.players import load_model_policy
from mahjong.contracts import MahjongError
from mahjong.inference.policy import PolicyInference
from .analyzer import (
    ReviewOptions,
    analyze_mjai_game,
    assemble_review_report,
    compare_review_reports,
    evaluate_selected_decisions,
    select_review_decisions,
)
from .render import render_review_html, render_review_markdown
from .replay import parse_mjai_jsonl, replay_mjai_game


def register_review_cli(parser: Any) -> None:
    parser.add_argument('--mjai', required=True, help='输入 MJAI JSONL 牌谱路径')
    parser.add_argument(
        '--model',
        required=True,
        help='复盘模型：weights:<文件>、checkpoint:<目录> 或 actor:<目录>',
    )
    parser.add_argument(
        '--compare-model',
        default=None,
        help='可选对比模型 B：weights:<文件>、checkpoint:<目录> 或 actor:<目录>',
    )
    parser.add_argument('--model-label', default=None, help='主模型 A 展示标签')
    parser.add_argument('--compare-label', default=None, help='对比模型 B 展示标签')
    parser.add_argument('--mode', choices=('single', 'tonpuu', 'hanchan'), default='hanchan')
    parser.add_argument('--seat', choices=('0', '1', '2', '3', 'all'), default='all')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda:0'), default='auto')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--include-forced', action='store_true', help='是否包含唯一合法动作的强制决策')
    parser.add_argument('--output', required=True, help='输出目录（写入 report.json / summary.md / report.html）')


def _resolve_device(requested: str) -> str:
    if requested != 'auto':
        return requested
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return 'cuda:0'
    return 'cpu'


def _load_review_policy(model_spec: str, *, device: str) -> PolicyInference:
    if model_spec.startswith(('weights:', 'checkpoint:')):
        kind, path = model_spec.split(':', 1)
        if not path:
            raise MahjongError('CONFIG_INVALID', '模型路径不能为空')
        return load_model_policy(Path(path).resolve(), kind=kind, device=device)
    if model_spec.startswith('actor:'):
        path = model_spec.split(':', 1)[1]
        if not path:
            raise MahjongError('CONFIG_INVALID', 'Actor 快照路径不能为空')
        return PolicyInference.from_actor_snapshot(Path(path).resolve(), device=device)
    raise MahjongError('CONFIG_INVALID', '模型格式须为 weights:<文件>、checkpoint:<目录> 或 actor:<目录>')


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def dispatch_review_cli(options: Any, *, cancel: Any = None) -> int:
    if type(options.top_k) is not int or options.top_k < 1:
        raise MahjongError('CONFIG_INVALID', 'top_k 必须为正整数')
    device = _resolve_device(options.device)
    seats = (0, 1, 2, 3) if options.seat == 'all' else (int(options.seat),)

    events = parse_mjai_jsonl(Path(options.mjai))
    replayed = replay_mjai_game(events, mode=options.mode, seats=seats)

    rev_opts = ReviewOptions(
        seats=seats,
        top_k=options.top_k,
        include_forced=bool(options.include_forced),
    )
    compare_spec = getattr(options, 'compare_model', None)
    if compare_spec:
        selected = select_review_decisions(replayed, rev_opts)
        policy_a = _load_review_policy(options.model, device=device)
        decs_a, probs_a = evaluate_selected_decisions(replayed, policy_a, selected, options=rev_opts, cancel=cancel)
        del policy_a
        import gc
        gc.collect()
        if device == 'cuda:0':
            import torch
            torch.cuda.empty_cache()

        policy_b = _load_review_policy(compare_spec, device=device)
        decs_b, probs_b = evaluate_selected_decisions(replayed, policy_b, selected, options=rev_opts, cancel=cancel)
        del policy_b
        report_a = assemble_review_report(replayed, decs_a, options=rev_opts)
        report_b = assemble_review_report(replayed, decs_b, options=rev_opts)
        label_a = getattr(options, 'model_label', None) or Path(options.model.split(':', 1)[1]).name
        label_b = getattr(options, 'compare_label', None) or Path(compare_spec.split(':', 1)[1]).name
        report = compare_review_reports(report_a, probs_a, report_b, probs_b, label_a=label_a, label_b=label_b)
    else:
        policy = _load_review_policy(options.model, device=device)
        report = analyze_mjai_game(
            replayed,
            policy,
            options=rev_opts,
            cancel=cancel,
        )

    out_dir = Path(options.output)
    _atomic_write(
        out_dir / 'report.json',
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
    )
    _atomic_write(out_dir / 'summary.md', render_review_markdown(report))
    _atomic_write(out_dir / 'report.html', render_review_html(report))
    ov = report['overall_summary']
    top1 = '—' if ov['top1_agreement'] is None else f"{ov['top1_agreement'] * 100:.1f}%"
    print(
        f"复盘完成: decisions={ov['decisions_analyzed']} top1={top1} "
        f"mistakes={ov['mistake_count']} output={out_dir}",
        flush=True,
    )
    return 0
