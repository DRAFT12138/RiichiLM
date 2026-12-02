"""Benchmark 1: Nanikiru 601 exact distribution, calibration, efficiency, and mistake export."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import csv
import gc
import json
from pathlib import Path
from typing import Any

import torch

from mahjong.bench._context_eval import (
    evaluate_decision_sample,
    extract_context_features,
    format_action_label,
    prepare_sample_meta,
)
from mahjong.bench.metrics import DistributionAccumulator
from mahjong.bench.models import (
    atomic_write_json,
    atomic_write_text,
    load_bench_policy,
    parse_model_spec,
    resolve_device,
)
from mahjong.contracts import MahjongError
from mahjong.data.mahjong.nanikiru import NanikiruEvalSource
from mahjong.tokenizer import MahjongTokenizer
from mahjong.tokenizer.policy_context import PolicyContextCodec

__all__ = ['run_nanikiru_benchmark']


def _turn_bucket(turn: int | None) -> str:
    if turn is None:
        return 'unknown'
    if turn <= 6:
        return 'turn_early_1_6'
    if turn <= 12:
        return 'turn_mid_7_12'
    return 'turn_late_13_plus'


def _load_question_records(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in (dataset_dir / 'questions.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        records[obj['id']] = obj
    return records


def _format_pct(v: float | None) -> str:
    return '—' if v is None else f'{v * 100:.2f}%'


def _format_f(v: float | None, digits: int = 4) -> str:
    return '—' if v is None else f'{v:.{digits}f}'


def render_nanikiru_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Nanikiru 牌理基准测试报告 ({report['total_questions']} 题)",
        '',
        f"- 数据集：`{report['dataset_dir']}`（SHA-256 验证通过）",
        f"- 计算设备：`{report['device']}`",
        '',
        '| 模型 | Top-1↑ | Top-2↑ | Top-3↑ | 正解平均概率↑ | NLL↓ | 熵 | ECE↓ | Brier↓ | 最大进张率↑ | 漏听率↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in report['models']:
        ov = row['metrics']['overall']
        eff = row['metrics']['efficiency']['overall']
        lines.append(
            f"| {row['identity']['label']} | {_format_pct(ov['top1'])} | {_format_pct(ov['top2'])} | "
            f"{_format_pct(ov['top3'])} | {_format_pct(ov['mean_target_prob'])} | {_format_f(ov['nll'])} | "
            f"{_format_f(ov['mean_entropy'])} | {_format_f(ov['ece'])} | {_format_f(ov['brier'])} | "
            f"{_format_pct(eff['max_ukeire_rate'])} | {_format_pct(eff['missed_tenpai_rate'])} |"
        )
    lines.extend([
        '',
        '## 按题型与巡目分层 (Top-1 准确率)',
        '',
        '| 模型 | discard (586) | riichi_discard (15) | 前巡 (1-6) | 中巡 (7-12) | 末巡 (13+) |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in report['models']:
        grp = row['metrics']['by_group']
        lines.append(
            f"| {row['identity']['label']} | "
            f"{_format_pct(grp.get('kind:discard', {}).get('top1'))} | "
            f"{_format_pct(grp.get('kind:riichi_discard', {}).get('top1'))} | "
            f"{_format_pct(grp.get('turn_early_1_6', {}).get('top1'))} | "
            f"{_format_pct(grp.get('turn_mid_7_12', {}).get('top1'))} | "
            f"{_format_pct(grp.get('turn_late_13_plus', {}).get('top1'))} |"
        )
    lines.append('')
    return '\n'.join(lines)


def run_nanikiru_benchmark(
    model_specs: Sequence[str],
    *,
    dataset_dir: str | Path = 'data/evaluation/nanikiru',
    output_dir: str | Path,
    device: str = 'auto',
    max_questions: int | None = None,
    export_mistakes: bool = True,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run Nanikiru 601 exact distribution + tile-efficiency evaluation on 1 or more models."""
    if not model_specs:
        raise MahjongError('CONFIG_INVALID', '至少需要一个模型规格 (--models)')
    if max_questions is not None and max_questions < 1:
        raise MahjongError('CONFIG_INVALID', 'max_questions 必须为正整数')

    ds_path = Path(dataset_dir)
    out_path = Path(output_dir)
    resolved_device = resolve_device(device)
    parsed_specs = [parse_model_spec(s) for s in model_specs]
    source = NanikiruEvalSource(ds_path, max_sequence_length=8192)
    raw_records = _load_question_records(ds_path)

    codec = MahjongTokenizer()
    ctx_codec = PolicyContextCodec()
    questions = source.questions[:max_questions] if max_questions is not None else source.questions

    prepared: list[tuple[dict[str, Any], dict[str, Any], Any, Any]] = []
    for idx, q in enumerate(questions):
        sid = q['sample_id']
        raw = raw_records.get(sid, {})
        meta = prepare_sample_meta(
            prefix_ids=q['input_ids'],
            raw_candidates=q['candidates'],
            raw_target_indices=q['target_indices'],
            sample_id=sid,
            rules_digest='nanikiru-v1',
            codec=codec,
            context_codec=ctx_codec,
            round_id=idx,
            window_id=idx,
            viewer=0,
        )
        ctx = ctx_codec.decode_policy_prefix(q['input_ids'])
        feats = extract_context_features(ctx, meta, compute_efficiency=True, compute_safety=False)
        prepared.append((q, raw, meta, feats))

    model_results: list[dict[str, Any]] = []
    for p_spec in parsed_specs:
        if cancel is not None and cancel():
            raise MahjongError('CANCELLED', 'Nanikiru 评测已取消')
        loaded = load_bench_policy(p_spec, device=resolved_device)
        identity = dict(loaded.identity)
        acc = DistributionAccumulator()
        mistakes: list[dict[str, Any]] = []
        try:
            for q, raw, meta, feats in prepared:
                if cancel is not None and cancel():
                    raise MahjongError('CANCELLED', 'Nanikiru 评测已取消')
                dist = evaluate_decision_sample(loaded.policy, meta, cancel=cancel)
                probs = [float(x) for x in dist.probs.tolist()]
                turn = raw.get('input', {}).get('turn')
                res = acc.add_decision(
                    probs=probs,
                    target_indices=meta.target_indices,
                    candidate_kinds=meta.candidate_kinds,
                    candidate_tile34=meta.candidate_tile34,
                    candidate_is_tedashi=meta.candidate_is_tedashi,
                    entropy=dist.entropy,
                    normalized_entropy=dist.normalized_entropy,
                    group_key=f"kind:{q['answer_kind']}",
                    is_orasu=feats.is_orasu,
                    safety=feats.safety,
                    efficiency=feats.efficiency,
                )
                tb = _turn_bucket(turn)
                from mahjong.bench.metrics import _CoreStats

                acc.by_group.setdefault(tb, _CoreStats()).add(
                    probs=probs,
                    target_indices=meta.target_indices,
                    entropy=dist.entropy,
                    normalized_entropy=dist.normalized_entropy,
                )

                if export_mistakes and not res['top1_hit']:
                    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
                    mistakes.append({
                        'sample_id': q['sample_id'],
                        'question_id': raw.get('question_id'),
                        'answer_kind': q['answer_kind'],
                        'turn': turn,
                        'hand': raw.get('input', {}).get('hand'),
                        'draw_tile': raw.get('input', {}).get('draw_tile'),
                        'dora_indicators': raw.get('input', {}).get('dora_indicators'),
                        'target_tiles': raw.get('target', {}).get('tiles'),
                        'target_actions': [format_action_label(meta.sorted_actions[i]) for i in meta.target_indices],
                        'target_prob': res['target_prob'],
                        'entropy': dist.entropy,
                        'top3': [
                            {'action': format_action_label(meta.sorted_actions[i]), 'prob': probs[i]}
                            for i in ranked[:3]
                        ],
                        'note': raw.get('target', {}).get('note'),
                    })
        finally:
            del loaded
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if export_mistakes:
            m_path = out_path / 'mistakes' / f"{identity['label']}.jsonl"
            m_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps(m, ensure_ascii=False, allow_nan=False) for m in mistakes]
            atomic_write_text(m_path, ('\n'.join(lines) + '\n') if lines else '')

        summary = acc.summary(include_bins=True)
        model_results.append({
            'identity': identity,
            'metrics': summary,
            'mistake_count': len(mistakes),
        })

    report = {
        'schema': 'mahjong-bench-nanikiru/1',
        'dataset_dir': str(ds_path),
        'total_questions': len(prepared),
        'device': resolved_device,
        'models': model_results,
    }
    atomic_write_json(out_path / 'report.json', report)
    atomic_write_text(out_path / 'summary.md', render_nanikiru_markdown(report))

    csv_path = out_path / 'comparison.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'label', 'decisions', 'top1', 'top2', 'top3', 'mean_target_prob',
            'nll', 'perplexity', 'mean_entropy', 'ece', 'brier',
            'max_ukeire_rate', 'shanten_regression_rate', 'missed_tenpai_rate',
        ])
        for row in model_results:
            ov = row['metrics']['overall']
            eff = row['metrics']['efficiency']['overall']
            writer.writerow([
                row['identity']['label'], ov['decisions'], ov['top1'], ov['top2'], ov['top3'],
                ov['mean_target_prob'], ov['nll'], ov['perplexity'], ov['mean_entropy'],
                ov['ece'], ov['brier'],
                eff['max_ukeire_rate'], eff['shanten_regression_rate'], eff['missed_tenpai_rate'],
            ])
    return report
