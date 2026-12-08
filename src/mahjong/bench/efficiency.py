"""Benchmark 2: Pure rule-engine objective Tile Efficiency (Shanten & Ukeire) benchmark."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import csv
import gc
from pathlib import Path
from typing import Any

import torch

from mahjong.bench._context_eval import (
    evaluate_decision_sample,
    extract_context_features,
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
from mahjong.bench.offline import OfflineSample, load_offline_samples
from mahjong.contracts import MahjongError
from mahjong.data.mahjong.nanikiru import NanikiruEvalSource
from mahjong.inference.prefix_cache import PrefixCache
from mahjong.tokenizer import MahjongTokenizer
from mahjong.tokenizer.policy_context import PolicyContextCodec

__all__ = ['run_efficiency_benchmark']


def _load_nanikiru_efficiency_samples(
    dataset_dir: Path,
    *,
    max_samples: int | None,
) -> tuple[list[OfflineSample], dict[str, Any]]:
    source = NanikiruEvalSource(dataset_dir, max_sequence_length=8192)
    codec = MahjongTokenizer()
    ctx_codec = PolicyContextCodec()
    questions = source.questions[:max_samples] if max_samples is not None else source.questions
    samples: list[OfflineSample] = []
    for idx, q in enumerate(questions):
        meta = prepare_sample_meta(
            prefix_ids=q['input_ids'],
            raw_candidates=q['candidates'],
            raw_target_indices=q['target_indices'],
            sample_id=q['sample_id'],
            rules_digest='nanikiru-v1',
            codec=codec,
            context_codec=ctx_codec,
            round_id=idx,
            window_id=idx,
            viewer=0,
        )
        ctx = ctx_codec.decode_policy_prefix(q['input_ids'])
        feats = extract_context_features(ctx, meta, compute_efficiency=True, compute_safety=False)
        if feats.efficiency is not None:
            samples.append(
                OfflineSample(
                    game_key=q['sample_id'],
                    viewer=0,
                    meta=meta,
                    features=feats,
                )
            )
    if not samples:
        raise MahjongError('EMPTY_VALIDATION_DATA', 'Nanikiru 数据集中未找到有效牌效决策')
    return samples, {
        'source_kind': 'nanikiru',
        'dataset_dir': str(dataset_dir),
        'decisions': len(samples),
    }


def _fmt_pct(v: float | None) -> str:
    return '—' if v is None else f'{v * 100:.2f}%'


def _fmt_f(v: float | None, d: int = 3) -> str:
    return '—' if v is None else f'{v:.{d}f}'


def render_efficiency_markdown(report: dict[str, Any]) -> str:
    src = report['source']
    lines = [
        '# 纯规则引擎客观牌效基准报告 (Shanten & Ukeire)',
        '',
        f"- 数据来源：`{src['source_kind']}`（共 {src['decisions']} 个非强制切牌决策；真值由 `riichienv.calculate_shanten` 实时计算，无人类主观偏置）",
        f"- 计算设备：`{report['device']}`",
        '',
        '| 模型 | 决策数 | 最大进张一致率↑ | 最小向听维持率↑ | 向听倒退率↓ | 均进张损失(张)↓ | 期望进张损失(张)↓ | 漏听率↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in report['models']:
        eff = row['efficiency']['overall']
        lines.append(
            f"| {row['identity']['label']} | {eff['decisions']} | {_fmt_pct(eff['max_ukeire_rate'])} | "
            f"{_fmt_pct(eff['min_shanten_rate'])} | {_fmt_pct(eff['shanten_regression_rate'])} | "
            f"{_fmt_f(eff['mean_ukeire_loss'])} | {_fmt_f(eff['expected_ukeire_loss'])} | "
            f"{_fmt_pct(eff['missed_tenpai_rate'])} |"
        )
    lines.extend([
        '',
        '## 按向听数分层 (最大进张一致率↑)',
        '',
        '| 模型 | 听牌 (0向听) | 1向听 | 2向听 | 3+向听 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in report['models']:
        bs = row['efficiency']['by_shanten']
        lines.append(
            f"| {row['identity']['label']} | "
            f"{_fmt_pct(bs['0']['max_ukeire_rate'])} | "
            f"{_fmt_pct(bs['1']['max_ukeire_rate'])} | "
            f"{_fmt_pct(bs['2']['max_ukeire_rate'])} | "
            f"{_fmt_pct(bs['3+']['max_ukeire_rate'])} |"
        )
    lines.append('')
    return '\n'.join(lines)


def run_efficiency_benchmark(
    model_specs: Sequence[str],
    *,
    source: str = 'nanikiru',
    dataset_dir: str | Path | None = None,
    corpus_dir: str | Path | None = None,
    mjai_dir: str | Path | None = None,
    source_prefix: str | None = None,
    mode: str = 'hanchan',
    max_games: int | None = None,
    max_samples: int | None = None,
    sample_seed: int = 20261202,
    output_dir: str | Path,
    device: str = 'auto',
    use_prefix_cache: bool = True,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run objective rule-engine tile efficiency evaluation across 1 or more models."""
    if not model_specs:
        raise MahjongError('CONFIG_INVALID', '至少需要一个模型规格 (--models)')
    if source not in ('nanikiru', 'corpus', 'mjai-dir'):
        raise MahjongError('CONFIG_INVALID', f'不支持的牌效数据源: {source}')

    resolved_device = resolve_device(device)
    parsed_specs = [parse_model_spec(s) for s in model_specs]
    out_path = Path(output_dir)

    if source == 'nanikiru':
        if dataset_dir is None:
            raise MahjongError('CONFIG_INVALID', '--source nanikiru 需要提供 --dataset-dir')
        samples, source_meta = _load_nanikiru_efficiency_samples(Path(dataset_dir), max_samples=max_samples)
        use_cache_loop = False
    elif source == 'corpus':
        if corpus_dir is None:
            raise MahjongError('CONFIG_INVALID', '--source corpus 需要提供 --corpus')
        samples, source_meta = load_offline_samples(
            corpus_dir=corpus_dir,
            source_prefix=source_prefix,
            max_games=max_games,
            max_samples=max_samples or 2000,
            sample_seed=sample_seed,
            compute_efficiency=True,
            compute_safety=False,
            only_free_discards=True,
            cancel=cancel,
        )
        use_cache_loop = use_prefix_cache
    else:
        if mjai_dir is None:
            raise MahjongError('CONFIG_INVALID', '--source mjai-dir 需要提供 --mjai-dir')
        samples, source_meta = load_offline_samples(
            mjai_dir=mjai_dir,
            mode=mode,
            max_games=max_games,
            max_samples=max_samples,
            compute_efficiency=True,
            compute_safety=False,
            only_free_discards=True,
            cancel=cancel,
        )
        use_cache_loop = use_prefix_cache

    model_results: list[dict[str, Any]] = []
    for p_spec in parsed_specs:
        if cancel is not None and cancel():
            raise MahjongError('CANCELLED', '牌效评测已取消')
        loaded = load_bench_policy(p_spec, device=resolved_device)
        identity = dict(loaded.identity)
        acc = DistributionAccumulator()
        caches: dict[tuple[str, int], PrefixCache] = {}
        last_game: str | None = None
        try:
            for sample in samples:
                if cancel is not None and cancel():
                    raise MahjongError('CANCELLED', '牌效评测已取消')
                if sample.game_key != last_game:
                    caches.clear()
                    last_game = sample.game_key
                cache = None
                if use_cache_loop:
                    cache = caches.setdefault((sample.game_key, sample.viewer), PrefixCache())
                dist = evaluate_decision_sample(loaded.policy, sample.meta, prefix_cache=cache, cancel=cancel)
                probs = [float(x) for x in dist.probs.tolist()]
                acc.add_decision(
                    probs=probs,
                    target_indices=sample.meta.target_indices,
                    candidate_kinds=sample.meta.candidate_kinds,
                    candidate_tile34=sample.meta.candidate_tile34,
                    candidate_is_tedashi=sample.meta.candidate_is_tedashi,
                    entropy=dist.entropy,
                    normalized_entropy=dist.normalized_entropy,
                    is_orasu=sample.features.is_orasu,
                    safety=None,
                    efficiency=sample.features.efficiency,
                )
        finally:
            caches.clear()
            del loaded
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        summary = acc.summary(include_bins=False)
        model_results.append({
            'identity': identity,
            'efficiency': summary['efficiency'],
        })

    report = {
        'schema': 'mahjong-bench-efficiency/1',
        'source': source_meta,
        'device': resolved_device,
        'models': model_results,
    }
    atomic_write_json(out_path / 'report.json', report)
    atomic_write_text(out_path / 'summary.md', render_efficiency_markdown(report))

    csv_path = out_path / 'comparison.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'label', 'decisions', 'max_ukeire_rate', 'min_shanten_rate',
            'shanten_regression_rate', 'mean_ukeire_loss', 'expected_ukeire_loss',
            'tenpai_opportunities', 'missed_tenpai', 'missed_tenpai_rate',
            'sh0_max_ukeire', 'sh1_max_ukeire', 'sh2_max_ukeire', 'sh3plus_max_ukeire',
        ])
        for row in model_results:
            eff = row['efficiency']['overall']
            bs = row['efficiency']['by_shanten']
            writer.writerow([
                row['identity']['label'], eff['decisions'], eff['max_ukeire_rate'],
                eff['min_shanten_rate'], eff['shanten_regression_rate'],
                eff['mean_ukeire_loss'], eff['expected_ukeire_loss'],
                eff['tenpai_opportunities'], eff['missed_tenpai'], eff['missed_tenpai_rate'],
                bs['0']['max_ukeire_rate'], bs['1']['max_ukeire_rate'],
                bs['2']['max_ukeire_rate'], bs['3+']['max_ukeire_rate'],
            ])
    return report
