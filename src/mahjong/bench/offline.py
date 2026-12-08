"""Benchmark 3: Multi-scenario offline alignment, calibration, and 6-axis style fingerprint."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import csv
from dataclasses import dataclass
import gc
from pathlib import Path
import random
from typing import Any

import torch

from mahjong.bench._context_eval import (
    DecisionFeatures,
    PreparedSampleMeta,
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
from mahjong.contracts import MahjongError
from mahjong.inference.prefix_cache import PrefixCache
from mahjong.review.replay import parse_mjai_jsonl, replay_mjai_game
from mahjong.tokenizer import MahjongTokenizer
from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA, PolicyContextCodec

__all__ = [
    'OfflineSample',
    'load_offline_samples',
    'run_offline_benchmark',
]


@dataclass(frozen=True)
class OfflineSample:
    game_key: str
    viewer: int
    meta: PreparedSampleMeta
    features: DecisionFeatures


def _load_corpus_samples(
    corpus_dir: Path,
    *,
    source_prefix: str | None,
    max_games: int | None,
    max_samples: int | None,
    sample_seed: int,
    compute_efficiency: bool,
    compute_safety: bool,
    only_free_discards: bool,
    cancel: Callable[[], bool] | None,
) -> tuple[list[OfflineSample], dict[str, Any]]:
    from mahjong.data.mahjong.policy import _Dataset

    dataset = _Dataset(
        corpus_dir,
        validation_fraction=0.02,
        split_seed=20261018,
        max_sequence_length=8192,
        input_schema=CONTEXT_SCHEMA,
    )
    codec = MahjongTokenizer()
    ctx_codec = PolicyContextCodec()
    try:
        val_indices = [int(i) for i in dataset.split_indices(True).tolist()]
        if source_prefix:
            val_indices = [
                i
                for i in val_indices
                if dataset.games[i][0].startswith(source_prefix)
                or any(part.startswith(source_prefix) for part in str(dataset.games[i][1]).split(':'))
            ]
        if not val_indices:
            raise MahjongError('EMPTY_VALIDATION_DATA', f'validation split 中无匹配样本 (source_prefix={source_prefix!r})')

        rng = random.Random(sample_seed)
        rng.shuffle(val_indices)

        samples: list[OfflineSample] = []
        games_used = 0
        for idx in val_indices:
            if cancel is not None and cancel():
                raise MahjongError('CANCELLED', '离线评估已取消')
            if max_games is not None and games_used >= max_games:
                break
            if max_samples is not None and len(samples) >= max_samples:
                break
            raw_samples = dataset.samples_for_game(idx)
            if not raw_samples:
                continue
            source_key, game_id = dataset.games[idx]
            added_from_game = False
            for w_idx, raw in enumerate(raw_samples):
                if max_samples is not None and len(samples) >= max_samples:
                    break
                prefix_ids = tuple(int(t) for t in raw['input_ids'])
                meta = prepare_sample_meta(
                    prefix_ids=prefix_ids,
                    raw_candidates=raw['candidates'],
                    raw_target_indices=(int(raw['target_index']),),
                    sample_id=raw['sample_id'],
                    rules_digest='corpus-val-v2',
                    codec=codec,
                    context_codec=ctx_codec,
                    round_id=w_idx,
                    window_id=w_idx,
                    viewer=int(raw['sample_id'].rsplit('/', 1)[-1]),
                )
                ctx = ctx_codec.decode_policy_prefix(prefix_ids)
                feats = extract_context_features(
                    ctx,
                    meta,
                    compute_efficiency=compute_efficiency,
                    compute_safety=compute_safety,
                )
                if only_free_discards and feats.efficiency is None:
                    continue
                samples.append(
                    OfflineSample(
                        game_key=f'{source_key}/{game_id}',
                        viewer=int(raw['sample_id'].rsplit('/', 1)[-1]),
                        meta=meta,
                        features=feats,
                    )
                )
                added_from_game = True
            if added_from_game:
                games_used += 1

        if not samples:
            raise MahjongError('EMPTY_VALIDATION_DATA', '未提取到符合条件的离线验证决策')
        meta_info = {
            'source_kind': 'corpus_validation',
            'corpus_dir': str(corpus_dir),
            'split_seed': 20261018,
            'validation_fraction': 0.02,
            'source_prefix': source_prefix,
            'sample_seed': sample_seed,
            'games_used': games_used,
            'decisions': len(samples),
        }
        return samples, meta_info
    finally:
        dataset.close()


def _load_mjai_dir_samples(
    mjai_dir: Path,
    *,
    mode: str,
    seats: tuple[int, ...],
    max_games: int | None,
    max_samples: int | None,
    compute_efficiency: bool,
    compute_safety: bool,
    only_free_discards: bool,
    cancel: Callable[[], bool] | None,
) -> tuple[list[OfflineSample], dict[str, Any]]:
    files = sorted(p for p in mjai_dir.glob('*.jsonl') if p.is_file())
    if not files:
        raise MahjongError('EMPTY_VALIDATION_DATA', f'{mjai_dir} 下未找到 .jsonl 牌谱')
    if max_games is not None:
        files = files[:max_games]

    codec = MahjongTokenizer()
    ctx_codec = PolicyContextCodec()
    samples: list[OfflineSample] = []
    games_used = 0
    for fpath in files:
        if cancel is not None and cancel():
            raise MahjongError('CANCELLED', '离线评估已取消')
        if max_samples is not None and len(samples) >= max_samples:
            break
        events = parse_mjai_jsonl(fpath)
        replayed = replay_mjai_game(events, mode=mode, seats=seats)
        added = False
        for dec in replayed.decisions:
            if max_samples is not None and len(samples) >= max_samples:
                break
            raw_candidates = [codec._encode_action_suffix_tuple(m.action) for m in dec.view.legal_moves]
            target_suffix = codec._encode_action_suffix_tuple(dec.actual_action)
            target_idx = next(i for i, s in enumerate(raw_candidates) if s == target_suffix)
            meta = prepare_sample_meta(
                prefix_ids=dec.view.prefix_ids,
                raw_candidates=raw_candidates,
                raw_target_indices=(target_idx,),
                sample_id=f'{fpath.stem}:{dec.decision_index}',
                rules_digest=dec.view.rules_digest,
                codec=codec,
                context_codec=ctx_codec,
                round_id=dec.round_id,
                window_id=dec.decision_index,
                viewer=dec.viewer,
            )
            ctx = ctx_codec.decode_policy_prefix(dec.view.prefix_ids)
            feats = extract_context_features(
                ctx,
                meta,
                compute_efficiency=compute_efficiency,
                compute_safety=compute_safety,
            )
            if only_free_discards and feats.efficiency is None:
                continue
            samples.append(
                OfflineSample(
                    game_key=str(fpath),
                    viewer=dec.viewer,
                    meta=meta,
                    features=feats,
                )
            )
            added = True
        if added:
            games_used += 1

    if not samples:
        raise MahjongError('EMPTY_VALIDATION_DATA', 'MJAI 目录中未提取到有效决策')
    meta_info = {
        'source_kind': 'mjai_dir',
        'mjai_dir': str(mjai_dir),
        'mode': mode,
        'seats': list(seats),
        'games_used': games_used,
        'decisions': len(samples),
    }
    return samples, meta_info


def load_offline_samples(
    *,
    corpus_dir: str | Path | None = None,
    mjai_dir: str | Path | None = None,
    source_prefix: str | None = None,
    mode: str = 'hanchan',
    seats: tuple[int, ...] = (0, 1, 2, 3),
    max_games: int | None = None,
    max_samples: int | None = None,
    sample_seed: int = 20261202,
    compute_efficiency: bool = True,
    compute_safety: bool = True,
    only_free_discards: bool = False,
    cancel: Callable[[], bool] | None = None,
) -> tuple[list[OfflineSample], dict[str, Any]]:
    if (corpus_dir is None) == (mjai_dir is None):
        raise MahjongError('CONFIG_INVALID', '必须且只能指定 --corpus 或 --mjai-dir 之一')
    if corpus_dir is not None:
        return _load_corpus_samples(
            Path(corpus_dir),
            source_prefix=source_prefix,
            max_games=max_games,
            max_samples=max_samples,
            sample_seed=sample_seed,
            compute_efficiency=compute_efficiency,
            compute_safety=compute_safety,
            only_free_discards=only_free_discards,
            cancel=cancel,
        )
    assert mjai_dir is not None
    return _load_mjai_dir_samples(
        Path(mjai_dir),
        mode=mode,
        seats=seats,
        max_games=max_games,
        max_samples=max_samples,
        compute_efficiency=compute_efficiency,
        compute_safety=compute_safety,
        only_free_discards=only_free_discards,
        cancel=cancel,
    )


def _fmt_pct(v: float | None) -> str:
    return '—' if v is None else f'{v * 100:.2f}%'


def _fmt_f(v: float | None, d: int = 4) -> str:
    return '—' if v is None else f'{v:.{d}f}'


def _fmt_delta(v: float | None) -> str:
    return '—' if v is None else f'{v * 100:+.2f}%'


def render_offline_markdown(report: dict[str, Any]) -> str:
    src = report['source']
    lines = [
        '# 离线专家多场景评估与客观风格指纹报告',
        '',
        f"- 数据来源：`{src['source_kind']}`（共 {src['games_used']} 场，{src['decisions']} 个决策）",
        f"- 计算设备：`{report['device']}`",
        '',
        '## 1. 整体策略对齐与概率校准',
        '',
        '| 模型 | 决策数 | Top-1↑ | Top-3↑ | 正解均概率↑ | NLL↓ | PPL↓ | 熵 | ECE↓ | Brier↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in report['models']:
        ov = row['metrics']['overall']
        lines.append(
            f"| {row['identity']['label']} | {ov['decisions']} | {_fmt_pct(ov['top1'])} | "
            f"{_fmt_pct(ov['top3'])} | {_fmt_pct(ov['mean_target_prob'])} | {_fmt_f(ov['nll'])} | "
            f"{_fmt_f(ov['perplexity'], 2)} | {_fmt_f(ov['mean_entropy'])} | {_fmt_f(ov['ece'])} | {_fmt_f(ov['brier'])} |"
        )

    lines.extend([
        '',
        '## 2. 六大战术子场景拆解',
        '',
        '| 模型 | 自由切牌 Top-1 | 立直 F1 | 鸣牌 F1 | 立直防守 Top-1 | 南四 Orasu Top-1 | 关键手 Top-1 | 最大进张率↑ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in report['models']:
        sc = row['metrics']['scenarios']
        eff = row['metrics']['efficiency']['overall']
        lines.append(
            f"| {row['identity']['label']} | "
            f"{_fmt_pct(sc['free_discard']['top1'])} | "
            f"{_fmt_f(sc['riichi_decision']['f1'], 3)} | "
            f"{_fmt_f(sc['call_decision']['f1'], 3)} | "
            f"{_fmt_pct(sc['defense_vs_riichi']['top1'])} | "
            f"{_fmt_pct(sc['all_last_orasu']['top1'])} | "
            f"{_fmt_pct(sc['key_decisions']['top1'])} | "
            f"{_fmt_pct(eff['max_ukeire_rate'])} |"
        )

    lines.extend([
        '',
        '## 3. 受控同局面六维客观风格指纹（剥离对手与牌运干扰）',
        '',
        '| 模型 | 对攻硬冲 Δ | 副露速度 Δ | 立直倾向 Δ | 守备现物 Δ | 最大进张率 | 果断度 (1-normH) | 客观风格标签 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in report['models']:
        fp = row['metrics']['style_fingerprint']
        tags = '、'.join(fp['archetype_tags'])
        lines.append(
            f"| {row['identity']['label']} | "
            f"{_fmt_delta(fp['aggression_push']['delta_vs_expert'])} | "
            f"{_fmt_delta(fp['call_speed']['delta_vs_expert'])} | "
            f"{_fmt_delta(fp['riichi_tendency']['delta_vs_expert'])} | "
            f"{_fmt_delta(fp['defense_caution']['delta_vs_expert'])} | "
            f"{_fmt_pct(fp['tile_efficiency']['max_ukeire_rate'])} | "
            f"{_fmt_f(fp['decisiveness']['decisiveness_index'], 3)} | "
            f"{tags} |"
        )
    lines.append('')
    return '\n'.join(lines)


def run_offline_benchmark(
    model_specs: Sequence[str],
    *,
    corpus_dir: str | Path | None = None,
    mjai_dir: str | Path | None = None,
    source_prefix: str | None = None,
    mode: str = 'hanchan',
    seats: tuple[int, ...] = (0, 1, 2, 3),
    max_games: int | None = None,
    max_samples: int | None = 2000,
    sample_seed: int = 20261202,
    output_dir: str | Path,
    device: str = 'auto',
    use_prefix_cache: bool = True,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run multi-scenario offline expert alignment, calibration, and 6-axis style fingerprinting."""
    if not model_specs:
        raise MahjongError('CONFIG_INVALID', '至少需要一个模型规格 (--models)')
    resolved_device = resolve_device(device)
    parsed_specs = [parse_model_spec(s) for s in model_specs]
    out_path = Path(output_dir)

    samples, source_meta = load_offline_samples(
        corpus_dir=corpus_dir,
        mjai_dir=mjai_dir,
        source_prefix=source_prefix,
        mode=mode,
        seats=seats,
        max_games=max_games,
        max_samples=max_samples,
        sample_seed=sample_seed,
        compute_efficiency=True,
        compute_safety=True,
        only_free_discards=False,
        cancel=cancel,
    )

    model_results: list[dict[str, Any]] = []
    for p_spec in parsed_specs:
        if cancel is not None and cancel():
            raise MahjongError('CANCELLED', '离线评估已取消')
        loaded = load_bench_policy(p_spec, device=resolved_device)
        identity = dict(loaded.identity)
        acc = DistributionAccumulator()
        caches: dict[tuple[str, int], PrefixCache] = {}
        last_game: str | None = None
        try:
            for sample in samples:
                if cancel is not None and cancel():
                    raise MahjongError('CANCELLED', '离线评估已取消')
                if sample.game_key != last_game:
                    caches.clear()
                    last_game = sample.game_key
                cache = None
                if use_prefix_cache:
                    ckey = (sample.game_key, sample.viewer)
                    cache = caches.setdefault(ckey, PrefixCache())
                dist = evaluate_decision_sample(
                    loaded.policy,
                    sample.meta,
                    prefix_cache=cache,
                    cancel=cancel,
                )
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
                    safety=sample.features.safety,
                    efficiency=sample.features.efficiency,
                )
        finally:
            caches.clear()
            del loaded
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        model_results.append({
            'identity': identity,
            'metrics': acc.summary(include_bins=True),
        })

    report = {
        'schema': 'mahjong-bench-offline/1',
        'source': source_meta,
        'device': resolved_device,
        'models': model_results,
    }
    atomic_write_json(out_path / 'report.json', report)
    atomic_write_text(out_path / 'summary.md', render_offline_markdown(report))

    csv_path = out_path / 'comparison.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'label', 'decisions', 'top1', 'top3', 'nll', 'ece', 'brier',
            'free_discard_top1', 'riichi_f1', 'call_f1', 'defense_top1',
            'orasu_top1', 'key_top1', 'max_ukeire_rate',
            'delta_push', 'delta_call', 'delta_riichi', 'delta_genbutsu',
            'decisiveness_index',
        ])
        for row in model_results:
            m = row['metrics']
            ov = m['overall']
            sc = m['scenarios']
            eff = m['efficiency']['overall']
            fp = m['style_fingerprint']
            writer.writerow([
                row['identity']['label'], ov['decisions'], ov['top1'], ov['top3'],
                ov['nll'], ov['ece'], ov['brier'],
                sc['free_discard']['top1'], sc['riichi_decision']['f1'], sc['call_decision']['f1'],
                sc['defense_vs_riichi']['top1'], sc['all_last_orasu']['top1'], sc['key_decisions']['top1'],
                eff['max_ukeire_rate'],
                fp['aggression_push']['delta_vs_expert'], fp['call_speed']['delta_vs_expert'],
                fp['riichi_tendency']['delta_vs_expert'], fp['defense_caution']['delta_vs_expert'],
                fp['decisiveness']['decisiveness_index'],
            ])
    return report
