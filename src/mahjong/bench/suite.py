"""Benchmark 5: Evaluation suite presets and unified Model Evaluation Card renderer."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path
from typing import Any

from mahjong.bench.efficiency import run_efficiency_benchmark
from mahjong.bench.ladder import run_paired_benchmark
from mahjong.bench.models import atomic_write_json, atomic_write_text, parse_model_spec
from mahjong.bench.nanikiru import run_nanikiru_benchmark
from mahjong.bench.offline import run_offline_benchmark
from mahjong.contracts import MahjongError

__all__ = [
    'SUITE_PROFILES',
    'render_suite_report',
    'run_bench_suite',
]

SUITE_PROFILES: dict[str, dict[str, Any]] = {
    'fast': {
        'description': '日常快速验证（约 3-5 分钟，strength_claim=False）',
        'offline_max_samples': 2000,
        'paired_seed_groups': 16,
    },
    'standard': {
        'description': '阶段里程碑评估（约 20-40 分钟，strength_claim=False）',
        'offline_max_samples': 10000,
        'paired_seed_groups': 64,
    },
    'release': {
        'description': '正式棋力验收（250 组复式 95% CI 门禁，strength_claim=True）',
        'offline_max_samples': 50000,
        'paired_seed_groups': 250,
    },
}


def _fmt_pct(v: float | None) -> str:
    return '—' if v is None else f'{v * 100:.2f}%'


def _fmt_f(v: float | None, d: int = 3) -> str:
    return '—' if v is None else f'{v:.{d}f}'


def _render_card_markdown(card: dict[str, Any]) -> str:
    lines = [
        '# RiichiLM 模型综合评估卡 (Model Evaluation Card)',
        '',
        f"- 聚合报告数：{len(card['sources'])}",
    ]
    if 'nanikiru' in card['sections']:
        rep = card['sections']['nanikiru']
        lines.extend([
            '',
            '## 1. Benchmark 1 — Nanikiru 牌理基准',
            '',
            '| 模型 | Top-1↑ | Top-3↑ | NLL↓ | ECE↓ | 最大进张率↑ |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for row in rep['models']:
            ov = row['metrics']['overall']
            eff = row['metrics']['efficiency']['overall']
            lines.append(
                f"| {row['identity']['label']} | {_fmt_pct(ov['top1'])} | {_fmt_pct(ov['top3'])} | "
                f"{_fmt_f(ov['nll'], 4)} | {_fmt_f(ov['ece'], 4)} | {_fmt_pct(eff['max_ukeire_rate'])} |"
            )

    if 'efficiency' in card['sections']:
        rep = card['sections']['efficiency']
        lines.extend([
            '',
            '## 2. Benchmark 2 — 纯规则引擎客观牌效 (Shanten & Ukeire)',
            '',
            '| 模型 | 决策数 | 最大进张率↑ | 向听倒退率↓ | 均进张损失↓ | 漏听率↓ |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for row in rep['models']:
            eff = row['efficiency']['overall']
            lines.append(
                f"| {row['identity']['label']} | {eff['decisions']} | {_fmt_pct(eff['max_ukeire_rate'])} | "
                f"{_fmt_pct(eff['shanten_regression_rate'])} | {_fmt_f(eff['mean_ukeire_loss'])} | "
                f"{_fmt_pct(eff['missed_tenpai_rate'])} |"
            )

    if 'offline' in card['sections']:
        rep = card['sections']['offline']
        lines.extend([
            '',
            '## 3. Benchmark 3 — 离线专家多场景对齐与六维风格指纹',
            '',
            '| 模型 | 整体 Top-1 | 立直 F1 | 鸣牌 F1 | 立直防守 Top-1 | 均势硬冲 Δ | 副露 Δ | 立直 Δ | 守备现物 Δ | 风格标签 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
        ])
        for row in rep['models']:
            m = row['metrics']
            ov = m['overall']
            sc = m['scenarios']
            fp = m['style_fingerprint']
            tags = '、'.join(fp['archetype_tags'])
            lines.append(
                f"| {row['identity']['label']} | {_fmt_pct(ov['top1'])} | "
                f"{_fmt_f(sc['riichi_decision']['f1'])} | {_fmt_f(sc['call_decision']['f1'])} | "
                f"{_fmt_pct(sc['defense_vs_riichi']['top1'])} | "
                f"{_fmt_pct(fp['aggression_push']['delta_vs_expert'])} | "
                f"{_fmt_pct(fp['call_speed']['delta_vs_expert'])} | "
                f"{_fmt_pct(fp['riichi_tendency']['delta_vs_expert'])} | "
                f"{_fmt_pct(fp['defense_caution']['delta_vs_expert'])} | {tags} |"
            )

    if 'paired' in card['sections']:
        rep = card['sections']['paired']
        st = rep['paired_statistics']
        du = st['rank_utility_delta']
        ci_s = (
            f"{du['mean']:+.4f} [{du['ci_low']:+.4f}, {du['ci_high']:+.4f}]"
            if du.get('status') == 'ok' and du.get('ci_low') is not None
            else (_fmt_f(du.get('mean'), 4))
        )
        lines.extend([
            '',
            '## 4. Benchmark 4A — 1v3 同牌山四席换座复式对比',
            '',
            f"- `{rep['candidate']['label']}` vs `{rep['baseline']['label']}`（完成 {rep['completed_groups']}/{rep['target_groups']} 组，`strength_claim={rep['strength_claim']}`）",
            f"- 顺位效用 ΔU [3,1,-1,-3] = `{ci_s}`，置换检验 `p = {_fmt_f(st['rank_utility_pvalue'], 4)}`",
        ])

    if 'ladder' in card['sections']:
        rep = card['sections']['ladder']
        lines.extend([
            '',
            '## 5. Benchmark 4B — 4 人 Plackett-Luce 天梯排行',
            '',
            '| 模型 | 场数 | PL Elo | 均顺↓ | 避四率↑ | 和牌率 | 放铳率 | 立直率 | 副露率 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for row in rep['leaderboard']:
            rates = (row.get('style') or {}).get('rates') or {}
            lines.append(
                f"| {row['label']} | {row['appearances']} | {_fmt_f(row['pl_elo'], 1)} | "
                f"{_fmt_f(row['mean_rank'], 3)} | {_fmt_pct(row['avoid_fourth_rate'])} | "
                f"{_fmt_pct(rates.get('win_rate'))} | {_fmt_pct(rates.get('deal_in_rate'))} | "
                f"{_fmt_pct(rates.get('riichi_rate'))} | {_fmt_pct(rates.get('meld_rate'))} |"
            )

    lines.append('')
    return '\n'.join(lines)


def render_suite_report(input_paths: Sequence[str | Path], *, output_dir: str | Path) -> dict[str, Any]:
    """Aggregate one or more bench JSON reports into a unified Model Evaluation Card."""
    if not input_paths:
        raise MahjongError('CONFIG_INVALID', '至少需要一个输入报告 JSON (--inputs)')

    sections: dict[str, Any] = {}
    sources: list[dict[str, Any]] = []
    schema_map = {
        'mahjong-bench-nanikiru/1': 'nanikiru',
        'mahjong-bench-efficiency/1': 'efficiency',
        'mahjong-bench-offline/1': 'offline',
        'mahjong-bench-paired/1': 'paired',
        'mahjong-bench-ladder/1': 'ladder',
    }
    for raw_path in input_paths:
        p = Path(raw_path)
        if p.is_dir():
            p = p / 'report.json'
        if not p.is_file():
            raise MahjongError('CONFIG_INVALID', f'报告文件不存在: {p}')
        obj = json.loads(p.read_text(encoding='utf-8'))
        schema = obj.get('schema')
        sec_key = schema_map.get(schema)
        if sec_key is None:
            raise MahjongError('CONTRACT_MISMATCH', f'未知的评估报告 schema: {schema!r} ({p})')
        sections[sec_key] = obj
        sources.append({'section': sec_key, 'path': str(p), 'schema': schema})

    card = {
        'schema': 'mahjong-bench-card/1',
        'sources': sources,
        'sections': sections,
    }
    out_dir = Path(output_dir)
    atomic_write_json(out_dir / 'eval-report.json', card)
    atomic_write_text(out_dir / 'eval-report.md', _render_card_markdown(card))
    return card


def run_bench_suite(
    *,
    candidate: str,
    baseline: str | None = None,
    opponent: str | None = None,
    profile: str = 'fast',
    output_dir: str | Path,
    device: str = 'auto',
    nanikiru_dir: str | Path | None = None,
    corpus_dir: str | Path | None = None,
    source_prefix: str | None = None,
    mjai_dir: str | Path | None = None,
    skip_nanikiru: bool = False,
    skip_efficiency: bool = False,
    skip_offline: bool = False,
    skip_paired: bool = False,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run all configured benchmarks for candidate (and optional baseline) and render Evaluation Card."""
    if profile not in SUITE_PROFILES:
        raise MahjongError('CONFIG_INVALID', f'未知预设 profile={profile!r}，可选: {", ".join(SUITE_PROFILES)}')
    cfg = SUITE_PROFILES[profile]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models_for_static = [candidate]
    if baseline is not None and parse_model_spec(baseline).arena_spec != parse_model_spec(candidate).arena_spec:
        models_for_static.append(baseline)

    report_paths: list[Path] = []
    if not skip_nanikiru and nanikiru_dir is not None and Path(nanikiru_dir).is_dir():
        run_nanikiru_benchmark(
            models_for_static,
            dataset_dir=nanikiru_dir,
            output_dir=out_dir / 'nanikiru',
            device=device,
            cancel=cancel,
        )
        report_paths.append(out_dir / 'nanikiru' / 'report.json')

    if not skip_efficiency and nanikiru_dir is not None and Path(nanikiru_dir).is_dir():
        run_efficiency_benchmark(
            models_for_static,
            source='nanikiru',
            dataset_dir=nanikiru_dir,
            output_dir=out_dir / 'efficiency',
            device=device,
            cancel=cancel,
        )
        report_paths.append(out_dir / 'efficiency' / 'report.json')

    if not skip_offline:
        if mjai_dir is not None:
            run_offline_benchmark(
                models_for_static,
                mjai_dir=mjai_dir,
                max_samples=cfg['offline_max_samples'],
                output_dir=out_dir / 'offline',
                device=device,
                cancel=cancel,
            )
            report_paths.append(out_dir / 'offline' / 'report.json')
        elif corpus_dir is not None and Path(corpus_dir).is_dir() and (Path(corpus_dir) / 'dataset.json').is_file():
            run_offline_benchmark(
                models_for_static,
                corpus_dir=corpus_dir,
                source_prefix=source_prefix,
                max_samples=cfg['offline_max_samples'],
                output_dir=out_dir / 'offline',
                device=device,
                cancel=cancel,
            )
            report_paths.append(out_dir / 'offline' / 'report.json')

    if not skip_paired and baseline is not None:
        run_paired_benchmark(
            candidate=candidate,
            baseline=baseline,
            opponent=opponent,
            output_dir=out_dir / 'paired',
            seed_groups=cfg['paired_seed_groups'],
            device=device,
            cancel=cancel,
        )
        report_paths.append(out_dir / 'paired' / 'report.json')

    if not report_paths:
        raise MahjongError('CONFIG_INVALID', 'suite 未执行任何子评估（请检查数据源或跳过参数）')
    return render_suite_report(report_paths, output_dir=out_dir)
