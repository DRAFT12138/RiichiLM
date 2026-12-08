"""Benchmark 4: Resumable multi-model 4P Plackett-Luce ladder & 1v3 duplicate paired evaluation."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
from mahjong.arena.evaluation import _ORIGINAL_RUN_MATCH, _compute_auto_num_tables, run_match
from mahjong.arena.llm import LLMPlayer, load_llm_configs
from mahjong.arena.memory import ModelMemoryBudget
from mahjong.arena.mjai_bot import MjaiBotPlayer, load_mjai_bot_configs
from mahjong.arena.players import ModelPlayer, RandomPlayer
from mahjong.bench.metrics import (
    aggregate_style_stats,
    bootstrap_plackett_luce,
    extract_match_style_stats,
    fit_bradley_terry_pairwise,
    paired_permutation_pvalue,
    seed_group_bootstrap_ci,
)
from mahjong.bench.models import (
    ParsedSpec,
    atomic_write_json,
    atomic_write_text,
    load_bench_policy,
    parse_model_spec,
    resolve_device,
)
from mahjong.contracts import MahjongError, derive_seed
from mahjong.inference.sampling import (
    DEFAULT_INFERENCE_TEMPERATURE,
    DEFAULT_INFERENCE_TOP_P,
    validate_sampling_params,
)

__all__ = [
    'run_ladder_benchmark',
    'run_paired_benchmark',
    'schedule_ladder_tables',
]

_SEED_PLANS = {
    'monitor': 20261120,
    'heldout': 20261121,
}
_RANK_UTILITY = (3.0, 1.0, -1.0, -3.0)


def schedule_ladder_tables(num_models: int, *, max_tables: int | None = None) -> list[tuple[int, int, int, int]]:
    """Return balanced 4-player table combinations covering M >= 4 participants."""
    if num_models < 4:
        raise MahjongError('CONFIG_INVALID', '天梯赛至少需要 4 个参赛模型')
    total_comb = math.comb(num_models, 4)
    limit = 35 if max_tables is None else max_tables
    if limit < 1:
        raise MahjongError('CONFIG_INVALID', 'max_tables 必须为正整数')
    if total_comb <= limit:
        return [tuple(c) for c in itertools.combinations(range(num_models), 4)]

    # Deterministic greedy balanced incomplete block design approximation
    all_combos = [tuple(c) for c in itertools.combinations(range(num_models), 4)]
    appear = [0] * num_models
    pair_cnt = [[0] * num_models for _ in range(num_models)]
    chosen: list[tuple[int, int, int, int]] = []
    used: set[tuple[int, int, int, int]] = set()
    for _ in range(limit):
        best_combo = None
        best_score = None
        for combo in all_combos:
            if combo in used:
                continue
            app_cost = sum((appear[i] + 1) ** 2 - appear[i] ** 2 for i in combo)
            pair_cost = 0
            for a_idx in range(4):
                for b_idx in range(a_idx + 1, 4):
                    u, v = combo[a_idx], combo[b_idx]
                    pair_cost += (pair_cnt[u][v] + 1) ** 2 - pair_cnt[u][v] ** 2
            score = (app_cost * 4 + pair_cost, combo)
            if best_score is None or score < best_score:
                best_score = score
                best_combo = combo
        assert best_combo is not None
        chosen.append(best_combo)
        used.add(best_combo)
        for i in best_combo:
            appear[i] += 1
        for a_idx in range(4):
            for b_idx in range(a_idx + 1, 4):
                u, v = best_combo[a_idx], best_combo[b_idx]
                pair_cnt[u][v] += 1
                pair_cnt[v][u] += 1
    return chosen


def _load_participants(
    parsed_specs: Sequence[ParsedSpec],
    *,
    device: str,
    llm_config: str | None,
    mjai_bot_config: str | None,
    gpu_memory_gib: float,
) -> tuple[str, ModelMemoryBudget, dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    has_local = any(p.kind in ('weights', 'checkpoint', 'actor') for p in parsed_specs)
    resolved_device = resolve_device(device) if has_local or device != 'auto' else 'cpu'
    memory_budget = ModelMemoryBudget(resolved_device, gpu_memory_gib)
    llm_configs = load_llm_configs(llm_config)
    mjai_configs = load_mjai_bot_configs(mjai_bot_config)

    policies: dict[str, Any] = {}
    loaded_by_arena: dict[str, Any] = {}
    identities: list[dict[str, Any]] = []
    for p in parsed_specs:
        if p.kind == 'random':
            identities.append({'label': p.label, 'spec': p.arena_spec, 'kind': 'random'})
        elif p.kind == 'llm':
            if p.arena_spec not in llm_configs:
                raise MahjongError('CONFIG_INVALID', f'LLM 策略未配置: {p.arena_spec}')
            identities.append({'label': p.label, 'spec': p.arena_spec, 'kind': 'llm', **llm_configs[p.arena_spec].public()})
        elif p.kind == 'mjai':
            if p.arena_spec not in mjai_configs:
                raise MahjongError('CONFIG_INVALID', f'MJAI Bot 策略未配置: {p.arena_spec}')
            identities.append({'label': p.label, 'spec': p.arena_spec, 'kind': 'mjai_bot', **mjai_configs[p.arena_spec].public()})
        else:
            if p.arena_spec not in loaded_by_arena:
                loaded_by_arena[p.arena_spec] = load_bench_policy(
                    p, device=resolved_device, memory_budget=memory_budget
                )
            loaded = loaded_by_arena[p.arena_spec]
            policies[p.arena_spec] = loaded.policy
            ident = deepcopy(loaded.identity)
            ident['label'] = p.label
            identities.append(ident)
    return resolved_device, memory_budget, llm_configs, mjai_configs, policies, identities


def _run_specs(
    match_specs: Sequence[Any],
    *,
    player_specs: Sequence[str],
    llm_configs: dict[str, Any],
    mjai_configs: dict[str, Any],
    policies: dict[str, Any],
    identities: list[dict[str, Any]],
    mode: str,
    device: str,
    memory_budget: ModelMemoryBudget,
    decision_timeout: float,
    max_windows: int,
    num_tables: int | None,
    max_batch_size: int | None,
    batch_wait_ms: float,
    env_workers: int | None,
    temperature: float,
    top_p: float,
    export_mjai_dir: Path | None,
    cancel: Callable[[], bool] | None,
    on_match: Callable[[dict[str, Any], list[dict[str, Any]]], None] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not match_specs:
        return [], {}
    total_matches = len(match_specs)
    has_llm = any(s in llm_configs for s in player_specs)
    has_mjai = any(s in mjai_configs for s in player_specs)
    use_batched = (
        run_match is _ORIGINAL_RUN_MATCH
        and (
            (device == 'cuda:0' and bool(policies))
            or (num_tables is not None and num_tables > 1)
            or (env_workers is not None and env_workers >= 1)
        )
    )
    if use_batched:
        from mahjong.arena.batched_eval import MatchSpec, run_arena_matches

        built_specs = [
            s if isinstance(s, MatchSpec) else MatchSpec(**s)
            for s in match_specs
        ]
        if num_tables is not None:
            effective_tables = min(total_matches, num_tables)
        elif device == 'cuda:0' and policies:
            effective_tables = _compute_auto_num_tables(memory_budget, player_specs[:4], len(policies), total_matches)
        else:
            effective_tables = min(total_matches, max(1, (os.cpu_count() or 4) // 2))
        effective_max_batch = max_batch_size if max_batch_size is not None else min(32, max(8, effective_tables * 2))
        if env_workers is not None:
            effective_env_workers = env_workers
        elif effective_tables >= 2 and not has_llm and not has_mjai:
            effective_env_workers = min(effective_tables, max(2, (os.cpu_count() or 4) // 2), 8)
        else:
            effective_env_workers = 0
        return run_arena_matches(
            seeds=[],
            rotate=False,
            player_specs=player_specs,
            llm_configs=llm_configs,
            mjai_configs=mjai_configs,
            policies=policies,
            identities=identities,
            mode=mode,
            device=device,
            decision_timeout=decision_timeout,
            max_windows=max_windows,
            num_tables=effective_tables,
            max_batch_size=effective_max_batch,
            batch_wait_ms=float(batch_wait_ms),
            env_workers=effective_env_workers,
            memory_budget=memory_budget,
            temperature=temperature,
            top_p=top_p,
            export_mjai_dir=export_mjai_dir,
            match_specs=built_specs,
            cancel=cancel,
            on_match=on_match,
        )

    # Sequential single-process execution
    outcomes: list[dict[str, Any]] = []
    profile = profile_for(mode)
    for spec in match_specs:
        bridge = ArenaDecisionBridge(profile, model_binding_digest='arena-non-model')
        players: list[Any] = []
        controllers: list[tuple[str, Any]] = []
        for seat, index in enumerate(spec['order']):
            pspec = player_specs[index]
            if pspec == 'random':
                derived = int.from_bytes(hashlib.sha256(f"arena/random/v1:{spec['seed']}:{seat}".encode()).digest(), 'big')
                players.append(RandomPlayer(derived))
                controllers.append(('random', None))
            elif pspec in llm_configs:
                players.append(LLMPlayer(llm_configs[pspec]))
                controllers.append(('llm', None))
            elif pspec in mjai_configs:
                players.append(MjaiBotPlayer(mjai_configs[pspec], bridge=bridge, seat=seat))
                controllers.append(('mjai_bot', None))
            else:
                derived = int.from_bytes(
                    hashlib.sha256(f"arena/model-sampling/v1:{spec['seed']}:{seat}".encode()).digest()[:8], 'big'
                )
                players.append(
                    ModelPlayer(
                        policies[pspec],
                        seed=derived,
                        memory_budget=memory_budget,
                        temperature=temperature,
                        top_p=top_p,
                    )
                )
                controllers.append(('model', policies[pspec]))
        bridge.bind_controllers(controllers)
        mjai_path = (
            None
            if export_mjai_dir is None
            else export_mjai_dir / f"match-{spec['match_id']}-seed-{spec['seed']}-rot-{spec['rotation']}.jsonl"
        )
        outcome = run_match(
            bridge,
            players,
            seed=spec['seed'],
            single_round=(mode == 'single'),
            decision_timeout=decision_timeout,
            max_windows=max_windows,
            cancel=cancel,
            export_mjai_path=mjai_path,
        )
        outcome.update(
            match_id=spec['match_id'],
            rotation=spec['rotation'],
            player_indices=list(spec['order']),
            prefix_cache=[p.prefix_cache.snapshot() if isinstance(p, ModelPlayer) else None for p in players],
            model_sampling_seeds=[p.generator.initial_seed() if isinstance(p, ModelPlayer) else None for p in players],
        )
        outcomes.append(outcome)
        if on_match is not None:
            on_match(deepcopy(outcome), deepcopy(identities))
        if outcome['status'] == 'cancelled':
            break
    return outcomes, {}


def _load_existing_matches(jsonl_path: Path) -> dict[tuple[int, int, int], dict[str, Any]]:
    records: dict[tuple[int, int, int], dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return records
    for line in jsonl_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        key = (int(obj['table_id']), int(obj['seed']), int(obj['rotation']))
        # Prefer complete match if retried
        if key not in records or obj.get('status') == 'complete':
            records[key] = obj
    return records


def _ranking_tuple(outcome: dict[str, Any]) -> tuple[int, int, int, int]:
    order = outcome['player_indices']
    ranks = outcome['ranks']
    scores = outcome['scores']
    seats = sorted(range(4), key=lambda s: (ranks[s], -scores[s], s))
    return (order[seats[0]], order[seats[1]], order[seats[2]], order[seats[3]])


def _fmt_pct(v: float | None) -> str:
    return '—' if v is None else f'{v * 100:.2f}%'


def _fmt_f(v: float | None, d: int = 2) -> str:
    return '—' if v is None else f'{v:.{d}f}'


def _render_ladder_markdown(report: dict[str, Any]) -> str:
    lines = [
        '# 多模型 4 人麻将天梯与风格雷达报告',
        '',
        (
            f"- 已尝试 {report['attempted_matches']} 场，失败/取消 {report['failed_matches']} 场，"
            f"纳入统计完整组 {report['completed_seed_groups']} 组（{report['counted_matches']} 场，mode=`{report['mode']}`）。"
        ),
        f"- 采样配置：`temperature={report['temperature']}`, `top_p={report['top_p']}`, `device={report['device']}`",
        '',
        '## 1. Plackett-Luce 天梯榜 (95% 种子组 Bootstrap CI)',
        '',
        '| 模型 | 场数 | PL Elo (95% CI)↑ | BT Elo | 均顺↓ | 均净点↑ | 避四率↑ | 1/2/3/4位 | 参考安定段位* |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |',
    ]
    for row in report['leaderboard']:
        ci = f"[{row['pl_elo_ci_low']:.0f}, {row['pl_elo_ci_high']:.0f}]" if row['pl_elo_ci_low'] is not None else '—'
        elo_str = f"{row['pl_elo']:.1f} {ci}" if row['pl_elo'] is not None else '—'
        bt_str = _fmt_f(row['bt_elo'], 1)
        rc = '／'.join(map(str, row['rank_counts']))
        sd = _fmt_f(row['tenhou_houou_stable_dan_ref'], 2)
        net = f"{row['mean_net_points']:+,.0f}" if row['mean_net_points'] is not None else '—'
        lines.append(
            f"| {row['label']} | {row['appearances']} | {elo_str} | {bt_str} | "
            f"{_fmt_f(row['mean_rank'], 3)} | {net} | {_fmt_pct(row['avoid_fourth_rate'])} | {rc} | {sd} |"
        )

    lines.extend([
        '',
        '## 2. 实战 18 项麻将风格与效率雷达',
        '',
        '| 模型 | 局数 | 和牌率 | 放铳率 | 和铳差 | 立直率 | 副露率 | 均和打点 | 均铳失点 | 净期望/局 | 自摸比 | 默听比 | 流局听牌 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in report['leaderboard']:
        st = (row.get('style') or {}).get('rates') or {}
        diff = st.get('win_deal_diff')
        diff_s = '—' if diff is None else f'{diff * 100:+.2f}%'
        ev = st.get('net_point_ev_per_hand')
        ev_s = '—' if ev is None else f'{ev:+.0f}'
        lines.append(
            f"| {row['label']} | {st.get('hands', 0)} | {_fmt_pct(st.get('win_rate'))} | "
            f"{_fmt_pct(st.get('deal_in_rate'))} | {diff_s} | {_fmt_pct(st.get('riichi_rate'))} | "
            f"{_fmt_pct(st.get('meld_rate'))} | {_fmt_f(st.get('avg_win_points'), 0)} | "
            f"{_fmt_f(st.get('avg_deal_in_points'), 0)} | {ev_s} | "
            f"{_fmt_pct(st.get('tsumo_share'))} | {_fmt_pct(st.get('dama_win_share'))} | "
            f"{_fmt_pct(st.get('tenpai_rate_at_draw'))} |"
        )

    lines.extend([
        '',
        '## 3. 场况自适应矩阵 (领先/落后/南四 Orasu 立直与副露调整)',
        '',
        '| 模型 | 领先立直/副露 | 均势立直/副露 | 落后立直/副露 | 南四 Orasu 立直/副露 |',
        '| --- | --- | --- | --- | --- |',
    ])
    for row in report['leaderboard']:
        ctx = (row.get('style') or {}).get('context_adaptation') or {}

        def _pair(bname: str) -> str:
            b = ctx.get(bname) or {}
            return f"{_fmt_pct(b.get('riichi_rate'))} / {_fmt_pct(b.get('meld_rate'))}"

        lines.append(
            f"| {row['label']} | {_pair('score_leading')} | {_pair('score_even')} | "
            f"{_pair('score_trailing')} | {_pair('stage_all_last')} |"
        )

    lines.extend([
        '',
        '*注：参考安定段位按天凤凤南公式 `(6*p1 + 3*p2)/p4 - 2` 计算，强依赖同桌对手池强度，仅作内部横向参考。',
    ])
    return '\n'.join(lines) + '\n'


def _build_ladder_report(
    *,
    records_by_key: dict[tuple[int, int, int], dict[str, Any]],
    tables: Sequence[tuple[int, int, int, int]],
    identities: list[dict[str, Any]],
    mode: str,
    device: str,
    temperature: float,
    top_p: float,
    anchor_index: int | None,
    bootstrap_seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    outcomes = list(records_by_key.values())
    initial_scores = profile_for(mode)['initial_scores']
    num_players = len(identities)

    # Identify complete 4-rotation seed groups per (table_id, seed)
    by_group: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for rec in outcomes:
        by_group.setdefault((int(rec['table_id']), int(rec['seed'])), []).append(rec)

    complete_groups: list[tuple[tuple[int, int], list[dict[str, Any]]]] = []
    for gk, grp in sorted(by_group.items()):
        if len(grp) == 4 and {int(r['rotation']) for r in grp} == {0, 1, 2, 3} and all(r['status'] == 'complete' for r in grp):
            complete_groups.append((gk, grp))

    group_rankings: list[list[tuple[int, int, int, int]]] = []
    flat_rankings: list[tuple[int, int, int, int]] = []
    per_player_ranks: list[list[int]] = [[] for _ in range(num_players)]
    per_player_nets: list[list[int]] = [[] for _ in range(num_players)]
    per_player_style: list[list[dict[str, Any]]] = [[] for _ in range(num_players)]
    per_player_grp_ranks: list[dict[tuple[int, int], list[int]]] = [{} for _ in range(num_players)]
    per_player_grp_nets: list[dict[tuple[int, int], list[float]]] = [{} for _ in range(num_players)]

    for gk, grp in complete_groups:
        grp_r: list[tuple[int, int, int, int]] = []
        for match in grp:
            if match.get('ranks') is not None:
                rt = _ranking_tuple(match)
                grp_r.append(rt)
                flat_rankings.append(rt)
            m_style = match.get('style_stats')
            for seat, pidx in enumerate(match['player_indices']):
                net = int(match['scores'][seat]) - int(initial_scores[seat])
                per_player_nets[pidx].append(net)
                per_player_grp_nets[pidx].setdefault(gk, []).append(float(net))
                if match.get('ranks') is not None:
                    r = int(match['ranks'][seat])
                    per_player_ranks[pidx].append(r)
                    per_player_grp_ranks[pidx].setdefault(gk, []).append(r)
                if isinstance(m_style, list) and seat < len(m_style) and isinstance(m_style[seat], dict):
                    per_player_style[pidx].append(m_style[seat])
        if grp_r:
            group_rankings.append(grp_r)

    pl = bootstrap_plackett_luce(
        group_rankings,
        num_players,
        anchor_index=anchor_index,
        seed=bootstrap_seed,
        samples=bootstrap_samples,
    ) if flat_rankings else {
        'elos': [None] * num_players,
        'ci_low': [None] * num_players,
        'ci_high': [None] * num_players,
        'se': [None] * num_players,
        'converged': True,
    }
    bt = fit_bradley_terry_pairwise(flat_rankings, num_players, anchor_index=anchor_index) if flat_rankings else {
        'elos': [None] * num_players,
    }

    leaderboard: list[dict[str, Any]] = []
    for pidx, ident in enumerate(identities):
        ranks = per_player_ranks[pidx]
        nets = per_player_nets[pidx]
        rc = [ranks.count(pos) for pos in range(1, 5)] if ranks else [0, 0, 0, 0]
        avoid_4th = (1.0 - rc[3] / len(ranks)) if ranks else None
        mean_util = (sum(_RANK_UTILITY[r - 1] for r in ranks) / len(ranks)) if ranks else None
        style = aggregate_style_stats(per_player_style[pidx], ranks=ranks or None) if per_player_style[pidx] else None
        stable_dan = (style or {}).get('rank_metrics', {}).get('tenhou_houou_stable_dan_ref')
        grp_rank_means = [sum(v) / len(v) for v in per_player_grp_ranks[pidx].values() if v]
        grp_net_means = [sum(v) / len(v) for v in per_player_grp_nets[pidx].values() if v]
        leaderboard.append({
            'player_index': pidx,
            'label': ident['label'],
            'identity': ident,
            'appearances': len(nets),
            'pl_elo': pl['elos'][pidx],
            'pl_elo_ci_low': pl['ci_low'][pidx],
            'pl_elo_ci_high': pl['ci_high'][pidx],
            'pl_elo_se': pl['se'][pidx],
            'bt_elo': bt['elos'][pidx],
            'mean_rank': (sum(ranks) / len(ranks)) if ranks else None,
            'mean_rank_ci': seed_group_bootstrap_ci(grp_rank_means, seed=bootstrap_seed),
            'mean_net_points': (sum(nets) / len(nets)) if nets else None,
            'mean_net_points_ci': seed_group_bootstrap_ci(grp_net_means, seed=bootstrap_seed),
            'rank_counts': rc,
            'avoid_fourth_rate': avoid_4th,
            'mean_rank_utility': mean_util,
            'tenhou_houou_stable_dan_ref': stable_dan,
            'style': style,
        })

    leaderboard.sort(
        key=lambda r: (-(r['pl_elo'] if r['pl_elo'] is not None else -1e9), r['mean_rank'] if r['mean_rank'] is not None else 99.0)
    )
    return {
        'schema': 'mahjong-bench-ladder/1',
        'mode': mode,
        'device': device,
        'temperature': temperature,
        'top_p': top_p,
        'tables': [list(t) for t in tables],
        'attempted_matches': len(outcomes),
        'failed_matches': sum(1 for o in outcomes if o.get('status') != 'complete'),
        'completed_seed_groups': len(complete_groups),
        'counted_matches': 4 * len(complete_groups),
        'participants': identities,
        'leaderboard': leaderboard,
    }


def _persist_ladder_artifacts(out_dir: Path, report: dict[str, Any]) -> None:
    atomic_write_json(out_dir / 'progress.json', report)
    atomic_write_json(out_dir / 'report.json', report)
    atomic_write_text(out_dir / 'summary.md', _render_ladder_markdown(report))
    csv_path = out_dir / 'leaderboard.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'label', 'appearances', 'pl_elo', 'pl_elo_ci_low', 'pl_elo_ci_high',
            'bt_elo', 'mean_rank', 'mean_net_points', 'avoid_fourth_rate',
            'first', 'second', 'third', 'fourth', 'win_rate', 'deal_in_rate',
            'riichi_rate', 'meld_rate', 'avg_win_points', 'avg_deal_in_points',
            'tenpai_rate_at_draw',
        ])
        for row in report['leaderboard']:
            rates = (row.get('style') or {}).get('rates') or {}
            writer.writerow([
                row['label'], row['appearances'], row['pl_elo'], row['pl_elo_ci_low'],
                row['pl_elo_ci_high'], row['bt_elo'], row['mean_rank'], row['mean_net_points'],
                row['avoid_fourth_rate'], *row['rank_counts'],
                rates.get('win_rate'), rates.get('deal_in_rate'), rates.get('riichi_rate'),
                rates.get('meld_rate'), rates.get('avg_win_points'), rates.get('avg_deal_in_points'),
                rates.get('tenpai_rate_at_draw'),
            ])


def run_ladder_benchmark(
    model_specs: Sequence[str],
    *,
    output_dir: str | Path,
    mode: str = 'hanchan',
    seeds_per_table: int = 8,
    root_seed: int = 20261202,
    max_tables: int | None = None,
    anchor: str | None = None,
    device: str = 'auto',
    gpu_memory_gib: float = 16.0,
    num_tables: int | None = None,
    max_batch_size: int | None = None,
    batch_wait_ms: float = 2.0,
    env_workers: int | None = None,
    temperature: float = DEFAULT_INFERENCE_TEMPERATURE,
    top_p: float = DEFAULT_INFERENCE_TOP_P,
    decision_timeout: float = 120.0,
    max_windows: int = 20000,
    llm_config: str | None = None,
    mjai_bot_config: str | None = None,
    export_mjai_dir: str | Path | None = None,
    resume: bool = False,
    bootstrap_samples: int = 500,
    llm_and_mjai_warn_ok: bool = True,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run a resumable balanced 4-player Plackett-Luce ladder across M >= 4 models."""
    del llm_and_mjai_warn_ok
    if mode not in ('hanchan', 'tonpuu'):
        raise MahjongError('CONFIG_INVALID', '天梯赛仅支持 hanchan 或 tonpuu 模式（需完整 4 席顺位）')
    if seeds_per_table < 1:
        raise MahjongError('CONFIG_INVALID', 'seeds_per_table 必须为正整数')
    temperature, top_p = validate_sampling_params(temperature, top_p)

    parsed_specs = [parse_model_spec(s) for s in model_specs]
    labels = [p.label for p in parsed_specs]
    if len(set(labels)) != len(labels):
        raise MahjongError('CONFIG_INVALID', '天梯赛各参与者标签 (label) 必须唯一，可用 name=<spec> 区分')

    tables = schedule_ladder_tables(len(parsed_specs), max_tables=max_tables)
    anchor_index: int | None = None
    if anchor is not None:
        if anchor in labels:
            anchor_index = labels.index(anchor)
        else:
            parsed_anchor = parse_model_spec(anchor)
            if parsed_anchor.arena_spec in [p.arena_spec for p in parsed_specs]:
                anchor_index = [p.arena_spec for p in parsed_specs].index(parsed_anchor.arena_spec)
            else:
                raise MahjongError('CONFIG_INVALID', f'anchor {anchor!r} 不在参赛列表中')

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prov_path = out_dir / 'provenance.json'
    jsonl_path = out_dir / 'matches.jsonl'

    resolved_device, memory_budget, llm_configs, mjai_configs, policies, identities = _load_participants(
        parsed_specs,
        device=device,
        llm_config=llm_config,
        mjai_bot_config=mjai_bot_config,
        gpu_memory_gib=gpu_memory_gib,
    )

    if resume and prov_path.is_file():
        prev_prov = json.loads(prov_path.read_text(encoding='utf-8'))
        if prev_prov.get('mode') != mode or [p['spec'] for p in prev_prov.get('participants', [])] != [
            p['spec'] for p in identities
        ]:
            raise MahjongError('CONFIG_INVALID', '--resume 时参与者列表或 mode 与已有目录不一致')
    elif not resume and jsonl_path.exists():
        raise MahjongError('CONFIG_INVALID', f'输出目录已存在对局记录，请指定新目录或传入 --resume: {jsonl_path}')

    atomic_write_json(
        prov_path,
        {
            'schema': 'mahjong-bench-ladder-provenance/1',
            'mode': mode,
            'root_seed': root_seed,
            'seeds_per_table': seeds_per_table,
            'tables': [list(t) for t in tables],
            'participants': identities,
            'temperature': temperature,
            'top_p': top_p,
        },
    )

    records_by_key = _load_existing_matches(jsonl_path) if resume else {}
    pending_specs: list[dict[str, Any]] = []
    spec_meta: dict[int, tuple[int, int]] = {}
    player_arena_specs = [p.arena_spec for p in parsed_specs]
    mid = 0
    for table_id, combo in enumerate(tables):
        for g in range(seeds_per_table):
            seed = derive_seed(root_seed, f'mahjong-bench/ladder/v1/t{table_id}/g{g}')
            for rot in range(4):
                key = (table_id, int(seed), rot)
                existing = records_by_key.get(key)
                if existing is not None and existing.get('status') == 'complete':
                    continue
                order = (combo[(0 - rot) % 4], combo[(1 - rot) % 4], combo[(2 - rot) % 4], combo[(3 - rot) % 4])
                pending_specs.append(
                    dict(
                        match_id=mid,
                        seed=int(seed),
                        rotation=rot,
                        order=order,
                        player_specs=tuple(player_arena_specs),
                        seed_order=table_id * seeds_per_table + g,
                    )
                )
                spec_meta[mid] = (table_id, g)
                mid += 1

    write_lock = threading.Lock()

    def _on_match(outcome: dict[str, Any], _idents: list[dict[str, Any]]) -> None:
        m_id = int(outcome['match_id'])
        table_id, group_idx = spec_meta[m_id]
        rec = dict(outcome)
        rec['table_id'] = table_id
        rec['group_idx'] = group_idx
        key = (table_id, int(rec['seed']), int(rec['rotation']))
        with write_lock:
            with jsonl_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
            records_by_key[key] = rec
            rep = _build_ladder_report(
                records_by_key=records_by_key,
                tables=tables,
                identities=identities,
                mode=mode,
                device=resolved_device,
                temperature=temperature,
                top_p=top_p,
                anchor_index=anchor_index,
                bootstrap_seed=root_seed,
                bootstrap_samples=bootstrap_samples,
            )
            _persist_ladder_artifacts(out_dir, rep)

    if pending_specs:
        _run_specs(
            pending_specs,
            player_specs=player_arena_specs,
            llm_configs=llm_configs,
            mjai_configs=mjai_configs,
            policies=policies,
            identities=identities,
            mode=mode,
            device=resolved_device,
            memory_budget=memory_budget,
            decision_timeout=decision_timeout,
            max_windows=max_windows,
            num_tables=num_tables,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            env_workers=env_workers,
            temperature=temperature,
            top_p=top_p,
            export_mjai_dir=Path(export_mjai_dir) if export_mjai_dir is not None else None,
            cancel=cancel,
            on_match=_on_match,
        )

    final_report = _build_ladder_report(
        records_by_key=records_by_key,
        tables=tables,
        identities=identities,
        mode=mode,
        device=resolved_device,
        temperature=temperature,
        top_p=top_p,
        anchor_index=anchor_index,
        bootstrap_seed=root_seed,
        bootstrap_samples=bootstrap_samples,
    )
    _persist_ladder_artifacts(out_dir, final_report)
    return final_report


def _render_paired_markdown(report: dict[str, Any]) -> str:
    st = report['paired_statistics']
    cand = report['candidate']
    base = report['baseline']

    def _ci_str(d: dict[str, Any], fmt: str = '+.4f', scale: float = 1.0) -> str:
        if d.get('mean') is None:
            return '—'
        m = f"{d['mean'] * scale:{fmt}}"
        if d.get('status') == 'ok' and d.get('ci_low') is not None:
            return f"{m} [{d['ci_low'] * scale:{fmt}}, {d['ci_high'] * scale:{fmt}}]"
        return f"{m} (不足两组)"

    lines = [
        '# 1v3 同牌山四席换座复式配对评估报告',
        '',
        f"- 候选模型 (Candidate)：`{cand['label']}` (`{cand['spec']}`)",
        f"- 基线模型 (Baseline)：`{base['label']}` (`{base['spec']}`)",
        f"- 三席对手 (Opponent)：`{report['opponent']['label']}`",
        f"- 完成组数：{report['completed_groups']} / {report['target_groups']}（失败 {report['failed_matches']} 场，`strength_claim={report['strength_claim']}`）",
        '',
        '## 1. 配对显著性检验 (Candidate − Baseline, 种子组级 95% Bootstrap CI)',
        '',
        '| 指标 | 配对差 Δ (95% CI) | 置换检验 p-value |',
        '| --- | ---: | ---: |',
        f"| 顺位效用 ΔU [3,1,-1,-3]↑ | {_ci_str(st['rank_utility_delta'])} | {_fmt_f(st['rank_utility_pvalue'], 4)} |",
        f"| 平均顺位 ΔR↓ | {_ci_str(st['mean_rank_delta'])} | {_fmt_f(st['mean_rank_pvalue'], 4)} |",
        f"| 避四率差 (%)↑ | {_ci_str(st['avoid_fourth_delta'], '+.2f', 100.0)} | {_fmt_f(st['avoid_fourth_pvalue'], 4)} |",
        f"| 场均净得点 Δ↑ | {_ci_str(st['net_points_delta'], '+.1f', 1.0)} | {_fmt_f(st['net_points_pvalue'], 4)} |",
        '',
        '## 2. 双侧全量表现与 18 项风格对比',
        '',
        '| 侧 | 场数 | 均顺↓ | 顺位效用↑ | 避四率↑ | 和牌率 | 放铳率 | 立直率 | 副露率 | 均和打点 | 均铳失点 | 流局听牌 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for side_key in ('candidate', 'baseline'):
        side = report['sides'][side_key]
        rates = (side.get('style') or {}).get('rates') or {}
        lines.append(
            f"| {side['label']} ({side_key}) | {side['appearances']} | {_fmt_f(side['mean_rank'], 3)} | "
            f"{_fmt_f(side['mean_rank_utility'], 3)} | {_fmt_pct(side['avoid_fourth_rate'])} | "
            f"{_fmt_pct(rates.get('win_rate'))} | {_fmt_pct(rates.get('deal_in_rate'))} | "
            f"{_fmt_pct(rates.get('riichi_rate'))} | {_fmt_pct(rates.get('meld_rate'))} | "
            f"{_fmt_f(rates.get('avg_win_points'), 0)} | {_fmt_f(rates.get('avg_deal_in_points'), 0)} | "
            f"{_fmt_pct(rates.get('tenpai_rate_at_draw'))} |"
        )
    lines.append('')
    if not report['strength_claim']:
        lines.append('> 注：当前未满足 `completed_groups >= 250` 且 `failed_matches == 0` 门槛，`strength_claim=False`，仅作趋势参考。')
    return '\n'.join(lines) + '\n'


def _build_paired_report(
    *,
    records_by_key: dict[tuple[int, int, int], dict[str, Any]],
    target_groups: int,
    identities: list[dict[str, Any]],
    mode: str,
    device: str,
    temperature: float,
    top_p: float,
    root_seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    outcomes = list(records_by_key.values())
    initial_scores = profile_for(mode)['initial_scores']
    # table_id 0 = baseline (idx 1), table_id 1 = candidate (idx 0), opp = idx 2
    by_seed: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for rec in outcomes:
        by_seed.setdefault(int(rec['seed']), {}).setdefault(int(rec['table_id']), []).append(rec)

    complete_group_seeds: list[int] = []
    util_deltas: list[float] = []
    rank_deltas: list[float] = []
    avoid4_deltas: list[float] = []
    net_deltas: list[float] = []

    side_data: dict[str, dict[str, Any]] = {
        'candidate': {'ranks': [], 'nets': [], 'style': []},
        'baseline': {'ranks': [], 'nets': [], 'style': []},
    }

    for seed, tbl_map in sorted(by_seed.items()):
        base_m = tbl_map.get(0, [])
        cand_m = tbl_map.get(1, [])
        if (
            len(base_m) == 4
            and len(cand_m) == 4
            and {int(r['rotation']) for r in base_m} == {0, 1, 2, 3}
            and {int(r['rotation']) for r in cand_m} == {0, 1, 2, 3}
            and all(r['status'] == 'complete' for r in base_m)
            and all(r['status'] == 'complete' for r in cand_m)
        ):
            complete_group_seeds.append(seed)
            base_by_rot = {int(r['rotation']): r for r in base_m}
            cand_by_rot = {int(r['rotation']): r for r in cand_m}
            g_du, g_dr, g_da4, g_dn = [], [], [], []
            for rot in range(4):
                bm = base_by_rot[rot]
                cm = cand_by_rot[rot]
                # Learner seat equals rot (see order construction below)
                br = int(bm['ranks'][rot])
                cr = int(cm['ranks'][rot])
                bn = float(bm['scores'][rot] - initial_scores[rot])
                cn = float(cm['scores'][rot] - initial_scores[rot])
                side_data['baseline']['ranks'].append(br)
                side_data['baseline']['nets'].append(bn)
                side_data['candidate']['ranks'].append(cr)
                side_data['candidate']['nets'].append(cn)
                bs_list = bm.get('style_stats')
                cs_list = cm.get('style_stats')
                if isinstance(bs_list, list) and rot < len(bs_list) and isinstance(bs_list[rot], dict):
                    side_data['baseline']['style'].append(bs_list[rot])
                if isinstance(cs_list, list) and rot < len(cs_list) and isinstance(cs_list[rot], dict):
                    side_data['candidate']['style'].append(cs_list[rot])
                g_du.append(_RANK_UTILITY[cr - 1] - _RANK_UTILITY[br - 1])
                g_dr.append(float(cr - br))
                g_da4.append((1.0 if cr < 4 else 0.0) - (1.0 if br < 4 else 0.0))
                g_dn.append(cn - bn)
            util_deltas.append(sum(g_du) / 4.0)
            rank_deltas.append(sum(g_dr) / 4.0)
            avoid4_deltas.append(sum(g_da4) / 4.0)
            net_deltas.append(sum(g_dn) / 4.0)

    sides_summary: dict[str, Any] = {}
    for key, pidx in (('candidate', 0), ('baseline', 1)):
        ranks = side_data[key]['ranks']
        nets = side_data[key]['nets']
        rc = [ranks.count(pos) for pos in range(1, 5)] if ranks else [0, 0, 0, 0]
        sides_summary[key] = {
            'label': identities[pidx]['label'],
            'appearances': len(nets),
            'mean_rank': (sum(ranks) / len(ranks)) if ranks else None,
            'mean_rank_utility': (sum(_RANK_UTILITY[r - 1] for r in ranks) / len(ranks)) if ranks else None,
            'avoid_fourth_rate': (1.0 - rc[3] / len(ranks)) if ranks else None,
            'mean_net_points': (sum(nets) / len(nets)) if nets else None,
            'rank_counts': rc,
            'style': aggregate_style_stats(side_data[key]['style'], ranks=ranks or None)
            if side_data[key]['style']
            else None,
        }

    failed = sum(1 for o in outcomes if o.get('status') != 'complete')
    strength_claim = len(complete_group_seeds) >= 250 and failed == 0
    return {
        'schema': 'mahjong-bench-paired/1',
        'mode': mode,
        'device': device,
        'temperature': temperature,
        'top_p': top_p,
        'candidate': identities[0],
        'baseline': identities[1],
        'opponent': identities[2],
        'target_groups': target_groups,
        'completed_groups': len(complete_group_seeds),
        'attempted_matches': len(outcomes),
        'failed_matches': failed,
        'strength_claim': strength_claim,
        'sides': sides_summary,
        'paired_statistics': {
            'rank_utility_delta': seed_group_bootstrap_ci(util_deltas, seed=root_seed, samples=bootstrap_samples),
            'rank_utility_pvalue': paired_permutation_pvalue(util_deltas, seed=root_seed),
            'mean_rank_delta': seed_group_bootstrap_ci(rank_deltas, seed=root_seed, samples=bootstrap_samples),
            'mean_rank_pvalue': paired_permutation_pvalue(rank_deltas, seed=root_seed),
            'avoid_fourth_delta': seed_group_bootstrap_ci(avoid4_deltas, seed=root_seed, samples=bootstrap_samples),
            'avoid_fourth_pvalue': paired_permutation_pvalue(avoid4_deltas, seed=root_seed),
            'net_points_delta': seed_group_bootstrap_ci(net_deltas, seed=root_seed, samples=bootstrap_samples),
            'net_points_pvalue': paired_permutation_pvalue(net_deltas, seed=root_seed),
        },
    }


def _persist_paired_artifacts(out_dir: Path, report: dict[str, Any]) -> None:
    atomic_write_json(out_dir / 'progress.json', report)
    atomic_write_json(out_dir / 'report.json', report)
    atomic_write_text(out_dir / 'summary.md', _render_paired_markdown(report))
    csv_path = out_dir / 'comparison.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'side', 'label', 'appearances', 'mean_rank', 'mean_rank_utility',
            'avoid_fourth_rate', 'mean_net_points', 'win_rate', 'deal_in_rate',
            'riichi_rate', 'meld_rate', 'avg_win_points', 'avg_deal_in_points',
            'tenpai_rate_at_draw',
        ])
        for sk in ('candidate', 'baseline'):
            side = report['sides'][sk]
            rates = (side.get('style') or {}).get('rates') or {}
            writer.writerow([
                sk, side['label'], side['appearances'], side['mean_rank'],
                side['mean_rank_utility'], side['avoid_fourth_rate'], side['mean_net_points'],
                rates.get('win_rate'), rates.get('deal_in_rate'), rates.get('riichi_rate'),
                rates.get('meld_rate'), rates.get('avg_win_points'), rates.get('avg_deal_in_points'),
                rates.get('tenpai_rate_at_draw'),
            ])


def run_paired_benchmark(
    *,
    candidate: str,
    baseline: str,
    opponent: str | None = None,
    output_dir: str | Path,
    mode: str = 'hanchan',
    seed_groups: int = 32,
    seed_plan: str = 'heldout',
    root_seed: int | None = None,
    device: str = 'auto',
    gpu_memory_gib: float = 16.0,
    num_tables: int | None = None,
    max_batch_size: int | None = None,
    batch_wait_ms: float = 2.0,
    env_workers: int | None = None,
    temperature: float = DEFAULT_INFERENCE_TEMPERATURE,
    top_p: float = DEFAULT_INFERENCE_TOP_P,
    decision_timeout: float = 120.0,
    max_windows: int = 20000,
    llm_config: str | None = None,
    mjai_bot_config: str | None = None,
    export_mjai_dir: str | Path | None = None,
    resume: bool = False,
    bootstrap_samples: int = 4000,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run resumable 1v3 duplicate-wall four-seat paired evaluation with 95% Bootstrap CI."""
    if mode not in ('hanchan', 'tonpuu'):
        raise MahjongError('CONFIG_INVALID', '复式配对评测仅支持 hanchan 或 tonpuu 模式')
    if seed_groups < 1:
        raise MahjongError('CONFIG_INVALID', 'seed_groups 必须为正整数')
    temperature, top_p = validate_sampling_params(temperature, top_p)
    effective_root = root_seed if root_seed is not None else _SEED_PLANS[seed_plan]

    cand_spec = parse_model_spec(candidate)
    base_spec = parse_model_spec(baseline)
    opp_spec = parse_model_spec(opponent if opponent is not None else baseline)
    parsed_specs = [cand_spec, base_spec, opp_spec]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prov_path = out_dir / 'provenance.json'
    jsonl_path = out_dir / 'matches.jsonl'

    resolved_device, memory_budget, llm_configs, mjai_configs, policies, identities = _load_participants(
        parsed_specs,
        device=device,
        llm_config=llm_config,
        mjai_bot_config=mjai_bot_config,
        gpu_memory_gib=gpu_memory_gib,
    )

    if resume and prov_path.is_file():
        prev = json.loads(prov_path.read_text(encoding='utf-8'))
        if prev.get('mode') != mode or [p['spec'] for p in prev.get('participants', [])] != [p['spec'] for p in identities]:
            raise MahjongError('CONFIG_INVALID', '--resume 时候选/基线/对手或 mode 与已有目录不一致')
    elif not resume and jsonl_path.exists():
        raise MahjongError('CONFIG_INVALID', f'输出目录已存在对局记录，请指定新目录或传入 --resume: {jsonl_path}')

    atomic_write_json(
        prov_path,
        {
            'schema': 'mahjong-bench-paired-provenance/1',
            'mode': mode,
            'seed_plan': seed_plan,
            'root_seed': effective_root,
            'seed_groups': seed_groups,
            'participants': identities,
            'temperature': temperature,
            'top_p': top_p,
        },
    )

    records_by_key = _load_existing_matches(jsonl_path) if resume else {}
    pending_specs: list[dict[str, Any]] = []
    spec_meta: dict[int, tuple[int, int]] = {}
    player_arena_specs = [p.arena_spec for p in parsed_specs]
    mid = 0
    for g in range(seed_groups):
        env_seed = derive_seed(effective_root, f'mahjong-rl/eval-env/v1/{g}')
        for rot in range(4):
            for table_id, learner_idx in ((0, 1), (1, 0)):  # 0=baseline, 1=candidate
                key = (table_id, int(env_seed), rot)
                existing = records_by_key.get(key)
                if existing is not None and existing.get('status') == 'complete':
                    continue
                order_list = [2, 2, 2, 2]
                order_list[rot] = learner_idx
                order = (order_list[0], order_list[1], order_list[2], order_list[3])
                pending_specs.append(
                    dict(
                        match_id=mid,
                        seed=int(env_seed),
                        rotation=rot,
                        order=order,
                        player_specs=tuple(player_arena_specs),
                        seed_order=g * 2 + table_id,
                    )
                )
                spec_meta[mid] = (table_id, g)
                mid += 1

    write_lock = threading.Lock()

    def _on_match(outcome: dict[str, Any], _idents: list[dict[str, Any]]) -> None:
        m_id = int(outcome['match_id'])
        table_id, group_idx = spec_meta[m_id]
        rec = dict(outcome)
        rec['table_id'] = table_id
        rec['side'] = 'candidate' if table_id == 1 else 'baseline'
        rec['group_idx'] = group_idx
        key = (table_id, int(rec['seed']), int(rec['rotation']))
        with write_lock:
            with jsonl_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
            records_by_key[key] = rec
            rep = _build_paired_report(
                records_by_key=records_by_key,
                target_groups=seed_groups,
                identities=identities,
                mode=mode,
                device=resolved_device,
                temperature=temperature,
                top_p=top_p,
                root_seed=effective_root,
                bootstrap_samples=bootstrap_samples,
            )
            _persist_paired_artifacts(out_dir, rep)

    if pending_specs:
        _run_specs(
            pending_specs,
            player_specs=player_arena_specs,
            llm_configs=llm_configs,
            mjai_configs=mjai_configs,
            policies=policies,
            identities=identities,
            mode=mode,
            device=resolved_device,
            memory_budget=memory_budget,
            decision_timeout=decision_timeout,
            max_windows=max_windows,
            num_tables=num_tables,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            env_workers=env_workers,
            temperature=temperature,
            top_p=top_p,
            export_mjai_dir=Path(export_mjai_dir) if export_mjai_dir is not None else None,
            cancel=cancel,
            on_match=_on_match,
        )

    final_report = _build_paired_report(
        records_by_key=records_by_key,
        target_groups=seed_groups,
        identities=identities,
        mode=mode,
        device=resolved_device,
        temperature=temperature,
        top_p=top_p,
        root_seed=effective_root,
        bootstrap_samples=bootstrap_samples,
    )
    _persist_paired_artifacts(out_dir, final_report)
    return final_report
