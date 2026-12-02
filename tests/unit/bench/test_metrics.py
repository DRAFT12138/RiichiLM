"""Unit tests for bench metrics, style fingerprinting, MJAI match stats, and 4P ratings."""
from __future__ import annotations

import random

import pytest

from mahjong.bench.metrics import (
    DistributionAccumulator,
    aggregate_style_stats,
    bootstrap_plackett_luce,
    extract_match_style_stats,
    fit_bradley_terry_pairwise,
    fit_plackett_luce,
    paired_permutation_pvalue,
    seed_group_bootstrap_ci,
)
from mahjong.bench.tile_eval import RiichiSafetyInfo, evaluate_discard_efficiency, tile_to_34


def test_distribution_accumulator_scenarios_and_style_fingerprint():
    acc = DistributionAccumulator()

    # 1. Free discard with efficiency analysis (multi-target)
    hand = [tile_to_34(t) for t in ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '2p', '3p', 'P', 'P', '9m']]
    c_tiles = [tile_to_34('9m'), tile_to_34('2p')]
    eff = evaluate_discard_efficiency(hand, c_tiles)
    acc.add_decision(
        probs=[0.8, 0.2],
        target_indices=[0],
        candidate_kinds=['A_DISCARD', 'A_DISCARD'],
        candidate_tile34=c_tiles,
        candidate_is_tedashi=[True, False],
        entropy=0.5,
        normalized_entropy=0.72,
        efficiency=eff,
    )

    # 2. Riichi decision (model picks riichi, expert picks discard -> FP)
    acc.add_decision(
        probs=[0.3, 0.7],
        target_indices=[0],
        candidate_kinds=['A_DISCARD', 'A_RIICHI_DISCARD'],
        candidate_tile34=[tile_to_34('1m'), tile_to_34('1m')],
        entropy=0.61,
        normalized_entropy=0.88,
    )

    # 3. Call decision (model calls, expert calls -> TP)
    acc.add_decision(
        probs=[0.2, 0.8],
        target_indices=[1],
        candidate_kinds=['A_PASS', 'A_PON'],
        entropy=0.5,
        normalized_entropy=0.72,
    )

    # 4. Defense vs opponent riichi holding Genbutsu (5m)
    safety = RiichiSafetyInfo(
        riichi_opponents=(1,),
        viewer_riichi=False,
        joint_genbutsu=frozenset({tile_to_34('5m')}),
        joint_suji=frozenset(),
    )
    acc.add_decision(
        probs=[0.9, 0.1],
        target_indices=[0],
        candidate_kinds=['A_DISCARD', 'A_DISCARD'],
        candidate_tile34=[tile_to_34('5m'), tile_to_34('1s')],
        entropy=0.32,
        normalized_entropy=0.46,
        is_orasu=True,
        safety=safety,
    )

    s = acc.summary()
    assert s['overall']['decisions'] == 4
    assert s['overall']['top1'] == pytest.approx(0.75)
    assert s['scenarios']['riichi_decision']['fp'] == 1
    assert s['scenarios']['call_decision']['tp'] == 1
    assert s['scenarios']['defense_vs_riichi']['model_expected_genbutsu_rate'] == pytest.approx(0.9)
    assert s['scenarios']['all_last_orasu']['decisions'] == 1
    assert s['efficiency']['overall']['max_ukeire_rate'] == pytest.approx(1.0)
    fp = s['style_fingerprint']
    assert fp['aggression_push']['model_push_rate'] == pytest.approx(0.1)
    assert fp['defense_caution']['model_expected_genbutsu_rate'] == pytest.approx(0.9)
    assert fp['archetype_tags']


def test_extract_match_style_stats_double_ron_ankan_and_draw():
    # Synthetic MJAI events testing:
    # - Round 1: seat 0 ankan (stays menzen!), seat 0 tsumo win
    # - Round 2: seat 1 riichi_accepted, seat 2 pon, seat 2 deals into double-ron (wins for 0 & 1) -> deal_ins == 1 for seat 2!
    # - Round 3: exhaustive draw with 4-tenpai (deltas = [0,0,0,0]) verified via calculate_shanten!
    tenpai_hand = ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', 'E', 'E', '2p', '3p']
    events = [
        {
            'type': 'start_kyoku',
            'bakaze': 'E',
            'kyoku': 1,
            'honba': 0,
            'kyotaku': 0,
            'oya': 0,
            'scores': [40000, 20000, 20000, 20000],
            'tehais': [tenpai_hand, tenpai_hand, tenpai_hand, tenpai_hand],
        },
        {'type': 'ankan', 'actor': 0, 'consumed': ['E', 'E', 'E', 'E']},
        {'type': 'tsumo', 'actor': 0, 'pai': '1p'},
        {'type': 'hora', 'actor': 0, 'target': 0, 'deltas': [4000, -2000, -1000, -1000]},
        {'type': 'end_kyoku'},
        {
            'type': 'start_kyoku',
            'bakaze': 'S',
            'kyoku': 4,
            'honba': 0,
            'kyotaku': 0,
            'oya': 3,
            'scores': [44000, 18000, 19000, 19000],
            'tehais': [tenpai_hand, tenpai_hand, tenpai_hand, tenpai_hand],
        },
        {'type': 'reach', 'actor': 1},
        {'type': 'dahai', 'actor': 1, 'pai': '2p', 'tsumogiri': False},
        {'type': 'reach_accepted', 'actor': 1},
        {'type': 'pon', 'actor': 2, 'target': 1, 'pai': '2p', 'consumed': ['2p', '2p']},
        {'type': 'dahai', 'actor': 2, 'pai': '4p', 'tsumogiri': False},
        {'type': 'hora', 'actor': 0, 'target': 2, 'deltas': [2000, 0, -2000, 0]},
        {'type': 'hora', 'actor': 1, 'target': 2, 'deltas': [0, 3900, -3900, 0]},
        {'type': 'end_kyoku'},
        {
            'type': 'start_kyoku',
            'bakaze': 'S',
            'kyoku': 4,
            'honba': 1,
            'kyotaku': 0,
            'oya': 3,
            'scores': [46000, 21900, 13100, 19000],
            'tehais': [tenpai_hand, tenpai_hand, tenpai_hand, tenpai_hand],
        },
        {'type': 'ryukyoku', 'reason': 'exhaustive_draw', 'deltas': [0, 0, 0, 0]},
        {'type': 'end_kyoku'},
    ]
    st = extract_match_style_stats(events)
    assert st[0]['hands'] == 3
    assert st[0]['wins'] == 2
    assert st[0]['tsumo_wins'] == 1
    assert st[0]['dama_wins'] == 2  # ankan stays menzen!
    assert st[0]['meld_hands'] == 0
    assert st[1]['riichi_hands'] == 1
    assert st[1]['riichi_wins'] == 1
    # Double ron counts as 1 deal_in event for seat 2 with combined point loss 5900
    assert st[2]['meld_hands'] == 1
    assert st[2]['deal_ins'] == 1
    assert st[2]['meld_deal_ins'] == 1
    assert st[2]['deal_in_points_sum'] == 5900
    # All 4 seats detected tenpai at 4-tenpai exhaustive draw
    for s in range(4):
        assert st[s]['ryukyoku_hands'] == 1
        assert st[s]['tenpai_at_ryukyoku'] == 1
    # Context buckets
    assert st[0]['context_buckets']['score_leading']['hands'] == 3
    assert st[0]['context_buckets']['stage_all_last']['hands'] == 2

    agg = aggregate_style_stats([st[0]], ranks=[1])
    assert agg is not None
    assert agg['rates']['win_rate'] == pytest.approx(2 / 3)
    assert agg['rates']['tenpai_rate_at_draw'] == pytest.approx(1.0)
    assert agg['rank_metrics']['avoid_fourth_rate'] == pytest.approx(1.0)


def test_plackett_luce_bradley_terry_and_bootstrap_ci():
    # Ground truth strengths: player 0 > 1 > 2 > 3
    rng = random.Random(123)
    true_gammas = [4.0, 2.0, 1.0, 0.5]
    seed_groups: list[list[tuple[int, int, int, int]]] = []
    for _ in range(40):
        grp = []
        for _ in range(4):
            rem = [0, 1, 2, 3]
            order = []
            while rem:
                weights = [true_gammas[i] for i in rem]
                pick = rng.choices(rem, weights=weights, k=1)[0]
                order.append(pick)
                rem.remove(pick)
            grp.append(tuple(order))
        seed_groups.append(grp)

    flat = [r for grp in seed_groups for r in grp]
    pl = fit_plackett_luce(flat, 4, anchor_index=2)
    assert pl['converged'] is True
    assert pl['elos'][0] > pl['elos'][1] > pl['elos'][2] > pl['elos'][3]
    assert pl['elos'][2] == pytest.approx(1500.0, abs=1e-6)

    bt = fit_bradley_terry_pairwise(flat, 4, anchor_index=2)
    assert bt['converged'] is True
    assert bt['elos'][0] > bt['elos'][1] > bt['elos'][2] > bt['elos'][3]

    boot = bootstrap_plackett_luce(seed_groups, 4, anchor_index=2, samples=100)
    assert boot['ci_low'][0] < boot['elos'][0] < boot['ci_high'][0]

    # Extreme 100% win case should remain finite thanks to regularization
    extreme = fit_plackett_luce([(0, 1, 2, 3)] * 10, 4)
    assert all(abs(e) < 5000 for e in extreme['elos'])

    ci = seed_group_bootstrap_ci([0.5, 0.6, 0.4, 0.7, 0.55])
    assert ci['status'] == 'ok'
    assert ci['ci_low'] < ci['mean'] < ci['ci_high']
    p = paired_permutation_pvalue([0.5, 0.6, 0.4, 0.7, 0.55])
    assert p is not None and p < 0.1
