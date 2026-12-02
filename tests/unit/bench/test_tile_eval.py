"""Unit tests for pure rule-engine shanten/ukeire and riichi safety analyzers."""
from __future__ import annotations

from mahjong.bench.tile_eval import (
    compute_riichi_safety_from_mjai,
    compute_riichi_safety_from_policy_events,
    compute_shanten_from_34,
    evaluate_discard_efficiency,
    tile_to_34,
)
from mahjong.tokenizer import Atom, Event


def test_tile_to_34_and_shanten_basic():
    assert tile_to_34('1m') == 0
    assert tile_to_34('TILE_5mr') == 4
    assert tile_to_34('0p') == 13
    assert tile_to_34('9s') == 26
    assert tile_to_34('TILE_E') == 27
    assert tile_to_34('7z') == 33

    # Tenpai 13-tile hand: 123m 456p 789s 11z 23p (waiting 1p/4p)
    tiles = ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', 'E', 'E', '2p', '3p']
    cnts = [0] * 34
    for t in tiles:
        cnts[tile_to_34(t)] += 1
    assert compute_shanten_from_34(cnts) == 0


def test_evaluate_discard_efficiency_and_visible_ukeire():
    # 14-tile hand: 123m 456p 789s 23p PP + 9m -> discarding 9m leaves 23456p (waits 1p, 4p, 7p = 4+3+4 = 11)
    hand_tiles = ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '2p', '3p', 'P', 'P', '9m']
    hand_34 = [tile_to_34(t) for t in hand_tiles]
    cands = sorted(set(hand_34))
    res = evaluate_discard_efficiency(hand_34, cands)
    t_9m = tile_to_34('9m')
    assert res.can_tenpai is True
    assert res.best_shanten == 0
    assert t_9m in res.optimal_discards
    assert res.per_discard[t_9m] == (0, 11)

    # Now make all 1p visible on table -> ukeire drops by 4
    vis = [0] * 34
    for t in hand_34:
        vis[t] += 1
    vis[tile_to_34('1p')] = 4
    res_vis = evaluate_discard_efficiency(hand_34, cands, visible_counts_34=vis)
    assert res_vis.per_discard[t_9m] == (0, 7)


def test_evaluate_discard_efficiency_melded_hand():
    # 10 closed tiles (1 meld already open -> 3n+2 = 11 tiles before discard):
    # 123m 456p 78s 22z + 9p
    hand_tiles = ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', 'S', 'S', '9p']
    hand_34 = [tile_to_34(t) for t in hand_tiles]
    res = evaluate_discard_efficiency(hand_34, sorted(set(hand_34)))
    assert res.best_shanten == 0
    assert tile_to_34('9p') in res.optimal_discards


def test_riichi_safety_mjai_and_policy_events():
    # Seat 1 discards 2m before riichi, declares reach on 5m, then seat 2 discards 8p after reach.
    # Seat 3 declares reach on 3s, then seat 0 discards 5m.
    mjai_events = [
        {'type': 'dahai', 'actor': 1, 'pai': '2m'},
        {'type': 'reach', 'actor': 1},
        {'type': 'dahai', 'actor': 1, 'pai': '5m'},
        {'type': 'reach_accepted', 'actor': 1},
        {'type': 'dahai', 'actor': 2, 'pai': '8p'},
        {'type': 'reach', 'actor': 3},
        {'type': 'dahai', 'actor': 3, 'pai': '3s'},
        {'type': 'reach_accepted', 'actor': 3},
        {'type': 'dahai', 'actor': 0, 'pai': '5m'},
    ]
    safety = compute_riichi_safety_from_mjai(mjai_events, viewer=0)
    assert safety.riichi_opponents == (1, 3)
    assert safety.viewer_riichi is False
    # 5m was discarded by seat 1 AND after seat 3's riichi -> joint Genbutsu
    assert tile_to_34('5m') in safety.joint_genbutsu
    # 2m is safe vs seat 1, NOT vs seat 3
    assert tile_to_34('2m') not in safety.joint_genbutsu
    # 2m/8m are suji to 5m for both seat 1 and seat 3
    assert tile_to_34('2m') in safety.joint_suji
    assert tile_to_34('8m') in safety.joint_suji

    # PolicyContextInput events (viewer=0 == SELF)
    policy_events = [
        Event('EV_DISCARD', 1, (Atom('SHIMOCHA'), Atom('TILE_2m'), Atom('TEDASHI'), False)),
        Event('EV_RIICHI_DECLARE', 2, (Atom('SHIMOCHA'),)),
        Event('EV_DISCARD', 3, (Atom('SHIMOCHA'), Atom('TILE_5m'), Atom('TEDASHI'), True)),
        Event('EV_DISCARD', 4, (Atom('KAMICHA'), Atom('TILE_5m'), Atom('TEDASHI'), True)),
    ]
    p_safety = compute_riichi_safety_from_policy_events(policy_events)
    assert p_safety.riichi_opponents == (1, 3)
    assert tile_to_34('5m') in p_safety.joint_genbutsu
    assert tile_to_34('2m') not in p_safety.joint_genbutsu
