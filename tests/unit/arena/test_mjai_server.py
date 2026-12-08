from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
from mahjong.arena.evaluation import run_match
from mahjong.arena.mjai_bot import MjaiBotConfig, MjaiBotPlayer
from mahjong.arena.mjai_server import (
    MjaiServerSession,
    ViewerMjaiTracker,
    action_to_mjai,
    serve_mjai_stream,
)
from mahjong.arena.players import RandomPlayer
from mahjong.contracts import MahjongError
from mahjong.envs.policy_bridge import SelectedDecision
from mahjong.inference.policy import PolicyInference
from mahjong.models.qwen3 import Qwen3PolicyAdapter, build_qwen3
from mahjong.tokenizer import Action, Atom, MahjongTokenizer
from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA


def _tiny_weights_file(tmp_path: Path) -> Path:
    settings = dict(
        name='qwen3',
        input_schema=CONTEXT_SCHEMA,
        vocab_size=MahjongTokenizer().vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=8192,
        rope_theta=1000000.0,
        attn_implementation='sdpa',
        use_cache=True,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen3PolicyAdapter(build_qwen3(settings, init_seed=20261204), input_schema=CONTEXT_SCHEMA)
    w_path = tmp_path / 'tiny_mjai_policy.pt'
    torch.save(model.state_dict(), w_path)
    (tmp_path / 'tiny_mjai_policy.json').write_text(json.dumps(settings), encoding='utf-8')
    return w_path


@pytest.mark.parametrize('mode,seed,viewer', [
    ('tonpuu', 42, 0),
    ('hanchan', 7, 1),
    ('hanchan', 2, 2),
])
def test_viewer_mjai_tracker_exact_prefix_and_legal_action_parity(mode: str, seed: int, viewer: int):
    bridge = ArenaDecisionBridge(profile_for(mode), model_binding_digest='parity-test')
    players = [RandomPlayer(seed * 100 + i) for i in range(4)]
    controllers = [('mjai_bot' if i == viewer else 'random', None) for i in range(4)]
    bridge.bind_controllers(controllers)
    bridge.reset(seed=seed)

    tracker = ViewerMjaiTracker(viewer=viewer, mode=mode)
    cursor = 0
    compared_windows = 0

    for _ in range(1500):
        new_evs, cursor = bridge.viewer_mjai_events(viewer, cursor)
        for ev in new_evs:
            # Verify strictly masked view from host before tracking.
            if ev.get('type') == 'start_kyoku':
                for p, hand in enumerate(ev['tehais']):
                    if p != viewer:
                        assert all(t == '?' for t in hand)
            elif ev.get('type') == 'tsumo' and ev.get('actor') != viewer:
                assert ev['pai'] == '?'
            tracker.observe(ev)

        if bridge._status == 'round_ended':
            bridge.next_round()
            if bridge._status == 'game_ended':
                break
            continue
        if bridge._status == 'game_ended':
            break

        views = bridge.decision_views()
        viewer_view = next((v for v in views if v.key.viewer == viewer), None)
        if viewer_view is not None:
            tracker_view = tracker.build_decision_view(input_schema=CONTEXT_SCHEMA)
            assert tracker_view is not None
            assert [m.action for m in tracker_view.legal_moves] == [m.action for m in viewer_view.legal_moves]
            assert tracker_view.prefix_ids == viewer_view.prefix_ids
            compared_windows += 1

        if bridge.is_response_window():
            decs = {}
            for v in views:
                choice = players[v.key.viewer].choose(v, deadline=1e18)
                chosen_action = next(m.action for m in v.legal_moves if m.execution_ref == choice.execution_ref)
                decs[v.key.viewer] = SelectedDecision(v.key, chosen_action, choice.execution_ref)
                if v.key.viewer == viewer:
                    tracker.record_response_choice(chosen_action.kind)
            bridge.apply_responses(views[0].key.window, decs)
        else:
            v = views[0]
            choice = players[v.key.viewer].choose(v, deadline=1e18)
            chosen_action = next(m.action for m in v.legal_moves if m.execution_ref == choice.execution_ref)
            bridge.apply(SelectedDecision(v.key, chosen_action, choice.execution_ref))

    assert compared_windows >= 20


def test_action_to_mjai_and_two_step_reach_handshake(tmp_path: Path):
    # Verify all action mappings first.
    melds = [{'meld_id': 0, 'name': 'MELD_PON', 'tiles': ['E', 'E', 'E']}]
    assert action_to_mjai(Action('A_PASS'), seat=1)[0] == {'type': 'none'}
    assert action_to_mjai(Action('A_DISCARD', (Atom('TILE_5mr'), Atom('TEDASHI'))), seat=1)[0] == {
        'type': 'dahai', 'actor': 1, 'pai': '5mr', 'tsumogiri': False,
    }
    reach_ev, pending = action_to_mjai(Action('A_RIICHI_DISCARD', (Atom('TILE_9s'), Atom('TSUMOGIRI'))), seat=1)
    assert reach_ev == {'type': 'reach', 'actor': 1}
    assert pending == ('9s', True)
    assert action_to_mjai(Action('A_CHI', (Atom('KAMICHA'), Atom('TILE_3m'), Atom('TILE_1m'), Atom('TILE_2m'))), seat=1)[0] == {
        'type': 'chi', 'actor': 1, 'target': 0, 'pai': '3m', 'consumed': ['1m', '2m'],
    }
    assert action_to_mjai(Action('A_PON', (Atom('TOIMEN'), Atom('TILE_P'), Atom('TILE_P'), Atom('TILE_P'))), seat=1)[0] == {
        'type': 'pon', 'actor': 1, 'target': 3, 'pai': 'P', 'consumed': ['P', 'P'],
    }
    assert action_to_mjai(Action('A_KAKAN', (0, Atom('TILE_E'))), seat=1, melds=melds)[0] == {
        'type': 'kakan', 'actor': 1, 'pai': 'E', 'consumed': ['E', 'E', 'E'],
    }
    assert action_to_mjai(Action('A_TSUMO_WIN'), seat=1)[0] == {'type': 'hora', 'actor': 1, 'target': 1}
    assert action_to_mjai(Action('A_RON', (Atom('SHIMOCHA'), Atom('TILE_4p'))), seat=1)[0] == {
        'type': 'hora', 'actor': 1, 'target': 2, 'pai': '4p',
    }
    assert action_to_mjai(Action('A_ABORT_KYUUSHU'), seat=1)[0] == {
        'type': 'ryukyoku', 'actor': 1, 'reason': 'kyushu_kyuhai',
    }

    # Test auto seat detection & two-step reach -> dahai handshake in both protocols.
    w_path = _tiny_weights_file(tmp_path)
    policy = PolicyInference.from_weights(w_path, device='cpu')

    for proto in ('mjai-can-act', 'mjai-standard'):
        session = MjaiServerSession(policy, mode='single', protocol=proto, seat=None, temperature=0.0)
        r0 = session.handle_event({'type': 'start_game', 'id': 2, 'names': ['0', '1', '2', '3'], 'can_act': False})
        assert session.tracker.viewer == 2
        if proto == 'mjai-can-act':
            assert r0 is None
        else:
            assert r0 == {'type': 'none'}

        session.handle_event({
            'type': 'start_kyoku',
            'bakaze': 'E',
            'kyoku': 1,
            'honba': 0,
            'kyotaku': 0,
            'oya': 2,
            'dora_marker': '1z',
            'scores': [25000, 25000, 25000, 25000],
            'tehais': [
                ['?'] * 13,
                ['?'] * 13,
                ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '1s', '1s', '5m', '5m'],
                ['?'] * 13,
            ],
            'can_act': False,
        })
        # Simulate tenpai draw for seat 2 with rich A_RIICHI_DISCARD candidate.
        ev_draw = {'type': 'tsumo', 'actor': 2, 'pai': '2s', 'can_act': True}
        reply = session.handle_event(ev_draw)
        assert reply is not None
        assert reply['type'] in ('dahai', 'reach')

        # Explicitly exercise two-step reach->dahai handshake when pending riichi discard is set.
        session._pending_riichi_discard = ('5m', False)
        echo_reply = session.handle_event({'type': 'reach', 'actor': 2, 'can_act': True})
        assert echo_reply == {'type': 'dahai', 'actor': 2, 'pai': '5m', 'tsumogiri': False}

    # Test stream loop writes clean JSON lines only and rejects malformed input.
    lines = [
        json.dumps({'type': 'start_game', 'id': 0, 'names': ['0', '1', '2', '3'], 'can_act': False}),
        json.dumps({'type': 'end_game', 'can_act': False}),
    ]
    out_buf = io.StringIO()
    rc = serve_mjai_stream(policy, io.StringIO('\n'.join(lines) + '\n'), out_buf, mode='single', protocol='mjai-standard')
    assert rc == 0
    out_lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert out_lines == [{'type': 'none'}, {'type': 'none'}]

    with pytest.raises(MahjongError, match='CONTRACT_MISMATCH|无效的 MJAI JSON'):
        serve_mjai_stream(policy, io.StringIO('not-json\n'), io.StringIO())


def test_serve_mjai_subprocess_round_trip_with_mjai_bot_player(tmp_path: Path):
    w_path = _tiny_weights_file(tmp_path)
    cfg = MjaiBotConfig(
        id='riichilm_serve',
        name='RiichiLM Serve Test',
        command=[
            sys.executable, '-m', 'mahjong', 'serve-mjai',
            '--model', f'weights:{w_path}',
            '--mode', 'single',
            '--protocol', 'mjai-can-act',
            '--device', 'cpu',
            '--temperature', '0',
            '--seed', '123',
        ],
        startup_timeout=30.0,
        request_timeout=15.0,
    )
    bridge = ArenaDecisionBridge(profile_for('single'), model_binding_digest='serve-roundtrip')
    players = [
        RandomPlayer(11),
        MjaiBotPlayer(cfg, bridge=bridge, seat=1),
        RandomPlayer(12),
        RandomPlayer(13),
    ]
    bridge.bind_controllers([('random', None), ('mjai_bot', None), ('random', None), ('random', None)])
    outcome = run_match(bridge, players, seed=42, single_round=True)
    assert outcome['status'] == 'complete'
    assert outcome['bot_stats'][1]['requests'] >= 1
