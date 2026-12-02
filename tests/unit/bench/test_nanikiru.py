"""Unit tests for bench nanikiru (weights + actor + candidate sort safety + mistakes)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from mahjong.arena.bridge import profile_for
from mahjong.bench.nanikiru import run_nanikiru_benchmark
from mahjong.contracts import canonical_json
from mahjong.data.mahjong.nanikiru import NanikiruEvalSource
from mahjong.inference.actor_loading import publish_actor
from mahjong.models.qwen3 import Qwen3PolicyAdapter, build_qwen3
from mahjong.tokenizer import Action, Atom, Event, HandMeldState, MahjongTokenizer
from mahjong.tokenizer.codec import BINDING
from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA, PolicyContextCodec, PolicyContextInput


def _make_tiny_weights_and_actor(tmp_path: Path):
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
    model = Qwen3PolicyAdapter(build_qwen3(settings, init_seed=7), input_schema=CONTEXT_SCHEMA)
    w_path = tmp_path / 'tiny_w.pt'
    torch.save(model.state_dict(), w_path)
    (tmp_path / 'tiny_w.json').write_text(json.dumps(settings), encoding='utf-8')

    actors_root = tmp_path / 'actors'
    ref = publish_actor(actors_root, model, settings, profile_for('hanchan'), {'source': 'test'})
    actor_dir = actors_root / ref['artifact_id']
    return w_path, actor_dir


def _build_subset_nanikiru_dir(tmp_path: Path, count: int = 3) -> Path:
    """Build a self-contained synthetic Nanikiru dataset without reading data/."""
    codec = MahjongTokenizer()
    ctx_codec = PolicyContextCodec()
    base_hands = [
        (['1m', '2m', '3m', '4m', '5m', '7m', '7m', '3p', '4p', '6p', '7p', '7s', '8s', '8s'], '3p', 'discard', 7),
        (['2m', '3m', '4m', '5m', '6m', '2p', '3p', '4p', '6p', '7p', '5s', '6s', '7s', '9s'], '9s', 'discard', 8),
        (['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '2s', '3s', 'E', 'E', '9m'], '9m', 'riichi_discard', 9),
    ]
    records = []
    for idx in range(count):
        tiles, draw_tile, ans_kind, turn = base_hands[idx % len(base_hands)]
        sorted_hand = sorted(tiles)
        header = {
            'mode': Atom('MODE_HANCHAN'),
            'round_wind': Atom('ROUND_E'),
            'round_number': 1,
            'honba': 0,
            'kyotaku': 0,
            'dealer': Atom('SELF'),
            'scores': [25000, 25000, 25000, 25000],
            'seat_winds': [Atom('TILE_E'), Atom('TILE_S'), Atom('TILE_W'), Atom('TILE_N')],
        }
        visible_history = [
            Event('EV_DORA_REVEAL', 1, (Atom('TILE_3p'),)),
            Event('EV_DRAW', 2, (Atom('SELF'), Atom(f'TILE_{draw_tile}'), Atom('DRAW_LIVE'))),
        ]
        hand_state = HandMeldState([Atom(f'TILE_{t}') for t in sorted_hand], [])
        seq = PolicyContextInput(header, visible_history, hand_state, ())
        prefix_ids = ctx_codec.encode_policy_prefix(seq)

        unique_tiles = list(dict.fromkeys(sorted_hand))
        candidates = []
        for t in unique_tiles:
            disc_kind = Atom('TSUMOGIRI' if t == draw_tile else 'TEDASHI')
            kind = 'A_RIICHI_DISCARD' if (ans_kind == 'riichi_discard' and t == unique_tiles[-1]) else 'A_DISCARD'
            candidates.append(codec.encode_action_suffix(Action(kind, (Atom(f'TILE_{t}'), disc_kind))))
        target_idx = len(candidates) - 1 if ans_kind == 'riichi_discard' else 0
        qid = f'nanikiru-syn-{idx + 1:04d}'
        rec = {
            'schema': 'mahjong-nanikiru/1',
            'dataset': 'nanikiru',
            'id': qid,
            'question_id': idx + 1,
            'status': 'ready',
            'issues': [],
            'context_policy': {'id': 'synthetic/1'},
            'input': {
                'hand': list(tiles),
                'draw_tile': draw_tile,
                'dora_indicators': ['3p'],
                'turn': turn,
            },
            'target': {'kind': ans_kind, 'tiles': [unique_tiles[target_idx]], 'note': None},
            'policy': {
                'input_schema': CONTEXT_SCHEMA,
                'input_ids': prefix_ids,
                'candidates': candidates,
                'target_indices': [target_idx],
            },
        }
        rec['record_sha256'] = hashlib.sha256(canonical_json(rec).encode()).hexdigest()
        records.append(json.dumps(rec, ensure_ascii=False))

    q_bytes = ('\n'.join(records) + '\n').encode('utf-8')
    out_dir = tmp_path / 'nanikiru_sub'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'questions.jsonl').write_bytes(q_bytes)
    manifest = {
        'schema': 'mahjong-nanikiru/1',
        'split': 'evaluation_only',
        'policy_input_schema': CONTEXT_SCHEMA,
        'tokenizer_binding': {
            'name': BINDING['name'],
            'vocab_sha256': BINDING['vocab_sha256'],
            'codec_spec_sha256': codec.codec_spec_sha256,
        },
        'questions_sha256': hashlib.sha256(q_bytes).hexdigest(),
        'records': count,
        'ready': count,
        'excluded': [],
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    NanikiruEvalSource(out_dir, max_sequence_length=8192)
    return out_dir


def test_bench_nanikiru_weights_and_actor(tmp_path: Path):
    w_path, actor_dir = _make_tiny_weights_and_actor(tmp_path)
    ds_dir = _build_subset_nanikiru_dir(tmp_path, count=3)
    out_dir = tmp_path / 'out_nanikiru'

    report = run_nanikiru_benchmark(
        [f'tiny_w=weights:{w_path}', f'tiny_a=actor:{actor_dir}'],
        dataset_dir=ds_dir,
        output_dir=out_dir,
        device='cpu',
        export_mistakes=True,
    )
    assert report['total_questions'] == 3
    assert len(report['models']) == 2
    # Identical weights loaded via weights: and actor: must produce identical distribution metrics
    m0 = report['models'][0]['metrics']['overall']
    m1 = report['models'][1]['metrics']['overall']
    assert m0['decisions'] == 3
    assert m0['top1'] == pytest.approx(m1['top1'])
    assert m0['nll'] == pytest.approx(m1['nll'], abs=1e-5)
    assert (out_dir / 'report.json').is_file()
    assert (out_dir / 'summary.md').is_file()
    assert (out_dir / 'comparison.csv').is_file()
    assert (out_dir / 'mistakes' / 'tiny_w.jsonl').is_file()
