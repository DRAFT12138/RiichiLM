from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from mahjong.app.cli import main as cli_main
from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
from mahjong.arena.evaluation import run_match
from mahjong.arena.players import RandomPlayer
from mahjong.inference.policy import PolicyInference
from mahjong.models.qwen3 import Qwen3PolicyAdapter, build_qwen3
from mahjong.review import (
    ReviewOptions,
    analyze_mjai_comparison,
    jensen_shannon_divergence,
    parse_mjai_jsonl,
    render_review_html,
    render_review_markdown,
    replay_mjai_game,
    total_variation_distance,
)
from mahjong.tokenizer import MahjongTokenizer
from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA


def _tiny_weights(tmp_path: Path, name: str, seed: int) -> Path:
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
    model = Qwen3PolicyAdapter(build_qwen3(settings, init_seed=seed), input_schema=CONTEXT_SCHEMA)
    w_path = tmp_path / f'{name}.pt'
    torch.save(model.state_dict(), w_path)
    (tmp_path / f'{name}.json').write_text(json.dumps(settings), encoding='utf-8')
    return w_path


def test_exact_tv_and_js_distance():
    assert total_variation_distance([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert jensen_shannon_divergence([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert total_variation_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0]) == pytest.approx(math.log(2.0), rel=1e-6)
    assert total_variation_distance([0.7, 0.3], [0.4, 0.6]) == pytest.approx(0.3)


def test_analyze_mjai_comparison_same_vs_distinct_models_and_cli(tmp_path: Path):
    bridge = ArenaDecisionBridge(profile_for('single'), model_binding_digest='cmp-sample')
    bridge.bind_controllers([('random', None)] * 4)
    mjai_path = tmp_path / 'sample.jsonl'
    outcome = run_match(bridge, [RandomPlayer(seed) for seed in (10, 20, 30, 40)], seed=77, single_round=True, export_mjai_path=mjai_path)
    assert outcome['status'] == 'complete'

    replayed = replay_mjai_game(parse_mjai_jsonl(mjai_path), mode='single', seats=(0,))
    w_a = _tiny_weights(tmp_path, 'model_a', 11)
    w_b = _tiny_weights(tmp_path, 'model_b', 99)
    pol_a = PolicyInference.from_weights(w_a, device='cpu')
    pol_b = PolicyInference.from_weights(w_b, device='cpu')

    same_report = analyze_mjai_comparison(
        replayed,
        pol_a,
        pol_a,
        label_a='A',
        label_b='A-copy',
        options=ReviewOptions(seats=(0,), top_k=3),
    )
    assert same_report['comparison_enabled'] is True
    assert same_report['comparison_summary']['top1_agreement_ab'] == pytest.approx(1.0)
    assert same_report['comparison_summary']['mean_tv_distance'] == pytest.approx(0.0, abs=1e-6)
    assert same_report['comparison_summary']['mean_js_divergence'] == pytest.approx(0.0, abs=1e-6)

    diff_report = analyze_mjai_comparison(
        replayed,
        pol_a,
        pol_b,
        label_a='Model-A',
        label_b='Model-B',
        options=ReviewOptions(seats=(0,), top_k=3),
    )
    summary = diff_report['comparison_summary']
    assert summary['decisions_compared'] == len(diff_report['decisions']) > 0
    assert summary['mean_tv_distance'] > 0.0
    assert summary['mean_js_divergence'] > 0.0
    tvs = [item['tv_distance'] for item in summary['top_divergences']]
    assert tvs == sorted(tvs, reverse=True)

    md = render_review_markdown(diff_report)
    assert '## 模型对比摘要 (Model-A vs Model-B)' in md
    html = render_review_html(diff_report)
    assert 'data-filter="divergent"' in html
    assert 'Model-A vs Model-B' in html

    out_dir = tmp_path / 'cli_cmp_out'
    rc = cli_main([
        'review',
        '--mjai', str(mjai_path),
        '--model', f'weights:{w_a}',
        '--compare-model', f'weights:{w_b}',
        '--model-label', 'Base-A',
        '--compare-label', 'Challenger-B',
        '--mode', 'single',
        '--seat', '0',
        '--device', 'cpu',
        '--output', str(out_dir),
    ])
    assert rc == 0
    disk_report = json.loads((out_dir / 'report.json').read_text(encoding='utf-8'))
    assert disk_report['comparison_enabled'] is True
    assert disk_report['comparison_models'] == {'a': {'label': 'Base-A'}, 'b': {'label': 'Challenger-B'}}
