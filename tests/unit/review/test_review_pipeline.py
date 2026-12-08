import json
import math
from types import SimpleNamespace

import pytest
import torch

from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
from mahjong.arena.evaluation import run_match
from mahjong.arena.players import RandomPlayer
from mahjong.models.qwen3 import Qwen3PolicyAdapter, build_qwen3
from mahjong.review import (
    ReviewOptions,
    analyze_mjai_game,
    parse_mjai_jsonl,
    render_review_html,
    render_review_markdown,
    replay_mjai_game,
)
from mahjong.review.cli import dispatch_review_cli
from mahjong.tokenizer import MahjongTokenizer
from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA


def _tiny_weights_file(tmp_path):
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
    w_path = tmp_path / 'tiny_policy.pt'
    torch.save(model.state_dict(), w_path)
    (tmp_path / 'tiny_policy.json').write_text(json.dumps(settings))
    return w_path


def _play_sample_game(tmp_path, mode='tonpuu', seed=42):
    bridge = ArenaDecisionBridge(profile_for(mode), model_binding_digest='test')
    players = [RandomPlayer(seed + i) for i in range(4)]
    bridge.bind_controllers([('random', None)] * 4)
    out_path = tmp_path / f'sample_{mode}_{seed}.jsonl'
    outcome = run_match(bridge, players, seed=seed, single_round=mode == 'single', export_mjai_path=out_path)
    assert outcome['status'] == 'complete'
    return out_path, outcome


def test_replay_and_analyze_full_tonpuu(tmp_path):
    mjai_path, outcome = _play_sample_game(tmp_path, mode='tonpuu', seed=101)
    events = parse_mjai_jsonl(mjai_path)
    replayed = replay_mjai_game(events, mode='tonpuu')
    assert replayed.decisions
    assert replayed.round_summaries
    assert list(replayed.final_scores) == outcome['scores']
    assert list(replayed.final_ranks) == outcome['ranks']

    for dec in replayed.decisions:
        assert dec.view.legal_moves[dec.actual_index].action == dec.actual_action
        assert dec.table_snapshot['players'][dec.viewer]['hand'] is not None

    w_path = _tiny_weights_file(tmp_path)
    from mahjong.inference.policy import PolicyInference

    policy = PolicyInference.from_weights(w_path, device='cpu')
    report = analyze_mjai_game(
        replayed,
        policy,
        options=ReviewOptions(seats=(0,), top_k=4),
    )
    assert report['schema'] == 'mahjong-review/1'
    assert report['overall_summary']['decisions_analyzed'] > 0

    for dec in report['decisions']:
        assert 0.0 <= dec['entropy'] <= math.log(dec['num_legal']) + 1e-6
        probs = [c['prob'] for c in dec['top_k']]
        assert probs == sorted(probs, reverse=True)

    md = render_review_markdown(report)
    html = render_review_html(report)
    assert '# RiichiLM 牌谱复盘报告' in md
    assert 'REPORT' in html


def test_review_cli_writes_all_three_artifacts(tmp_path):
    mjai_path, _ = _play_sample_game(tmp_path, mode='single', seed=7)
    w_path = _tiny_weights_file(tmp_path)
    out_dir = tmp_path / 'review_out'
    opts = SimpleNamespace(
        mjai=str(mjai_path),
        model=f'weights:{w_path}',
        mode='single',
        seat='0',
        device='cpu',
        top_k=3,
        include_forced=False,
        output=str(out_dir),
    )
    rc = dispatch_review_cli(opts)
    assert rc == 0
    assert (out_dir / 'report.json').is_file()
    assert (out_dir / 'summary.md').is_file()
    assert (out_dir / 'report.html').is_file()
    parsed = json.loads((out_dir / 'report.json').read_text())
    assert parsed['schema'] == 'mahjong-review/1'
