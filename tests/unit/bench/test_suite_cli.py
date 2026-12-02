"""Unit tests for bench CLI, suite/report aggregation, and arena actor: + style_stats."""
from __future__ import annotations

import json
from pathlib import Path

from mahjong.app.cli import main as cli_main
from mahjong.bench.suite import render_suite_report, run_bench_suite
from tests.unit.bench.test_nanikiru import _build_subset_nanikiru_dir, _make_tiny_weights_and_actor


def test_arena_evaluate_supports_actor_and_style_stats(tmp_path: Path):
    w_path, actor_dir = _make_tiny_weights_and_actor(tmp_path)
    report_path = tmp_path / 'arena_actor.json'
    code = cli_main([
        'arena-evaluate',
        '--players', f'actor:{actor_dir}', f'weights:{w_path}', 'random', 'random',
        '--mode', 'tonpuu',
        '--device', 'cpu',
        '--seeds', '42',
        '--output', str(report_path),
    ])
    assert code == 0
    rep = json.loads(report_path.read_text(encoding='utf-8'))
    assert rep['outcomes'][0]['style_stats'] is not None
    assert len(rep['outcomes'][0]['style_stats']) == 4
    # Two distinct model entries (actor: vs weights:)
    assert len(rep['model_summaries']) == 2
    for row in rep['model_summaries']:
        assert 'rank_counts' in row
        assert 'avoid_fourth_rate' in row
        assert 'mean_rank_utility' in row
        assert row['style']['rates']['hands'] > 0


def test_bench_suite_and_report_cli(tmp_path: Path):
    w_path, actor_dir = _make_tiny_weights_and_actor(tmp_path)
    ds_dir = _build_subset_nanikiru_dir(tmp_path, count=2)
    suite_dir = tmp_path / 'suite_out'

    card = run_bench_suite(
        candidate=f'cand=actor:{actor_dir}',
        baseline=f'base=weights:{w_path}',
        profile='fast',
        output_dir=suite_dir,
        device='cpu',
        nanikiru_dir=ds_dir,
        skip_offline=True,
        skip_paired=True,
    )
    assert set(card['sections']) == {'nanikiru', 'efficiency'}
    assert (suite_dir / 'eval-report.json').is_file()
    assert (suite_dir / 'eval-report.md').is_file()

    # Test `mahjong bench report` CLI aggregation
    rep_dir = tmp_path / 'card_cli'
    code = cli_main([
        'bench', 'report',
        '--inputs', str(suite_dir / 'nanikiru'), str(suite_dir / 'efficiency'),
        '--output', str(rep_dir),
    ])
    assert code == 0
    assert (rep_dir / 'eval-report.md').is_file()
    card2 = render_suite_report([suite_dir / 'nanikiru' / 'report.json'], output_dir=tmp_path / 'card_one')
    assert 'nanikiru' in card2['sections']
