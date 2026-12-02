"""Unit tests for bench ladder (resumability + Plackett-Luce) and bench paired."""
from __future__ import annotations

import json
from pathlib import Path

from mahjong.bench.ladder import (
    run_ladder_benchmark,
    run_paired_benchmark,
    schedule_ladder_tables,
)
from tests.unit.bench.test_nanikiru import _make_tiny_weights_and_actor


def test_schedule_ladder_tables_exact_and_balanced():
    t5 = schedule_ladder_tables(5)
    assert len(t5) == 5  # C(5,4) = 5
    t8 = schedule_ladder_tables(8, max_tables=10)
    assert len(t8) == 10
    counts = [sum(1 for t in t8 if i in t) for i in range(8)]
    assert max(counts) - min(counts) <= 1


def test_bench_ladder_and_resume_no_duplicates(tmp_path: Path):
    w_path, actor_dir = _make_tiny_weights_and_actor(tmp_path)
    out_dir = tmp_path / 'ladder_run'
    specs = [
        f'w=weights:{w_path}',
        f'a=actor:{actor_dir}',
        'r1=random',
        'r2=random',
    ]

    rep1 = run_ladder_benchmark(
        specs,
        output_dir=out_dir,
        mode='tonpuu',
        seeds_per_table=1,
        anchor='r1',
        device='cpu',
    )
    assert rep1['completed_seed_groups'] == 1
    assert rep1['counted_matches'] == 4
    assert len(rep1['leaderboard']) == 4
    lines1 = (out_dir / 'matches.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(lines1) == 4

    # Resume with expanded seeds_per_table=2 -> only runs the 4 new matches
    rep2 = run_ladder_benchmark(
        specs,
        output_dir=out_dir,
        mode='tonpuu',
        seeds_per_table=2,
        anchor='r1',
        device='cpu',
        resume=True,
    )
    assert rep2['completed_seed_groups'] == 2
    assert rep2['counted_matches'] == 8
    lines2 = (out_dir / 'matches.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(lines2) == 8
    for row in rep2['leaderboard']:
        assert row['pl_elo'] is not None
        assert row['style'] is not None
        assert row['style']['rates']['hands'] > 0
    assert (out_dir / 'leaderboard.csv').is_file()


def test_bench_paired_duplicate_and_gate(tmp_path: Path):
    w_path, actor_dir = _make_tiny_weights_and_actor(tmp_path)
    out_dir = tmp_path / 'paired_run'
    rep = run_paired_benchmark(
        candidate=f'cand=actor:{actor_dir}',
        baseline=f'base=weights:{w_path}',
        opponent='opp=random',
        output_dir=out_dir,
        mode='tonpuu',
        seed_groups=2,
        device='cpu',
    )
    assert rep['completed_groups'] == 2
    assert rep['attempted_matches'] == 16
    assert rep['failed_matches'] == 0
    assert rep['strength_claim'] is False
    st = rep['paired_statistics']
    assert st['rank_utility_delta']['status'] == 'ok'
    assert st['rank_utility_pvalue'] is not None
    assert (out_dir / 'summary.md').is_file()
    assert (out_dir / 'comparison.csv').is_file()
