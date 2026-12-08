"""Unit tests for bench efficiency and bench offline using synthetic MJAI logs."""
from __future__ import annotations

from pathlib import Path

from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
from mahjong.arena.evaluation import run_match
from mahjong.arena.players import RandomPlayer
from mahjong.bench.efficiency import run_efficiency_benchmark
from mahjong.bench.offline import run_offline_benchmark
from tests.unit.bench.test_nanikiru import _build_subset_nanikiru_dir, _make_tiny_weights_and_actor


def _create_mjai_dir(tmp_path: Path) -> Path:
    mjai_dir = tmp_path / 'mjai_logs'
    mjai_dir.mkdir(parents=True, exist_ok=True)
    bridge = ArenaDecisionBridge(profile_for('tonpuu'), model_binding_digest='test')
    players = [RandomPlayer(100 + i) for i in range(4)]
    bridge.bind_controllers([('random', None)] * 4)
    outcome = run_match(
        bridge,
        players,
        seed=1234,
        single_round=False,
        export_mjai_path=mjai_dir / 'game1.jsonl',
    )
    assert outcome['status'] == 'complete'
    return mjai_dir


def test_bench_efficiency_nanikiru_and_mjai(tmp_path: Path):
    w_path, _ = _make_tiny_weights_and_actor(tmp_path)
    ds_dir = _build_subset_nanikiru_dir(tmp_path, count=3)

    rep_nan = run_efficiency_benchmark(
        [f'tiny=weights:{w_path}'],
        source='nanikiru',
        dataset_dir=ds_dir,
        output_dir=tmp_path / 'eff_nan',
        device='cpu',
    )
    assert rep_nan['models'][0]['efficiency']['overall']['decisions'] == 3
    assert (tmp_path / 'eff_nan' / 'comparison.csv').is_file()

    mjai_dir = _create_mjai_dir(tmp_path)
    rep_mjai = run_efficiency_benchmark(
        [f'tiny=weights:{w_path}'],
        source='mjai-dir',
        mjai_dir=mjai_dir,
        mode='tonpuu',
        max_samples=20,
        output_dir=tmp_path / 'eff_mjai',
        device='cpu',
    )
    assert rep_mjai['models'][0]['efficiency']['overall']['decisions'] > 0


def test_bench_offline_mjai_dir_scenarios_and_style_fingerprint(tmp_path: Path):
    w_path, actor_dir = _make_tiny_weights_and_actor(tmp_path)
    mjai_dir = _create_mjai_dir(tmp_path)

    out_dir = tmp_path / 'off_out'
    rep = run_offline_benchmark(
        [f'w=weights:{w_path}', f'a=actor:{actor_dir}'],
        mjai_dir=mjai_dir,
        mode='tonpuu',
        seats=(0, 1),
        max_samples=30,
        output_dir=out_dir,
        device='cpu',
    )
    assert len(rep['models']) == 2
    assert rep['source']['decisions'] == 30
    m0 = rep['models'][0]['metrics']
    m1 = rep['models'][1]['metrics']
    assert m0['overall']['nll'] == m1['overall']['nll']
    assert 'style_fingerprint' in m0
    assert 'free_discard' in m0['scenarios']
    assert (out_dir / 'summary.md').is_file()
    assert (out_dir / 'comparison.csv').is_file()
