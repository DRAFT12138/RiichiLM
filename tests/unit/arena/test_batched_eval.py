"""Tests for concurrent multi-table & multi-process Arena evaluation."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from mahjong.app.cli import parser
from mahjong.arena.evaluation import evaluate_cli
from mahjong.contracts import MahjongError
from mahjong.inference.sampling import DEFAULT_INFERENCE_TEMPERATURE, DEFAULT_INFERENCE_TOP_P
from tests.unit.inference.test_weights import weights


def test_arena_cli_parses_auto_device_and_concurrency_flags():
    p = parser()
    defaults = p.parse_args(['arena-evaluate', '--players', *['random'] * 4, '--output', 'out.json'])
    assert defaults.device == 'auto'
    assert defaults.num_tables is None
    assert defaults.max_batch_size is None
    assert defaults.batch_wait_ms == 2.0
    assert defaults.env_workers is None
    assert defaults.temperature == DEFAULT_INFERENCE_TEMPERATURE
    assert defaults.top_p == DEFAULT_INFERENCE_TOP_P

    explicit = p.parse_args([
        'arena-evaluate',
        '--players', *['random'] * 4,
        '--device', 'cuda:0',
        '--num-tables', '8',
        '--max-batch-size', '16',
        '--batch-wait-ms', '3.5',
        '--env-workers', '4',
        '--temperature', '0.5',
        '--top-p', '0.85',
        '--output', 'out.json',
    ])
    assert explicit.device == 'cuda:0'
    assert explicit.num_tables == 8
    assert explicit.max_batch_size == 16
    assert explicit.batch_wait_ms == 3.5
    assert explicit.env_workers == 4
    assert explicit.temperature == 0.5
    assert explicit.top_p == 0.85


@pytest.mark.parametrize('env_workers', [0, 2])
@pytest.mark.parametrize(
    'device',
    ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU unavailable'))],
)
def test_batched_eval_threaded_and_multiprocess_modes(weights, tmp_path, env_workers, device):
    if device == 'cuda:0' and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 GPU unavailable')
    path, _, _ = weights
    output = tmp_path / f'arena-{device}-{env_workers}.json'
    seen_callbacks = []

    def on_match(outcome, identities):
        seen_callbacks.append((outcome['seed'], outcome['rotation'], outcome['status']))

    args = SimpleNamespace(
        players=[f'weights:{path}', f'weights:{path}', 'random', 'random'],
        mode='single',
        device=device,
        llm_config=None,
        seeds=[42, 43],
        rotate=True,
        decision_timeout=60,
        max_windows=1000,
        num_tables=4,
        max_batch_size=8,
        batch_wait_ms=1.0,
        env_workers=env_workers,
        output=str(output),
    )
    assert evaluate_cli(args, on_match=on_match) == 0
    assert len(seen_callbacks) == 8
    assert all(st == 'complete' for _, _, st in seen_callbacks)

    report = json.loads(output.read_text())
    assert report['failed_matches'] == 0
    assert report['completed_seed_groups'] == 2
    assert len(report['outcomes']) == 8
    assert [(o['seed'], o['rotation']) for o in report['outcomes']] == [
        (42, 0), (42, 1), (42, 2), (42, 3),
        (43, 0), (43, 1), (43, 2), (43, 3),
    ]
    for outcome in report['outcomes']:
        assert sum(outcome['scores']) == 100000
        assert sum(c['hits'] for c in outcome['prefix_cache'] if c is not None) > 0
        for seat, p_idx in enumerate(outcome['player_indices']):
            if p_idx in (0, 1):
                expected_seed = int.from_bytes(
                    hashlib.sha256(f"arena/model-sampling/v1:{outcome['seed']}:{seat}".encode()).digest()[:8],
                    'big',
                )
                assert outcome['model_sampling_seeds'][seat] == expected_seed
            else:
                assert outcome['model_sampling_seeds'][seat] is None
    summary, = report['model_summaries']
    assert summary['appearances'] == 16
    assert summary['player_indices'] == [0, 1]


def test_batched_eval_sequential_vs_multiprocess_cpu_parity(weights, tmp_path):
    path, _, _ = weights
    out_seq = tmp_path / 'seq.json'
    out_mp = tmp_path / 'mp.json'

    seq_args = SimpleNamespace(
        players=[f'weights:{path}', 'random', 'random', 'random'],
        mode='single',
        device='cpu',
        llm_config=None,
        seeds=[123],
        rotate=False,
        decision_timeout=30,
        max_windows=1000,
        output=str(out_seq),
    )
    mp_args = SimpleNamespace(
        players=[f'weights:{path}', 'random', 'random', 'random'],
        mode='single',
        device='cpu',
        llm_config=None,
        seeds=[123],
        rotate=False,
        decision_timeout=30,
        max_windows=1000,
        num_tables=1,
        max_batch_size=1,
        batch_wait_ms=0.0,
        env_workers=1,
        output=str(out_mp),
    )
    assert evaluate_cli(seq_args) == 0
    assert evaluate_cli(mp_args) == 0

    r_seq = json.loads(out_seq.read_text())
    r_mp = json.loads(out_mp.read_text())
    o_seq, o_mp = r_seq['outcomes'][0], r_mp['outcomes'][0]
    assert o_seq['scores'] == o_mp['scores']
    assert o_seq['windows'] == o_mp['windows']
    assert o_seq['rounds'] == o_mp['rounds']
    assert o_seq['decisions'] == o_mp['decisions']
    assert o_seq['model_sampling_seeds'] == o_mp['model_sampling_seeds']
    assert o_seq['prefix_cache'] == o_mp['prefix_cache']


@pytest.mark.parametrize('env_workers', [0, 2])
def test_batched_eval_failure_and_cancellation(weights, tmp_path, env_workers):
    path, _, _ = weights
    fail_out = tmp_path / f'fail-{env_workers}.json'
    fail_args = SimpleNamespace(
        players=[f'weights:{path}', 'random', 'random', 'random'],
        mode='single',
        device='cpu',
        llm_config=None,
        seeds=[42],
        rotate=True,
        decision_timeout=30,
        max_windows=1,
        num_tables=2,
        max_batch_size=4,
        batch_wait_ms=0.5,
        env_workers=env_workers,
        output=str(fail_out),
    )
    assert evaluate_cli(fail_args) == 1
    fail_rep = json.loads(fail_out.read_text())
    assert fail_rep['failed_matches'] == 4
    assert fail_rep['completed_seed_groups'] == 0
    assert all(o['scores'] is None for o in fail_rep['outcomes'])

    cancel_out = tmp_path / f'cancel-{env_workers}.json'
    cancel_args = SimpleNamespace(
        players=[f'weights:{path}', 'random', 'random', 'random'],
        mode='single',
        device='cpu',
        llm_config=None,
        seeds=[42],
        rotate=True,
        decision_timeout=30,
        max_windows=1000,
        num_tables=2,
        max_batch_size=4,
        batch_wait_ms=0.5,
        env_workers=env_workers,
        output=str(cancel_out),
    )
    assert evaluate_cli(cancel_args, cancel=lambda: True) == 1
    cancel_rep = json.loads(cancel_out.read_text())
    assert cancel_rep['failed_matches'] == 4
    assert all(o['status'] == 'cancelled' and o['scores'] is None for o in cancel_rep['outcomes'])


def test_arena_eval_propagates_temperature_and_top_p(weights, tmp_path):
    path, _, _ = weights
    out_seq = tmp_path / 'seq-temp.json'
    out_mp = tmp_path / 'mp-temp.json'
    common = dict(
        players=[f'weights:{path}', 'random', 'random', 'random'],
        mode='single',
        device='cpu',
        llm_config=None,
        seeds=[99],
        rotate=False,
        decision_timeout=30,
        max_windows=1000,
        temperature=0.0,
        top_p=0.5,
    )
    assert evaluate_cli(SimpleNamespace(**common, output=str(out_seq))) == 0
    assert evaluate_cli(
        SimpleNamespace(**common, num_tables=1, max_batch_size=1, batch_wait_ms=0.0, env_workers=1, output=str(out_mp))
    ) == 0
    r_seq = json.loads(out_seq.read_text())
    r_mp = json.loads(out_mp.read_text())
    assert r_seq['model_temperature'] == 0.0 and r_seq['model_top_p'] == 0.5
    assert r_mp['model_temperature'] == 0.0 and r_mp['model_top_p'] == 0.5
    assert r_seq['outcomes'][0]['scores'] == r_mp['outcomes'][0]['scores']
    assert r_seq['outcomes'][0]['decisions'] == r_mp['outcomes'][0]['decisions']
