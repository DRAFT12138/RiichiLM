"""Unit tests for pretraining internal health metrics and activation hooks."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest
import torch

from mahjong.app.cli import main as cli_main
from mahjong.app.config import parse_new, validate
from mahjong.app.runs import active_attempt
from mahjong.contracts import MahjongError
from mahjong.data.mahjong.corpus_pack import pack_corpus
from mahjong.models.qwen3 import Qwen3PolicyAdapter
from mahjong.observability.internal_health import (
    HEALTH_SCHEMA,
    PretrainingActivationProbe,
    compute_activation_stats,
    compute_logits_health,
)
from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA
from mahjong.training.checkpoint import FileCheckpointStore
from tests.support.policy import manual_build


def _make_corpus(tmp_path: Path) -> Path:
    inputs = [manual_build(tmp_path / f'old-{i}', f'health-{i}') for i in range(2)]
    corpus = tmp_path / 'training'
    pack_corpus(inputs, corpus, workers=1)
    for p in inputs:
        shutil.rmtree(p)
    return corpus


def _latest_state(out_root: Path) -> tuple[Path, dict]:
    run_dir = next(p for p in out_root.iterdir() if p.is_dir())
    attempt_id = active_attempt(run_dir)
    store = FileCheckpointStore()
    ref = store.find_latest(run_dir, attempt_id)
    snap = store.load(ref, run_dir=run_dir)
    events_path = run_dir / 'attempts' / attempt_id / 'events.jsonl'
    events = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return run_dir, {'snapshot': snap, 'events': events}


@pytest.mark.parametrize('shared_context', [True, False])
def test_pretraining_health_is_bitwise_neutral_and_emits_events(tmp_path, shared_context):
    corpus = _make_corpus(tmp_path)
    base_args = [
        f'data.build_dir={corpus}',
        f'data.shared_context={"true" if shared_context else "false"}',
        'data.validation_fraction=0.5',
        'data.validation_max_samples=2',
        'runtime.device=cpu',
        'runtime.precision=32-true',
        'model.num_hidden_layers=2',
        'model.hidden_size=16',
        'model.intermediate_size=32',
        'model.num_attention_heads=2',
        'model.num_key_value_heads=1',
        'model.head_dim=8',
        'evaluation.nanikiru_dir=null',
        'validation.enabled=false',
        'observability.tensorboard_enabled=false',
        'checkpoint.every_seconds=null',
        'training.max_updates=2',
    ]

    results = {}
    for level in ('off', 'basic', 'sampled'):
        out_root = tmp_path / f'out-{level}'
        args = [
            'pretrain',
            f'output.root={out_root}',
            f'observability.internal_health_level={level}',
            'observability.internal_health_basic_every_updates=1',
            'observability.internal_health_sampled_every_updates=1',
            'observability.internal_health_max_tokens_per_site=16',
            'observability.internal_health_max_param_coords=64',
            *base_args,
        ]
        rc = cli_main(args)
        assert rc == 0
        _, data = _latest_state(out_root)
        results[level] = data

    base_model = results['off']['snapshot'].runtime.model
    for level in ('basic', 'sampled'):
        other_model = results[level]['snapshot'].runtime.model
        for key, tensor in base_model.items():
            assert torch.equal(tensor, other_model[key]), f'parameter mismatch on {key} for {level}'

    off_health = [e for e in results['off']['events'] if e['type'] == 'internal_health']
    assert off_health == []

    basic_health = [e for e in results['basic']['events'] if e['type'] == 'internal_health']
    assert len(basic_health) == 2
    for ev in basic_health:
        p = ev['payload']
        assert p['schema'] == HEALTH_SCHEMA
        assert p['grad']['status'] == 'ok'
        assert p['distribution']['status'] in ('ok', 'not_applicable')
        assert p['update'] is None
        assert p['activations'] is None

    sampled_health = [e for e in results['sampled']['events'] if e['type'] == 'internal_health']
    assert len(sampled_health) == 2
    p = sampled_health[-1]['payload']
    assert p['grad']['status'] == 'ok'
    assert p['update']['status'] == 'ok'
    assert p['update']['sampled_coords'] == 64
    assert p['activations']['status'] == 'ok'
    sites = p['activations']['sites']
    assert 'layer_0' in sites and 'layer_1' in sites and 'final_norm' in sites
    if shared_context:
        assert sites['layer_0']['attn_branch_ratio'] is not None
        assert sites['layer_0']['mlp_branch_ratio'] is not None
    # Verify strict JSON serializability (no NaN/Inf)
    json.dumps(p, allow_nan=False)


def test_activation_probe_cleans_up_hooks_on_error():
    cfg = parse_new([
        'model.num_hidden_layers=2', 'model.hidden_size=16',
        'model.intermediate_size=32', 'model.num_attention_heads=2',
        'model.num_key_value_heads=1', 'model.head_dim=8',
        'runtime.device=cpu', 'runtime.precision=32-true',
    ], Path.cwd(), config_name='pretrain')
    from mahjong.models.qwen3 import build_qwen3
    lm = build_qwen3({k: v for k, v in cfg['model'].items() if k in {
        'name', 'input_schema', 'num_hidden_layers', 'hidden_size', 'intermediate_size',
        'num_attention_heads', 'num_key_value_heads', 'head_dim', 'vocab_size',
        'max_position_embeddings', 'attn_implementation', 'tie_word_embeddings',
        'rope_theta', 'use_cache', 'bos_token_id', 'eos_token_id', 'pad_token_id',
    }}, init_seed=0)
    adapter = Qwen3PolicyAdapter(lm, input_schema=CONTEXT_SCHEMA)
    probe = PretrainingActivationProbe(adapter, max_tokens=8, seed=1)
    with pytest.raises(RuntimeError, match='boom'):
        with probe:
            assert any(len(m._forward_hooks) > 0 for m in adapter.modules())
            raise RuntimeError('boom')
    assert all(len(m._forward_hooks) == 0 for m in adapter.modules())


def test_resume_backward_compatible_with_missing_health_config_keys(tmp_path):
    corpus = _make_corpus(tmp_path)
    out_root = tmp_path / 'out'
    assert cli_main([
        'pretrain',
        f'output.root={out_root}',
        f'data.build_dir={corpus}',
        'data.validation_fraction=0.5',
        'data.validation_max_samples=2',
        'runtime.device=cpu',
        'runtime.precision=32-true',
        'model.num_hidden_layers=1',
        'model.hidden_size=16',
        'model.intermediate_size=32',
        'model.num_attention_heads=2',
        'model.num_key_value_heads=1',
        'model.head_dim=8',
        'evaluation.nanikiru_dir=null',
        'validation.enabled=false',
        'observability.tensorboard_enabled=false',
        'checkpoint.every_seconds=null',
        'training.max_updates=1',
    ]) == 0
    run_dir = next(p for p in out_root.iterdir() if p.is_dir())
    # Strip internal_health_* keys from saved config inside snapshot to emulate legacy checkpoint
    store = FileCheckpointStore()
    ref = store.find_latest(run_dir, active_attempt(run_dir))
    ckpt_file = run_dir / ref.path / 'state.pt'
    raw_state = torch.load(ckpt_file, map_location='cpu', weights_only=True)
    for k in list(raw_state['config']['observability'].keys()):
        if k.startswith('internal_health_'):
            del raw_state['config']['observability'][k]
    validate(raw_state['config'])
    torch.save(raw_state, ckpt_file)
    import hashlib
    manifest_file = run_dir / ref.path / 'manifest.json'
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    manifest['state_sha256'] = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
    manifest['state_bytes'] = ckpt_file.stat().st_size
    manifest_file.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding='utf-8')

    assert cli_main([
        'resume',
        '--run', str(run_dir),
        '--checkpoint', str(run_dir / ref.path),
        'training.max_updates=2',
        'observability.internal_health_level=sampled',
        'observability.internal_health_sampled_every_updates=1',
    ]) == 0
    _, data = _latest_state(out_root)
    assert any(e['type'] == 'internal_health' for e in data['events'])


def test_activation_stats_and_logits_health_helpers():
    x = torch.randn(10, 8)
    s = compute_activation_stats(x, max_tokens=4, seed=99)
    assert s['status'] == 'ok' and s['sampled_elements'] == 32
    logits = torch.tensor([[2.0, 0.0, -5.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False, True], [True, False, False, False]])
    dist = compute_logits_health(logits, mask)
    assert dist['status'] == 'ok'
    assert dist['forced_count'] == 1 and dist['non_forced_count'] == 1
    assert dist['forced_token_fraction'] == pytest.approx(0.5)

    cfg = parse_new([], Path.cwd(), config_name='train')
    cfg['observability']['internal_health_level'] = 'invalid'
    with pytest.raises(MahjongError):
        validate(cfg)
