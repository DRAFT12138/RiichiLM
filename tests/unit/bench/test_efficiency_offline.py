"""Public unit tests for bench efficiency and offline benchmark using purely synthetic inputs."""
from __future__ import annotations

from pathlib import Path

from mahjong.bench._context_eval import extract_context_features, prepare_sample_meta
from mahjong.bench.efficiency import run_efficiency_benchmark
from mahjong.bench.offline import OfflineSample, run_offline_benchmark
from mahjong.data.mahjong.nanikiru import NanikiruEvalSource
from mahjong.tokenizer import MahjongTokenizer
from mahjong.tokenizer.policy_context import PolicyContextCodec
from tests.unit.bench.test_nanikiru import _build_subset_nanikiru_dir, _make_tiny_weights_and_actor


def test_bench_efficiency_synthetic_nanikiru(tmp_path: Path):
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


def test_bench_offline_synthetic_samples_and_style_fingerprint(tmp_path: Path, monkeypatch):
    w_path, actor_dir = _make_tiny_weights_and_actor(tmp_path)
    ds_dir = _build_subset_nanikiru_dir(tmp_path, count=3)
    source = NanikiruEvalSource(ds_dir, max_sequence_length=8192)
    codec = MahjongTokenizer()
    ctx_codec = PolicyContextCodec()

    synthetic_samples: list[OfflineSample] = []
    for idx, q in enumerate(source.questions):
        meta = prepare_sample_meta(
            prefix_ids=q['input_ids'],
            raw_candidates=q['candidates'],
            raw_target_indices=q['target_indices'],
            sample_id=q['sample_id'],
            rules_digest='synthetic-v2',
            codec=codec,
            context_codec=ctx_codec,
            round_id=idx,
            window_id=idx,
            viewer=0,
        )
        ctx = ctx_codec.decode_policy_prefix(q['input_ids'])
        feats = extract_context_features(ctx, meta, compute_efficiency=True, compute_safety=True)
        synthetic_samples.append(OfflineSample(game_key='syn-game', viewer=0, meta=meta, features=feats))

    import mahjong.bench.offline as offline_mod

    monkeypatch.setattr(
        offline_mod,
        'load_offline_samples',
        lambda **_kwargs: (synthetic_samples, {'source_kind': 'synthetic', 'games_used': 1, 'decisions': len(synthetic_samples)}),
    )

    out_dir = tmp_path / 'off_out'
    rep = run_offline_benchmark(
        [f'w=weights:{w_path}', f'a=actor:{actor_dir}'],
        corpus_dir=tmp_path,
        output_dir=out_dir,
        device='cpu',
    )
    assert len(rep['models']) == 2
    assert rep['source']['decisions'] == 3
    m0 = rep['models'][0]['metrics']
    m1 = rep['models'][1]['metrics']
    assert m0['overall']['nll'] == m1['overall']['nll']
    assert 'style_fingerprint' in m0
    assert 'free_discard' in m0['scenarios']
    assert (out_dir / 'summary.md').is_file()
    assert (out_dir / 'comparison.csv').is_file()
