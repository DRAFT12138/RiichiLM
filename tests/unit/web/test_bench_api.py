from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid

from fastapi.testclient import TestClient
import pytest

from mahjong.contracts import MahjongError
from mahjong.web.bench_service import BenchCatalog
from mahjong.web.server import create_app

ORIGIN = 'http://127.0.0.1:8765'


def _headers(token: str) -> dict[str, str]:
    return {'Origin': ORIGIN, 'X-Session-Token': token}


def _seed_bench_reports(root: Path) -> None:
    # 1. Nanikiru
    d_nan = root / 'nanikiru-demo'
    d_nan.mkdir(parents=True)
    nan_report = {
        'schema': 'mahjong-bench-nanikiru/1',
        'total_questions': 601,
        'models': [{
            'identity': {'label': 'RiichiLM-1M'},
            'metrics': {
                'overall': {'top1': 0.72, 'top2': 0.88, 'top3': 0.94, 'nll': 0.85, 'ece': 0.03, 'brier': 0.21},
                'efficiency': {'overall': {'max_ukeire_rate': 0.86, 'shanten_regression_rate': 0.02, 'missed_tenpai_rate': 0.01}},
            },
        }],
    }
    (d_nan / 'report.json').write_text(json.dumps(nan_report), encoding='utf-8')
    (d_nan / 'summary.md').write_text('# Nanikiru\n', encoding='utf-8')

    # 2. Efficiency
    d_eff = root / 'eff-demo'
    d_eff.mkdir(parents=True)
    eff_report = {
        'schema': 'mahjong-bench-efficiency/1',
        'models': [{
            'identity': {'label': 'RiichiLM-1M'},
            'efficiency': {
                'overall': {
                    'decisions': 1200, 'max_ukeire_rate': 0.85, 'min_shanten_rate': 0.96,
                    'shanten_regression_rate': 0.03, 'mean_ukeire_loss': 0.42, 'missed_tenpai_rate': 0.015,
                },
                'by_shanten': {
                    '0': {'max_ukeire_rate': 0.95}, '1': {'max_ukeire_rate': 0.88},
                    '2': {'max_ukeire_rate': 0.81}, '3+': {'max_ukeire_rate': 0.76},
                },
            },
        }],
    }
    (d_eff / 'report.json').write_text(json.dumps(eff_report), encoding='utf-8')

    # 3. Offline
    d_off = root / 'offline-demo'
    d_off.mkdir(parents=True)
    off_report = {
        'schema': 'mahjong-bench-offline/1',
        'models': [{
            'identity': {'label': 'RiichiLM-1M'},
            'metrics': {
                'overall': {'top1': 0.64, 'top3': 0.91, 'nll': 1.05},
                'scenarios': {
                    'free_discard': {'top1': 0.61},
                    'riichi_decision': {'f1': 0.74},
                    'call_decision': {'f1': 0.69},
                    'defense_vs_riichi': {'top1': 0.71},
                    'orasu_all_last': {'top1': 0.62},
                    'key_decisions': {'top1': 0.59},
                },
                'style_fingerprint': {
                    'aggression_push': {'model_push_rate': 0.42, 'expert_push_rate': 0.40, 'delta_vs_expert': 0.02},
                    'call_speed': {'model_expected_call_rate': 0.24, 'expert_call_rate': 0.22, 'delta_vs_expert': 0.02},
                    'riichi_tendency': {'model_expected_riichi_rate': 0.19, 'expert_riichi_rate': 0.20, 'delta_vs_expert': -0.01},
                    'defense_caution': {'model_expected_genbutsu_rate': 0.58, 'expert_genbutsu_rate': 0.60, 'delta_vs_expert': -0.02},
                    'tile_efficiency': {'max_ukeire_rate': 0.86},
                    'decisiveness': {'decisiveness_index': 0.71},
                    'archetype_tags': ['高牌效 (High-Efficiency)'],
                },
            },
        }],
    }
    (d_off / 'report.json').write_text(json.dumps(off_report), encoding='utf-8')

    # 4. Paired
    d_pair = root / 'paired-demo'
    d_pair.mkdir(parents=True)
    pair_report = {
        'schema': 'mahjong-bench-paired/1',
        'candidate': {'label': 'Cand-RL'},
        'baseline': {'label': 'Base-1M'},
        'opponent': {'label': 'Base-1M'},
        'target_groups': 250,
        'completed_groups': 250,
        'strength_claim': True,
        'paired_statistics': {
            'rank_utility_delta': {'mean': 0.21, 'ci_low': 0.08, 'ci_high': 0.34, 'status': 'ok'},
            'rank_utility_pvalue': 0.002,
            'mean_rank_delta': {'mean': -0.10, 'ci_low': -0.16, 'ci_high': -0.04, 'status': 'ok'},
            'mean_rank_pvalue': 0.003,
            'avoid_fourth_delta': {'mean': 0.04, 'ci_low': 0.01, 'ci_high': 0.07, 'status': 'ok'},
            'avoid_fourth_pvalue': 0.012,
            'net_points_delta': {'mean': 1400.0, 'ci_low': 500.0, 'ci_high': 2300.0, 'status': 'ok'},
            'net_points_pvalue': 0.004,
        },
        'sides': {
            'candidate': {'style': {'rates': {'win_rate': 0.24, 'deal_in_rate': 0.11}}},
            'baseline': {'style': {'rates': {'win_rate': 0.21, 'deal_in_rate': 0.13}}},
        },
    }
    (d_pair / 'report.json').write_text(json.dumps(pair_report), encoding='utf-8')

    # 5. Ladder
    d_lad = root / 'ladder-demo'
    d_lad.mkdir(parents=True)
    lad_report = {
        'schema': 'mahjong-bench-ladder/1',
        'counted_matches': 64,
        'leaderboard': [
            {
                'label': 'Cand-RL', 'appearances': 64, 'pl_elo': 1568.5,
                'pl_elo_ci_low': 1532.0, 'pl_elo_ci_high': 1605.0,
                'mean_rank': 2.28, 'avoid_fourth_rate': 0.82,
                'style': {'rates': {'win_rate': 0.24, 'deal_in_rate': 0.11, 'riichi_rate': 0.20, 'meld_rate': 0.28}},
            },
            {
                'label': 'Base-1M', 'appearances': 64, 'pl_elo': 1500.0,
                'pl_elo_ci_low': 1465.0, 'pl_elo_ci_high': 1535.0,
                'mean_rank': 2.50, 'avoid_fourth_rate': 0.75,
                'style': {'rates': {'win_rate': 0.21, 'deal_in_rate': 0.13, 'riichi_rate': 0.19, 'meld_rate': 0.26}},
            },
        ],
    }
    (d_lad / 'report.json').write_text(json.dumps(lad_report), encoding='utf-8')

    # 6. Unified card
    d_card = root / 'suite-card'
    d_card.mkdir(parents=True)
    card = {
        'schema': 'mahjong-bench-card/1',
        'sources': [{'section': 'nanikiru', 'path': str(d_nan / 'report.json'), 'schema': 'mahjong-bench-nanikiru/1'}],
        'sections': {'nanikiru': nan_report, 'efficiency': eff_report, 'offline': off_report, 'paired': pair_report},
    }
    (d_card / 'eval-report.json').write_text(json.dumps(card), encoding='utf-8')
    (d_card / 'eval-report.md').write_text('# Evaluation Card\n', encoding='utf-8')


def test_bench_catalog_lists_all_schemas_and_blocks_traversal(tmp_path: Path):
    bench_root = tmp_path / 'bench'
    _seed_bench_reports(bench_root)

    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'report.json').write_text(json.dumps({'schema': 'mahjong-bench-nanikiru/1', 'models': []}))
    try:
        os.symlink(outside, bench_root / 'escape-link')
    except OSError:
        pass

    cat = BenchCatalog(bench_root)
    listing = cat.list_runs()
    assert listing['exists'] is True
    kinds = {r['kind'] for r in listing['runs']}
    assert kinds == {'card', 'nanikiru', 'efficiency', 'offline', 'paired', 'ladder'}
    assert 'escape-link' not in {r['run_id'] for r in listing['runs']}

    card = cat.get_run('suite-card')
    assert card['kind'] == 'card'
    assert card['markdown'] == '# Evaluation Card\n'

    for bad in ('', '../outside', '/etc/passwd', 'a\\b', 'escape-link'):
        with pytest.raises(MahjongError):
            cat.get_run(bad)


@pytest.mark.parametrize('missing', [None, float('nan'), float('inf')])
@pytest.mark.parametrize(('kind', 'section', 'score', 'secondary'), [
    ('nanikiru', 'metrics', 'top1', 'nll'), ('offline', 'metrics', 'top1', 'nll'),
    ('efficiency', 'efficiency', 'max_ukeire_rate', 'shanten_regression_rate'),
])
def test_bench_highlights_prefer_zero_to_missing(tmp_path: Path, kind, section, score, secondary, missing):
    run = tmp_path / 'run'
    run.mkdir()
    report = {
        'schema': f'mahjong-bench-{kind}/1',
        'models': [{section: {'overall': {score: missing, secondary: 0.5}}},
                   {section: {'overall': {score: 0.0, secondary: 0.25}}}],
    }
    (run / 'report.json').write_text(json.dumps(report))
    catalog = BenchCatalog(tmp_path)
    highlights = catalog.list_runs()['runs'][0]['highlights']
    assert (highlights[score], highlights[secondary]) == (0.0, 0.25)
    assert catalog.get_run('run')['report']['models'][0][section]['overall'][score] is None


def test_web_bench_endpoints_and_compare_model_forwarding(tmp_path: Path, monkeypatch):
    bench_root = tmp_path / 'bench'
    _seed_bench_reports(bench_root / 'batch')
    broken = bench_root / 'batch' / 'broken'
    broken.mkdir(parents=True)
    (broken / 'report.json').write_text(json.dumps({'schema': 'mahjong-bench-paired/1', 'candidate': ['bad row']}))
    app = create_app(models_root=tmp_path, weights_root=tmp_path, bench_root=bench_root)
    client = TestClient(app, base_url=ORIGIN)

    # Unauthenticated request rejected by session guard.
    assert client.get('/api/bench/runs').status_code == 403

    boot = client.get('/api/bootstrap').json()
    token = boot['token']
    page_id = uuid.uuid4().hex
    assert client.post('/api/page', headers=_headers(token), json={'page_id': page_id, 'generation': boot['generation']}).status_code == 200

    res = client.get('/api/bench/runs', headers=_headers(token))
    assert res.status_code == 200
    assert len(res.json()['runs']) == 6
    [error] = res.json()['errors']
    assert error.startswith('batch/broken/report.json: ')

    detail = client.get('/api/bench/runs/batch/paired-demo', headers=_headers(token))
    assert detail.status_code == 200
    assert detail.json()['report']['strength_claim'] is True

    # Traversal rejected via HTTP 409 (MahjongError).
    bad = client.get('/api/bench/runs/..%2Foutside', headers=_headers(token))
    assert bad.status_code == 409

    # Forward compare_model_id in /api/review/start cleanly.
    captured: dict[str, object] = {}

    def fake_start(**kwargs):
        captured.update(kwargs)
        return {'job_id': 'job123', 'status': 'running'}

    monkeypatch.setattr(app.state.review_manager, 'start', fake_start)
    rv = client.post(
        '/api/review/start',
        headers=_headers(token),
        json={
            'page_id': page_id,
            'mjai_jsonl': '{"type":"start_game"}\n',
            'model_id': 'w1',
            'compare_model_id': 'w2',
        },
    )
    assert rv.status_code == 200
    assert captured['model_id'] == 'w1'
    assert captured['compare_model_id'] == 'w2'
