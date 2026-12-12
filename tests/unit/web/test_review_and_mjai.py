"""Tests for Web MJAI export, ReviewManager endpoints, and mjai: bot seats."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import threading
import time
import uuid

from fastapi.testclient import TestClient
import pytest

from mahjong.contracts import MahjongError
from mahjong.web.review_service import ReviewManager
from mahjong.web.server import create_app
from mahjong.web.session import Session
from mahjong.web.worker import TableEngine


ORIGIN = "http://127.0.0.1:8765"

MOCK_BOT_SCRIPT = """
import json, sys

seat = None
hand = []
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    ev = json.loads(line)
    kind = ev.get("type")
    if kind == "start_game":
        seat = ev["id"]
    elif kind == "start_kyoku":
        hand = list(ev["tehais"][seat])
    elif kind == "tsumo" and ev.get("actor") == seat:
        hand.append(ev["pai"])
    elif kind == "dahai" and ev.get("actor") == seat:
        if ev["pai"] in hand:
            hand.remove(ev["pai"])
    elif kind == "end_game":
        break

    if not ev.get("can_act", False):
        continue

    if kind == "tsumo" and ev.get("actor") == seat:
        pai = hand[0] if hand else ev["pai"]
        out = {"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": pai == ev["pai"]}
    elif kind in ("chi", "pon", "daiminkan") and ev.get("actor") == seat:
        pai = hand[0]
        out = {"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": False}
    elif kind == "reach" and ev.get("actor") == seat:
        pai = hand[-1]
        out = {"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": True}
    else:
        out = {"type": "none"}
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
"""


def _wait_until(check, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("deadline exceeded")


def _headers(token: str) -> dict[str, str]:
    return {"Origin": ORIGIN, "X-Session-Token": token}


def _bootstrap_client(tmp_path: Path, **app_kwargs):
    kwargs = dict(models_root=tmp_path, weights_root=tmp_path)
    kwargs.update(app_kwargs)
    app = create_app(**kwargs)
    client = TestClient(app, base_url=ORIGIN)
    boot = client.get("/api/bootstrap").json()
    token = boot["token"]
    generation = boot["generation"]
    page_id = uuid.uuid4().hex
    res = client.post(
        "/api/page",
        headers=_headers(token),
        json={"page_id": page_id, "generation": generation},
    )
    assert res.status_code == 200, res.text
    return app, client, token, generation, page_id


def test_catalog_exposes_mjai_bots(tmp_path: Path):
    mjai_cfg = tmp_path / "mjai-bots.json"
    mjai_cfg.write_text(
        json.dumps([
            {
                "id": "dummy",
                "name": "Dummy Bot",
                "protocol": "mjai-can-act",
                "command": [sys.executable, "-c", "pass"],
            }
        ]),
        encoding="utf-8",
    )
    _, client, token, _, _ = _bootstrap_client(
        tmp_path,
        mjai_bot_config=mjai_cfg,
    )
    with client:
        cat = client.get("/api/catalog", headers=_headers(token))
        assert cat.status_code == 200
        payload = cat.json()
        assert payload["mjai_bots"] == [
            {"id": "mjai:dummy", "name": "Dummy Bot", "protocol": "mjai-can-act"}
        ]
        ref = client.post("/api/catalog/refresh", headers=_headers(token))
        assert ref.status_code == 200
        assert ref.json()["mjai_bots"] == payload["mjai_bots"]

    _, client2, token2, _, _ = _bootstrap_client(tmp_path)
    with client2:
        cat2 = client2.get("/api/catalog", headers=_headers(token2)).json()
        assert cat2["mjai_bots"] == []


def test_table_mjai_export_refused_while_playing_and_allowed_when_finished(tmp_path: Path):
    _, client, token, _, page_id = _bootstrap_client(tmp_path)
    with client:
        headers = _headers(token)
        created = client.post(
            "/api/table",
            headers=headers,
            json={
                "page_id": page_id,
                "request_id": uuid.uuid4().hex,
                "mode": "single",
                "opponents": ["random", "random", "random"],
                "spectator": False,
            },
        )
        assert created.status_code == 200, created.text
        table_id = created.json()["table_id"]

        snap = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            snap = client.get(f"/api/table?page_id={page_id}", headers=headers).json()
            if snap["state"] == "playing":
                break
            time.sleep(0.05)
        assert snap is not None and snap["state"] == "playing"

        live_export = client.get(f"/api/table/mjai?page_id={page_id}", headers=headers)
        assert live_export.status_code == 409
        assert live_export.json()["code"] == "STALE_DECISION"

        # Step through the single round using the first legal candidate until finished.
        for _ in range(240):
            if snap["state"] == "finished":
                break
            if snap["state"] == "playing" and snap["candidates"] and not snap["busy"]:
                resp = client.post(
                    "/api/table/action",
                    headers=headers,
                    json={
                        "page_id": page_id,
                        "table_id": table_id,
                        "request_id": uuid.uuid4().hex,
                        "window": snap["window"],
                        "candidate": snap["candidates"][0]["id"],
                    },
                )
                assert resp.status_code == 200, resp.text
            time.sleep(0.03)
            snap = client.get(f"/api/table?page_id={page_id}", headers=headers).json()

        assert snap["state"] == "finished", f"expected finished, got {snap['state']}"
        exported = client.get(f"/api/table/mjai?page_id={page_id}", headers=headers)
        assert exported.status_code == 200, exported.text
        body = exported.json()
        assert body["finished"] is True
        assert body["mode"] == "single"
        lines = [json.loads(line) for line in body["mjai_jsonl"].splitlines() if line.strip()]
        types = [ev["type"] for ev in lines]
        assert types[0] == "start_game"
        assert "start_kyoku" in types
        assert types[-1] in ("end_kyoku", "end_game")


def _fake_review_worker_done(conn, payload):
    conn.send(dict(type="progress", done=1, total=2))
    time.sleep(0.05)
    conn.send(
        dict(
            type="done",
            report=dict(
                schema="riichilm.review.v1",
                mode=payload["mode"],
                seats=[0, 1, 2, 3],
                total_rounds=1,
                final_scores=[25000, 25000, 25000, 25000],
                final_ranks=[1, 2, 3, 4],
                overall_summary=dict(
                    decisions_analyzed=2,
                    top1_agreement=1.0,
                    top3_agreement=1.0,
                    mean_nll=0.1,
                    mean_entropy=0.2,
                    key_decision_count=0,
                    mistake_count=0,
                    notable_count=0,
                ),
                seat_summaries={},
                decisions=[],
            ),
        )
    )
    conn.close()


def _fake_review_worker_slow(conn, payload):
    conn.send(dict(type="progress", done=1, total=10))
    time.sleep(30)


def test_review_manager_start_status_cancel_and_page_reset(tmp_path: Path):
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "demo.pt").write_bytes(b"weights-stub")

    app, client, token, generation, page_id = _bootstrap_client(
        tmp_path,
        weights_root=weights_dir,
    )
    headers = _headers(token)
    sample_mjai = '{"type":"start_game","names":["0","1","2","3"],"id":0}\n{"type":"end_game"}\n'

    with client:
        cat = client.get("/api/catalog", headers=headers).json()
        model_id = cat["runs"][0]["checkpoints"][0]["id"]

        # Empty MJAI is rejected
        bad = client.post(
            "/api/review/start",
            headers=headers,
            json={"page_id": page_id, "mjai_jsonl": "  ", "model_id": model_id},
        )
        assert bad.status_code == 409
        assert bad.json()["code"] == "CONFIG_INVALID"

        # Test slow worker -> cancel
        app.state.review_manager._worker_target = _fake_review_worker_slow
        started = client.post(
            "/api/review/start",
            headers=headers,
            json={
                "page_id": page_id,
                "mjai_jsonl": sample_mjai,
                "model_id": model_id,
                "seat": "all",
                "mode": "single",
                "top_k": 5,
            },
        )
        assert started.status_code == 200, started.text
        job_id = started.json()["job_id"]
        _wait_until(
            lambda: client.get(
                f"/api/review/status?page_id={page_id}&job_id={job_id}", headers=headers
            ).json()["progress_done"] == 1
        )
        cancelled = client.post(
            "/api/review/cancel",
            headers=headers,
            json={"page_id": page_id, "job_id": job_id},
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"

        # Test done worker + page takeover cleanup
        app.state.review_manager._worker_target = _fake_review_worker_done
        done_job = client.post(
            "/api/review/start",
            headers=headers,
            json={
                "page_id": page_id,
                "mjai_jsonl": sample_mjai,
                "model_id": model_id,
                "seat": "0",
                "mode": "single",
            },
        ).json()["job_id"]
        _wait_until(
            lambda: client.get(
                f"/api/review/status?page_id={page_id}&job_id={done_job}", headers=headers
            ).json()["status"] == "done"
        )
        res = client.get(
            f"/api/review/status?page_id={page_id}&job_id={done_job}", headers=headers
        ).json()
        assert res["report"]["mode"] == "single"

        # New page takes over -> triggers review_manager.stop() and expires old page
        new_page = uuid.uuid4().hex
        current_gen = client.get("/api/bootstrap", headers=headers).json()["generation"]
        assert (
            client.post(
                "/api/page",
                headers=headers,
                json={"page_id": new_page, "generation": current_gen},
            ).status_code
            == 200
        )
        stale = client.get(
            f"/api/review/status?page_id={page_id}&job_id={done_job}", headers=headers
        )
        assert stale.status_code == 409


def test_page_takeover_overlaps_review_status_cancel_and_replacement(tmp_path: Path):
    (tmp_path / "demo.pt").write_bytes(b"weights-stub")
    session = Session(tmp_path, weights_root=tmp_path)
    manager = ReviewManager(session, worker_target=_fake_review_worker_slow)
    old_page, new_page = "page-old", "page-new"
    takeover = threading.Barrier(2, timeout=10)
    replacement_started = threading.Barrier(2, timeout=10)

    def delayed_reset(retired_page):
        takeover.wait()
        replacement_started.wait()
        manager.stop(retired_page)

    try:
        session.init_page(old_page, 0)
        model_id = session.catalog.snapshot()["runs"][0]["checkpoints"][0]["id"]
        options = dict(model_id=model_id, mjai_jsonl='{"type":"end_game"}')
        old_job = manager.start(page_id=old_page, **options)["job_id"]
        _wait_until(lambda: manager.status(page_id=old_page, job_id=old_job)["progress_done"] == 1)
        old_reader, old_pid = manager._reader, manager._proc.pid
        session.on_page_reset = delayed_reset
        with ThreadPoolExecutor(max_workers=1) as pool:
            reset = pool.submit(session.init_page, new_page, session.generation)
            takeover.wait()
            for operation in (manager.status, manager.cancel):
                with pytest.raises(MahjongError) as stale:
                    operation(page_id=old_page, job_id=old_job)
                assert stale.value.code == "STALE_DECISION"
            new_job = manager.start(page_id=new_page, **options)["job_id"]
            replacement_started.wait()
            assert reset.result(timeout=5) == {"page_id": new_page}

        assert not old_reader.is_alive()
        assert old_pid not in {child.pid for child in multiprocessing.active_children()}
        current = dict(page_id=new_page, job_id=new_job)
        _wait_until(lambda: manager.status(**current)["progress_done"] == 1)
        assert manager.status(**current)["status"] == "running"
        assert manager._proc.is_alive()
        new_reader, new_pid = manager._reader, manager._proc.pid
        assert manager.cancel(**current)["status"] == "cancelled"
        assert not new_reader.is_alive()
        assert new_pid not in {child.pid for child in multiprocessing.active_children()}
        assert manager.status(**current)["status"] == "cancelled"
    finally:
        manager.stop()
        session.close()


def test_web_table_engine_runs_mock_mjai_bot_to_round_end(tmp_path: Path):
    bot_py = tmp_path / "mock_bot.py"
    bot_py.write_text(MOCK_BOT_SCRIPT, encoding="utf-8")

    engine = TableEngine(
        {
            "seed": 42,
            "mode": "single",
            "spectator": True,
            "opponents": [
                {
                    "kind": "mjai_bot",
                    "config": {
                        "id": "mock",
                        "name": "Mock Bot",
                        "protocol": "mjai-can-act",
                        "command": [sys.executable, str(bot_py)],
                    },
                },
                None,
                None,
                None,
            ],
        },
        device="cpu",
    )
    try:
        for _ in range(300):
            if engine.status != "playing":
                break
            engine.drive()
        assert engine.status in ("round_result", "finished")
        lines = engine.bridge.export_mjai_log()
        assert lines
        assert lines[0]["type"] == "start_game"
    finally:
        engine.close()
