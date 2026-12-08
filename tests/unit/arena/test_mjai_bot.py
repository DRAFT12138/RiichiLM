import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from mahjong.arena.bridge import ArenaDecisionBridge, profile_for
from mahjong.arena.evaluation import evaluate_cli, run_match
from mahjong.arena.mjai_bot import (
    MjaiBotConfig,
    MjaiBotPlayer,
    load_mjai_bot_configs,
    mjai_response_to_legal_move,
)
from mahjong.arena.players import RandomPlayer
from mahjong.contracts import MahjongError
from mahjong.tokenizer import Atom

MOCK_BOT_SCRIPT = """
import json, sys

seat = None
log_path = sys.argv[1] if len(sys.argv) > 1 else None
mode = sys.argv[2] if len(sys.argv) > 2 else "normal"
hand = []
riichi_done = False

def record(obj):
    if log_path:
        with open(log_path, "a") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\\n")

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    ev = json.loads(line)
    record(ev)
    kind = ev.get("type")
    if kind == "start_game":
        seat = ev["id"]
    elif kind == "start_kyoku":
        hand = list(ev["tehais"][seat])
        riichi_done = False
    elif kind == "tsumo" and ev.get("actor") == seat:
        hand.append(ev["pai"])
    elif kind == "dahai" and ev.get("actor") == seat:
        if ev["pai"] in hand:
            hand.remove(ev["pai"])
    elif kind == "end_game":
        break

    if not ev.get("can_act", False):
        continue

    if mode == "bad_json":
        sys.stdout.write("NOT_JSON\\n")
        sys.stdout.flush()
        continue
    if mode == "illegal":
        sys.stdout.write(json.dumps({"type": "dahai", "actor": seat, "pai": "9z", "tsumogiri": False}) + "\\n")
        sys.stdout.flush()
        continue
    if mode == "sleep":
        time.sleep(2.0)
        continue
    if mode == "crash":
        sys.exit(2)

    if kind == "tsumo" and ev.get("actor") == seat:
        if mode == "force_reach_once" and not riichi_done:
            riichi_done = True
            sys.stdout.write(json.dumps({"type": "reach", "actor": seat}) + "\\n")
            sys.stdout.flush()
            continue
        sys.stdout.write(json.dumps({
            "type": "dahai",
            "actor": seat,
            "pai": ev["pai"],
            "tsumogiri": True,
            "meta": {"shanten": 1, "q_values": [0.2, -0.1], "eval_time_ns": 1500000},
        }) + "\\n")
        sys.stdout.flush()
    elif kind == "reach" and ev.get("actor") == seat:
        pai = hand[-1]
        sys.stdout.write(json.dumps({"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": True}) + "\\n")
        sys.stdout.flush()
    else:
        sys.stdout.write(json.dumps({"type": "none"}) + "\\n")
        sys.stdout.flush()
"""


def _write_mock_bot(tmp_path: Path) -> Path:
    script = tmp_path / "mock_mjai_bot.py"
    script.write_text("import time\n" + MOCK_BOT_SCRIPT)
    return script


def test_load_mjai_bot_configs_validates_and_hides_command_in_public(tmp_path):
    cfg_path = tmp_path / "bots.json"
    cfg_path.write_text(json.dumps([
        {
            "id": "mortal_test",
            "name": "Mortal Test",
            "command": [sys.executable, "/secret/path/bridge.py"],
            "cwd": "/secret/cwd",
            "env": {"SECRET_KEY": "123"},
            "protocol": "mjai-can-act",
        }
    ]))
    loaded = load_mjai_bot_configs(cfg_path)
    assert "mjai:mortal_test" in loaded
    pub = loaded["mjai:mortal_test"].public()
    assert pub == {"id": "mjai:mortal_test", "name": "Mortal Test", "protocol": "mjai-can-act"}
    assert "command" not in pub and "cwd" not in pub and "env" not in pub


def test_mjai_bot_plays_full_single_round_with_strict_masking_and_meta(tmp_path):
    script = _write_mock_bot(tmp_path)
    log_path = tmp_path / "bot_seen.jsonl"
    cfg = MjaiBotConfig(
        id="mock",
        name="Mock Bot",
        command=[sys.executable, str(script), str(log_path), "normal"],
    )
    bridge = ArenaDecisionBridge(profile_for("single"), model_binding_digest="test")
    players = [
        RandomPlayer(101),
        MjaiBotPlayer(cfg, bridge=bridge, seat=1, explain=True),
        RandomPlayer(102),
        RandomPlayer(103),
    ]
    bridge.bind_controllers([("random", None), ("mjai_bot", None), ("random", None), ("random", None)])
    mjai_out = tmp_path / "game.jsonl"
    outcome = run_match(bridge, players, seed=42, single_round=True, export_mjai_path=mjai_out)
    assert outcome["status"] == "complete"
    assert outcome["bot_stats"][1]["requests"] > 0
    assert outcome["bot_stats"][1]["meta_count"] > 0
    assert mjai_out.is_file()

    seen = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    assert seen[0]["type"] == "start_game" and seen[0]["id"] == 1 and seen[0]["can_act"] is False
    for ev in seen:
        if ev["type"] == "start_kyoku":
            for p, hand in enumerate(ev["tehais"]):
                if p != 1:
                    assert all(t == "?" for t in hand)
                else:
                    assert all(t != "?" for t in hand)
        elif ev["type"] == "tsumo" and ev["actor"] != 1:
            assert ev["pai"] == "?"


def test_mjai_bot_two_step_reach_handshake_and_dedup(tmp_path):
    script = _write_mock_bot(tmp_path)
    log_path = tmp_path / "reach_seen.jsonl"
    cfg = MjaiBotConfig(
        id="reach_bot",
        name="Reach Bot",
        command=[sys.executable, str(script), str(log_path), "force_reach_once"],
    )
    bridge = ArenaDecisionBridge(profile_for("single"), model_binding_digest="test")
    bot = MjaiBotPlayer(cfg, bridge=bridge, seat=0)
    bridge.bind_controllers([("mjai_bot", None), ("random", None), ("random", None), ("random", None)])
    bridge.reset(seed=7)

    # Construct a view that exposes at least one A_RIICHI_DISCARD move on seat 0's turn.
    real_view = bridge.snapshot(0)
    legal = list(real_view.legal_moves)
    # Verify response mapping handles reach->dahai cleanly via two-step handshake on synthetic riichi legal moves.
    riichi_moves = tuple(
        type(m)(type(m.action)("A_RIICHI_DISCARD", m.action.args), f"9{idx}")
        for idx, m in enumerate(legal)
        if m.action.kind == "A_DISCARD"
    )
    synthetic_moves = riichi_moves + real_view.legal_moves
    synthetic_view = type(real_view)._from_encoded(
        real_view.key, real_view.prefix_ids, synthetic_moves, real_view.rules_digest, True
    )
    try:
        choice = bot.choose(synthetic_view, deadline=time.monotonic() + 5.0)
        assert choice.execution_ref.startswith("9")
        assert bot.stats["riichi_handshakes"] == 1
        assert bot._suppress_next_reach is True
    finally:
        bot.close()
    seen = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    assert seen[-2] == {"type": "reach", "actor": 0, "can_act": True}
    assert seen[-1] == {"type": "end_game"}


def test_mjai_response_to_legal_move_all_action_kinds():
    class FakeAction:
        def __init__(self, kind, *args):
            self.kind = kind
            self.args = args

    class FakeMove:
        def __init__(self, kind, ref, *args):
            self.action = FakeAction(kind, *args)
            self.execution_ref = ref

    view = SimpleNamespace(
        legal_moves=(
            FakeMove("A_PASS", "0"),
            FakeMove("A_DISCARD", "1", Atom("TILE_5mr"), Atom("TEDASHI")),
            FakeMove("A_CHI", "2", Atom("KAMICHA"), Atom("TILE_3m"), Atom("TILE_1m"), Atom("TILE_2m")),
            FakeMove("A_PON", "3", Atom("TOIMEN"), Atom("TILE_E"), Atom("TILE_E"), Atom("TILE_E")),
            FakeMove("A_DAIMINKAN", "4", Atom("SHIMOCHA"), Atom("TILE_9p"), Atom("TILE_9p"), Atom("TILE_9p"), Atom("TILE_9p")),
            FakeMove("A_ANKAN", "5", Atom("TILE_5sr"), Atom("TILE_5s"), Atom("TILE_5s"), Atom("TILE_5s")),
            FakeMove("A_KAKAN", "6", 0, Atom("TILE_E")),
            FakeMove("A_RON", "7", Atom("SHIMOCHA"), Atom("TILE_4p")),
            FakeMove("A_TSUMO_WIN", "8"),
            FakeMove("A_ABORT_KYUUSHU", "9"),
        )
    )
    assert mjai_response_to_legal_move({"type": "none"}, view, seat=0).execution_ref == "0"
    assert mjai_response_to_legal_move({"type": "dahai", "pai": "0m", "tsumogiri": False}, view, seat=0).execution_ref == "1"
    assert mjai_response_to_legal_move({"type": "chi", "target": 3, "pai": "3m", "consumed": ["2m", "1m"]}, view, seat=0).execution_ref == "2"
    assert mjai_response_to_legal_move({"type": "pon", "target": 2, "pai": "1z", "consumed": ["E", "E"]}, view, seat=0).execution_ref == "3"
    assert mjai_response_to_legal_move({"type": "daiminkan", "target": 1, "pai": "9p", "consumed": ["9p", "9p", "9p"]}, view, seat=0).execution_ref == "4"
    assert mjai_response_to_legal_move({"type": "ankan", "consumed": ["5s", "0s", "5s", "5s"]}, view, seat=0).execution_ref == "5"
    assert mjai_response_to_legal_move({"type": "kakan", "pai": "E"}, view, seat=0).execution_ref == "6"
    assert mjai_response_to_legal_move({"type": "hora", "target": 1, "pai": "4p"}, view, seat=0).execution_ref == "7"
    assert mjai_response_to_legal_move({"type": "hora", "target": 0}, view, seat=0).execution_ref == "8"
    assert mjai_response_to_legal_move({"type": "ryukyoku"}, view, seat=0).execution_ref == "9"


@pytest.mark.parametrize("mode,err_match", [
    ("bad_json", "非 JSON"),
    ("illegal", "非法舍牌"),
    ("sleep", "超时"),
    ("crash", "code=2"),
])
def test_mjai_bot_error_paths_and_process_cleanup(tmp_path, mode, err_match):
    script = _write_mock_bot(tmp_path)
    cfg = MjaiBotConfig(
        id="err_bot",
        name="Error Bot",
        command=[sys.executable, str(script), "", mode],
        request_timeout=0.3,
        startup_timeout=0.3,
    )
    bridge = ArenaDecisionBridge(profile_for("single"), model_binding_digest="test")
    bot = MjaiBotPlayer(cfg, bridge=bridge, seat=0)
    bridge.bind_controllers([("mjai_bot", None), ("random", None), ("random", None), ("random", None)])
    bridge.reset(seed=11)
    view = bridge.snapshot(0)
    with pytest.raises(MahjongError, match=err_match):
        bot.choose(view, deadline=time.monotonic() + 0.5)
    proc = bot._proc
    bot.close()
    assert proc is not None
    assert proc.poll() is not None


def test_arena_evaluate_with_mjai_bot_rotate_and_export(tmp_path):
    script = _write_mock_bot(tmp_path)
    cfg_path = tmp_path / "mjai.json"
    cfg_path.write_text(json.dumps([
        {"id": "mock", "name": "Mock Bot", "command": [sys.executable, str(script), "", "normal"]}
    ]))
    out_report = tmp_path / "report.json"
    export_dir = tmp_path / "mjai_out"
    opts = SimpleNamespace(
        players=["mjai:mock", "random", "random", "random"],
        llm_config=None,
        mjai_bot_config=str(cfg_path),
        export_mjai_dir=str(export_dir),
        mode="single",
        device="cpu",
        gpu_memory_gib=16.0,
        num_tables=2,
        max_batch_size=None,
        batch_wait_ms=1.0,
        env_workers=0,
        seeds=[42],
        rotate=True,
        decision_timeout=10.0,
        max_windows=2000,
        output=str(out_report),
    )
    rc = evaluate_cli(opts)
    assert rc == 0
    report = json.loads(out_report.read_text())
    assert report["completed_seed_groups"] == 1
    assert len(report["bot_summaries"]) == 1
    assert report["bot_summaries"][0]["appearances"] == 4
    assert report["model_summaries"] == []
    exported = sorted(export_dir.glob("*.jsonl"))
    assert len(exported) == 4
    first_events = [json.loads(line) for line in exported[0].read_text().splitlines() if line.strip()]
    assert first_events[0]["type"] == "start_game"
    assert any(ev["type"] == "start_kyoku" for ev in first_events)
