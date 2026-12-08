"""Reviewed match profiles shared by the interactive and headless runners."""

from importlib.resources import files
import json

from mahjong.contracts import MahjongError
from mahjong.envs.policy_bridge import PROFILE_DIGEST
from mahjong.inference.context_bridge import ContextDecisionBridge
from mahjong.inference.policy import digest, fail


def profile_for(mode):
    if mode not in ("single", "tonpuu", "hanchan"):
        raise MahjongError("CONFIG_INVALID", "未知赛制")
    return json.loads(files("mahjong.arena").joinpath(
        "resources", "tonpuu.json" if mode == "tonpuu" else "hanchan.json"
    ).read_text())


class ArenaDecisionBridge(ContextDecisionBridge):
    _supported_profiles = frozenset((PROFILE_DIGEST, digest(profile_for("tonpuu"))))

    def bind_controllers(self, controllers):
        """Allow NTP checkpoints, weights, and published RL Actor snapshots in Arena matches."""
        if self._valid or self._seat_bindings is not None or len(controllers) != 4:
            fail('CONTRACT_MISMATCH', 'controllers must be bound once before reset')
        from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA, LEGACY_SCHEMA
        kinds, bindings, schemas = [], [], []
        for kind, model in controllers:
            if kind not in ('human', 'random', 'model', 'llm', 'mjai_bot') or ((kind == 'model') != (model is not None)):
                fail('CONTRACT_MISMATCH', 'invalid controller binding')
            actor_ref = (
                model.source.get('actor_ref')
                if (model is not None and isinstance(model.source, dict))
                else None
            )
            kinds.append(kind)
            bindings.append((None if model is None else model.binding_digest, actor_ref))
            schemas.append(
                CONTEXT_SCHEMA
                if kind in ('llm', 'mjai_bot')
                else LEGACY_SCHEMA
                if model is None
                else model.input_schema
            )
        self._controller_types = tuple(kinds)
        self._controller_schemas = tuple(schemas)
        self._seat_bindings = tuple(bindings)
