"""Players choose against immutable, viewer-specific decisions."""

from dataclasses import dataclass
import random
import time
from typing import Protocol

from mahjong.contracts import MahjongError
from mahjong.inference.sampling import (
    DEFAULT_INFERENCE_TEMPERATURE,
    DEFAULT_INFERENCE_TOP_P,
    validate_sampling_params,
)


def check_deadline(deadline, cancel=None):
    if cancel is not None and cancel():
        raise MahjongError("CANCELLED", "玩家决策已取消")
    if time.monotonic() >= deadline:
        raise MahjongError("DEADLINE_EXCEEDED", "玩家决策超时")


@dataclass(frozen=True)
class PlayerChoice:
    key: object
    execution_ref: str | None = None
    generation: object = None
    summary: str | None = None


class Player(Protocol):
    def choose(self, view, *, deadline, cancel=None) -> PlayerChoice: ...


class RandomPlayer:
    def __init__(self, seed):
        self.random = random.Random(seed)

    def choose(self, view, *, deadline, cancel=None):
        check_deadline(deadline, cancel)
        return PlayerChoice(view.key, self.random.choice(view.legal_moves).execution_ref)


class ModelPlayer:
    """Preserve the checkpoint policy's generated-action binding and probabilities."""

    def __init__(self, policy, *, seed=0, memory_budget=None,
                 temperature=DEFAULT_INFERENCE_TEMPERATURE,
                 top_p=DEFAULT_INFERENCE_TOP_P):
        import torch
        from mahjong.inference.prefix_cache import PrefixCache

        self.temperature, self.top_p = validate_sampling_params(temperature, top_p, phase='inference')
        self.policy = policy
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.prefix_cache = PrefixCache()
        self.memory_budget = memory_budget
        if memory_budget is not None:
            memory_budget.register(self.prefix_cache)

    def choose(self, view, *, deadline, cancel=None):
        from mahjong.inference.policy import DecodeOptions

        if self.memory_budget is not None:
            self.memory_budget.refresh()
        options = DecodeOptions(
            strategy="categorical",
            temperature=self.temperature,
            top_p=self.top_p,
        )
        result = self.policy.generate(
            self.policy.prepare(view), options=options,
            generator=self.generator, deadline_monotonic=deadline, cancel=cancel,
            prefix_cache=self.prefix_cache if self.memory_budget is not None else None,
        )
        return PlayerChoice(view.key, generation=result)


def load_model_policy(path, *, kind='checkpoint', device='cpu', memory_budget=None):
    """Use one model execution policy for Web and headless model players."""
    from mahjong.inference.policy import PolicyInference
    from mahjong.policy.execution import policy_precision, set_policy_precision

    if memory_budget is not None:
        memory_budget.refresh()
    precision = 'bf16-mixed' if device == 'cuda:0' else '32-true'
    if kind == 'weights':
        return PolicyInference.from_weights(path, device=device, precision=precision)
    if kind == 'checkpoint':
        return PolicyInference.from_checkpoint(path, device=device, precision=precision)
    if kind == 'actor':
        loaded = PolicyInference.from_actor_snapshot(path, device=device)
        if policy_precision(loaded.model) != precision:
            if precision == 'bf16-mixed':
                loaded.lm.set_attn_implementation('sdpa')
            set_policy_precision(loaded.model, precision)
            return PolicyInference(loaded.model, source=loaded.source, precision=precision)
        return loaded
    raise MahjongError('CONFIG_INVALID', 'unknown model player source')
