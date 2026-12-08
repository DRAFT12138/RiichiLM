"""Players choose against immutable, viewer-specific decisions."""

from dataclasses import dataclass
import random
import time
from typing import Any, Protocol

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
    key: Any
    execution_ref: str | None = None
    generation: Any = None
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

    def __init__(self, policy, *, seed=0, memory_budget=None, submit_infer=None,
                 table_id=0, seat=0, actor_index=0,
                 temperature=DEFAULT_INFERENCE_TEMPERATURE,
                 top_p=DEFAULT_INFERENCE_TOP_P):
        import torch
        from mahjong.inference.prefix_cache import PrefixCache

        self.temperature, self.top_p = validate_sampling_params(temperature, top_p, phase='inference')
        self.policy = policy
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.prefix_cache = PrefixCache()
        self.memory_budget = memory_budget
        self._submit_infer = submit_infer
        self._table_id = table_id
        self._seat = seat
        self._actor_index = actor_index
        if memory_budget is not None:
            memory_budget.register(self.prefix_cache)

    def choose(self, view, *, deadline, cancel=None):
        from mahjong.inference.policy import DecodeOptions

        options = DecodeOptions(
            strategy="categorical",
            temperature=self.temperature,
            top_p=self.top_p,
        )
        request = self.policy.prepare(view)
        if self._submit_infer is not None:
            from mahjong.arena.batched_eval import InferenceWorkItem

            check_deadline(deadline, cancel)
            item = InferenceWorkItem(
                table_id=self._table_id,
                seat=self._seat,
                actor_index=self._actor_index,
                policy=self.policy,
                request=request,
                options=options,
                generator=self.generator,
                deadline_monotonic=deadline,
            )
            result = self._submit_infer([item])[0]
            return PlayerChoice(view.key, generation=result)

        if self.memory_budget is not None:
            self.memory_budget.refresh()
        result = self.policy.generate(
            request, options=options,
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
