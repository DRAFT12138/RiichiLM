"""Exact trie-constrained legal-action distribution evaluation with PrefixCache support."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import time
from typing import Any

import torch

from mahjong.contracts import MahjongError
from mahjong.inference.policy import PolicyInference, PreparedDecision
from mahjong.inference.prefix_cache import (
    GPU_PREFILL_CHUNK_TOKENS,
    PrefixCache,
    incremental_attention,
)
from mahjong.policy.constraints import deterministic_tail
from mahjong.policy.execution import policy_execution

__all__ = ['LegalDistributionResult', 'evaluate_legal_distribution']


@dataclass(frozen=True)
class LegalDistributionResult:
    """Exact full probability distribution over a PreparedDecision's legal action set."""

    probs: torch.Tensor
    action_logprobs: tuple[float, ...]
    token_logprobs: tuple[tuple[float, ...], ...]
    entropy: float
    normalized_entropy: float
    forward_tokens: int


def evaluate_legal_distribution(
    policy: PolicyInference,
    request: PreparedDecision,
    *,
    prefix_cache: PrefixCache | None = None,
    cancel: Callable[[], bool] | None = None,
    deadline_monotonic: float | None = None,
) -> LegalDistributionResult:
    """Compute exact trie-constrained probabilities, log-probabilities, and entropy for all K legal suffixes."""

    def check() -> None:
        if cancel is not None and cancel():
            if prefix_cache is not None:
                prefix_cache.clear()
            raise MahjongError('CANCELLED', 'decision evaluation cancelled', 'inference')
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            if prefix_cache is not None:
                prefix_cache.clear()
            raise MahjongError('DEADLINE_EXCEEDED', 'decision evaluation deadline exceeded', 'inference')

    check()
    if policy._prepared.get(request.key) != request or request.binding_digest != policy.binding_digest:
        raise MahjongError('STALE_DECISION', 'request differs from frozen preparation', 'inference')

    trie, _ = policy._validate(request.prefix_ids, request.legal_suffixes)
    k = len(request.legal_suffixes)
    if k == 1:
        zeros = (0.0,) * len(request.legal_suffixes[0])
        return LegalDistributionResult(
            probs=torch.tensor([1.0], dtype=torch.float32),
            action_logprobs=(0.0,),
            token_logprobs=(zeros,),
            entropy=0.0,
            normalized_entropy=0.0,
            forward_tokens=0,
        )

    end_decision_id = int(policy.codec.token_id('END_DECISION'))
    prefix = request.prefix_ids
    all_token_logprobs: list[tuple[float, ...] | None] = [None] * k
    cache = None
    reused = 0
    forward_tokens = 0
    success = False

    def _forward_chunked(
        ids: tuple[int, ...],
        cur_end: int,
        cur_cache: Any,
    ) -> tuple[torch.Tensor, Any]:
        nonlocal forward_tokens
        gpu_bf16 = bool(
            policy.device.type == 'cuda'
            and torch.is_autocast_enabled('cuda')
        )
        chunk_size = GPU_PREFILL_CHUNK_TOKENS if gpu_bf16 else len(ids)
        out = None
        for start in range(0, len(ids), chunk_size):
            check()
            chunk = ids[start : start + chunk_size]
            end = cur_end - len(ids) + start + len(chunk)
            kwargs: dict[str, Any] = dict(
                input_ids=torch.tensor([chunk], device=policy.device),
                attention_mask=torch.ones((1, end), dtype=torch.int64, device=policy.device),
                position_ids=torch.arange(end - len(chunk), end, device=policy.device)[None],
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            if cur_cache is not None:
                kwargs['past_key_values'] = cur_cache
            aligned = bool(gpu_bf16 and cur_cache is not None and len(chunk) > 1)
            if aligned:
                kwargs['attention_mask'] = {'full_attention': None}
            with incremental_attention(policy.lm, aligned):
                out = policy.lm(**kwargs)
            cur_cache = out.past_key_values
            forward_tokens += len(chunk)
            check()
        assert out is not None
        return out.logits[0, -1].float(), cur_cache

    def _crop_cache(cur_cache: Any, target_len: int) -> None:
        if cur_cache is None:
            return
        remove = cur_cache.get_seq_length() - target_len
        if remove > 0:
            cur_cache.crop(-remove)

    def _walk(
        node: dict[Any, Any],
        pending_ids: tuple[int, ...],
        cached_len: int,
        acc_logprobs: tuple[float, ...],
    ) -> None:
        nonlocal cache
        if deterministic_tail(node):
            cur = node
            tail_lps = list(acc_logprobs)
            while True:
                allowed_tail = [tok for tok in cur if tok is not None]
                tok = allowed_tail[0]
                tail_lps.append(0.0)
                cur = cur[tok]
                if tok == end_decision_id:
                    leaf_idx = int(cur[None])
                    all_token_logprobs[leaf_idx] = tuple(tail_lps)
                    return

        allowed = sorted(tok for tok in node if tok is not None)
        if len(allowed) == 1:
            tok = allowed[0]
            child = node[tok]
            if tok == end_decision_id:
                leaf_idx = int(child[None])
                all_token_logprobs[leaf_idx] = acc_logprobs + (0.0,)
                return
            _walk(child, pending_ids + (tok,), cached_len, acc_logprobs + (0.0,))
            return

        branch_len = cached_len + len(pending_ids)
        logits, cache = _forward_chunked(pending_ids, branch_len, cache)
        allowed_logits = logits[allowed]
        if not bool(torch.isfinite(allowed_logits).all()):
            raise MahjongError('NONFINITE_LOGITS', 'nonfinite legal logits during distribution evaluation', 'inference')
        log_probs_vec = torch.log_softmax(allowed_logits, dim=-1).detach().cpu().tolist()

        for tok, lp in zip(allowed, log_probs_vec):
            lp_f = float(lp)
            child = node[tok]
            if tok == end_decision_id:
                leaf_idx = int(child[None])
                all_token_logprobs[leaf_idx] = acc_logprobs + (lp_f,)
            else:
                _walk(child, (tok,), branch_len, acc_logprobs + (lp_f,))
                _crop_cache(cache, branch_len)

    try:
        with torch.inference_mode(), policy_execution(policy.model):
            if prefix_cache is not None:
                cache, reused = prefix_cache.take(policy, request)
            initial_pending = prefix[reused:] if reused else prefix
            _walk(trie, initial_pending, reused, ())
            if prefix_cache is not None and cache is not None:
                prefix_cache.put(policy, request, cache)
            success = True
    except MahjongError:
        raise
    except RuntimeError as exc:
        raise MahjongError('MODEL_EXECUTION_FAILED', f'legal distribution forward failed: {exc}', 'inference') from exc
    finally:
        if not success and prefix_cache is not None:
            prefix_cache.clear()
        cache = None

    if any(item is None for item in all_token_logprobs):
        raise MahjongError('INCOMPLETE_GENERATION', 'legal trie distribution missed one or more candidates', 'inference')

    resolved_token_lps = tuple(item for item in all_token_logprobs if item is not None)
    action_lps = tuple(math.fsum(lps) for lps in resolved_token_lps)
    probs_f64 = torch.softmax(torch.tensor(action_lps, dtype=torch.float64), dim=-1)
    probs = probs_f64.to(dtype=torch.float32)
    entropy = max(0.0, float(-math.fsum(p * math.log(p) for p in probs_f64.tolist() if p > 0.0)))
    normalized_entropy = min(1.0, max(0.0, entropy / math.log(k))) if k > 1 else 0.0
    return LegalDistributionResult(
        probs=probs,
        action_logprobs=action_lps,
        token_logprobs=resolved_token_lps,
        entropy=entropy,
        normalized_entropy=normalized_entropy,
        forward_tokens=forward_tokens,
    )
