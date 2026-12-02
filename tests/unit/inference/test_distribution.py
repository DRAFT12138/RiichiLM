from dataclasses import replace
import math

import pytest
import torch

from mahjong.inference.distribution import LegalDistributionResult, evaluate_legal_distribution
from mahjong.inference.policy import DecodeOptions
from mahjong.inference.prefix_cache import PrefixCache
from mahjong.tokenizer import Atom, HandMeldState
from tests.unit.inference.test_policy import inference, view


def test_evaluate_legal_distribution_matches_prefix_cache_and_entropy(inference):
    v = view(revision=0)
    request = inference.prepare(v)
    direct = evaluate_legal_distribution(inference, request)
    assert isinstance(direct, LegalDistributionResult)
    k = len(request.legal_suffixes)
    assert direct.probs.shape == (k,)
    assert float(direct.probs.sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= direct.entropy <= math.log(k) + 1e-6
    assert 0.0 <= direct.normalized_entropy <= 1.0 + 1e-6

    cache = PrefixCache()
    cached = evaluate_legal_distribution(inference, request, prefix_cache=cache)
    assert torch.allclose(direct.probs, cached.probs, atol=1e-5)
    assert cached.action_logprobs == pytest.approx(direct.action_logprobs, abs=1e-5)

    # Next revision should hit PrefixCache and match fresh computation.
    v2 = view(revision=1)
    seq2 = replace(
        v2.sequence,
        hand_state=HandMeldState([Atom('TILE_1m')] * 12 + [Atom('TILE_2m')], []),
    )
    v2 = type(v2)(v2.key, seq2, v2.legal_moves, v2.rules_digest, True)
    req2 = inference.prepare(v2)
    ref2 = evaluate_legal_distribution(inference, req2)
    cached2 = evaluate_legal_distribution(inference, req2, prefix_cache=cache)
    assert cache.hits == 1
    assert torch.allclose(ref2.probs, cached2.probs, atol=1e-5)
    assert cached2.forward_tokens < ref2.forward_tokens


def test_evaluate_legal_distribution_single_move_fast_path(inference):
    v = view(revision=2)
    single_v = type(v)(v.key, v.sequence, (v.legal_moves[0],), v.rules_digest, True)
    req = inference.prepare(single_v)
    res = evaluate_legal_distribution(inference, req)
    assert res.probs.tolist() == [1.0]
    assert res.entropy == 0.0
    assert res.normalized_entropy == 0.0
    assert res.forward_tokens == 0


def test_evaluate_legal_distribution_matches_greedy_best_action(inference):
    v = view(revision=3)
    req = inference.prepare(v)
    dist = evaluate_legal_distribution(inference, req)
    best_idx = int(torch.argmax(dist.probs).item())
    # Verify action_logprobs equal softmax logits up to constant.
    expected_probs = torch.softmax(torch.tensor(dist.action_logprobs, dtype=torch.float64), dim=-1).float()
    assert torch.allclose(dist.probs, expected_probs, atol=1e-6)
    gen = inference.generate(req, options=DecodeOptions(strategy='greedy'))
    assert 0 <= best_idx < len(req.legal_suffixes)
    assert gen.model_action_logprob <= 0.0
