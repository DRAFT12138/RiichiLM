"""Shared legal-distribution & context-feature extraction helpers for offline benchmarks."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mahjong.bench.tile_eval import (
    DiscardEfficiencyAnalysis,
    RiichiSafetyInfo,
    compute_riichi_safety_from_policy_events,
    evaluate_discard_efficiency,
    tile_to_34,
)
from mahjong.inference.distribution import LegalDistributionResult, evaluate_legal_distribution
from mahjong.inference.policy import (
    DecisionKey,
    DecisionView,
    LegalMove,
    PolicyInference,
    WindowKey,
)
from mahjong.inference.prefix_cache import PrefixCache
from mahjong.tokenizer import Action, Atom, MahjongTokenizer
from mahjong.tokenizer.policy_context import PolicyContextCodec, PolicyContextInput

__all__ = [
    'DecisionFeatures',
    'PreparedSampleMeta',
    'evaluate_decision_sample',
    'extract_context_features',
    'format_action_label',
    'prepare_sample_meta',
]


class DecisionFeatures:
    __slots__ = ('is_orasu', 'safety', 'efficiency')

    def __init__(
        self,
        *,
        is_orasu: bool,
        safety: RiichiSafetyInfo | None,
        efficiency: DiscardEfficiencyAnalysis | None,
    ) -> None:
        self.is_orasu = is_orasu
        self.safety = safety
        self.efficiency = efficiency


class PreparedSampleMeta:
    __slots__ = (
        'view',
        'sorted_actions',
        'sorted_suffixes',
        'target_indices',
        'candidate_kinds',
        'candidate_tile34',
        'candidate_is_tedashi',
    )

    def __init__(
        self,
        *,
        view: DecisionView,
        sorted_actions: tuple[Action, ...],
        sorted_suffixes: tuple[tuple[int, ...], ...],
        target_indices: tuple[int, ...],
        candidate_kinds: tuple[str, ...],
        candidate_tile34: tuple[int | None, ...],
        candidate_is_tedashi: tuple[bool | None, ...],
    ) -> None:
        self.view = view
        self.sorted_actions = sorted_actions
        self.sorted_suffixes = sorted_suffixes
        self.target_indices = target_indices
        self.candidate_kinds = candidate_kinds
        self.candidate_tile34 = candidate_tile34
        self.candidate_is_tedashi = candidate_is_tedashi


def format_action_label(action: Action) -> str:
    kind = action.kind
    args = [getattr(a, 'name', str(a)) for a in action.args]
    if kind in ('A_DISCARD', 'A_RIICHI_DISCARD') and len(args) >= 2:
        tile = args[0].removeprefix('TILE_')
        tag = '摸切' if args[1] == 'TSUMOGIRI' else '手切'
        prefix = '立直 ' if kind == 'A_RIICHI_DISCARD' else ''
        return f'{prefix}{tile}({tag})'
    if not args:
        return kind
    clean_args = [a.removeprefix('TILE_') for a in args]
    return f'{kind}({",".join(clean_args)})'


def _action_tile34_and_tedashi(action: Action) -> tuple[int | None, bool | None]:
    if action.kind in ('A_DISCARD', 'A_RIICHI_DISCARD') and len(action.args) >= 2:
        tile_name = getattr(action.args[0], 'name', '')
        disc_kind = getattr(action.args[1], 'name', '')
        t34 = tile_to_34(tile_name) if tile_name.startswith('TILE_') else None
        is_tedashi = True if disc_kind == 'TEDASHI' else False if disc_kind == 'TSUMOGIRI' else None
        return t34, is_tedashi
    return None, None


def prepare_sample_meta(
    *,
    prefix_ids: tuple[int, ...],
    raw_candidates: Sequence[Sequence[int]],
    raw_target_indices: Sequence[int],
    sample_id: str,
    rules_digest: str,
    codec: MahjongTokenizer,
    context_codec: PolicyContextCodec,
    round_id: int = 0,
    window_id: int = 0,
    viewer: int = 0,
) -> PreparedSampleMeta:
    """Sort candidates into canonical PolicyInference order and resolve target indices by suffix."""
    accepted_suffixes = {tuple(int(t) for t in raw_candidates[i]) for i in raw_target_indices}
    decoded_pairs: list[tuple[tuple[int, ...], Action, str]] = []
    for idx, raw_suffix in enumerate(raw_candidates):
        s_tuple = tuple(int(t) for t in raw_suffix)
        act = codec.decode_action_suffix(s_tuple)
        canon_s = codec._encode_action_suffix_tuple(act)
        decoded_pairs.append((canon_s, act, str(idx)))

    decoded_pairs.sort(key=lambda item: item[0])
    sorted_suffixes = tuple(item[0] for item in decoded_pairs)
    sorted_actions = tuple(item[1] for item in decoded_pairs)
    target_indices = tuple(i for i, s in enumerate(sorted_suffixes) if s in accepted_suffixes)
    if not target_indices:
        raise ValueError(f'Sample {sample_id}: target suffix missing after canonical sort')

    moves = tuple(LegalMove(act, ref) for _, act, ref in decoded_pairs)
    key = DecisionKey(WindowKey('bench', sample_id, round_id, window_id, 0), viewer)
    view = DecisionView._from_encoded(key, tuple(int(t) for t in prefix_ids), moves, rules_digest, True)
    candidate_kinds = tuple(act.kind for act in sorted_actions)
    t34_list: list[int | None] = []
    tedashi_list: list[bool | None] = []
    for act in sorted_actions:
        t34, ted = _action_tile34_and_tedashi(act)
        t34_list.append(t34)
        tedashi_list.append(ted)

    return PreparedSampleMeta(
        view=view,
        sorted_actions=sorted_actions,
        sorted_suffixes=sorted_suffixes,
        target_indices=target_indices,
        candidate_kinds=candidate_kinds,
        candidate_tile34=tuple(t34_list),
        candidate_is_tedashi=tuple(tedashi_list),
    )


def _visible_counts_from_context(ctx: PolicyContextInput) -> tuple[list[int], list[int]]:
    hand_34 = [tile_to_34(atom.name) for atom in ctx.hand_state.hands]
    vis = [0] * 34
    for t in hand_34:
        vis[t] += 1
    for meld in ctx.hand_state.melds:
        for t_atom in meld.get('tiles', ()):
            name = getattr(t_atom, 'name', str(t_atom))
            if name.startswith('TILE_'):
                vis[tile_to_34(name)] += 1

    def _add_atom(atom: Any) -> None:
        name = getattr(atom, 'name', '')
        if isinstance(name, str) and name.startswith('TILE_') and name != 'TILE_HIDDEN':
            try:
                vis[tile_to_34(name)] += 1
            except ValueError:
                pass

    for ev in ctx.visible_history:
        kind = getattr(ev, 'kind', '')
        payload = getattr(ev, 'payload', ())
        if kind == 'EV_DORA_REVEAL' and payload:
            _add_atom(payload[0])
        elif kind == 'EV_DISCARD' and len(payload) >= 2:
            _add_atom(payload[1])
        elif kind in ('EV_CHI', 'EV_PON', 'EV_DAIMINKAN') and len(payload) >= 4:
            actor_name = getattr(payload[0], 'name', '')
            if actor_name != 'SELF' and isinstance(payload[3], (list, tuple)):
                for atom in payload[3]:
                    _add_atom(atom)
        elif kind == 'EV_ANKAN_ATTEMPT' and len(payload) >= 3:
            actor_name = getattr(payload[0], 'name', '')
            if actor_name != 'SELF' and isinstance(payload[2], (list, tuple)):
                for atom in payload[2]:
                    _add_atom(atom)
        elif kind == 'EV_KAKAN_ATTEMPT' and len(payload) >= 2:
            actor_name = getattr(payload[0], 'name', '')
            if actor_name != 'SELF':
                _add_atom(payload[1])

    for i in range(34):
        vis[i] = min(4, vis[i])
    return hand_34, vis


def extract_context_features(
    ctx: PolicyContextInput,
    meta: PreparedSampleMeta,
    *,
    compute_efficiency: bool = True,
    compute_safety: bool = True,
) -> DecisionFeatures:
    """Extract round stage, riichi safety, and pure rule-engine discard efficiency from decoded prefix."""
    header = ctx.header
    round_wind = getattr(header.get('round_wind'), 'name', '')
    round_num = int(header.get('round_number', 1))
    is_orasu = (round_wind == 'ROUND_S' and round_num >= 4) or round_wind in ('ROUND_W', 'ROUND_N')

    safety: RiichiSafetyInfo | None = None
    if compute_safety:
        safety = compute_riichi_safety_from_policy_events(ctx.visible_history)

    efficiency: DiscardEfficiencyAnalysis | None = None
    if compute_efficiency and all(ck in ('A_DISCARD', 'A_RIICHI_DISCARD') for ck in meta.candidate_kinds):
        discard_types = [t for t in meta.candidate_tile34 if t is not None]
        if len(set(discard_types)) >= 2:
            hand_34, vis_34 = _visible_counts_from_context(ctx)
            if len(hand_34) % 3 == 2:
                try:
                    efficiency = evaluate_discard_efficiency(hand_34, discard_types, vis_34)
                except ValueError:
                    efficiency = None

    return DecisionFeatures(is_orasu=is_orasu, safety=safety, efficiency=efficiency)


def evaluate_decision_sample(
    policy: PolicyInference,
    meta: PreparedSampleMeta,
    *,
    prefix_cache: PrefixCache | None = None,
    cancel: Any = None,
) -> LegalDistributionResult:
    """Prepare DecisionView and compute exact trie-constrained distribution."""
    request = policy.prepare(meta.view)
    if request.legal_suffixes != meta.sorted_suffixes:
        raise RuntimeError('Prepared legal_suffixes order diverged from canonical order')
    return evaluate_legal_distribution(policy, request, prefix_cache=prefix_cache, cancel=cancel)
