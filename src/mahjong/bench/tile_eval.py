"""Pure rule-engine tile efficiency (shanten/ukeire) and riichi safety analyzers."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import riichienv

__all__ = [
    'DiscardEfficiencyAnalysis',
    'RiichiSafetyInfo',
    'compute_riichi_safety_from_mjai',
    'compute_riichi_safety_from_policy_events',
    'compute_shanten_from_34',
    'evaluate_discard_efficiency',
    'hand_to_136_ids',
    'normalize_tile_name',
    'tile_to_34',
]

_HONOR_TO_IDX = {
    'E': 27, '1z': 27,
    'S': 28, '2z': 28,
    'W': 29, '3z': 29,
    'N': 30, '4z': 30,
    'P': 31, '5z': 31,
    'F': 32, '6z': 32,
    'C': 33, '7z': 33,
}
_SUIT_OFFSET = {'m': 0, 'p': 9, 's': 18}
_RELATIVE_SEAT_OFFSET = {
    'SELF': 0,
    'SHIMOCHA': 1,
    'TOIMEN': 2,
    'KAMICHA': 3,
}


def normalize_tile_name(tile: str) -> str:
    """Normalize Atom/MJAI tile names (strip TILE_, map 0m/0p/0s and 1z..7z)."""
    s = str(tile)
    if s.startswith('TILE_'):
        s = s[5:]
    if s in ('0m', '0p', '0s'):
        return f'5{s[1]}r'
    if s in ('1z', '2z', '3z', '4z', '5z', '6z', '7z'):
        return {'1z': 'E', '2z': 'S', '3z': 'W', '4z': 'N', '5z': 'P', '6z': 'F', '7z': 'C'}[s]
    return s


def tile_to_34(tile: str) -> int:
    """Map an MJAI or Atom tile string to a 34-tile type index (0..33)."""
    s = normalize_tile_name(tile)
    if s in _HONOR_TO_IDX:
        return _HONOR_TO_IDX[s]
    base = s[:-1] if s.endswith('r') else s
    if len(base) == 2 and base[1] in _SUIT_OFFSET and '1' <= base[0] <= '9':
        return _SUIT_OFFSET[base[1]] + (int(base[0]) - 1)
    raise ValueError(f'Unknown tile string: {tile!r}')


def hand_to_136_ids(tile_types_34: Sequence[int]) -> list[int]:
    """Convert 34-tile type indices to distinct 136-tile IDs for riichienv.calculate_shanten."""
    seen = [0] * 34
    ids: list[int] = []
    for t in tile_types_34:
        if not (0 <= t < 34):
            raise ValueError(f'Invalid 34-tile index: {t}')
        copy = seen[t]
        if copy >= 4:
            raise ValueError(f'More than 4 copies of tile type {t}')
        ids.append(t * 4 + copy)
        seen[t] = copy + 1
    return ids


def compute_shanten_from_34(counts_34: Sequence[int]) -> int:
    """Compute exact Riichi Mahjong shanten from a 34-element tile count vector."""
    if len(counts_34) != 34:
        raise ValueError(f'Expected 34 tile counts, got {len(counts_34)}')
    ids: list[int] = []
    for t, c in enumerate(counts_34):
        if c < 0 or c > 4:
            raise ValueError(f'Invalid tile count {c} for tile {t}')
        for copy in range(c):
            ids.append(t * 4 + copy)
    if not ids:
        raise ValueError('Cannot compute shanten for empty hand')
    return int(riichienv.calculate_shanten(ids))


@dataclass(frozen=True)
class DiscardEfficiencyAnalysis:
    """Pure rule-engine shanten & visible-aware ukeire analysis for a discard window."""

    per_discard: dict[int, tuple[int, int]]
    best_shanten: int
    best_ukeire: int
    optimal_discards: frozenset[int]
    min_shanten_discards: frozenset[int]
    can_tenpai: bool


def evaluate_discard_efficiency(
    hand_34: Sequence[int],
    candidate_discard_types: Sequence[int],
    visible_counts_34: Sequence[int] | None = None,
) -> DiscardEfficiencyAnalysis:
    """Evaluate exact post-discard shanten and remaining-tile ukeire for each candidate discard."""
    if len(hand_34) % 3 != 2:
        raise ValueError(f'Discard efficiency requires 3n+2 closed tiles, got {len(hand_34)}')
    hand_counts = [0] * 34
    for t in hand_34:
        hand_counts[int(t)] += 1
    if visible_counts_34 is None:
        vis = list(hand_counts)
    else:
        if len(visible_counts_34) != 34:
            raise ValueError(f'Expected 34 visible counts, got {len(visible_counts_34)}')
        vis = [max(int(visible_counts_34[t]), hand_counts[t]) for t in range(34)]

    unique_candidates = sorted({int(d) for d in candidate_discard_types if hand_counts[int(d)] > 0})
    if not unique_candidates:
        raise ValueError('No legal candidate discard types match closed hand')

    per_discard: dict[int, tuple[int, int]] = {}
    for d in unique_candidates:
        after = list(hand_counts)
        after[d] -= 1
        shanten = compute_shanten_from_34(after)
        ukeire = 0
        for t in range(34):
            rem = 4 - vis[t]
            if rem <= 0 or after[t] >= 4:
                continue
            after[t] += 1
            if compute_shanten_from_34(after) < shanten:
                ukeire += rem
            after[t] -= 1
        per_discard[d] = (shanten, ukeire)

    best_shanten = min(sh for sh, _ in per_discard.values())
    min_shanten_discards = frozenset(d for d, (sh, _) in per_discard.items() if sh == best_shanten)
    best_ukeire = max(per_discard[d][1] for d in min_shanten_discards)
    optimal_discards = frozenset(d for d in min_shanten_discards if per_discard[d][1] == best_ukeire)
    return DiscardEfficiencyAnalysis(
        per_discard=per_discard,
        best_shanten=best_shanten,
        best_ukeire=best_ukeire,
        optimal_discards=optimal_discards,
        min_shanten_discards=min_shanten_discards,
        can_tenpai=(best_shanten == 0),
    )


@dataclass(frozen=True)
class RiichiSafetyInfo:
    """Genbutsu and Suji safety sets against active opponent riichi declarations."""

    riichi_opponents: tuple[int, ...]
    viewer_riichi: bool
    joint_genbutsu: frozenset[int]
    joint_suji: frozenset[int]


def _suji_for_genbutsu(genbutsu: set[int]) -> set[int]:
    suji: set[int] = set()
    for offset in (0, 9, 18):
        if (offset + 3) in genbutsu:  # 4 -> 1, 7
            suji.add(offset + 0)
            suji.add(offset + 6)
        if (offset + 4) in genbutsu:  # 5 -> 2, 8
            suji.add(offset + 1)
            suji.add(offset + 7)
        if (offset + 5) in genbutsu:  # 6 -> 3, 9
            suji.add(offset + 2)
            suji.add(offset + 8)
    return suji


def _finalize_safety(
    riichi_opps: list[int],
    viewer_riichi: bool,
    opp_genbutsu: dict[int, set[int]],
) -> RiichiSafetyInfo:
    if not riichi_opps:
        return RiichiSafetyInfo((), viewer_riichi, frozenset(), frozenset())
    joint_gen: set[int] | None = None
    joint_suji: set[int] | None = None
    for opp in riichi_opps:
        g = opp_genbutsu.get(opp, set())
        s = _suji_for_genbutsu(g)
        joint_gen = set(g) if joint_gen is None else (joint_gen & g)
        joint_suji = set(s) if joint_suji is None else (joint_suji & s)
    return RiichiSafetyInfo(
        riichi_opponents=tuple(sorted(riichi_opps)),
        viewer_riichi=viewer_riichi,
        joint_genbutsu=frozenset(joint_gen or ()),
        joint_suji=frozenset(joint_suji or ()),
    )


def compute_riichi_safety_from_mjai(events_in_round: Sequence[dict[str, Any]], viewer: int) -> RiichiSafetyInfo:
    """Compute joint Genbutsu & Suji sets from MJAI events in the current round up to a decision."""
    riichi_seats: set[int] = set()
    opp_genbutsu: dict[int, set[int]] = {}
    discards_by_seat: dict[int, set[int]] = {0: set(), 1: set(), 2: set(), 3: set()}

    for ev in events_in_round:
        etype = ev.get('type')
        if etype in ('reach', 'reach_accepted'):
            actor = ev.get('actor')
            if isinstance(actor, int) and 0 <= actor < 4 and actor not in riichi_seats:
                riichi_seats.add(actor)
                if actor != viewer:
                    opp_genbutsu[actor] = set(discards_by_seat[actor])
        elif etype == 'dahai':
            actor = ev.get('actor')
            pai = ev.get('pai')
            if isinstance(actor, int) and 0 <= actor < 4 and isinstance(pai, str):
                t34 = tile_to_34(pai)
                discards_by_seat[actor].add(t34)
                for opp in riichi_seats:
                    if opp != viewer:
                        opp_genbutsu.setdefault(opp, set()).add(t34)

    riichi_opps = [s for s in sorted(riichi_seats) if s != viewer]
    return _finalize_safety(riichi_opps, viewer in riichi_seats, opp_genbutsu)


def compute_riichi_safety_from_policy_events(visible_history: Sequence[Any]) -> RiichiSafetyInfo:
    """Compute joint Genbutsu & Suji sets from decoded PolicyContextInput.visible_history (viewer=0)."""
    riichi_seats: set[int] = set()
    opp_genbutsu: dict[int, set[int]] = {}
    discards_by_seat: dict[int, set[int]] = {0: set(), 1: set(), 2: set(), 3: set()}

    def _rel_seat(atom: Any) -> int | None:
        name = getattr(atom, 'name', None)
        return _RELATIVE_SEAT_OFFSET.get(name)

    for ev in visible_history:
        kind = getattr(ev, 'kind', '')
        payload = getattr(ev, 'payload', ())
        if kind in ('EV_RIICHI_DECLARE', 'EV_RIICHI_ACCEPT') and payload:
            actor = _rel_seat(payload[0])
            if actor is not None and actor not in riichi_seats:
                riichi_seats.add(actor)
                if actor != 0:
                    opp_genbutsu[actor] = set(discards_by_seat[actor])
        elif kind == 'EV_DISCARD' and len(payload) >= 4:
            actor = _rel_seat(payload[0])
            tile_atom = payload[1]
            riichi_flag = bool(payload[3])
            tile_name = getattr(tile_atom, 'name', None)
            if actor is not None and isinstance(tile_name, str) and tile_name.startswith('TILE_'):
                t34 = tile_to_34(tile_name)
                if riichi_flag and actor not in riichi_seats:
                    riichi_seats.add(actor)
                    if actor != 0:
                        opp_genbutsu[actor] = set(discards_by_seat[actor])
                discards_by_seat[actor].add(t34)
                for opp in riichi_seats:
                    if opp != 0:
                        opp_genbutsu.setdefault(opp, set()).add(t34)

    riichi_opps = [s for s in sorted(riichi_seats) if s != 0]
    return _finalize_safety(riichi_opps, 0 in riichi_seats, opp_genbutsu)
