"""Replay MJAI JSONL logs into non-clairvoyant DecisionViews and round BoundaryStates."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from mahjong.arena.bridge import profile_for
from mahjong.contracts import MahjongError
from mahjong.data.mahjong.cleaning.replay import RESPONSE_RESOLVERS, RoundBuilder
from mahjong.envs.mjai_events import SourceEvent
from mahjong.envs.offline_mjai import OfflineSession
from mahjong.envs.policy_bridge import HISTORY_KINDS, _get_mjai_to_first_tid
from mahjong.envs.projection import project_current_hand, project_event, project_header, seat as rel_seat
from mahjong.envs.rule_profile import offline_options_from_profile
from mahjong.inference.policy import (
    DecisionKey,
    DecisionView,
    LegalMove,
    WindowKey,
    digest,
)
from mahjong.tokenizer import Action, Atom, MahjongTokenizer
from mahjong.tokenizer.policy_context import PREVIOUS_ROUNDS, PolicyContextInput, RoundContext

_STRIP_RESULT_KEYS = ('yakus', 'fan', 'pao', 'hora_points', 'hora_tehais')
_AKA_TO_MJAI = {'0m': '5mr', '0p': '5pr', '0s': '5sr'}
_Z_TO_HONOR = {'1z': 'E', '2z': 'S', '3z': 'W', '4z': 'N', '5z': 'P', '6z': 'F', '7z': 'C'}


def _norm_tile(tile: str) -> str:
    if tile in _AKA_TO_MJAI:
        return _AKA_TO_MJAI[tile]
    if tile in _Z_TO_HONOR:
        return _Z_TO_HONOR[tile]
    return tile


def _normalize_mjai_event(raw: dict[str, Any]) -> dict[str, Any]:
    ev = deepcopy(raw)
    for key in ('pai', 'dora_marker'):
        if isinstance(ev.get(key), str):
            ev[key] = _norm_tile(ev[key])
    if isinstance(ev.get('consumed'), list):
        ev['consumed'] = [_norm_tile(t) for t in ev['consumed']]
    if isinstance(ev.get('tehais'), list):
        ev['tehais'] = [[_norm_tile(t) for t in hand] for hand in ev['tehais']]
    if isinstance(ev.get('ura_markers'), list):
        ev['ura_markers'] = [_norm_tile(t) for t in ev['ura_markers']]
    return ev


def parse_mjai_jsonl(
    source: str | Path,
    *,
    max_bytes: int = 4 * 1024 * 1024,
    max_lines: int = 20000,
) -> list[dict[str, Any]]:
    """Parse MJAI JSONL, MJAI JSON array, or open Tenhou JSON from a path or raw string."""
    from .convert import convert_paipu_to_mjai_events

    return convert_paipu_to_mjai_events(source, fmt='auto', max_bytes=max_bytes, max_lines=max_lines)



@dataclass(frozen=True)
class BoundaryState:
    round_wind: int
    round_number: int
    honba: int
    kyotaku: int
    dealer: int
    scores: tuple[int, int, int, int]
    starting_dealer: int


@dataclass(frozen=True)
class ReplayedDecision:
    decision_index: int
    round_id: int
    round_label: str
    step_in_round: int
    viewer: int
    slot: int
    view: DecisionView
    actual_index: int
    actual_action: Action
    actual_mjai_type: str
    table_snapshot: dict[str, Any]


@dataclass(frozen=True)
class ReplayedRoundSummary:
    round_id: int
    round_label: str
    boundary: BoundaryState
    kind: str
    reason: str | None
    winners: tuple[int, ...]
    loser: int | None
    score_delta: tuple[int, int, int, int]
    scores_after: tuple[int, int, int, int]
    riichi_actors: tuple[int, ...]
    meld_actors: tuple[int, ...]


@dataclass(frozen=True)
class ReplayedGame:
    mode: str
    decisions: tuple[ReplayedDecision, ...]
    round_summaries: tuple[ReplayedRoundSummary, ...]
    boundary_states: tuple[BoundaryState, ...]
    final_scores: tuple[int, int, int, int]
    final_ranks: tuple[int, int, int, int]
    starting_dealer: int


def _round_label(bakaze: str, kyoku: int, honba: int) -> str:
    wind_zh = {'E': '东', 'S': '南', 'W': '西', 'N': '北'}.get(bakaze, bakaze)
    base = f'{wind_zh}{kyoku}局'
    return f'{base} {honba}本场' if honba > 0 else base


def _normalize_native_action(
    native: Any,
    viewer: int,
    *,
    session: OfflineSession,
    builder: RoundBuilder,
    codec: MahjongTokenizer,
    riichi: bool = False,
) -> Action:
    from riichienv import ActionType
    from riichienv.convert import tid_to_mjai

    mirror = session.env
    kind = native.action_type
    tile = None if native.tile is None else Atom('TILE_' + tid_to_mjai(native.tile))
    consumed = tuple(sorted((Atom('TILE_' + tid_to_mjai(t)) for t in native.consume_tiles), key=codec.tile_key))
    window = builder.pending_window
    source = None if window is None else int(builder.ir_windows[window['window_id']]['source'].name[-1])

    if kind == ActionType.DISCARD:
        tsumogiri = native.tile == mirror.drawn_tile and not session.after_call
        return Action('A_RIICHI_DISCARD' if riichi else 'A_DISCARD', (tile, Atom('TSUMOGIRI' if tsumogiri else 'TEDASHI')))
    simple = {
        ActionType.PASS: 'A_PASS',
        ActionType.TSUMO: 'A_TSUMO_WIN',
        ActionType.KYUSHU_KYUHAI: 'A_ABORT_KYUUSHU',
    }
    if kind in simple:
        return Action(simple[kind])
    if kind == ActionType.RON:
        return Action('A_RON', (rel_seat(source, viewer), tile))
    calls = {ActionType.CHI: 'A_CHI', ActionType.PON: 'A_PON', ActionType.DAIMINKAN: 'A_DAIMINKAN'}
    if kind in calls:
        return Action(calls[kind], (rel_seat(source, viewer), tile, *consumed))
    if kind == ActionType.ANKAN:
        return Action('A_ANKAN', consumed)
    if kind == ActionType.KAKAN:
        melds = session.snapshot()['melds'][viewer]
        matches = [m for m in melds if m['name'] == 'MELD_PON' and m['base_tile'] == tid_to_mjai(native.tile).removesuffix('r')]
        if len(matches) != 1:
            raise MahjongError('ACTION_UNREPRESENTABLE', 'kakan original pon reference is ambiguous')
        return Action('A_KAKAN', (matches[0]['meld_id'], tile))
    raise MahjongError('ACTION_UNREPRESENTABLE', f'unmapped native action {kind}')


def _enumerate_legal_actions(
    session: OfflineSession,
    builder: RoundBuilder,
    codec: MahjongTokenizer,
    viewer: int,
    *,
    response: bool,
) -> tuple[Action, ...]:
    from riichienv import Action as NativeAction, ActionType

    mirror = session.env
    actions: list[tuple[Any, bool]] = []
    if response:
        window = builder.pending_window
        assert window is not None
        source = int(builder.ir_windows[window['window_id']]['source'].name[-1])
        pending = session.pending
        tile = pending['event'].get('pai', pending['reserved'][0]) if pending else session.last_discard['pai']
        tid = _get_mjai_to_first_tid()[tile]
        if pending is None:
            actions = [
                (a, False)
                for a in mirror.policy_claim_actions(viewer, source, tid)
                if a.action_type != ActionType.RON
            ]
        ron = session.ron_available(viewer, tile, kan_kind=None if pending is None else pending['kind'])
        if ron is None:
            raise MahjongError('LEGAL_SET_INCOMPLETE', 'ron availability unknown during replay')
        if ron:
            actions.append((NativeAction(ActionType.RON, tid, [], viewer), False))
        actions.append((NativeAction(ActionType.PASS, None, [], viewer), False))
    else:
        for action in mirror._get_legal_actions(viewer):
            if action.action_type == ActionType.RIICHI:
                actions.extend((a, True) for a in mirror.policy_riichi_discards(viewer))
            else:
                actions.append((action, False))

    dedup: dict[tuple[int, ...], Action] = {}
    for native, is_riichi in actions:
        act = _normalize_native_action(native, viewer, session=session, builder=builder, codec=codec, riichi=is_riichi)
        suffix = codec._encode_action_suffix_tuple(act)
        dedup.setdefault(suffix, act)
        if (
            act.kind in ('A_DISCARD', 'A_RIICHI_DISCARD')
            and act.args[1] == Atom('TSUMOGIRI')
            and viewer not in session.accepted
            and mirror.hands[viewer].count(native.tile) > 1
        ):
            alt = Action(act.kind, (act.args[0], Atom('TEDASHI')))
            alt_suffix = codec._encode_action_suffix_tuple(alt)
            dedup.setdefault(alt_suffix, alt)

    sorted_items = sorted(dedup.items(), key=lambda item: item[0])
    return tuple(act for _, act in sorted_items)


def _match_self_actual(
    events: Sequence[dict[str, Any]],
    start_idx: int,
    actor: int,
    legal_actions: Sequence[Action],
) -> tuple[int, str]:
    saw_reach = False
    j = start_idx + 1
    while j < len(events):
        ev = events[j]
        kind = ev['type']
        if kind == 'dora':
            j += 1
            continue
        if kind == 'reach' and ev.get('actor') == actor and not saw_reach:
            saw_reach = True
            j += 1
            continue
        if kind == 'dahai' and ev.get('actor') == actor:
            target_kind = 'A_RIICHI_DISCARD' if saw_reach else 'A_DISCARD'
            tile_atom = Atom('TILE_' + ev['pai'])
            flag_atom = Atom('TSUMOGIRI' if ev.get('tsumogiri') else 'TEDASHI')
            for idx, act in enumerate(legal_actions):
                if act.kind == target_kind and act.args[0] == tile_atom and act.args[1] == flag_atom:
                    return idx, ('reach+dahai' if saw_reach else 'dahai')
            matches = [idx for idx, act in enumerate(legal_actions) if act.kind == target_kind and act.args[0] == tile_atom]
            if len(matches) == 1:
                return matches[0], ('reach+dahai' if saw_reach else 'dahai')
            raise MahjongError('CONTRACT_MISMATCH', f'回放实际舍牌不在合法集中: {ev!r}')
        if kind == 'ankan' and ev.get('actor') == actor:
            want = sorted((Atom('TILE_' + t) for t in ev['consumed']), key=lambda a: a.name)
            for idx, act in enumerate(legal_actions):
                if act.kind == 'A_ANKAN' and sorted(act.args, key=lambda a: a.name) == want:
                    return idx, 'ankan'
            raise MahjongError('CONTRACT_MISMATCH', f'回放实际暗杠不在合法集中: {ev!r}')
        if kind == 'kakan' and ev.get('actor') == actor:
            tile_atom = Atom('TILE_' + ev['pai'])
            for idx, act in enumerate(legal_actions):
                if act.kind == 'A_KAKAN' and act.args[1] == tile_atom:
                    return idx, 'kakan'
            raise MahjongError('CONTRACT_MISMATCH', f'回放实际加杠不在合法集中: {ev!r}')
        if kind == 'hora' and ev.get('actor') == actor:
            for idx, act in enumerate(legal_actions):
                if act.kind == 'A_TSUMO_WIN':
                    return idx, 'hora'
            raise MahjongError('CONTRACT_MISMATCH', f'回放实际自摸不在合法集中: {ev!r}')
        if kind == 'ryukyoku' and ev.get('reason') == 'kyushu_kyuhai':
            for idx, act in enumerate(legal_actions):
                if act.kind == 'A_ABORT_KYUUSHU':
                    return idx, 'ryukyoku'
            raise MahjongError('CONTRACT_MISMATCH', f'回放九种九牌不在合法集中: {ev!r}')
        break
    raise MahjongError('EVENT_STREAM_INCOMPLETE', f'无法定位 actor={actor} 在事件 {start_idx} 后的实际动作')


def _match_response_actual(
    events: Sequence[dict[str, Any]],
    start_idx: int,
    viewer: int,
    legal_actions: Sequence[Action],
) -> tuple[int, str]:
    j = start_idx + 1
    while j < len(events) and events[j]['type'] in ('reach_accepted', 'dora'):
        j += 1
    if j < len(events):
        ev = events[j]
        kind = ev['type']
        if kind == 'hora':
            group = [ev]
            k = j + 1
            while k < len(events) and events[k]['type'] == 'hora':
                group.append(events[k])
                k += 1
            for win_ev in group:
                if win_ev.get('actor') == viewer:
                    for idx, act in enumerate(legal_actions):
                        if act.kind == 'A_RON':
                            return idx, 'hora'
                    raise MahjongError('CONTRACT_MISMATCH', f'回放荣和不在合法集中: {win_ev!r}')
        elif kind in ('chi', 'pon', 'daiminkan') and ev.get('actor') == viewer:
            want_kind = 'A_' + kind.upper()
            want_tile = Atom('TILE_' + ev['pai'])
            want_consumed = sorted((Atom('TILE_' + t) for t in ev['consumed']), key=lambda a: a.name)
            for idx, act in enumerate(legal_actions):
                if (
                    act.kind == want_kind
                    and act.args[1] == want_tile
                    and sorted(act.args[2:], key=lambda a: a.name) == want_consumed
                ):
                    return idx, kind
            raise MahjongError('CONTRACT_MISMATCH', f'回放鸣牌不在合法集中: {ev!r}')
    for idx, act in enumerate(legal_actions):
        if act.kind == 'A_PASS':
            return idx, 'none'
    raise MahjongError('CONTRACT_MISMATCH', f'响应窗口缺少 A_PASS 候选 (viewer={viewer})')


def _snapshot_for_viewer(
    session: OfflineSession,
    builder: RoundBuilder,
    codec: MahjongTokenizer,
    rivers: list[list[dict[str, Any]]],
    viewer: int,
    *,
    response: bool,
) -> dict[str, Any]:
    raw = session.snapshot()
    header = session.header
    players = []
    for actor in range(4):
        melds = deepcopy(raw['melds'][actor])
        if actor != viewer and session.options.ankan_public == 'base_only':
            for meld in melds:
                if meld['name'] == 'MELD_ANKAN':
                    meld['tiles'] = [meld['base_tile']] * 4
        hand = sorted(raw['hands'][actor], key=lambda t: codec.tile_key(Atom('TILE_' + t))) if actor == viewer else None
        drawn = None
        if actor == viewer and hand is not None and len(hand) % 3 == 2 and not session.after_call and session.last_draw:
            p, tile = session.last_draw
            if p == actor and tile in hand:
                drawn = tile
                hand.remove(tile)
        players.append(
            dict(
                seat=actor,
                wind='ESWN'[(actor - header['oya']) % 4],
                score=raw['scores'][actor],
                dealer=actor == header['oya'],
                riichi=actor in session.accepted,
                hand=hand,
                drawn=drawn,
                hand_count=len(raw['hands'][actor]),
                melds=melds,
                river=deepcopy(rivers[actor]),
            )
        )
    response_trigger = None
    if response and builder.pending_window is not None:
        trigger = builder.ir_windows[builder.pending_window['window_id']]
        response_trigger = dict(
            source=int(trigger['source'].name[-1]),
            tile=trigger['tile'].name.removeprefix('TILE_'),
            kind='kan' if trigger['phase'].name == 'PHASE_KAN_RESPONSE' else 'discard',
        )
    return dict(
        round_wind=header['bakaze'],
        round_number=int(header['kyoku']),
        honba=int(header['honba']),
        kyotaku=int(raw['kyotaku']),
        live_remaining=int(raw['live_remaining']),
        dora_indicators=list(raw['dora_indicators']),
        players=players,
        viewer=viewer,
        response_window=response,
        response_trigger=response_trigger,
    )


def replay_mjai_game(
    events: Sequence[dict[str, Any]],
    *,
    mode: str = 'hanchan',
    seats: Sequence[int] | None = None,
) -> ReplayedGame:
    """Replay normalized MJAI events into PolicyContextInput DecisionViews & BoundaryStates."""
    profile = profile_for(mode)
    profile_digest = digest(profile)
    options = offline_options_from_profile(
        profile, dict(revision='mjai/recorded-deltas-1', settlement_deltas='per_event')
    )
    session = OfflineSession(options)
    codec = MahjongTokenizer()
    target_seats = set(range(4) if seats is None else seats)

    previous_rounds: list[tuple[RoundContext, ...]] = []
    builder: RoundBuilder | None = None
    round_id = -1
    step_in_round = 0
    decisions: list[ReplayedDecision] = []
    round_summaries: list[ReplayedRoundSummary] = []
    boundary_states: list[BoundaryState] = []
    rivers: list[list[dict[str, Any]]] = [[] for _ in range(4)]
    riichi_discard: set[int] = set()
    current_riichi_actors: set[int] = set()
    current_meld_actors: set[int] = set()
    current_boundary: BoundaryState | None = None

    def _record_decision_window(ev_idx: int, *, response: bool) -> None:
        nonlocal step_in_round
        assert builder is not None
        assert current_boundary is not None
        window = builder.windows[-1]
        win_id = window['window_id']
        step_in_round += 1
        win_key = WindowKey('review', 'review', round_id, win_id, step_in_round)
        header_by_viewer: dict[int, Any] = {}
        history_by_viewer: dict[int, list[Any]] = {}
        for viewer in window['viewers']:
            if viewer not in target_seats:
                continue
            legal_actions = _enumerate_legal_actions(session, builder, codec, viewer, response=response)
            actual_idx, actual_kind = (
                _match_response_actual(events, ev_idx, viewer, legal_actions)
                if response
                else _match_self_actual(events, ev_idx, viewer, legal_actions)
            )
            snap = session.snapshot()
            hand_state = project_current_hand(snap['hands'][viewer], snap['melds'][viewer], viewer)
            hdr = header_by_viewer.setdefault(viewer, project_header(builder.initial, viewer, options.mode))
            hist = history_by_viewer.setdefault(
                viewer,
                [project_event(e, viewer, ankan_public=options.ankan_public) for e in builder.events if e.kind in HISTORY_KINDS],
            )
            seq = PolicyContextInput(
                header=hdr,
                visible_history=hist,
                hand_state=hand_state,
                previous_rounds=tuple(r[viewer] for r in previous_rounds),
            )
            moves = tuple(LegalMove(act, str(i)) for i, act in enumerate(legal_actions))
            view = DecisionView(DecisionKey(win_key, viewer), seq, moves, profile_digest, True)
            decisions.append(
                ReplayedDecision(
                    decision_index=len(decisions),
                    round_id=round_id,
                    round_label=_round_label(
                        'ESWN'[current_boundary.round_wind],
                        current_boundary.round_number,
                        current_boundary.honba,
                    ),
                    step_in_round=step_in_round,
                    viewer=viewer,
                    slot=win_id % 4,
                    view=view,
                    actual_index=actual_idx,
                    actual_action=legal_actions[actual_idx],
                    actual_mjai_type=actual_kind,
                    table_snapshot=_snapshot_for_viewer(session, builder, codec, rivers, viewer, response=response),
                )
            )

    def _finalize_round_summary(group: list[dict[str, Any]]) -> None:
        assert current_boundary is not None
        assert session.round_result is not None
        kind = session.round_result['kind']
        reason = group[0].get('reason')
        winners = tuple(int(e['actor']) for e in group) if group[0]['type'] == 'hora' else ()
        loser = None
        if group[0]['type'] == 'hora' and group[0]['actor'] != group[0]['target']:
            loser = int(group[0]['target'])
        delta = tuple(sum(int(e['deltas'][p]) for e in group) for p in range(4))
        scores_after = tuple(int(s) for s in session.env.scores())
        round_summaries.append(
            ReplayedRoundSummary(
                round_id=round_id,
                round_label=_round_label(
                    'ESWN'[current_boundary.round_wind],
                    current_boundary.round_number,
                    current_boundary.honba,
                ),
                boundary=current_boundary,
                kind=kind,
                reason=reason,
                winners=winners,
                loser=loser,
                score_delta=(delta[0], delta[1], delta[2], delta[3]),
                scores_after=(scores_after[0], scores_after[1], scores_after[2], scores_after[3]),
                riichi_actors=tuple(sorted(current_riichi_actors)),
                meld_actors=tuple(sorted(current_meld_actors)),
            )
        )

    saw_end_game = False
    idx = 0
    while idx < len(events):
        ev = events[idx]
        kind = ev['type']
        if kind == 'start_game':
            idx += 1
            continue
        if kind == 'start_kyoku':
            if builder is not None:
                if not builder.complete and session.ended:
                    builder.apply(SourceEvent(idx, {'type': 'end_kyoku'}))
                session.round_decision().check_boundary(ev)
                builder.next_state(
                    dict(
                        game_over=False,
                        next_dealer=Atom('ABS_P' + str(ev['oya'])),
                        next_round=dict(
                            round_wind=Atom('ROUND_' + ev['bakaze']),
                            round_number=ev['kyoku'],
                            rounds_played=round_id + 1,
                        ),
                        next_honba=ev['honba'],
                        next_kyotaku=ev['kyotaku'],
                        reason=None,
                    ),
                    idx,
                )
                previous_rounds.append(
                    tuple(
                        RoundContext(
                            project_header(builder.initial, v, options.mode),
                            [
                                project_event(e, v, ankan_public=options.ankan_public)
                                for e in builder.events
                                if e.kind in HISTORY_KINDS
                            ],
                            True,
                        )
                        for v in range(4)
                    )
                )
                previous_rounds = previous_rounds[-PREVIOUS_ROUNDS:]
            round_id += 1
            step_in_round = 0
            rivers = [[] for _ in range(4)]
            riichi_discard.clear()
            current_riichi_actors.clear()
            current_meld_actors.clear()
            builder = RoundBuilder(round_id, ev, idx, session)
            starting_dealer = int(session.starting_dealer if session.starting_dealer is not None else ev['oya'])
            current_boundary = BoundaryState(
                round_wind='ESWN'.index(ev['bakaze']),
                round_number=int(ev['kyoku']),
                honba=int(ev['honba']),
                kyotaku=int(ev['kyotaku']),
                dealer=int(ev['oya']),
                scores=tuple(int(s) for s in ev['scores']),  # type: ignore[arg-type]
                starting_dealer=starting_dealer,
            )
            boundary_states.append(current_boundary)
            idx += 1
            continue

        if kind == 'end_game':
            saw_end_game = True
            break

        if builder is None:
            raise MahjongError('EVENT_STREAM_INCOMPLETE', 'MJAI 牌谱在 start_kyoku 前出现事件')

        if kind in ('hora', 'ryukyoku'):
            group = [ev]
            while idx + 1 < len(events) and events[idx + 1]['type'] == 'hora':
                idx += 1
                group.append(events[idx])
            cleaned = [{k: v for k, v in e.items() if k not in _STRIP_RESULT_KEYS} for e in group]
            builder.result([SourceEvent(idx, e) for e in cleaned])
            _finalize_round_summary(group)
            idx += 1
            continue

        # Update visual river/stats tracking alongside canonical RoundBuilder.
        if kind == 'reach':
            riichi_discard.add(int(ev['actor']))
            current_riichi_actors.add(int(ev['actor']))
        elif kind == 'dahai':
            actor = int(ev['actor'])
            rivers[actor].append(
                dict(
                    tile=ev['pai'],
                    tsumogiri=bool(ev.get('tsumogiri', False)),
                    riichi=actor in riichi_discard,
                    called=False,
                )
            )
            riichi_discard.discard(actor)
        elif kind in ('chi', 'pon', 'daiminkan'):
            current_meld_actors.add(int(ev['actor']))
            target = int(ev['target'])
            if rivers[target]:
                rivers[target][-1]['called'] = True
        elif kind in ('ankan', 'kakan'):
            current_meld_actors.add(int(ev['actor']))

        windows_before = len(builder.windows)
        builder.apply(SourceEvent(idx, ev))
        if len(builder.windows) > windows_before:
            last_win = builder.windows[-1]
            slot = last_win['window_id'] % 4
            _record_decision_window(idx, response=slot in (2, 3))
        idx += 1

    if builder is None or not round_summaries:
        raise MahjongError('EVENT_STREAM_INCOMPLETE', 'MJAI 牌谱未包含完整对局')

    starting_dealer = int(session.starting_dealer if session.starting_dealer is not None else 0)
    decision = session.round_decision()
    if saw_end_game or (decision is not None and decision.outcomes and decision.outcomes[0].game_over):
        _, ranks = session.finalize()
    else:
        ranks = session.payment_rules.ranks(session.env.scores(), starting_dealer)
    final_scores_list = list(session.env.scores())
    assert len(final_scores_list) == 4
    final_scores = (
        int(final_scores_list[0]),
        int(final_scores_list[1]),
        int(final_scores_list[2]),
        int(final_scores_list[3]),
    )
    final_ranks = (int(ranks[0]), int(ranks[1]), int(ranks[2]), int(ranks[3]))
    return ReplayedGame(
        mode=mode,
        decisions=tuple(decisions),
        round_summaries=tuple(round_summaries),
        boundary_states=tuple(boundary_states),
        final_scores=final_scores,
        final_ranks=final_ranks,
        starting_dealer=starting_dealer,
    )
