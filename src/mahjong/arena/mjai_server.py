"""Non-clairvoyant bidirectional MJAI protocol bot server (`mahjong serve-mjai`)."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, IO

from mahjong.arena.bridge import profile_for
from mahjong.arena.players import load_model_policy
from mahjong.contracts import MahjongError
from mahjong.envs.furiten import FuritenKnowledge, FuritenRules
from mahjong.envs.hand_rules import HandRules
from mahjong.envs.mjai_ir import HIDDEN
from mahjong.envs.policy_bridge import HISTORY_KINDS, _get_mjai_to_first_tid
from mahjong.envs.projection import project_current_hand, project_event, project_header, seat as rel_seat
from mahjong.envs.round_ir import abs_seat
from mahjong.envs.rule_profile import offline_options_from_profile
from mahjong.inference.policy import (
    DecisionKey,
    DecisionView,
    DecodeOptions,
    LegalMove,
    PolicyInference,
    WindowKey,
    digest,
)
from mahjong.inference.prefix_cache import PrefixCache
from mahjong.inference.sampling import (
    DEFAULT_INFERENCE_TEMPERATURE,
    DEFAULT_INFERENCE_TOP_P,
    validate_sampling_params,
)
from mahjong.tokenizer import Action, Atom, Event, MahjongTokenizer, PolicySequenceInput
from mahjong.tokenizer.policy_context import CONTEXT_SCHEMA, PREVIOUS_ROUNDS, PolicyContextInput, RoundContext

_VALID_PROTOCOLS = frozenset(('mjai-can-act', 'mjai-standard'))
_AKA_TO_MJAI = {'0m': '5mr', '0p': '5pr', '0s': '5sr'}
_Z_TO_HONOR = {'1z': 'E', '2z': 'S', '3z': 'W', '4z': 'N', '5z': 'P', '6z': 'F', '7z': 'C'}
_RESPONSE_RESOLVERS = frozenset(('hora', 'ryukyoku', 'chi', 'pon', 'daiminkan', 'tsumo'))
_DEFERRABLE_PUBLIC = frozenset(('reach_accepted', 'dora'))


def _norm_tile(tile: Any) -> str:
    if not isinstance(tile, str) or not tile:
        raise MahjongError('CONTRACT_MISMATCH', f'无效的 MJAI 牌面: {tile!r}')
    if tile == '?':
        return '?'
    if tile in _AKA_TO_MJAI:
        return _AKA_TO_MJAI[tile]
    if tile in _Z_TO_HONOR:
        return _Z_TO_HONOR[tile]
    return tile


def _normalize_event(raw: dict[str, Any]) -> dict[str, Any]:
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


def _base_tile(tile: str) -> str:
    return tile.removesuffix('r')


def _tile_atom(tile: str) -> Atom:
    return Atom('TILE_HIDDEN') if tile == '?' else Atom('TILE_' + tile)


@dataclass(frozen=True)
class MjaiDecisionState:
    response: bool
    window_id: int
    trigger_id: int
    source: int | None
    kan_kind: str | None


class ViewerMjaiTracker:
    """Strictly non-clairvoyant single-seat state tracker mirroring canonical projection & rules."""

    def __init__(self, *, viewer: int = 0, mode: str = 'hanchan') -> None:
        if type(viewer) is not int or not 0 <= viewer < 4:
            raise MahjongError('CONFIG_INVALID', f'viewer 席位必须为 0..3: {viewer!r}')
        if mode not in ('single', 'tonpuu', 'hanchan'):
            raise MahjongError('CONFIG_INVALID', f'不支持的赛制: {mode!r}')

        from riichienv import GameRule, RiichiEnv

        self.viewer = viewer
        self.mode = mode
        self.profile = profile_for(mode)
        self.profile_digest = digest(self.profile)
        self.options = offline_options_from_profile(
            self.profile,
            dict(revision='mjai/recorded-deltas-1', settlement_deltas='per_event'),
        )
        self.rule = GameRule(**self.options.native_rules)
        self._game_mode = '4p-red-half' if self.options.mode == 'MODE_HANCHAN' else '4p-red-east'
        self.codec = MahjongTokenizer()
        self.win_rules = None
        if self.options.win_rules is not None:
            from mahjong.envs.win_rules import WinRules
            self.win_rules = WinRules.from_dict(self.options.win_rules)
        self.riichi_policy = None
        if self.options.riichi_policy is not None:
            from mahjong.envs.riichi_policy import RiichiPolicy
            self.riichi_policy = RiichiPolicy.from_dict(self.options.riichi_policy)
        self.hand_rules = None if self.options.hand_rules is None else HandRules.from_dict(self.options.hand_rules)
        self.furiten = (
            None
            if self.options.furiten_rules is None
            else FuritenKnowledge(FuritenRules.from_dict(self.options.furiten_rules))
        )

        self.env = RiichiEnv(game_mode=self._game_mode, skip_mjai_logging=True, rule=self.rule)
        self.previous_rounds: list[RoundContext] = []
        self.round_id = -1
        self.revision = 0
        self.ended = True
        self.round_initial: dict[str, Any] | None = None
        self.events: list[Event] = []
        self.last_discard_event_id: int | None = None
        self.next_meld = 0
        self.meld_refs: list[list[dict[str, Any]]] = [[] for _ in range(4)]
        self.pending: dict[str, Any] | None = None
        self.pending_window: MjaiDecisionState | None = None
        self.current_window: MjaiDecisionState | None = None
        self.deferred_public: list[dict[str, Any]] = []
        self.action_actor: int | None = None
        self.last_draw: tuple[int, str] | None = None
        self.last_discard: dict[str, Any] | None = None
        self.after_call = False
        self.declarations: set[int] = set()
        self.accepted: set[int] = set()
        self.riichi_waits: list[Any] = [None] * 4
        self.rinshan_actor: int | None = None
        self.rinshan_meld: int | None = None
        self.dora_pending: list[dict[str, Any]] = []
        self._waits_cache: list[Any] = [None] * 4
        self._no_yaku_temp_on_last_discard: set[int] = set()
        self._viewer_response_choice: str | None = None
        self._pending_rinshan_flag = False
        self._instance_id = 'mjai-server'
        self._game_id = 'mjai-game'

    def _emit(self, kind: str, payload: tuple[Any, ...]) -> int:
        event_id = len(self.events)
        self.events.append(Event(kind, event_id, payload))
        return event_id

    def _finalize_prev_round(self) -> None:
        if self.round_initial is None:
            return
        ctx = RoundContext(
            project_header(self.round_initial, self.viewer, self.options.mode),
            [
                project_event(e, self.viewer, ankan_public=self.options.ankan_public)
                for e in self.events
                if e.kind in HISTORY_KINDS
            ],
            True,
        )
        self.previous_rounds.append(ctx)
        if len(self.previous_rounds) > PREVIOUS_ROUNDS:
            self.previous_rounds = self.previous_rounds[-PREVIOUS_ROUNDS:]
        self.round_initial = None

    def _before_discard_dora_pending(self) -> bool:
        return any(
            p['timing'] == 'before_discard_or_next_rinshan' and p['rinshan_drawn']
            for p in self.dora_pending
        )

    def _prepare_dora_boundary(self, kind: str, actor: int | None) -> None:
        if kind == 'dahai' and actor == self.action_actor and self.pending is None:
            for pending in self.dora_pending:
                if (
                    pending['actor'] == actor
                    and pending['timing'] == 'before_discard_or_next_rinshan'
                    and pending['rinshan_drawn']
                ):
                    pending['eligible'] = True

    def _furiten_state(self, actor: int) -> dict[str, bool | None]:
        discard = False
        hand = self.env.hands[actor]
        melds = self.env.melds[actor]
        if actor == self.viewer and len(hand) + 3 * len(melds) == 13:
            hand_key = tuple(hand)
            melds_key = tuple((int(m.meld_type), tuple(m.tiles)) for m in melds)
            cached = self._waits_cache[actor]
            if cached is not None and cached[0] == hand_key and cached[1] == melds_key:
                waits = cached[2]
            else:
                waits = frozenset(HandRules.waits(hand, melds))
                self._waits_cache[actor] = (hand_key, melds_key, waits)
            discard = bool(waits.intersection(t // 4 for t in self.env.discards[actor]))
        return dict(
            discard=discard,
            temp=None if self.furiten is None else self.furiten.temp[actor],
            riichi=None if self.furiten is None else self.furiten.riichi[actor],
        )

    def _evaluate_win(self, actor: int, winning_tile: str, is_tsumo: bool, *, chankan: bool = False) -> Any:
        from riichienv import Conditions, HandEvaluator

        win_id = _get_mjai_to_first_tid()[winning_tile]
        reached = actor in self.accepted
        evaluator = HandEvaluator(self.env.hands[actor], self.env.melds[actor])
        oya = self.round_initial['oya']
        bakaze = self.round_initial['bakaze']
        return evaluator.calc(
            win_id,
            dora_indicators=self.env.dora_indicators,
            conditions=Conditions(
                tsumo=is_tsumo,
                player_wind=(actor - oya) % 4,
                round_wind='ESWN'.index(bakaze),
                riichi=reached,
                double_riichi=reached and self.env.double_riichi_declared[actor],
                ippatsu=reached and self.env.ippatsu_cycle[actor],
                rinshan=is_tsumo and self.env.is_rinshan_flag,
                chankan=chankan,
                haitei=is_tsumo and self.env.live_remaining == 0 and not self.env.is_rinshan_flag,
                houtei=not is_tsumo and self.env.live_remaining == 0 and not chankan,
                tsumo_first_turn=is_tsumo and self.env.is_first_turn and not self.env.discards[actor],
                **({} if self.win_rules is None else self.win_rules.conditions()),
            ),
        )

    def _ron_available(self, actor: int, winning_tile: str, *, kan_kind: str | None = None) -> bool | None:
        if actor != self.viewer or winning_tile == '?':
            return None
        if kan_kind == 'ankan' and not self.options.allow_ankan_chankan:
            return False
        if kan_kind == 'kakan' and not self.options.allow_kakan_chankan:
            return False
        states = self._furiten_state(actor)
        if any(v is True for v in states.values()):
            return False
        value = self._evaluate_win(actor, winning_tile, False, chankan=kan_kind is not None)
        if not value.has_win_shape:
            return False
        if kan_kind == 'ankan':
            if not frozenset((42, 49)).intersection(value.yaku):
                return False
        if not value.is_win:
            return None if actor in self.declarations and actor not in self.accepted else False
        return None if any(v is None for v in states.values()) else True

    def _fix_native_source(self, actor: int, ref: dict[str, Any]) -> None:
        melds = self.env.melds
        idx = next(i for i, m in enumerate(self.meld_refs[actor]) if m['meld_id'] == ref['meld_id'])
        if idx < len(melds[actor]):
            melds[actor][idx].from_who = -1 if ref['from'] is None else ref['from']
            self.env.melds = melds

    def _apply_native_call(self, event: dict[str, Any]) -> None:
        previous = list(self.env.ippatsu_cycle)
        self.env.apply_event(event)
        if self.riichi_policy is not None and not self.riichi_policy.cancel_on(event['type']):
            self.env.ippatsu_cycle = previous

    def _commit_kan(self, event_id: int) -> dict[str, Any]:
        assert self.pending is not None
        pending = self.pending
        actor, kind = pending['actor'], pending['kind']
        ref = deepcopy(pending['ref'])
        self._apply_native_call(pending['event'])
        if kind == 'ankan':
            ref['created_event'] = event_id
            self.meld_refs[actor].append(ref)
        elif kind == 'kakan':
            ref.update(name='MELD_KAKAN', updated_event=event_id)
            idx = next(i for i, m in enumerate(self.meld_refs[actor]) if m['meld_id'] == ref['meld_id'])
            self.meld_refs[actor][idx] = ref
        else:
            self.meld_refs[actor].append(ref)
        self._fix_native_source(actor, ref)
        for old in self.dora_pending:
            if (
                old['actor'] == actor
                and old['timing'] == 'before_discard_or_next_rinshan'
                and old['rinshan_drawn']
            ):
                old['eligible'] = True
        timing = self.options.dora_timing[kind]
        self.dora_pending.append(
            dict(
                actor=actor,
                kind=kind,
                eligible=timing == 'commit',
                timing=timing,
                meld_id=ref['meld_id'],
                commit_event=event_id,
                rinshan_drawn=False,
            )
        )
        self.env.pending_kan_dora_count += 1
        self.pending = None
        self.action_actor = None
        self.rinshan_actor = actor
        self.rinshan_meld = ref['meld_id']
        self.last_draw = None
        return ref

    def _flush_public(self) -> None:
        deferred, self.deferred_public = self.deferred_public, []
        for ev in deferred:
            self._apply_single(ev, allow_defer=False)

    def _close_response(self, next_event: dict[str, Any]) -> None:
        if self.pending_window is None:
            if self.deferred_public:
                self._prepare_dora_boundary(next_event['type'], next_event.get('actor'))
                self._flush_public()
            return

        kind = next_event['type']
        pending = self.pending
        # Update furiten knowledge for viewer across closed response window.
        if self.furiten is not None and self.viewer != self.pending_window.source:
            tile = (
                pending['event'].get('pai', pending['reserved'][0])
                if pending is not None
                else (self.last_discard['pai'] if self.last_discard is not None else '?')
            )
            kan_kind = None if pending is None else pending['kind']
            available = self._ron_available(self.viewer, tile, kan_kind=kan_kind)
            choice = self._viewer_response_choice
            if choice is None:
                if kind == 'hora' and next_event.get('actor') == self.viewer:
                    choice = 'RON'
                elif kind in ('chi', 'pon', 'daiminkan') and next_event.get('actor') == self.viewer:
                    choice = kind.upper()
                elif kind in ('tsumo', 'chi', 'pon', 'daiminkan', 'hora'):
                    # Viewer either passed or had ron unavailable when no-ron proof arrived.
                    choice = 'NO_RON' if available is False else 'PASS'
            reached = self.viewer in self.accepted
            if choice is not None:
                self.furiten.observe(
                    self.viewer,
                    riichi=reached,
                    ron_available=available,
                    choice=choice,
                )
        self._viewer_response_choice = None

        for pending_dora in self.dora_pending:
            if pending_dora.get('discarded') and (kind != 'hora' or self.options.reveal_before_ron):
                pending_dora['eligible'] = True

        self._emit('EV_RESPONSE_CLOSE', (self.pending_window.window_id, Atom('RESOLVE_NO_CALL'), {}))
        self.pending_window = None

        if pending is not None:
            if kind == 'hora':
                # Robbed kan: remove reserved tile from viewer hand if viewer was actor.
                if pending['actor'] == self.viewer and pending['reserved']:
                    from riichienv.convert import tid_to_mjai
                    robbed_tile = next_event.get('pai', pending['reserved'][0])
                    hands = self.env.hands
                    idx = next(i for i, t in enumerate(hands[self.viewer]) if tid_to_mjai(t) == robbed_tile)
                    hands[self.viewer].pop(idx)
                    self.env.hands = hands
                self.pending = None
                self.action_actor = None
                self._emit('EV_KAN_ROBBED', (abs_seat(pending['actor']), pending['ref']['meld_id'], 0))
            else:
                event_id = len(self.events)
                ref = self._commit_kan(event_id)
                self._emit('EV_KAN_COMMIT', (abs_seat(pending['actor']), ref['meld_id']))
        self._flush_public()

    def record_response_choice(self, action_kind: str) -> None:
        """Record viewer's explicit choice for accurate local furiten tracking."""
        mapping = {
            'A_PASS': 'PASS',
            'A_RON': 'RON',
            'A_CHI': 'CHI',
            'A_PON': 'PON',
            'A_DAIMINKAN': 'DAIMINKAN',
        }
        if action_kind in mapping:
            self._viewer_response_choice = mapping[action_kind]

    def observe(self, raw_event: dict[str, Any]) -> None:
        """Consume a single normalized or raw MJAI event synchronously."""
        ev = _normalize_event(raw_event)
        kind = ev.get('type')
        if kind == 'start_game':
            if isinstance(ev.get('id'), int) and 0 <= ev['id'] < 4:
                self.viewer = int(ev['id'])
            return
        if kind == 'end_game':
            self._finalize_prev_round()
            self.ended = True
            self.current_window = None
            return
        if kind == 'end_kyoku':
            self._finalize_prev_round()
            self.ended = True
            self.current_window = None
            return
        if kind == 'start_kyoku':
            self._finalize_prev_round()
            self.round_id += 1
            self.revision = 0
            self.ended = False
            self.round_initial = deepcopy(ev)
            self.events = []
            self.last_discard_event_id = None
            self.next_meld = 0
            self.meld_refs = [[] for _ in range(4)]
            self.pending = None
            self.pending_window = None
            self.current_window = None
            self.deferred_public = []
            self.action_actor = None
            self.last_draw = None
            self.last_discard = None
            self.after_call = False
            self.declarations = set()
            self.accepted = set()
            self.riichi_waits = [None] * 4
            self.rinshan_actor = None
            self.rinshan_meld = None
            self.dora_pending = []
            self._waits_cache = [None] * 4
            self._no_yaku_temp_on_last_discard = set()
            self._viewer_response_choice = None
            if self.furiten is not None:
                self.furiten.reset()
            self.env.apply_event(ev)
            self._emit('EV_ROUND_START', ({},))
            self._emit('EV_DORA_REVEAL', (_tile_atom(ev['dora_marker']),))
            return
        if self.round_initial is None:
            return
        if kind in ('hora', 'ryukyoku'):
            self._close_response(ev)
            self.ended = True
            self.action_actor = None
            self.current_window = None
            return
        self._apply_single(ev, allow_defer=True)
        self.revision += 1

    def _apply_single(self, ev: dict[str, Any], *, allow_defer: bool) -> None:
        kind = ev['type']
        if allow_defer and (
            (kind in _DEFERRABLE_PUBLIC and self.pending_window is not None and self.pending is None)
            or (
                kind == 'dora'
                and self.pending_window is None
                and self.action_actor is not None
                and self._before_discard_dora_pending()
            )
        ):
            self.deferred_public.append(ev)
            return

        self._close_response(ev)
        self.current_window = None
        actor = ev.get('actor')

        if kind == 'tsumo':
            draw_kind = 'DRAW_RINSHAN' if self.rinshan_actor is not None else 'DRAW_LIVE'
            self.env.is_rinshan_flag = draw_kind == 'DRAW_RINSHAN'
            self.env.apply_event(ev)
            if actor == self.viewer and self.furiten is not None:
                self.furiten.own_draw(actor)
            if draw_kind == 'DRAW_RINSHAN':
                self.env.rinshan_draw_count += 1
                for pending_dora in self.dora_pending:
                    if pending_dora['meld_id'] == self.rinshan_meld:
                        pending_dora['rinshan_drawn'] = True
            self.action_actor = actor
            self.last_draw = (actor, ev['pai'])
            self.after_call = False
            self.rinshan_actor = None
            self.rinshan_meld = None
            self._no_yaku_temp_on_last_discard = set()
            eid = self._emit('EV_DRAW', (abs_seat(actor), _tile_atom(ev['pai']), Atom(draw_kind)))
            if actor == self.viewer:
                self.current_window = MjaiDecisionState(
                    response=False, window_id=4 * eid, trigger_id=eid, source=actor, kan_kind=None
                )
            return

        if kind == 'dahai':
            riichi_tile = actor in self.declarations and actor not in self.accepted
            if riichi_tile and actor == self.viewer and self.hand_rules is not None:
                from riichienv.convert import tid_to_mjai
                remaining = list(self.env.hands[self.viewer])
                idx = next(i for i, t in enumerate(remaining) if tid_to_mjai(t) == ev['pai'])
                remaining.pop(idx)
                self.riichi_waits[self.viewer] = self.hand_rules.waits(remaining, self.env.melds[self.viewer])
            self.env.apply_event(ev)
            self.env.is_rinshan_flag = False
            self._no_yaku_temp_on_last_discard = set()
            if (
                self.furiten is not None
                and actor != self.viewer
                and self.viewer not in self.declarations
                and not any(v is True for v in self._furiten_state(self.viewer).values())
            ):
                value = self._evaluate_win(self.viewer, ev['pai'], False)
                if value.has_win_shape and not value.is_win:
                    was_temp = bool(self.furiten.temp[self.viewer])
                    self.furiten.observe(self.viewer, riichi=False, ron_available=True, choice='NO_RON')
                    if not was_temp:
                        self._no_yaku_temp_on_last_discard.add(self.viewer)
            self.action_actor = None
            self.last_draw = None
            self.last_discard = deepcopy(ev)
            self.after_call = False
            for pending_dora in self.dora_pending:
                if pending_dora['actor'] == actor and pending_dora['timing'] == 'after_discard_response':
                    pending_dora['discarded'] = True
            eid = self._emit(
                'EV_DISCARD',
                (
                    abs_seat(actor),
                    _tile_atom(ev['pai']),
                    Atom('TSUMOGIRI' if ev.get('tsumogiri') else 'TEDASHI'),
                    riichi_tile,
                ),
            )
            self.last_discard_event_id = eid
            win_id = 4 * eid + 2
            self._emit('EV_RESPONSE_OPEN', (dict(window_id=win_id),))
            state = MjaiDecisionState(response=True, window_id=win_id, trigger_id=eid, source=actor, kan_kind=None)
            self.pending_window = state
            if actor != self.viewer:
                self.current_window = state
            return

        if kind in ('chi', 'pon', 'daiminkan'):
            pai = ev['pai']
            consumed = list(ev['consumed'])
            tiles = [pai, *consumed]
            if kind == 'chi':
                base_tile = sorted(_base_tile(t) for t in tiles)[0]
            else:
                base_tile = _base_tile(pai)
            meld_id = self.next_meld
            self.next_meld += 1
            created = len(self.events)
            ref = dict(
                name='MELD_' + kind.upper(),
                actor=actor,
                meld_id=meld_id,
                base_tile=base_tile,
                **{'from': ev['target']},
                called_tile=pai,
                trigger_id=self.last_discard_event_id,
                created_event=created,
                updated_event=None,
            )
            if kind == 'daiminkan':
                self.pending = dict(actor=actor, kind='daiminkan', event=deepcopy(ev), reserved=consumed, ref=ref)
                eid = self._emit(
                    'EV_DAIMINKAN',
                    (
                        abs_seat(actor),
                        abs_seat(ev['target']),
                        _tile_atom(pai),
                        [_tile_atom(t) for t in consumed],
                        meld_id,
                        self.last_discard_event_id,
                    ),
                )
                commit = len(self.events)
                self._commit_kan(commit)
                self._emit('EV_KAN_COMMIT', (abs_seat(actor), meld_id))
            else:
                self._apply_native_call(ev)
                self.meld_refs[actor].append(ref)
                self._fix_native_source(actor, ref)
                self.action_actor = actor
                self.after_call = True
                self.last_draw = None
                eid = self._emit(
                    'EV_' + kind.upper(),
                    (
                        abs_seat(actor),
                        abs_seat(ev['target']),
                        _tile_atom(pai),
                        [_tile_atom(t) for t in consumed],
                        meld_id,
                        self.last_discard_event_id,
                    ),
                )
                if actor == self.viewer:
                    self.current_window = MjaiDecisionState(
                        response=False, window_id=4 * eid + 1, trigger_id=eid, source=actor, kan_kind=None
                    )
            return

        if kind in ('ankan', 'kakan'):
            attempt_id = len(self.events)
            window_id = 4 * attempt_id + 3
            if kind == 'ankan':
                consumed = list(ev['consumed'])
                base_tile = _base_tile(consumed[0]) if consumed and consumed[0] != '?' else _base_tile(ev.get('pai', '1m'))
                meld_id = self.next_meld
                self.next_meld += 1
                ref = dict(
                    name='MELD_ANKAN',
                    actor=actor,
                    meld_id=meld_id,
                    base_tile=base_tile,
                    **{'from': None},
                    called_tile=None,
                    trigger_id=None,
                    created_event=None,
                    updated_event=None,
                )
                reserved = consumed
                payload = (
                    abs_seat(actor),
                    _tile_atom(base_tile),
                    [HIDDEN if t == '?' else _tile_atom(t) for t in consumed],
                    meld_id,
                    window_id,
                )
            else:
                pai = ev['pai']
                base_tile = _base_tile(pai)
                matches = [m for m in self.meld_refs[actor] if m['name'] == 'MELD_PON' and m['base_tile'] == base_tile]
                if len(matches) != 1:
                    raise MahjongError('CONTRACT_MISMATCH', f'kakan 未找到对应的 pon 副露 (actor={actor}, pai={pai})')
                ref = deepcopy(matches[0])
                meld_id = ref['meld_id']
                reserved = [pai]
                payload = (abs_seat(actor), _tile_atom(pai), meld_id, window_id)
            self.pending = dict(
                actor=actor,
                kind=kind,
                event=deepcopy(ev),
                reserved=reserved,
                ref=ref,
                attempt_event=attempt_id,
                window_id=window_id,
            )
            self._no_yaku_temp_on_last_discard = set()
            eid = self._emit('EV_' + kind.upper() + '_ATTEMPT', payload)
            self._emit('EV_RESPONSE_OPEN', (dict(window_id=window_id),))
            state = MjaiDecisionState(response=True, window_id=window_id, trigger_id=eid, source=actor, kan_kind=kind)
            self.pending_window = state
            if actor != self.viewer:
                self.current_window = state
            return

        if kind == 'reach':
            self.env.apply_event(ev)
            self.declarations.add(actor)
            self._emit('EV_RIICHI_DECLARE', (abs_seat(actor),))
            if actor == self.viewer:
                eid = len(self.events) - 1
                self.current_window = MjaiDecisionState(
                    response=False, window_id=4 * eid, trigger_id=eid, source=actor, kan_kind=None
                )
            return

        if kind == 'reach_accepted':
            self.env.apply_event(ev)
            self.accepted.add(actor)
            self._emit('EV_RIICHI_ACCEPT', (abs_seat(actor),))
            return

        if kind == 'dora':
            if self.dora_pending:
                self.dora_pending.pop(0)
            self.env.apply_event(ev)
            self.env.pending_kan_dora_count = max(0, self.env.pending_kan_dora_count - 1)
            self._emit('EV_DORA_REVEAL', (_tile_atom(ev['dora_marker']),))
            return

    def _normalize_native(self, native: Any, *, riichi: bool = False, source: int | None = None) -> Action:
        from riichienv import ActionType
        from riichienv.convert import tid_to_mjai

        kind = native.action_type
        tile = None if native.tile is None else Atom('TILE_' + tid_to_mjai(native.tile))
        consumed = tuple(sorted((Atom('TILE_' + tid_to_mjai(t)) for t in native.consume_tiles), key=self.codec.tile_key))
        if kind == ActionType.DISCARD:
            tsumogiri = native.tile == self.env.drawn_tile and not self.after_call
            return Action('A_RIICHI_DISCARD' if riichi else 'A_DISCARD', (tile, Atom('TSUMOGIRI' if tsumogiri else 'TEDASHI')))
        simple = {
            ActionType.PASS: 'A_PASS',
            ActionType.TSUMO: 'A_TSUMO_WIN',
            ActionType.KYUSHU_KYUHAI: 'A_ABORT_KYUUSHU',
        }
        if kind in simple:
            return Action(simple[kind])
        if kind == ActionType.RON:
            assert source is not None
            return Action('A_RON', (rel_seat(source, self.viewer), tile))
        calls = {ActionType.CHI: 'A_CHI', ActionType.PON: 'A_PON', ActionType.DAIMINKAN: 'A_DAIMINKAN'}
        if kind in calls:
            assert source is not None
            return Action(calls[kind], (rel_seat(source, self.viewer), tile, *consumed))
        if kind == ActionType.ANKAN:
            return Action('A_ANKAN', consumed)
        if kind == ActionType.KAKAN:
            matches = [
                m
                for m in self.meld_refs[self.viewer]
                if m['name'] == 'MELD_PON' and m['base_tile'] == _base_tile(tid_to_mjai(native.tile))
            ]
            if len(matches) != 1:
                raise MahjongError('ACTION_UNREPRESENTABLE', 'kakan 找不到唯一对应的 pon 副露')
            return Action('A_KAKAN', (matches[0]['meld_id'], tile))
        raise MahjongError('ACTION_UNREPRESENTABLE', f'未映射的动作类型: {kind}')

    def enumerate_legal_actions(self) -> tuple[Action, ...]:
        """Enumerate canonical legal actions for `self.viewer` at the current decision point."""
        from riichienv import Action as NativeAction, ActionType

        if self.round_initial is None or self.ended or self.current_window is None:
            return ()

        state = self.current_window
        actions: list[tuple[Any, bool]] = []
        if state.response:
            tile = (
                self.pending['event'].get('pai', self.pending['reserved'][0])
                if self.pending is not None
                else self.last_discard['pai']
            )
            tid = _get_mjai_to_first_tid()[tile]
            if self.pending is None and state.source is not None:
                actions = [
                    (a, False)
                    for a in self.env.policy_claim_actions(self.viewer, state.source, tid)
                    if a.action_type != ActionType.RON
                ]
            ron = self._ron_available(self.viewer, tile, kan_kind=None if self.pending is None else self.pending['kind'])
            if ron is True:
                actions.append((NativeAction(ActionType.RON, tid, [], self.viewer), False))
            actions.append((NativeAction(ActionType.PASS, None, [], self.viewer), False))
        else:
            for action in self.env._get_legal_actions(self.viewer):
                if action.action_type == ActionType.RIICHI:
                    actions.extend((a, True) for a in self.env.policy_riichi_discards(self.viewer))
                else:
                    actions.append((action, False))

        dedup: dict[tuple[int, ...], Action] = {}
        for native, is_riichi in actions:
            act = self._normalize_native(native, riichi=is_riichi, source=state.source)
            suffix = self.codec._encode_action_suffix_tuple(act)
            dedup.setdefault(suffix, act)
            if (
                act.kind in ('A_DISCARD', 'A_RIICHI_DISCARD')
                and act.args[1] == Atom('TSUMOGIRI')
                and self.viewer not in self.accepted
                and self.env.hands[self.viewer].count(native.tile) > 1
            ):
                alt = Action(act.kind, (act.args[0], Atom('TEDASHI')))
                alt_suffix = self.codec._encode_action_suffix_tuple(alt)
                dedup.setdefault(alt_suffix, alt)

        return tuple(act for _, act in sorted(dedup.items(), key=lambda item: item[0]))

    def build_sequence_input(self, *, input_schema: str = CONTEXT_SCHEMA) -> PolicyContextInput | PolicySequenceInput:
        from riichienv.convert import tid_to_mjai

        assert self.round_initial is not None
        header = project_header(self.round_initial, self.viewer, self.options.mode)
        visible_history = [
            project_event(e, self.viewer, ankan_public=self.options.ankan_public)
            for e in self.events
            if e.kind in HISTORY_KINDS
        ]
        raw_hand = [tid_to_mjai(t) for t in self.env.hands[self.viewer]]
        melds_with_tiles = []
        for m in self.env.melds[self.viewer]:
            melds_with_tiles.append([tid_to_mjai(t) for t in m.tiles])
        melds = [
            dict(ref, tiles=mtiles)
            for ref, mtiles in zip(self.meld_refs[self.viewer], melds_with_tiles)
        ]
        hand_state = project_current_hand(raw_hand, melds, self.viewer)
        if input_schema == CONTEXT_SCHEMA:
            return PolicyContextInput(
                header=header,
                visible_history=visible_history,
                hand_state=hand_state,
                previous_rounds=tuple(self.previous_rounds),
            )
        return PolicySequenceInput(header=header, visible_history=visible_history, hand_state=hand_state)

    def build_decision_view(self, *, input_schema: str = CONTEXT_SCHEMA) -> DecisionView | None:
        legal_actions = self.enumerate_legal_actions()
        if not legal_actions or self.current_window is None:
            return None
        seq = self.build_sequence_input(input_schema=input_schema)
        moves = tuple(LegalMove(act, str(i)) for i, act in enumerate(legal_actions))
        key = DecisionKey(
            WindowKey(self._instance_id, self._game_id, self.round_id, self.current_window.window_id, self.revision),
            self.viewer,
        )
        return DecisionView(key, seq, moves, self.profile_digest, True)


def action_to_mjai(
    action: Action,
    *,
    seat: int,
    melds: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], tuple[str, bool] | None]:
    """Translate a canonical Action into an outbound MJAI dict (+ optional pending riichi discard)."""
    kind = action.kind
    args = action.args

    if kind == 'A_PASS':
        return {'type': 'none'}, None
    if kind == 'A_DISCARD':
        pai = args[0].name.removeprefix('TILE_')
        tsumogiri = args[1] == Atom('TSUMOGIRI')
        return {'type': 'dahai', 'actor': seat, 'pai': pai, 'tsumogiri': tsumogiri}, None
    if kind == 'A_RIICHI_DISCARD':
        pai = args[0].name.removeprefix('TILE_')
        tsumogiri = args[1] == Atom('TSUMOGIRI')
        return {'type': 'reach', 'actor': seat}, (pai, tsumogiri)
    if kind in ('A_CHI', 'A_PON', 'A_DAIMINKAN'):
        mjai_kind = kind.removeprefix('A_').lower()
        rel = args[0].name
        offset = {'SELF': 0, 'SHIMOCHA': 1, 'TOIMEN': 2, 'KAMICHA': 3}[rel]
        target = (seat + offset) % 4
        pai = args[1].name.removeprefix('TILE_')
        consumed = [a.name.removeprefix('TILE_') for a in args[2:]]
        return {
            'type': mjai_kind,
            'actor': seat,
            'target': target,
            'pai': pai,
            'consumed': consumed,
        }, None
    if kind == 'A_ANKAN':
        consumed = [a.name.removeprefix('TILE_') for a in args]
        return {'type': 'ankan', 'actor': seat, 'consumed': consumed}, None
    if kind == 'A_KAKAN':
        meld_id = int(args[0])
        pai = args[1].name.removeprefix('TILE_')
        consumed: list[str] = []
        if melds:
            match = next((m for m in melds if m.get('meld_id') == meld_id), None)
            if match and isinstance(match.get('tiles'), list):
                consumed = list(match['tiles'])
        if not consumed:
            consumed = [_base_tile(pai)] * 3
        return {'type': 'kakan', 'actor': seat, 'pai': pai, 'consumed': consumed}, None
    if kind == 'A_TSUMO_WIN':
        return {'type': 'hora', 'actor': seat, 'target': seat}, None
    if kind == 'A_RON':
        rel = args[0].name
        offset = {'SELF': 0, 'SHIMOCHA': 1, 'TOIMEN': 2, 'KAMICHA': 3}[rel]
        target = (seat + offset) % 4
        pai = args[1].name.removeprefix('TILE_')
        return {'type': 'hora', 'actor': seat, 'target': target, 'pai': pai}, None
    if kind == 'A_ABORT_KYUUSHU':
        return {'type': 'ryukyoku', 'actor': seat, 'reason': 'kyushu_kyuhai'}, None
    raise MahjongError('ACTION_UNREPRESENTABLE', f'无法映射到 MJAI 响应的动作: {kind}')


class MjaiServerSession:
    """Stateful single-game MJAI stdin/stdout session backed by a PolicyInference."""

    def __init__(
        self,
        policy: PolicyInference,
        *,
        mode: str = 'hanchan',
        protocol: str = 'mjai-can-act',
        seat: int | None = None,
        temperature: float = DEFAULT_INFERENCE_TEMPERATURE,
        top_p: float = DEFAULT_INFERENCE_TOP_P,
        seed: int = 20261204,
    ) -> None:
        if protocol not in _VALID_PROTOCOLS:
            raise MahjongError('CONFIG_INVALID', f'不支持的 MJAI 协议: {protocol!r}')
        self.temperature, self.top_p = validate_sampling_params(temperature, top_p, phase='inference')
        self.policy = policy
        self.protocol = protocol
        self.mode = mode
        self._explicit_seat = seat
        self.tracker = ViewerMjaiTracker(viewer=0 if seat is None else int(seat), mode=mode)
        self.prefix_cache = PrefixCache()
        import torch

        self.generator = torch.Generator(device='cpu').manual_seed(int(seed))
        self._pending_riichi_discard: tuple[str, bool] | None = None

    def _should_act_standard(self, ev: dict[str, Any]) -> bool:
        kind = ev.get('type')
        seat = self.tracker.viewer
        if self._pending_rinshan_guard(ev):
            return True
        if kind in ('tsumo', 'chi', 'pon', 'reach') and ev.get('actor') == seat:
            return True
        if kind in ('dahai', 'ankan', 'kakan') and ev.get('actor') != seat:
            return True
        return False

    def _pending_rinshan_guard(self, ev: dict[str, Any]) -> bool:
        return bool(self._pending_riichi_discard is not None and ev.get('type') == 'reach' and ev.get('actor') == self.tracker.viewer)

    def handle_event(self, raw_event: dict[str, Any]) -> dict[str, Any] | None:
        """Process one MJAI event and return an outbound MJAI dict or None."""
        if not isinstance(raw_event, dict) or not isinstance(raw_event.get('type'), str):
            raise MahjongError('CONTRACT_MISMATCH', f'MJAI 输入事件缺少有效 type 字段: {raw_event!r}')

        ev = _normalize_event(raw_event)
        kind = ev['type']
        if kind == 'start_game' and self._explicit_seat is not None:
            ev['id'] = int(self._explicit_seat)

        self.tracker.observe(ev)
        seat = self.tracker.viewer

        # Determine whether a reply is expected on stdout.
        if self.protocol == 'mjai-can-act':
            expect_reply = bool(raw_event.get('can_act', False))
            if not expect_reply:
                return None
        else:
            if not self._should_act_standard(ev):
                return {'type': 'none'}

        # Step 2 of two-step riichi handshake (`reach` echoed back with discard prompt).
        if self._pending_riichi_discard is not None and kind == 'reach' and ev.get('actor') == seat:
            pai, tsumogiri = self._pending_riichi_discard
            self._pending_riichi_discard = None
            return {'type': 'dahai', 'actor': seat, 'pai': pai, 'tsumogiri': tsumogiri}

        view = self.tracker.build_decision_view(input_schema=self.policy.input_schema)
        if view is None:
            return {'type': 'none'}

        if len(view.legal_moves) == 1:
            chosen_action = view.legal_moves[0].action
        else:
            req = self.policy.prepare(view)
            options = DecodeOptions(
                strategy='greedy' if self.temperature == 0.0 else 'categorical',
                temperature=self.temperature,
                top_p=self.top_p,
            )
            gen = self.policy.generate(
                req,
                options=options,
                generator=self.generator,
                prefix_cache=self.prefix_cache,
            )
            chosen_action = view.legal_moves[gen.candidate_index].action

        if self.tracker.current_window is not None and self.tracker.current_window.response:
            self.tracker.record_response_choice(chosen_action.kind)

        from riichienv.convert import tid_to_mjai
        melds = [
            dict(ref, tiles=[tid_to_mjai(t) for t in m.tiles])
            for ref, m in zip(self.tracker.meld_refs[seat], self.tracker.env.melds[seat])
        ]
        response, pending_riichi = action_to_mjai(chosen_action, seat=seat, melds=melds)
        if pending_riichi is not None:
            self._pending_riichi_discard = pending_riichi
        return response


def _load_serve_policy(model_spec: str, *, device: str) -> PolicyInference:
    if model_spec.startswith(('weights:', 'checkpoint:', 'actor:')):
        kind, path = model_spec.split(':', 1)
        if not path:
            raise MahjongError('CONFIG_INVALID', '模型路径不能为空')
        return load_model_policy(Path(path).resolve(), kind=kind, device=device)
    raise MahjongError('CONFIG_INVALID', '模型格式须为 weights:<文件>、checkpoint:<目录> 或 actor:<目录>')


def serve_mjai_stream(
    policy: PolicyInference,
    stdin: IO[str],
    stdout: IO[str],
    *,
    mode: str = 'hanchan',
    protocol: str = 'mjai-can-act',
    seat: int | None = None,
    temperature: float = DEFAULT_INFERENCE_TEMPERATURE,
    top_p: float = DEFAULT_INFERENCE_TOP_P,
    seed: int = 20261204,
    cancel: Any = None,
) -> int:
    """Run line-delimited JSON stdin/stdout loop until EOF or `end_game`."""
    session = MjaiServerSession(
        policy,
        mode=mode,
        protocol=protocol,
        seat=seat,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    for raw_line in stdin:
        if cancel is not None and cancel():
            break
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError as exc:
            raise MahjongError('CONTRACT_MISMATCH', f'无效的 MJAI JSON 输入行: {exc}') from exc
        reply = session.handle_event(event)
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False, separators=(',', ':')) + '\n')
            stdout.flush()
        if isinstance(event, dict) and event.get('type') == 'end_game':
            break
    return 0


def serve_mjai_cli(options: Any, *, cancel: Any = None) -> int:
    device = options.device
    if device == 'auto':
        import torch

        device = 'cuda:0' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'cpu'
    policy = _load_serve_policy(options.model, device=device)
    return serve_mjai_stream(
        policy,
        sys.stdin,
        sys.stdout,
        mode=options.mode,
        protocol=options.protocol,
        seat=options.seat,
        temperature=options.temperature,
        top_p=options.top_p,
        seed=options.seed,
        cancel=cancel,
    )
