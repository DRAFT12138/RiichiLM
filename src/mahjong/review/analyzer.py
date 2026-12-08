"""Policy probability/entropy diagnostics and multi-model review comparison."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any

import torch

from mahjong.contracts import MahjongError
from mahjong.inference.distribution import evaluate_legal_distribution
from mahjong.inference.policy import PolicyInference
from mahjong.inference.prefix_cache import PrefixCache
_MELD_ACTION_KINDS = frozenset(('A_CHI', 'A_PON', 'A_DAIMINKAN', 'A_ANKAN', 'A_KAKAN'))
_RIICHI_EVENT_KINDS = frozenset(('EV_RIICHI_DECLARE', 'EV_RIICHI_ACCEPT', 'E_RIICHI_DECLARE', 'E_RIICHI_ACCEPT'))


@dataclass(frozen=True)
class KeyDecisionConfig:
    min_entropy: float = 0.8
    min_normalized_entropy: float = 0.5
    trigger_on_riichi: bool = True
    trigger_on_meld: bool = True
    trigger_on_defense: bool = True


@dataclass(frozen=True)
class KeyDecisionScore:
    is_key: bool
    entropy: float
    normalized_entropy: float
    num_legal: int
    reasons: tuple[str, ...]


def _normalize_action_probs(action_probs: torch.Tensor | Sequence[float], expected_len: int) -> list[float]:
    raw = (
        [float(x) for x in action_probs.detach().cpu().to(dtype=torch.float64).tolist()]
        if isinstance(action_probs, torch.Tensor)
        else [float(x) for x in action_probs]
    )
    if len(raw) != expected_len:
        raise MahjongError('CONTRACT_MISMATCH', f'action_probs length {len(raw)} mismatches legal move count {expected_len}')
    total = math.fsum(raw)
    if not math.isfinite(total) or total <= 0.0:
        raise MahjongError('CONTRACT_MISMATCH', 'action_probs must sum to a positive finite value')
    return [p / total for p in raw]


def score_decision_keyness(
    view: DecisionView,
    action_probs: torch.Tensor | Sequence[float] | None = None,
    *,
    config: KeyDecisionConfig = KeyDecisionConfig(),
) -> KeyDecisionScore:
    k = len(view.legal_moves)
    probs = _normalize_action_probs(action_probs, k) if action_probs is not None else None
    if k <= 1:
        return KeyDecisionScore(is_key=False, entropy=0.0, normalized_entropy=0.0, num_legal=k, reasons=())
    log_k = math.log(float(k))
    if probs is None:
        entropy, normalized_entropy = log_k, 1.0
    else:
        entropy = max(0.0, float(-math.fsum(p * math.log(p) for p in probs if p > 0.0)))
        normalized_entropy = min(1.0, max(0.0, entropy / log_k)) if log_k > 0.0 else 0.0
    reasons: list[str] = []
    if (config.min_entropy > 0.0 and entropy >= config.min_entropy) or (
        config.min_normalized_entropy > 0.0 and normalized_entropy >= config.min_normalized_entropy
    ) or (config.min_entropy == 0.0 and config.min_normalized_entropy == 0.0):
        reasons.append('high_entropy')
    if config.trigger_on_riichi and any(m.action.kind == 'A_RIICHI_DISCARD' for m in view.legal_moves):
        reasons.append('riichi_choice')
    if config.trigger_on_meld and any(m.action.kind in _MELD_ACTION_KINDS for m in view.legal_moves):
        reasons.append('meld_choice')
    if config.trigger_on_defense and any(
        event.kind in _RIICHI_EVENT_KINDS and len(event.payload) >= 1 and event.payload[0] != Atom('SELF')
        for event in view.sequence.visible_history
    ):
        reasons.append('defense_vs_riichi')
    return KeyDecisionScore(
        is_key=bool(reasons),
        entropy=entropy,
        normalized_entropy=normalized_entropy,
        num_legal=k,
        reasons=tuple(reasons),
    )
from mahjong.tokenizer import Action, Atom
from .replay import ReplayedDecision, ReplayedGame

_TILE_LABELS = {
    'E': '东',
    'S': '南',
    'W': '西',
    'N': '北',
    'P': '白',
    'F': '发',
    'C': '中',
}
_SEAT_REL_LABELS = {
    'SELF': '自家',
    'SHIMOCHA': '下家',
    'TOIMEN': '对家',
    'KAMICHA': '上家',
}


def _tile_label(atom: Any) -> str:
    name = atom.name if isinstance(atom, Atom) else str(atom)
    raw = name.removeprefix('TILE_')
    return _TILE_LABELS.get(raw, raw)


def _arg_plain(arg: Any) -> Any:
    return arg.name if isinstance(arg, Atom) else arg


def format_action_label(action: Action) -> str:
    """Format a canonical Action into a concise readable label."""
    kind = action.kind
    args = action.args
    if kind == 'A_DISCARD':
        suffix = '摸切' if len(args) > 1 and args[1] == Atom('TSUMOGIRI') else '手切'
        return f'打 {_tile_label(args[0])} ({suffix})'
    if kind == 'A_RIICHI_DISCARD':
        suffix = '摸切' if len(args) > 1 and args[1] == Atom('TSUMOGIRI') else '手切'
        return f'立直打 {_tile_label(args[0])} ({suffix})'
    if kind == 'A_PASS':
        return '跳过'
    if kind == 'A_TSUMO_WIN':
        return '自摸和牌'
    if kind == 'A_ABORT_KYUUSHU':
        return '九种九牌流局'
    if kind == 'A_RON':
        rel = _SEAT_REL_LABELS.get(args[0].name, args[0].name)
        return f'荣和 {rel} {_tile_label(args[1])}'
    if kind in ('A_CHI', 'A_PON', 'A_DAIMINKAN'):
        verb = {'A_CHI': '吃', 'A_PON': '碰', 'A_DAIMINKAN': '大明杠'}[kind]
        tiles = ''.join(_tile_label(a) for a in args[2:])
        return f'{verb} {_tile_label(args[1])} ({tiles})'
    if kind == 'A_ANKAN':
        return f'暗杠 {_tile_label(args[0])}'
    if kind == 'A_KAKAN':
        return f'加杠 {_tile_label(args[1])}'
    return kind


@dataclass(frozen=True)
class ReviewOptions:
    seats: tuple[int, ...] = (0, 1, 2, 3)
    top_k: int = 5
    include_forced: bool = False
    key_config: KeyDecisionConfig = KeyDecisionConfig()


def _classify_deviation(actual_rank: int, prob_ratio: float, best_prob: float) -> str:
    if actual_rank == 1:
        return 'match'
    if prob_ratio < 0.2 and best_prob >= 0.4:
        return 'mistake'
    if prob_ratio < 0.5 and best_prob >= 0.25:
        return 'notable'
    return 'minor'


def total_variation_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Exact L1/2 total variation distance in [0, 1] between two discrete distributions."""
    if len(p) != len(q):
        raise MahjongError('CONTRACT_MISMATCH', f'分布维度不一致: {len(p)} != {len(q)}')
    tv = 0.5 * sum(abs(float(a) - float(b)) for a, b in zip(p, q))
    return max(0.0, min(1.0, float(tv)))


def jensen_shannon_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Symmetric natural-log Jensen-Shannon divergence in [0, ln 2] between two distributions."""
    if len(p) != len(q):
        raise MahjongError('CONTRACT_MISMATCH', f'分布维度不一致: {len(p)} != {len(q)}')
    js = 0.0
    for a_raw, b_raw in zip(p, q):
        a = max(0.0, float(a_raw))
        b = max(0.0, float(b_raw))
        m = 0.5 * (a + b)
        if m <= 0.0:
            continue
        if a > 0.0:
            js += 0.5 * a * math.log(a / m)
        if b > 0.0:
            js += 0.5 * b * math.log(b / m)
    return max(0.0, float(js))


def select_review_decisions(replayed: ReplayedGame, options: ReviewOptions) -> list[ReplayedDecision]:
    seat_set = set(options.seats)
    return [
        d
        for d in replayed.decisions
        if d.viewer in seat_set and (options.include_forced or len(d.view.legal_moves) > 1)
    ]


def evaluate_selected_decisions(
    replayed: ReplayedGame,
    policy: PolicyInference,
    selected: Sequence[ReplayedDecision],
    *,
    options: ReviewOptions = ReviewOptions(),
    progress_cb: Callable[[int, int], None] | None = None,
    progress_offset: int = 0,
    progress_total: int | None = None,
    cancel: Callable[[], bool] | None = None,
) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """Evaluate one policy across pre-selected ReplayedDecisions, returning entries & full prob vectors."""
    seat_set = set(options.seats)
    total = len(selected) if progress_total is None else progress_total
    if progress_cb is not None and progress_offset == 0:
        progress_cb(0, total)

    caches = {s: PrefixCache() for s in seat_set}
    analyzed_decisions: list[dict[str, Any]] = []
    prob_vectors: list[list[float]] = []

    for idx, dec in enumerate(selected):
        if cancel is not None and cancel():
            raise MahjongError('CANCELLED', '复盘分析已取消')
        req = policy.prepare(dec.view)
        dist = evaluate_legal_distribution(
            policy,
            req,
            prefix_cache=caches.setdefault(dec.viewer, PrefixCache()),
            cancel=cancel,
        )
        probs = [float(x) for x in dist.probs.tolist()]
        logprobs = [float(x) for x in dist.action_logprobs]
        prob_vectors.append(probs)
        k = len(dec.view.legal_moves)

        ranked_indices = sorted(range(k), key=lambda i: (-probs[i], i))
        rank_of_idx = {cand_i: rank_1 for rank_1, cand_i in enumerate(ranked_indices, 1)}

        top_k_entries: list[dict[str, Any]] = []
        for rank_1, cand_i in enumerate(ranked_indices[: max(1, options.top_k)], 1):
            act = dec.view.legal_moves[cand_i].action
            top_k_entries.append(
                dict(
                    rank=rank_1,
                    action=dict(kind=act.kind, args=[_arg_plain(a) for a in act.args]),
                    label=format_action_label(act),
                    prob=float(probs[cand_i]),
                    logprob=float(logprobs[cand_i]),
                    is_actual=cand_i == dec.actual_index,
                )
            )

        actual_i = dec.actual_index
        actual_rank = rank_of_idx[actual_i]
        actual_prob = float(probs[actual_i])
        actual_lp = float(logprobs[actual_i])
        best_i = ranked_indices[0]
        best_prob = float(probs[best_i])
        best_lp = float(logprobs[best_i])
        prob_ratio = actual_prob / best_prob if best_prob > 0.0 else 1.0
        nll = -math.log(max(actual_prob, 1e-12))
        nll_gap = max(0.0, best_lp - actual_lp)
        severity = _classify_deviation(actual_rank, prob_ratio, best_prob)

        key_score = score_decision_keyness(dec.view, dist.probs, config=options.key_config)
        analyzed_decisions.append(
            dict(
                decision_index=dec.decision_index,
                round_id=dec.round_id,
                round_label=dec.round_label,
                step_in_round=dec.step_in_round,
                viewer=dec.viewer,
                slot=dec.slot,
                num_legal=k,
                entropy=float(dist.entropy),
                normalized_entropy=float(dist.normalized_entropy),
                is_key_decision=bool(key_score.is_key),
                key_reasons=list(key_score.reasons),
                actual=dict(
                    action=dict(kind=dec.actual_action.kind, args=[_arg_plain(a) for a in dec.actual_action.args]),
                    label=format_action_label(dec.actual_action),
                    mjai_type=dec.actual_mjai_type,
                    rank=actual_rank,
                    prob=actual_prob,
                    logprob=actual_lp,
                    best_prob=best_prob,
                    prob_ratio=float(prob_ratio),
                    nll=float(nll),
                    nll_gap=float(nll_gap),
                    severity=severity,
                ),
                top_k=top_k_entries,
                table_snapshot=dec.table_snapshot,
            )
        )
        if progress_cb is not None:
            progress_cb(progress_offset + idx + 1, total)

    return analyzed_decisions, prob_vectors


def assemble_review_report(
    replayed: ReplayedGame,
    analyzed_decisions: list[dict[str, Any]],
    *,
    options: ReviewOptions = ReviewOptions(),
) -> dict[str, Any]:
    seat_set = set(options.seats)
    per_seat_summary: dict[str, dict[str, Any]] = {}
    for seat_idx in sorted(seat_set):
        s_decs = [d for d in analyzed_decisions if d['viewer'] == seat_idx]
        cnt = len(s_decs)
        wins = sum(1 for rs in replayed.round_summaries if seat_idx in rs.winners)
        deal_ins = sum(1 for rs in replayed.round_summaries if rs.loser == seat_idx)
        riichis = sum(1 for rs in replayed.round_summaries if seat_idx in rs.riichi_actors)
        melds = sum(1 for rs in replayed.round_summaries if seat_idx in rs.meld_actors)
        per_seat_summary[str(seat_idx)] = dict(
            seat=seat_idx,
            decisions_analyzed=cnt,
            top1_agreement=(sum(1 for d in s_decs if d['actual']['rank'] == 1) / cnt) if cnt else None,
            top3_agreement=(sum(1 for d in s_decs if d['actual']['rank'] <= 3) / cnt) if cnt else None,
            mean_nll=(sum(d['actual']['nll'] for d in s_decs) / cnt) if cnt else None,
            mean_entropy=(sum(d['entropy'] for d in s_decs) / cnt) if cnt else None,
            key_decision_count=sum(1 for d in s_decs if d['is_key_decision']),
            mistake_count=sum(1 for d in s_decs if d['actual']['severity'] == 'mistake'),
            notable_count=sum(1 for d in s_decs if d['actual']['severity'] == 'notable'),
            final_score=replayed.final_scores[seat_idx],
            final_rank=replayed.final_ranks[seat_idx],
            wins=wins,
            deal_ins=deal_ins,
            riichi_rounds=riichis,
            meld_rounds=melds,
        )

    total_n = len(analyzed_decisions)
    overall_summary = dict(
        decisions_analyzed=total_n,
        top1_agreement=(sum(1 for d in analyzed_decisions if d['actual']['rank'] == 1) / total_n) if total_n else None,
        top3_agreement=(sum(1 for d in analyzed_decisions if d['actual']['rank'] <= 3) / total_n) if total_n else None,
        mean_nll=(sum(d['actual']['nll'] for d in analyzed_decisions) / total_n) if total_n else None,
        mean_entropy=(sum(d['entropy'] for d in analyzed_decisions) / total_n) if total_n else None,
        key_decision_count=sum(1 for d in analyzed_decisions if d['is_key_decision']),
        mistake_count=sum(1 for d in analyzed_decisions if d['actual']['severity'] == 'mistake'),
        notable_count=sum(1 for d in analyzed_decisions if d['actual']['severity'] == 'notable'),
    )

    return dict(
        schema='mahjong-review/1',
        mode=replayed.mode,
        seats=list(sorted(seat_set)),
        total_rounds=len(replayed.round_summaries),
        final_scores=list(replayed.final_scores),
        final_ranks=list(replayed.final_ranks),
        overall_summary=overall_summary,
        seat_summaries=per_seat_summary,
        decisions=analyzed_decisions,
    )


def analyze_mjai_game(
    replayed: ReplayedGame,
    policy: PolicyInference,
    *,
    options: ReviewOptions = ReviewOptions(),
    progress_cb: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Evaluate exact policy distributions across a replayed game."""
    selected = select_review_decisions(replayed, options)
    analyzed_decisions, _ = evaluate_selected_decisions(
        replayed,
        policy,
        selected,
        options=options,
        progress_cb=progress_cb,
        cancel=cancel,
    )
    return assemble_review_report(replayed, analyzed_decisions, options=options)


def compare_review_reports(
    report_a: dict[str, Any],
    probs_a: Sequence[Sequence[float]],
    report_b: dict[str, Any],
    probs_b: Sequence[Sequence[float]],
    *,
    label_a: str = 'Model A',
    label_b: str = 'Model B',
) -> dict[str, Any]:
    """Attach exact side-by-side distribution divergence diagnostics to a Model A review report."""
    decs_a = report_a.get('decisions', [])
    decs_b = report_b.get('decisions', [])
    if len(decs_a) != len(decs_b) or len(probs_a) != len(decs_a) or len(probs_b) != len(decs_b):
        raise MahjongError('CONTRACT_MISMATCH', '对比复盘的决策序列长度不一致')

    merged = deepcopy(report_a)
    divergences: list[dict[str, Any]] = []
    tv_values: list[float] = []
    js_values: list[float] = []
    agree_count = 0

    for da, pa, db, pb in zip(merged['decisions'], probs_a, decs_b, probs_b):
        if da['decision_index'] != db['decision_index']:
            raise MahjongError('CONTRACT_MISMATCH', '对比复盘的决策索引未对齐')
        tv = total_variation_distance(pa, pb)
        js = jensen_shannon_divergence(pa, pb)
        top1_a = da['top_k'][0] if da['top_k'] else None
        top1_b = db['top_k'][0] if db['top_k'] else None
        top1_agree = (
            top1_a is not None
            and top1_b is not None
            and top1_a['action'] == top1_b['action']
        )
        if top1_agree:
            agree_count += 1
        tv_values.append(tv)
        js_values.append(js)
        top1_a_label = top1_a['label'] if top1_a is not None else '—'
        top1_b_label = top1_b['label'] if top1_b is not None else '—'

        da['comparison'] = dict(
            tv_distance=float(tv),
            js_divergence=float(js),
            top1_agree=bool(top1_agree),
            top1_a_label=top1_a_label,
            top1_b_label=top1_b_label,
            entropy_b=float(db['entropy']),
            normalized_entropy_b=float(db['normalized_entropy']),
            actual_b=deepcopy(db['actual']),
            top_k_b=deepcopy(db['top_k']),
        )
        divergences.append(
            dict(
                decision_index=da['decision_index'],
                round_label=da['round_label'],
                step_in_round=da['step_in_round'],
                viewer=da['viewer'],
                tv_distance=float(tv),
                js_divergence=float(js),
                top1_agree=bool(top1_agree),
                top1_a_label=top1_a_label,
                top1_b_label=top1_b_label,
                actual_label=da['actual']['label'],
            )
        )

    n = len(merged['decisions'])
    divergences.sort(key=lambda item: (-item['tv_distance'], -item['js_divergence'], item['decision_index']))
    merged['comparison_enabled'] = True
    merged['comparison_models'] = {
        'a': {'label': label_a},
        'b': {'label': label_b},
    }
    merged['comparison_summary'] = dict(
        decisions_compared=n,
        top1_agreement_ab=(agree_count / n) if n else None,
        top1_disagreement_count=n - agree_count,
        mean_tv_distance=(sum(tv_values) / n) if n else None,
        max_tv_distance=max(tv_values) if n else None,
        mean_js_divergence=(sum(js_values) / n) if n else None,
        model_a=deepcopy(report_a['overall_summary']),
        model_b=deepcopy(report_b['overall_summary']),
        top_divergences=divergences[:20],
    )
    return merged


def analyze_mjai_comparison(
    replayed: ReplayedGame,
    policy_a: PolicyInference,
    policy_b: PolicyInference,
    *,
    label_a: str = 'Model A',
    label_b: str = 'Model B',
    options: ReviewOptions = ReviewOptions(),
    progress_cb: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Evaluate two models across the exact same replayed decisions and compare full distributions."""
    selected = select_review_decisions(replayed, options)
    total_steps = 2 * len(selected)
    if progress_cb is not None:
        progress_cb(0, total_steps)
    decs_a, probs_a = evaluate_selected_decisions(
        replayed,
        policy_a,
        selected,
        options=options,
        progress_cb=progress_cb,
        progress_offset=0,
        progress_total=total_steps,
        cancel=cancel,
    )
    decs_b, probs_b = evaluate_selected_decisions(
        replayed,
        policy_b,
        selected,
        options=options,
        progress_cb=progress_cb,
        progress_offset=len(selected),
        progress_total=total_steps,
        cancel=cancel,
    )
    report_a = assemble_review_report(replayed, decs_a, options=options)
    report_b = assemble_review_report(replayed, decs_b, options=options)
    return compare_review_reports(
        report_a,
        probs_a,
        report_b,
        probs_b,
        label_a=label_a,
        label_b=label_b,
    )
