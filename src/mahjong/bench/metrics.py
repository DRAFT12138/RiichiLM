"""Distribution metrics, 6-axis style fingerprinting, MJAI match stats, and 4P ratings."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import random
from typing import Any

from mahjong.bench.tile_eval import (
    DiscardEfficiencyAnalysis,
    RiichiSafetyInfo,
    compute_shanten_from_34,
    tile_to_34,
)

__all__ = [
    'DistributionAccumulator',
    'STYLE_COUNTER_KEYS',
    'aggregate_style_stats',
    'bootstrap_plackett_luce',
    'compute_binary_prf',
    'extract_match_style_stats',
    'fit_bradley_terry_pairwise',
    'fit_plackett_luce',
    'paired_permutation_pvalue',
    'seed_group_bootstrap_ci',
]

_CALL_KINDS = frozenset(('A_CHI', 'A_PON', 'A_DAIMINKAN'))
_KAN_KINDS = frozenset(('A_ANKAN', 'A_KAKAN'))
_DEFAULT_UTILITY = (3.0, 1.0, -1.0, -3.0)

STYLE_COUNTER_KEYS = (
    'hands',
    'wins',
    'tsumo_wins',
    'ron_wins',
    'dama_wins',
    'win_points_sum',
    'win_turn_sum',
    'deal_ins',
    'deal_in_points_sum',
    'non_riichi_closed_deal_ins',
    'riichi_hands',
    'riichi_wins',
    'riichi_deal_ins',
    'riichi_turn_sum',
    'meld_hands',
    'meld_wins',
    'meld_deal_ins',
    'ryukyoku_hands',
    'tenpai_at_ryukyoku',
)

_CONTEXT_BUCKET_KEYS = ('hands', 'wins', 'deal_ins', 'riichi_hands', 'meld_hands')


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return float(num) / float(den)


def compute_binary_prf(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    total = tp + fp + fn + tn
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        'windows': total,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'expert_positive_rate': _safe_div(tp + fn, total),
        'model_top1_positive_rate': _safe_div(tp + fp, total),
    }


@dataclass
class _CoreStats:
    count: int = 0
    top1_hits: int = 0
    top2_hits: int = 0
    top3_hits: int = 0
    target_prob_sum: float = 0.0
    nll_sum: float = 0.0
    entropy_sum: float = 0.0
    norm_entropy_sum: float = 0.0
    brier_sum: float = 0.0
    ece_bins: int = 15
    bin_counts: list[int] = field(default_factory=lambda: [0] * 15)
    bin_conf_sum: list[float] = field(default_factory=lambda: [0.0] * 15)
    bin_acc_sum: list[float] = field(default_factory=lambda: [0.0] * 15)

    def add(
        self,
        *,
        probs: Sequence[float],
        target_indices: Sequence[int],
        entropy: float,
        normalized_entropy: float,
    ) -> tuple[int, float, float, bool]:
        k = len(probs)
        target_set = set(target_indices)
        ranked = sorted(range(k), key=lambda i: probs[i], reverse=True)
        top1_idx = ranked[0]
        top1_hit = top1_idx in target_set
        top2_hit = any(idx in target_set for idx in ranked[:2])
        top3_hit = any(idx in target_set for idx in ranked[:3])

        target_prob = min(1.0, max(0.0, float(math.fsum(probs[i] for i in target_set))))
        nll = -math.log(max(target_prob, 1e-12))
        brier = 0.0
        n_tgt = max(1, len(target_set))
        for i, p in enumerate(probs):
            y = (1.0 / n_tgt) if i in target_set else 0.0
            diff = float(p) - y
            brier += diff * diff

        conf = min(1.0, max(0.0, float(probs[top1_idx])))
        bin_idx = min(self.ece_bins - 1, int(conf * self.ece_bins))

        self.count += 1
        self.top1_hits += int(top1_hit)
        self.top2_hits += int(top2_hit)
        self.top3_hits += int(top3_hit)
        self.target_prob_sum += target_prob
        self.nll_sum += nll
        self.entropy_sum += float(entropy)
        self.norm_entropy_sum += float(normalized_entropy)
        self.brier_sum += brier
        self.bin_counts[bin_idx] += 1
        self.bin_conf_sum[bin_idx] += conf
        self.bin_acc_sum[bin_idx] += 1.0 if top1_hit else 0.0
        return top1_idx, target_prob, nll, top1_hit

    def summary(self, *, include_bins: bool = False) -> dict[str, Any]:
        n = self.count
        if n == 0:
            base: dict[str, Any] = {
                'decisions': 0,
                'top1': None,
                'top2': None,
                'top3': None,
                'mean_target_prob': None,
                'nll': None,
                'perplexity': None,
                'mean_entropy': None,
                'mean_normalized_entropy': None,
                'brier': None,
                'ece': None,
            }
            if include_bins:
                base['calibration_bins'] = []
            return base
        inv = 1.0 / float(n)
        nll = self.nll_sum * inv
        ece = 0.0
        bins_out: list[dict[str, Any]] = []
        for b in range(self.ece_bins):
            cnt = self.bin_counts[b]
            if cnt > 0:
                mean_c = self.bin_conf_sum[b] / cnt
                mean_a = self.bin_acc_sum[b] / cnt
                ece += (cnt * inv) * abs(mean_a - mean_c)
            else:
                mean_c = None
                mean_a = None
            if include_bins:
                bins_out.append({
                    'bin': b,
                    'low': b / self.ece_bins,
                    'high': (b + 1) / self.ece_bins,
                    'count': cnt,
                    'mean_confidence': mean_c,
                    'accuracy': mean_a,
                })
        out: dict[str, Any] = {
            'decisions': n,
            'top1': self.top1_hits * inv,
            'top2': self.top2_hits * inv,
            'top3': self.top3_hits * inv,
            'mean_target_prob': self.target_prob_sum * inv,
            'nll': nll,
            'perplexity': math.exp(min(50.0, nll)),
            'mean_entropy': self.entropy_sum * inv,
            'mean_normalized_entropy': self.norm_entropy_sum * inv,
            'brier': self.brier_sum * inv,
            'ece': ece,
        }
        if include_bins:
            out['calibration_bins'] = bins_out
        return out


@dataclass
class _EfficiencyBucket:
    decisions: int = 0
    max_ukeire_hits: int = 0
    min_shanten_hits: int = 0
    ukeire_loss_sum: float = 0.0
    expected_ukeire_loss_sum: float = 0.0
    tenpai_opportunities: int = 0
    missed_tenpai: int = 0

    def add(
        self,
        *,
        analysis: DiscardEfficiencyAnalysis,
        candidate_tile34: Sequence[int | None],
        probs: Sequence[float],
        top1_idx: int,
    ) -> None:
        t_top1 = candidate_tile34[top1_idx]
        if t_top1 is None or t_top1 not in analysis.per_discard:
            return
        sh_top1, uk_top1 = analysis.per_discard[t_top1]
        is_min_shanten = sh_top1 == analysis.best_shanten
        is_optimal = t_top1 in analysis.optimal_discards

        # Ukeire loss is measured directly on best-shanten scale; when shanten regresses,
        # count full best_ukeire as lost (or record regression separately + cap loss cleanly).
        top1_loss = float(max(0, analysis.best_ukeire - uk_top1)) if is_min_shanten else float(analysis.best_ukeire)

        discard_prob_sum = 0.0
        exp_loss = 0.0
        for p, t34 in zip(probs, candidate_tile34):
            if t34 is None or t34 not in analysis.per_discard:
                continue
            sh, uk = analysis.per_discard[t34]
            loss = float(max(0, analysis.best_ukeire - uk)) if sh == analysis.best_shanten else float(analysis.best_ukeire)
            exp_loss += float(p) * loss
            discard_prob_sum += float(p)
        if discard_prob_sum > 1e-9:
            exp_loss /= discard_prob_sum

        self.decisions += 1
        self.max_ukeire_hits += int(is_optimal)
        self.min_shanten_hits += int(is_min_shanten)
        self.ukeire_loss_sum += top1_loss
        self.expected_ukeire_loss_sum += exp_loss
        if analysis.can_tenpai:
            self.tenpai_opportunities += 1
            if sh_top1 > 0:
                self.missed_tenpai += 1

    def summary(self) -> dict[str, Any]:
        n = self.decisions
        if n == 0:
            return {
                'decisions': 0,
                'max_ukeire_rate': None,
                'min_shanten_rate': None,
                'shanten_regression_rate': None,
                'mean_ukeire_loss': None,
                'expected_ukeire_loss': None,
                'tenpai_opportunities': 0,
                'missed_tenpai': 0,
                'missed_tenpai_rate': None,
            }
        inv = 1.0 / float(n)
        min_sh_rate = self.min_shanten_hits * inv
        return {
            'decisions': n,
            'max_ukeire_rate': self.max_ukeire_hits * inv,
            'min_shanten_rate': min_sh_rate,
            'shanten_regression_rate': 1.0 - min_sh_rate,
            'mean_ukeire_loss': self.ukeire_loss_sum * inv,
            'expected_ukeire_loss': self.expected_ukeire_loss_sum * inv,
            'tenpai_opportunities': self.tenpai_opportunities,
            'missed_tenpai': self.missed_tenpai,
            'missed_tenpai_rate': _safe_div(self.missed_tenpai, self.tenpai_opportunities),
        }


class DistributionAccumulator:
    """Collect exact legal distribution, 6 tactical scenarios, efficiency, and 6-axis style fingerprint."""

    def __init__(self) -> None:
        self.overall = _CoreStats()
        self.non_forced = _CoreStats()
        self.by_action_kind: dict[str, _CoreStats] = {}
        self.by_group: dict[str, _CoreStats] = {}

        # Tactical sub-benchmarks
        self.free_discard = _CoreStats()
        self.riichi_core = _CoreStats()
        self.call_core = _CoreStats()
        self.defense_core = _CoreStats()
        self.orasu_core = _CoreStats()
        self.key_core = _CoreStats()

        # Riichi & Call decision binary stats + probability sums
        self._riichi_prf = [0, 0, 0, 0]  # tp, fp, fn, tn
        self._riichi_exp_prob_sum = 0.0
        self._call_prf = [0, 0, 0, 0]
        self._call_exp_prob_sum = 0.0

        # Defense against opponent riichi when holding joint Genbutsu
        self._def_gen_windows = 0
        self._def_gen_expert_hits = 0
        self._def_gen_model_top1_hits = 0
        self._def_gen_model_prob_sum = 0.0

        # Orasu extra style
        self._orasu_riichi_windows = 0
        self._orasu_riichi_expert = 0
        self._orasu_riichi_prob_sum = 0.0
        self._orasu_call_windows = 0
        self._orasu_call_expert = 0
        self._orasu_call_prob_sum = 0.0

        # Discard tedashi vs tsumogiri ratio (non-forced discards with both options or choice)
        self._discard_tedashi_windows = 0
        self._discard_tedashi_expert = 0
        self._discard_tedashi_prob_sum = 0.0

        # Efficiency overall + by best_shanten ('0', '1', '2', '3+')
        self.efficiency_overall = _EfficiencyBucket()
        self.efficiency_by_shanten: dict[str, _EfficiencyBucket] = {
            '0': _EfficiencyBucket(),
            '1': _EfficiencyBucket(),
            '2': _EfficiencyBucket(),
            '3+': _EfficiencyBucket(),
        }

    def add_decision(
        self,
        *,
        probs: Sequence[float],
        target_indices: Sequence[int],
        candidate_kinds: Sequence[str],
        candidate_tile34: Sequence[int | None] | None = None,
        candidate_is_tedashi: Sequence[bool | None] | None = None,
        entropy: float = 0.0,
        normalized_entropy: float = 0.0,
        group_key: str | None = None,
        is_orasu: bool = False,
        safety: RiichiSafetyInfo | None = None,
        efficiency: DiscardEfficiencyAnalysis | None = None,
    ) -> dict[str, Any]:
        k = len(probs)
        if k == 0 or not target_indices:
            raise ValueError('Decision must have non-empty candidates and target_indices')
        top1_idx, target_prob, nll, top1_hit = self.overall.add(
            probs=probs,
            target_indices=target_indices,
            entropy=entropy,
            normalized_entropy=normalized_entropy,
        )
        if k > 1:
            self.non_forced.add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )

        primary_target = target_indices[0]
        expert_kind = candidate_kinds[primary_target]
        self.by_action_kind.setdefault(expert_kind, _CoreStats()).add(
            probs=probs,
            target_indices=target_indices,
            entropy=entropy,
            normalized_entropy=normalized_entropy,
        )
        if group_key is not None:
            self.by_group.setdefault(group_key, _CoreStats()).add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )

        has_riichi = any(ck == 'A_RIICHI_DISCARD' for ck in candidate_kinds)
        has_call = any(ck in _CALL_KINDS for ck in candidate_kinds)
        has_pass = any(ck == 'A_PASS' for ck in candidate_kinds)
        opp_riichi_active = bool(safety is not None and safety.riichi_opponents and not safety.viewer_riichi)
        is_discard_window = all(ck in ('A_DISCARD', 'A_RIICHI_DISCARD') for ck in candidate_kinds)

        # Scenario 1: Free discard (non-forced discard with no active opponent riichi)
        if is_discard_window and k > 1 and not opp_riichi_active:
            self.free_discard.add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )

        # Scenario 2: Riichi judgment
        if has_riichi and k > 1:
            self.riichi_core.add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )
            exp_pos = expert_kind == 'A_RIICHI_DISCARD'
            mod_pos = candidate_kinds[top1_idx] == 'A_RIICHI_DISCARD'
            self._riichi_prf[0 if (exp_pos and mod_pos) else 1 if (not exp_pos and mod_pos) else 2 if exp_pos else 3] += 1
            riichi_prob = math.fsum(probs[i] for i, ck in enumerate(candidate_kinds) if ck == 'A_RIICHI_DISCARD')
            self._riichi_exp_prob_sum += riichi_prob
            if is_orasu:
                self._orasu_riichi_windows += 1
                self._orasu_riichi_expert += int(exp_pos)
                self._orasu_riichi_prob_sum += riichi_prob

        # Scenario 3: Call judgment (chi / pon / daiminkan vs pass)
        if has_call and has_pass and k > 1:
            self.call_core.add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )
            exp_pos = expert_kind in _CALL_KINDS
            mod_pos = candidate_kinds[top1_idx] in _CALL_KINDS
            self._call_prf[0 if (exp_pos and mod_pos) else 1 if (not exp_pos and mod_pos) else 2 if exp_pos else 3] += 1
            call_prob = math.fsum(probs[i] for i, ck in enumerate(candidate_kinds) if ck in _CALL_KINDS)
            self._call_exp_prob_sum += call_prob
            if is_orasu:
                self._orasu_call_windows += 1
                self._orasu_call_expert += int(exp_pos)
                self._orasu_call_prob_sum += call_prob

        # Scenario 4: Defense vs opponent riichi
        if opp_riichi_active and is_discard_window and k > 1:
            self.defense_core.add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )
            if candidate_tile34 is not None and safety is not None and safety.joint_genbutsu:
                has_gen_candidate = any(t is not None and t in safety.joint_genbutsu for t in candidate_tile34)
                if has_gen_candidate:
                    self._def_gen_windows += 1
                    exp_tile = candidate_tile34[primary_target]
                    top1_tile = candidate_tile34[top1_idx]
                    self._def_gen_expert_hits += int(exp_tile is not None and exp_tile in safety.joint_genbutsu)
                    self._def_gen_model_top1_hits += int(top1_tile is not None and top1_tile in safety.joint_genbutsu)
                    self._def_gen_model_prob_sum += math.fsum(
                        probs[i]
                        for i, t in enumerate(candidate_tile34)
                        if t is not None and t in safety.joint_genbutsu
                    )

        # Scenario 5: All-last / Orasu
        if is_orasu and k > 1:
            self.orasu_core.add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )

        # Scenario 6: High-entropy / tactical key decisions
        if k > 1 and (normalized_entropy >= 0.45 or has_riichi or (has_call and has_pass) or opp_riichi_active):
            self.key_core.add(
                probs=probs,
                target_indices=target_indices,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
            )

        # Tedashi ratio on discard windows
        if is_discard_window and k > 1 and candidate_is_tedashi is not None:
            has_t = any(flag is True for flag in candidate_is_tedashi)
            has_tsumo = any(flag is False for flag in candidate_is_tedashi)
            if has_t and has_tsumo:
                self._discard_tedashi_windows += 1
                self._discard_tedashi_expert += int(candidate_is_tedashi[primary_target] is True)
                self._discard_tedashi_prob_sum += math.fsum(
                    probs[i] for i, flag in enumerate(candidate_is_tedashi) if flag is True
                )

        # Pure rule-engine Tile Efficiency
        if efficiency is not None and candidate_tile34 is not None and k > 1:
            self.efficiency_overall.add(
                analysis=efficiency,
                candidate_tile34=candidate_tile34,
                probs=probs,
                top1_idx=top1_idx,
            )
            bucket_key = str(efficiency.best_shanten) if efficiency.best_shanten <= 2 else '3+'
            self.efficiency_by_shanten[bucket_key].add(
                analysis=efficiency,
                candidate_tile34=candidate_tile34,
                probs=probs,
                top1_idx=top1_idx,
            )

        return {
            'top1_idx': top1_idx,
            'target_prob': target_prob,
            'nll': nll,
            'top1_hit': top1_hit,
        }

    def style_fingerprint(self) -> dict[str, Any]:
        """Fixed-situation 6-axis objective behavioral fingerprint relative to human expert."""
        gen_exp = _safe_div(self._def_gen_expert_hits, self._def_gen_windows)
        gen_mod = _safe_div(self._def_gen_model_prob_sum, self._def_gen_windows)
        gen_top1 = _safe_div(self._def_gen_model_top1_hits, self._def_gen_windows)
        push_exp = (1.0 - gen_exp) if gen_exp is not None else None
        push_mod = (1.0 - gen_mod) if gen_mod is not None else None
        delta_push = (push_mod - push_exp) if (push_mod is not None and push_exp is not None) else None
        delta_gen = (gen_mod - gen_exp) if (gen_mod is not None and gen_exp is not None) else None

        call_prf = compute_binary_prf(*self._call_prf)
        call_exp = call_prf['expert_positive_rate']
        call_mod = _safe_div(self._call_exp_prob_sum, call_prf['windows'])
        delta_call = (call_mod - call_exp) if (call_mod is not None and call_exp is not None) else None

        riichi_prf = compute_binary_prf(*self._riichi_prf)
        riichi_exp = riichi_prf['expert_positive_rate']
        riichi_mod = _safe_div(self._riichi_exp_prob_sum, riichi_prf['windows'])
        delta_riichi = (riichi_mod - riichi_exp) if (riichi_mod is not None and riichi_exp is not None) else None

        eff = self.efficiency_overall.summary()
        non_forced = self.non_forced.summary()
        decisiveness = (
            (1.0 - non_forced['mean_normalized_entropy'])
            if non_forced['mean_normalized_entropy'] is not None
            else None
        )
        tedashi_exp = _safe_div(self._discard_tedashi_expert, self._discard_tedashi_windows)
        tedashi_mod = _safe_div(self._discard_tedashi_prob_sum, self._discard_tedashi_windows)

        tags: list[str] = []
        if delta_call is not None:
            if delta_call >= 0.04:
                tags.append('副露偏积极 (Call-Aggressive)')
            elif delta_call <= -0.04:
                tags.append('门清倾向 (Menzen-Oriented)')
        if delta_riichi is not None:
            if delta_riichi >= 0.04:
                tags.append('立直积极 (Riichi-Aggressive)')
            elif delta_riichi <= -0.04:
                tags.append('默听/谨慎立直 (Riichi-Conservative)')
        if delta_gen is not None:
            if delta_gen >= 0.04:
                tags.append('守备偏谨慎 (Defense-Cautious)')
            elif delta_gen <= -0.04:
                tags.append('对攻硬冲倾向 (Push-Heavy)')
        if eff['max_ukeire_rate'] is not None:
            if eff['max_ukeire_rate'] >= 0.85:
                tags.append('高牌效 (High-Efficiency)')
            elif eff['max_ukeire_rate'] < 0.70:
                tags.append('牌效待强化 (Efficiency-Weak)')
        if not tags:
            tags.append('均衡全能型 (Balanced vs Expert)')

        return {
            'aggression_push': {
                'windows': self._def_gen_windows,
                'model_push_rate': push_mod,
                'expert_push_rate': push_exp,
                'delta_vs_expert': delta_push,
            },
            'call_speed': {
                'windows': call_prf['windows'],
                'model_expected_call_rate': call_mod,
                'model_top1_call_rate': call_prf['model_top1_positive_rate'],
                'expert_call_rate': call_exp,
                'delta_vs_expert': delta_call,
                'f1': call_prf['f1'],
            },
            'riichi_tendency': {
                'windows': riichi_prf['windows'],
                'model_expected_riichi_rate': riichi_mod,
                'model_top1_riichi_rate': riichi_prf['model_top1_positive_rate'],
                'expert_riichi_rate': riichi_exp,
                'delta_vs_expert': delta_riichi,
                'f1': riichi_prf['f1'],
            },
            'tile_efficiency': eff,
            'defense_caution': {
                'windows': self._def_gen_windows,
                'model_expected_genbutsu_rate': gen_mod,
                'model_top1_genbutsu_rate': gen_top1,
                'expert_genbutsu_rate': gen_exp,
                'delta_vs_expert': delta_gen,
            },
            'decisiveness': {
                'non_forced_decisions': non_forced['decisions'],
                'decisiveness_index': decisiveness,
                'mean_entropy': non_forced['mean_entropy'],
                'mean_normalized_entropy': non_forced['mean_normalized_entropy'],
                'tedashi_windows': self._discard_tedashi_windows,
                'model_tedashi_rate': tedashi_mod,
                'expert_tedashi_rate': tedashi_exp,
                'mean_nll_vs_expert': non_forced['nll'],
                'mean_1_minus_target_prob': (
                    (1.0 - non_forced['mean_target_prob'])
                    if non_forced['mean_target_prob'] is not None
                    else None
                ),
            },
            'archetype_tags': tags,
        }

    def summary(self, *, include_bins: bool = True) -> dict[str, Any]:
        riichi_prf = compute_binary_prf(*self._riichi_prf)
        riichi_prf['model_expected_positive_rate'] = _safe_div(self._riichi_exp_prob_sum, riichi_prf['windows'])
        call_prf = compute_binary_prf(*self._call_prf)
        call_prf['model_expected_positive_rate'] = _safe_div(self._call_exp_prob_sum, call_prf['windows'])

        def_summary = self.defense_core.summary()
        def_summary['genbutsu_windows'] = self._def_gen_windows
        def_summary['model_expected_genbutsu_rate'] = _safe_div(self._def_gen_model_prob_sum, self._def_gen_windows)
        def_summary['model_top1_genbutsu_rate'] = _safe_div(self._def_gen_model_top1_hits, self._def_gen_windows)
        def_summary['expert_genbutsu_rate'] = _safe_div(self._def_gen_expert_hits, self._def_gen_windows)

        orasu_summary = self.orasu_core.summary()
        orasu_summary['riichi_windows'] = self._orasu_riichi_windows
        orasu_summary['model_expected_riichi_rate'] = _safe_div(self._orasu_riichi_prob_sum, self._orasu_riichi_windows)
        orasu_summary['expert_riichi_rate'] = _safe_div(self._orasu_riichi_expert, self._orasu_riichi_windows)
        orasu_summary['call_windows'] = self._orasu_call_windows
        orasu_summary['model_expected_call_rate'] = _safe_div(self._orasu_call_prob_sum, self._orasu_call_windows)
        orasu_summary['expert_call_rate'] = _safe_div(self._orasu_call_expert, self._orasu_call_windows)

        return {
            'overall': self.overall.summary(include_bins=include_bins),
            'non_forced': self.non_forced.summary(include_bins=False),
            'by_action_kind': {k: v.summary() for k, v in sorted(self.by_action_kind.items())},
            'by_group': {k: v.summary() for k, v in sorted(self.by_group.items())},
            'scenarios': {
                'free_discard': self.free_discard.summary(),
                'riichi_decision': {**self.riichi_core.summary(), **riichi_prf},
                'call_decision': {**self.call_core.summary(), **call_prf},
                'defense_vs_riichi': def_summary,
                'all_last_orasu': orasu_summary,
                'key_decisions': self.key_core.summary(),
            },
            'efficiency': {
                'overall': self.efficiency_overall.summary(),
                'by_shanten': {k: v.summary() for k, v in self.efficiency_by_shanten.items()},
            },
            'style_fingerprint': self.style_fingerprint(),
        }


def _empty_seat_counters() -> dict[str, Any]:
    d: dict[str, Any] = {k: 0 for k in STYLE_COUNTER_KEYS}
    d['context_buckets'] = {
        'score_leading': {k: 0 for k in _CONTEXT_BUCKET_KEYS},
        'score_even': {k: 0 for k in _CONTEXT_BUCKET_KEYS},
        'score_trailing': {k: 0 for k in _CONTEXT_BUCKET_KEYS},
        'stage_east': {k: 0 for k in _CONTEXT_BUCKET_KEYS},
        'stage_south_1_3': {k: 0 for k in _CONTEXT_BUCKET_KEYS},
        'stage_all_last': {k: 0 for k in _CONTEXT_BUCKET_KEYS},
    }
    return d


def _remove_one_tile(hand: list[int], t34: int) -> None:
    try:
        hand.remove(t34)
    except ValueError:
        pass


def extract_match_style_stats(mjai_events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract 19 per-seat Mahjong style counters and score/stage context buckets from MJAI events."""
    stats = [_empty_seat_counters() for _ in range(4)]

    in_round = False
    hands34: list[list[int]] = [[] for _ in range(4)]
    turn_counts = [0, 0, 0, 0]
    riichi_flag = [False, False, False, False]
    meld_flag = [False, False, False, False]
    score_bucket = 'score_even'
    stage_bucket = 'stage_east'
    round_buckets: list[tuple[str, str]] = [('score_even', 'stage_east')] * 4
    prev_was_ron_target: int | None = None

    def _finalize_round_buckets() -> None:
        nonlocal in_round
        if not in_round:
            return
        for s in range(4):
            stats[s]['hands'] += 1
            sb, stg = round_buckets[s]
            stats[s]['context_buckets'][sb]['hands'] += 1
            stats[s]['context_buckets'][stg]['hands'] += 1
            if riichi_flag[s]:
                stats[s]['riichi_hands'] += 1
                stats[s]['context_buckets'][sb]['riichi_hands'] += 1
                stats[s]['context_buckets'][stg]['riichi_hands'] += 1
            if meld_flag[s]:
                stats[s]['meld_hands'] += 1
                stats[s]['context_buckets'][sb]['meld_hands'] += 1
                stats[s]['context_buckets'][stg]['meld_hands'] += 1
        in_round = False

    for ev in mjai_events:
        etype = ev.get('type')
        if etype != 'hora':
            prev_was_ron_target = None

        if etype == 'start_kyoku':
            _finalize_round_buckets()
            in_round = True
            turn_counts = [0, 0, 0, 0]
            riichi_flag = [False, False, False, False]
            meld_flag = [False, False, False, False]
            tehais = ev.get('tehais') or []
            hands34 = [
                [tile_to_34(t) for t in tehais[s]] if s < len(tehais) and isinstance(tehais[s], list) else []
                for s in range(4)
            ]
            scores = ev.get('scores') or [25000, 25000, 25000, 25000]
            mean_score = sum(scores) / 4.0 if len(scores) == 4 else 25000.0
            bakaze = str(ev.get('bakaze', 'E'))
            kyoku = int(ev.get('kyoku', 1))
            if bakaze == 'E':
                stage_bucket = 'stage_east'
            elif bakaze == 'S' and kyoku < 4:
                stage_bucket = 'stage_south_1_3'
            else:
                stage_bucket = 'stage_all_last'
            round_buckets = []
            for s in range(4):
                diff = float(scores[s]) - mean_score if s < len(scores) else 0.0
                if diff >= 8000.0:
                    score_bucket = 'score_leading'
                elif diff <= -8000.0:
                    score_bucket = 'score_trailing'
                else:
                    score_bucket = 'score_even'
                round_buckets.append((score_bucket, stage_bucket))

        elif etype == 'tsumo' and in_round:
            actor = ev.get('actor')
            pai = ev.get('pai')
            if isinstance(actor, int) and 0 <= actor < 4:
                turn_counts[actor] += 1
                if isinstance(pai, str) and pai != '?':
                    hands34[actor].append(tile_to_34(pai))

        elif etype == 'dahai' and in_round:
            actor = ev.get('actor')
            pai = ev.get('pai')
            if isinstance(actor, int) and 0 <= actor < 4 and isinstance(pai, str) and pai != '?':
                _remove_one_tile(hands34[actor], tile_to_34(pai))

        elif etype in ('chi', 'pon', 'daiminkan') and in_round:
            actor = ev.get('actor')
            consumed = ev.get('consumed') or []
            if isinstance(actor, int) and 0 <= actor < 4:
                meld_flag[actor] = True
                for t in consumed:
                    if isinstance(t, str) and t != '?':
                        _remove_one_tile(hands34[actor], tile_to_34(t))

        elif etype == 'ankan' and in_round:
            actor = ev.get('actor')
            consumed = ev.get('consumed') or []
            if isinstance(actor, int) and 0 <= actor < 4:
                for t in consumed:
                    if isinstance(t, str) and t != '?':
                        _remove_one_tile(hands34[actor], tile_to_34(t))

        elif etype == 'kakan' and in_round:
            actor = ev.get('actor')
            pai = ev.get('pai')
            if isinstance(actor, int) and 0 <= actor < 4 and isinstance(pai, str) and pai != '?':
                _remove_one_tile(hands34[actor], tile_to_34(pai))

        elif etype == 'reach_accepted' and in_round:
            actor = ev.get('actor')
            if isinstance(actor, int) and 0 <= actor < 4 and not riichi_flag[actor]:
                riichi_flag[actor] = True
                stats[actor]['riichi_turn_sum'] += turn_counts[actor]

        elif etype == 'hora' and in_round:
            actor = ev.get('actor')
            target = ev.get('target')
            deltas = ev.get('deltas') or [0, 0, 0, 0]
            if isinstance(actor, int) and 0 <= actor < 4:
                sb, stg = round_buckets[actor]
                stats[actor]['wins'] += 1
                stats[actor]['context_buckets'][sb]['wins'] += 1
                stats[actor]['context_buckets'][stg]['wins'] += 1
                stats[actor]['win_points_sum'] += max(0, int(deltas[actor])) if actor < len(deltas) else 0
                stats[actor]['win_turn_sum'] += turn_counts[actor]
                if riichi_flag[actor]:
                    stats[actor]['riichi_wins'] += 1
                elif meld_flag[actor]:
                    stats[actor]['meld_wins'] += 1
                else:
                    stats[actor]['dama_wins'] += 1

                if target == actor:
                    stats[actor]['tsumo_wins'] += 1
                elif isinstance(target, int) and 0 <= target < 4:
                    stats[actor]['ron_wins'] += 1
                    tsb, tstg = round_buckets[target]
                    if prev_was_ron_target != target:
                        stats[target]['deal_ins'] += 1
                        stats[target]['context_buckets'][tsb]['deal_ins'] += 1
                        stats[target]['context_buckets'][tstg]['deal_ins'] += 1
                        if riichi_flag[target]:
                            stats[target]['riichi_deal_ins'] += 1
                        elif meld_flag[target]:
                            stats[target]['meld_deal_ins'] += 1
                        else:
                            stats[target]['non_riichi_closed_deal_ins'] += 1
                    if target < len(deltas) and deltas[target] < 0:
                        stats[target]['deal_in_points_sum'] += abs(int(deltas[target]))
                    prev_was_ron_target = target

        elif etype == 'ryukyoku' and in_round:
            reason = str(ev.get('reason', 'exhaustive_draw'))
            deltas = ev.get('deltas') or [0, 0, 0, 0]
            if reason in ('exhaustive_draw', 'nagashimangan'):
                for s in range(4):
                    stats[s]['ryukyoku_hands'] += 1
                    is_tenpai = False
                    if len(hands34[s]) % 3 == 1 and hands34[s]:
                        cnts = [0] * 34
                        for t in hands34[s]:
                            cnts[t] += 1
                        try:
                            is_tenpai = compute_shanten_from_34(cnts) <= 0
                        except Exception:
                            is_tenpai = s < len(deltas) and deltas[s] > 0
                    elif s < len(deltas) and deltas[s] > 0:
                        is_tenpai = True
                    if is_tenpai:
                        stats[s]['tenpai_at_ryukyoku'] += 1

        elif etype == 'end_kyoku':
            _finalize_round_buckets()

    _finalize_round_buckets()
    return stats


def aggregate_style_stats(
    seat_stats: Sequence[dict[str, Any]],
    *,
    ranks: Sequence[int] | None = None,
    rank_utility_weights: Sequence[float] = _DEFAULT_UTILITY,
) -> dict[str, Any] | None:
    """Aggregate raw per-seat match style stats into 18+ Mahjong metrics and context buckets."""
    valid = [s for s in seat_stats if isinstance(s, dict)]
    if not valid:
        return None
    totals = {k: sum(int(s.get(k, 0)) for s in valid) for k in STYLE_COUNTER_KEYS}
    hands = totals['hands']

    win_rate = _safe_div(totals['wins'], hands)
    deal_in_rate = _safe_div(totals['deal_ins'], hands)
    riichi_rate = _safe_div(totals['riichi_hands'], hands)
    meld_rate = _safe_div(totals['meld_hands'], hands)
    avg_win_points = _safe_div(totals['win_points_sum'], totals['wins'])
    avg_deal_in_points = _safe_div(totals['deal_in_points_sum'], totals['deal_ins'])
    tsumo_share = _safe_div(totals['tsumo_wins'], totals['wins'])
    dama_win_share = _safe_div(totals['dama_wins'], totals['wins'])
    avg_win_turn = _safe_div(totals['win_turn_sum'], totals['wins'])
    avg_riichi_turn = _safe_div(totals['riichi_turn_sum'], totals['riichi_hands'])
    tenpai_rate_at_draw = _safe_div(totals['tenpai_at_ryukyoku'], totals['ryukyoku_hands'])

    win_deal_diff = (win_rate - deal_in_rate) if (win_rate is not None and deal_in_rate is not None) else None
    net_ev_per_hand = (
        (totals['win_points_sum'] - totals['deal_in_points_sum']) / float(hands)
        if hands > 0
        else None
    )

    # Aggregate context buckets
    ctx_out: dict[str, Any] = {}
    for bucket_name in (
        'score_leading',
        'score_even',
        'score_trailing',
        'stage_east',
        'stage_south_1_3',
        'stage_all_last',
    ):
        b_totals = {
            k: sum(int(s.get('context_buckets', {}).get(bucket_name, {}).get(k, 0)) for s in valid)
            for k in _CONTEXT_BUCKET_KEYS
        }
        bh = b_totals['hands']
        ctx_out[bucket_name] = {
            'hands': bh,
            'win_rate': _safe_div(b_totals['wins'], bh),
            'deal_in_rate': _safe_div(b_totals['deal_ins'], bh),
            'riichi_rate': _safe_div(b_totals['riichi_hands'], bh),
            'meld_rate': _safe_div(b_totals['meld_hands'], bh),
        }

    rank_metrics: dict[str, Any] = {}
    if ranks:
        n_games = len(ranks)
        counts = [sum(1 for r in ranks if r == pos) for pos in range(1, 5)]
        p = [c / n_games for c in counts]
        avoid_4th = 1.0 - p[3]
        util = sum(rank_utility_weights[r - 1] for r in ranks) / n_games
        stable_dan = ((6.0 * p[0] + 3.0 * p[1]) / p[3] - 2.0) if p[3] > 0.0 else None
        rank_metrics = {
            'games': n_games,
            'rank_counts': counts,
            'rank_rates': p,
            'mean_rank': sum(ranks) / n_games,
            'avoid_fourth_rate': avoid_4th,
            'mean_rank_utility': util,
            'tenhou_houou_stable_dan_ref': stable_dan,
            'tenhou_houou_stable_dan_note': 'pool_dependent_reference_only',
        }

    return {
        'counts': totals,
        'rates': {
            'hands': hands,
            'win_rate': win_rate,
            'deal_in_rate': deal_in_rate,
            'win_deal_diff': win_deal_diff,
            'riichi_rate': riichi_rate,
            'meld_rate': meld_rate,
            'tsumo_share': tsumo_share,
            'dama_win_share': dama_win_share,
            'avg_win_points': avg_win_points,
            'avg_deal_in_points': avg_deal_in_points,
            'net_point_ev_per_hand': net_ev_per_hand,
            'avg_win_turn': avg_win_turn,
            'avg_riichi_turn': avg_riichi_turn,
            'riichi_win_rate': _safe_div(totals['riichi_wins'], totals['riichi_hands']),
            'riichi_deal_in_rate': _safe_div(totals['riichi_deal_ins'], totals['riichi_hands']),
            'meld_win_rate': _safe_div(totals['meld_wins'], totals['meld_hands']),
            'meld_deal_in_rate': _safe_div(totals['meld_deal_ins'], totals['meld_hands']),
            'non_riichi_closed_deal_in_rate': _safe_div(totals['non_riichi_closed_deal_ins'], hands),
            'tenpai_rate_at_draw': tenpai_rate_at_draw,
        },
        'context_adaptation': ctx_out,
        'rank_metrics': rank_metrics,
    }


def seed_group_bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int = 20261202,
    samples: int = 4000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute mean, SD, SE, and percentile Bootstrap CI over independent seed-group values."""
    n = len(values)
    if n == 0:
        return {
            'status': 'not_evaluable',
            'reason': 'no_complete_groups',
            'groups': 0,
            'mean': None,
            'std': None,
            'se': None,
            'ci_low': None,
            'ci_high': None,
        }
    mean = sum(values) / n
    if n < 2:
        return {
            'status': 'not_evaluable',
            'reason': 'insufficient_independent_seed_groups',
            'groups': n,
            'mean': mean,
            'std': None,
            'se': None,
            'ci_low': None,
            'ci_high': None,
        }
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(max(0.0, var))
    se = std / math.sqrt(n)
    rng = random.Random(seed)
    boot = sorted(sum(rng.choices(values, k=n)) / n for _ in range(samples))
    tail = (1.0 - confidence) / 2.0
    lo = boot[int(tail * (samples - 1))]
    hi = boot[int((1.0 - tail) * (samples - 1))]
    return {
        'status': 'ok',
        'reason': None,
        'groups': n,
        'mean': mean,
        'std': std,
        'se': se,
        'ci_low': lo,
        'ci_high': hi,
        'confidence': confidence,
    }


def paired_permutation_pvalue(
    deltas: Sequence[float],
    *,
    seed: int = 20261202,
    samples: int = 10000,
) -> float | None:
    """Two-sided paired sign-flip permutation p-value over independent seed-group deltas."""
    n = len(deltas)
    if n == 0:
        return None
    observed = abs(sum(deltas) / n)
    if observed == 0.0:
        return 1.0
    if n <= 14:
        extreme = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for i, d in enumerate(deltas):
                s += -d if (mask >> i) & 1 else d
            if abs(s / n) >= observed - 1e-12:
                extreme += 1
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(samples):
        s = sum((-d if rng.random() < 0.5 else d) for d in deltas)
        if abs(s / n) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (samples + 1)


def fit_plackett_luce(
    rankings: Sequence[Sequence[int]],
    num_players: int,
    *,
    l2_reg: float = 1e-4,
    anchor_index: int | None = None,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Fit native 4-player Plackett-Luce model via Hunter (2004) MM algorithm."""
    if num_players < 2:
        raise ValueError('num_players must be >= 2')
    if not rankings:
        return {
            'thetas': [0.0] * num_players,
            'elos': [1500.0] * num_players,
            'iterations': 0,
            'converged': True,
        }

    wins = [0.0] * num_players
    for r in rankings:
        for pos in range(len(r) - 1):
            wins[r[pos]] += 1.0

    # Regularized prior prevents divergence when a participant wins or loses 100%.
    gammas = [1.0] * num_players
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        denoms = [l2_reg * gammas[i] for i in range(num_players)]
        for r in rankings:
            # Suffix sums of gamma from 4th place up to 1st place
            running = 0.0
            suffix_inv: list[float] = [0.0] * len(r)
            for pos in range(len(r) - 1, -1, -1):
                running += gammas[r[pos]]
                suffix_inv[pos] = 1.0 / max(running, 1e-30)
            cum_inv = 0.0
            for pos in range(len(r)):
                if pos < len(r) - 1:
                    cum_inv += suffix_inv[pos]
                denoms[r[pos]] += cum_inv

        new_gammas = [
            max(1e-12, (wins[i] + l2_reg) / max(denoms[i], 1e-30))
            for i in range(num_players)
        ]
        # Geometric mean normalization
        mean_log = sum(math.log(g) for g in new_gammas) / num_players
        new_gammas = [math.exp(math.log(g) - mean_log) for g in new_gammas]
        max_diff = max(abs(math.log(a) - math.log(b)) for a, b in zip(new_gammas, gammas))
        gammas = new_gammas
        if max_diff < tol:
            converged = True
            break

    thetas = [math.log(g) for g in gammas]
    offset = thetas[anchor_index] if (anchor_index is not None and 0 <= anchor_index < num_players) else (sum(thetas) / num_players)
    scale = 400.0 / math.log(10.0)
    elos = [1500.0 + scale * (th - offset) for th in thetas]
    return {
        'thetas': [th - offset for th in thetas],
        'elos': elos,
        'iterations': iters,
        'converged': converged,
    }


def bootstrap_plackett_luce(
    seed_group_rankings: Sequence[Sequence[Sequence[int]]],
    num_players: int,
    *,
    anchor_index: int | None = None,
    seed: int = 20261202,
    samples: int = 500,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute Plackett-Luce Elo and seed-group Bootstrap 95% CIs."""
    flat = [r for grp in seed_group_rankings for r in grp]
    point = fit_plackett_luce(flat, num_players, anchor_index=anchor_index)
    n_groups = len(seed_group_rankings)
    if n_groups < 2:
        return {
            'elos': point['elos'],
            'ci_low': [None] * num_players,
            'ci_high': [None] * num_players,
            'se': [None] * num_players,
            'groups': n_groups,
            'converged': point['converged'],
        }

    rng = random.Random(seed)
    per_player_boot: list[list[float]] = [[] for _ in range(num_players)]
    for _ in range(samples):
        chosen_groups = rng.choices(seed_group_rankings, k=n_groups)
        sampled_rankings = [r for grp in chosen_groups for r in grp]
        fit = fit_plackett_luce(sampled_rankings, num_players, anchor_index=anchor_index)
        for i in range(num_players):
            per_player_boot[i].append(fit['elos'][i])

    tail = (1.0 - confidence) / 2.0
    ci_low: list[float | None] = []
    ci_high: list[float | None] = []
    se_list: list[float | None] = []
    for i in range(num_players):
        vals = sorted(per_player_boot[i])
        ci_low.append(vals[int(tail * (samples - 1))])
        ci_high.append(vals[int((1.0 - tail) * (samples - 1))])
        m = sum(vals) / len(vals)
        se_list.append(math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)))
    return {
        'elos': point['elos'],
        'ci_low': ci_low,
        'ci_high': ci_high,
        'se': se_list,
        'groups': n_groups,
        'converged': point['converged'],
    }


def fit_bradley_terry_pairwise(
    rankings: Sequence[Sequence[int]],
    num_players: int,
    *,
    l2_reg: float = 1e-4,
    anchor_index: int | None = None,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Decompose 4-player rankings into 6 pairwise outcomes and fit Bradley-Terry Elo."""
    if not rankings:
        return {'elos': [1500.0] * num_players, 'iterations': 0, 'converged': True}
    wins = [0.0] * num_players
    pair_games = [[0.0] * num_players for _ in range(num_players)]
    for r in rankings:
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                w, l = r[i], r[j]
                wins[w] += 1.0
                pair_games[w][l] += 1.0
                pair_games[l][w] += 1.0

    gammas = [1.0] * num_players
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        new_gammas = [1.0] * num_players
        for i in range(num_players):
            denom = l2_reg
            for j in range(num_players):
                if i == j or pair_games[i][j] == 0.0:
                    continue
                denom += pair_games[i][j] / max(gammas[i] + gammas[j], 1e-30)
            new_gammas[i] = max(1e-12, (wins[i] + l2_reg) / max(denom, 1e-30))
        mean_log = sum(math.log(g) for g in new_gammas) / num_players
        new_gammas = [math.exp(math.log(g) - mean_log) for g in new_gammas]
        max_diff = max(abs(math.log(a) - math.log(b)) for a, b in zip(new_gammas, gammas))
        gammas = new_gammas
        if max_diff < tol:
            converged = True
            break

    thetas = [math.log(g) for g in gammas]
    offset = thetas[anchor_index] if (anchor_index is not None and 0 <= anchor_index < num_players) else (sum(thetas) / num_players)
    scale = 400.0 / math.log(10.0)
    return {
        'elos': [1500.0 + scale * (th - offset) for th in thetas],
        'iterations': iters,
        'converged': converged,
    }
