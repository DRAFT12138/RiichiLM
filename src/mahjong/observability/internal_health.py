"""Unified FP32 pretraining internal health metrics and accumulator."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from typing import Any

import torch
from torch import nn

HEALTH_SCHEMA = 'mahjong-internal-health/v1'


__all__ = [
    'HEALTH_SCHEMA',
    'InternalHealthAccumulator',
    'PretrainingActivationProbe',
    'compute_activation_stats',
    'compute_grad_stats',
    'compute_legal_token_entropy',
    'compute_logits_health',
    'compute_param_update_stats',
    'compute_residual_branch_ratio',
    'deduplicate_parameters',
    'sanitize_json_health',
    'snapshot_parameter_coords',
]


def deduplicate_parameters(params: Iterable[nn.Parameter]) -> list[nn.Parameter]:
    """Return parameters in first-seen order with object and shared-storage ties deduplicated."""
    seen_ids: set[int] = set()
    seen_storage: set[tuple[Any, ...]] = set()
    unique: list[nn.Parameter] = []
    for param in params:
        param_id = id(param)
        if param_id in seen_ids:
            continue
        data_ptr = param.untyped_storage().data_ptr()
        if data_ptr != 0:
            storage_key = (
                param.device,
                data_ptr,
                param.storage_offset(),
                tuple(param.shape),
                tuple(param.stride()),
                param.dtype,
            )
            if storage_key in seen_storage:
                seen_ids.add(param_id)
                continue
            seen_storage.add(storage_key)
        seen_ids.add(param_id)
        unique.append(param)
    return unique


def compute_grad_stats(
    params: Iterable[nn.Parameter],
    *,
    clip_max_norm: float | None = None,
    post_clip_l2: float | None = None,
) -> dict[str, Any]:
    """Compute deduplicated FP32/FP64-accurate gradient norms, coverage, and clipping metrics."""
    trainable = [p for p in deduplicate_parameters(params) if p.requires_grad]
    expected_tensor_count = len(trainable)
    if expected_tensor_count == 0:
        return {
            'status': 'not_applicable',
            'expected_tensor_count': 0,
            'present_tensor_count': 0,
            'present_element_count': 0,
            'nonfinite_count': 0,
            'missing_tensor_fraction': None,
            'zero_element_fraction': None,
            'grad_l2_pre_clip': None,
            'grad_rms_pre_clip': None,
            'grad_l2_post_clip': None,
            'grad_clip_scale': None,
        }

    present_tensor_count = 0
    present_element_count = 0
    nonfinite_count = 0
    zero_count = 0
    sum_sq = 0.0

    grads_by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for param in trainable:
        if param.grad is None:
            continue
        present_tensor_count += 1
        grad = param.grad.detach()
        numel = grad.numel()
        present_element_count += numel
        if numel == 0:
            continue
        grads_by_key.setdefault((grad.device, grad.dtype), []).append(grad)

    for (_, dtype), grads in grads_by_key.items():
        if dtype in (torch.float32, torch.float64):
            norms = torch._foreach_norm(grads, 2.0)
            sq_acc = (torch.stack(list(norms)).to(torch.float64) ** 2).sum()
        else:
            sq_acc = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64) ** 2 for g in grads]).sum()
        group_numel = sum(g.numel() for g in grads)
        nonzero_acc = torch.stack([torch.count_nonzero(g) for g in grads]).sum()
        sq_val = float(sq_acc.item())
        zero_count += group_numel - int(nonzero_acc.item())
        if math.isfinite(sq_val):
            sum_sq += sq_val
        else:
            for g in grads:
                nonfinite_count += int((~torch.isfinite(g)).sum().item())

    missing_tensor_fraction = (expected_tensor_count - present_tensor_count) / expected_tensor_count

    clip_max_norm_val: float | None = float(clip_max_norm) if clip_max_norm is not None else None
    post_clip_l2_val: float | None = float(post_clip_l2) if post_clip_l2 is not None else None

    if post_clip_l2_val is not None and not math.isfinite(post_clip_l2_val):
        nonfinite_count += 1

    if clip_max_norm_val is not None and not math.isfinite(clip_max_norm_val):
        nonfinite_count += 1

    if present_element_count == 0:
        if nonfinite_count > 0:
            return {
                'status': 'nonfinite',
                'expected_tensor_count': expected_tensor_count,
                'present_tensor_count': present_tensor_count,
                'present_element_count': 0,
                'nonfinite_count': nonfinite_count,
                'missing_tensor_fraction': missing_tensor_fraction,
                'zero_element_fraction': None,
                'grad_l2_pre_clip': None,
                'grad_rms_pre_clip': None,
                'grad_l2_post_clip': None,
                'grad_clip_scale': None,
            }
        return {
            'status': 'not_applicable',
            'expected_tensor_count': expected_tensor_count,
            'present_tensor_count': present_tensor_count,
            'present_element_count': 0,
            'nonfinite_count': 0,
            'missing_tensor_fraction': missing_tensor_fraction,
            'zero_element_fraction': None,
            'grad_l2_pre_clip': None,
            'grad_rms_pre_clip': None,
            'grad_l2_post_clip': None,
            'grad_clip_scale': None,
        }

    zero_element_fraction = zero_count / present_element_count

    if nonfinite_count > 0:
        return {
            'status': 'nonfinite',
            'expected_tensor_count': expected_tensor_count,
            'present_tensor_count': present_tensor_count,
            'present_element_count': present_element_count,
            'nonfinite_count': nonfinite_count,
            'missing_tensor_fraction': missing_tensor_fraction,
            'zero_element_fraction': zero_element_fraction,
            'grad_l2_pre_clip': None,
            'grad_rms_pre_clip': None,
            'grad_l2_post_clip': None,
            'grad_clip_scale': None,
        }

    grad_l2_pre_clip = math.sqrt(sum_sq)
    grad_rms_pre_clip = math.sqrt(sum_sq / present_element_count)
    if not (math.isfinite(grad_l2_pre_clip) and math.isfinite(grad_rms_pre_clip)):
        return {
            'status': 'nonfinite',
            'expected_tensor_count': expected_tensor_count,
            'present_tensor_count': present_tensor_count,
            'present_element_count': present_element_count,
            'nonfinite_count': nonfinite_count + 1,
            'missing_tensor_fraction': missing_tensor_fraction,
            'zero_element_fraction': zero_element_fraction,
            'grad_l2_pre_clip': None,
            'grad_rms_pre_clip': None,
            'grad_l2_post_clip': None,
            'grad_clip_scale': None,
        }

    has_negative_clip_arg = (
        (post_clip_l2_val is not None and post_clip_l2_val < 0.0)
        or (clip_max_norm_val is not None and clip_max_norm_val < 0.0)
    )
    if has_negative_clip_arg:
        grad_l2_post_clip: float | None = None
    elif post_clip_l2_val is not None:
        grad_l2_post_clip = post_clip_l2_val
    elif clip_max_norm_val is not None:
        grad_l2_post_clip = min(grad_l2_pre_clip, clip_max_norm_val)
    else:
        grad_l2_post_clip = None

    if grad_l2_post_clip is not None and grad_l2_pre_clip > 0.0:
        grad_clip_scale: float | None = grad_l2_post_clip / grad_l2_pre_clip
    else:
        grad_clip_scale = None

    if (grad_l2_post_clip is not None and not math.isfinite(grad_l2_post_clip)) or (
        grad_clip_scale is not None and not math.isfinite(grad_clip_scale)
    ):
        return {
            'status': 'nonfinite',
            'expected_tensor_count': expected_tensor_count,
            'present_tensor_count': present_tensor_count,
            'present_element_count': present_element_count,
            'nonfinite_count': nonfinite_count + 1,
            'missing_tensor_fraction': missing_tensor_fraction,
            'zero_element_fraction': zero_element_fraction,
            'grad_l2_pre_clip': None,
            'grad_rms_pre_clip': None,
            'grad_l2_post_clip': None,
            'grad_clip_scale': None,
        }

    return {
        'status': 'ok',
        'expected_tensor_count': expected_tensor_count,
        'present_tensor_count': present_tensor_count,
        'present_element_count': present_element_count,
        'nonfinite_count': 0,
        'missing_tensor_fraction': missing_tensor_fraction,
        'zero_element_fraction': zero_element_fraction,
        'grad_l2_pre_clip': grad_l2_pre_clip,
        'grad_rms_pre_clip': grad_rms_pre_clip,
        'grad_l2_post_clip': grad_l2_post_clip,
        'grad_clip_scale': grad_clip_scale,
    }


def _sample_unique_indices(total_elements: int, target_coords: int, seed: int) -> torch.Tensor:
    if total_elements <= target_coords:
        return torch.arange(total_elements, dtype=torch.int64)

    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))

    # Avoid giant randperm allocations (e.g., 101.5M params -> ~811 MB) by capping exact randperm
    # to <= 2M elements (~16 MB) and using O(target_coords) unbiased sampling above that.
    if total_elements <= 2_000_000:
        return torch.randperm(total_elements, generator=gen, dtype=torch.int64)[:target_coords].sort().values

    chunks: list[torch.Tensor] = []
    unique_count = 0
    merged = torch.empty(0, dtype=torch.int64)
    while unique_count < target_coords:
        remaining = target_coords - unique_count
        draws = torch.randint(0, total_elements, (remaining,), generator=gen, dtype=torch.int64)
        chunks.append(draws)
        merged = torch.unique(torch.cat(chunks, dim=0), sorted=True)
        unique_count = int(merged.numel())
        if unique_count < target_coords:
            chunks = [merged]
    return merged


def _gather_at_indices(params: list[nn.Parameter], indices: torch.Tensor) -> torch.Tensor:
    total_sampled = int(indices.numel())
    if total_sampled == 0:
        return torch.empty(0, dtype=torch.float32)

    nonempty_params: list[tuple[torch.Tensor, int]] = []
    ends: list[int] = []
    offset = 0
    for param in params:
        numel = param.numel()
        if numel == 0:
            continue
        ends.append(offset + numel)
        nonempty_params.append((param.detach().reshape(-1), offset))
        offset += numel

    if not ends or int(indices[-1].item()) >= offset:
        raise ValueError(f'Snapshot coordinate index out of range for total_elements={offset}')

    indices_cpu = indices if indices.device.type == 'cpu' else indices.to(device='cpu')
    bounds = torch.searchsorted(indices_cpu, torch.tensor(ends, dtype=torch.int64), right=False).tolist()
    dev_indices_cache: dict[torch.device, torch.Tensor] = {torch.device('cpu'): indices_cpu}
    dev_chunks: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
    cursor = 0
    ordered_slots: list[tuple[torch.device, int]] = []
    for (flat, p_offset), hi in zip(nonempty_params, bounds):
        if hi <= cursor:
            continue
        dev = flat.device
        dev_idx = dev_indices_cache.get(dev)
        if dev_idx is None:
            dev_idx = indices_cpu.to(device=dev)
            dev_indices_cache[dev] = dev_idx
        local_idx = dev_idx[cursor:hi] - p_offset
        gathered = flat.index_select(0, local_idx).to(dtype=torch.float32)
        if dev.type == 'cpu':
            gathered = gathered.clone()
        bucket = dev_chunks.setdefault(dev, [])
        ordered_slots.append((dev, len(bucket)))
        bucket.append((cursor, gathered))
        cursor = hi
        if cursor >= total_sampled:
            break

    if cursor != total_sampled:
        raise ValueError(f'Snapshot coordinate index out of range for total_elements={offset}')

    if len(dev_chunks) == 1:
        dev, items = next(iter(dev_chunks.items()))
        out = torch.cat([t for _, t in items], dim=0)
        return out if dev.type == 'cpu' else out.to(device='cpu')

    cpu_parts = {
        dev: (
            [t for _, t in items]
            if dev.type == 'cpu'
            else list(torch.split(torch.cat([t for _, t in items], dim=0).to(device='cpu'), [int(t.numel()) for _, t in items]))
        )
        for dev, items in dev_chunks.items()
    }
    return torch.cat([cpu_parts[dev][idx] for dev, idx in ordered_slots], dim=0)


def snapshot_parameter_coords(
    params: Iterable[nn.Parameter],
    *,
    max_coords: int = 65536,
    seed: int = 20261120,
) -> dict[str, Any]:
    """Deterministically snapshot parameter coordinates using a local CPU RNG only."""
    dedup = deduplicate_parameters(params)
    total_elements = sum(p.numel() for p in dedup)
    if total_elements == 0 or max_coords <= 0:
        return {
            'indices': torch.empty(0, dtype=torch.int64),
            'before': torch.empty(0, dtype=torch.float32),
            'sampled_coords': 0,
            'total_elements': total_elements,
            'param_rms': None,
            'param_abs_max': None,
        }

    target_coords = min(total_elements, int(max_coords))
    indices = _sample_unique_indices(total_elements, target_coords, seed)
    before = _gather_at_indices(dedup, indices)
    sampled_coords = int(before.numel())

    if sampled_coords == 0 or not bool(torch.isfinite(before).all()):
        param_rms: float | None = None
        param_abs_max: float | None = None
    else:
        before_f64 = before.to(torch.float64)
        param_rms = math.sqrt(float(torch.mean(before_f64 * before_f64).item()))
        param_abs_max = float(torch.max(torch.abs(before)).item())

    return {
        'indices': indices,
        'before': before,
        'sampled_coords': sampled_coords,
        'total_elements': total_elements,
        'param_rms': param_rms,
        'param_abs_max': param_abs_max,
    }


def compute_param_update_stats(
    snapshot: dict[str, Any],
    params: Iterable[nn.Parameter],
    *,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute real parameter update RMS and relative step magnitude on a coordinate snapshot."""
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f'eps must be finite and positive, got {eps_val}')

    indices = snapshot['indices']
    before = snapshot['before'].detach().to(device='cpu', dtype=torch.float32).reshape(-1)
    sampled_coords = int(snapshot.get('sampled_coords', before.numel()))

    if sampled_coords == 0 or before.numel() == 0:
        return {
            'status': 'not_applicable',
            'sampled_coords': 0,
            'nonfinite_count': 0,
            'param_rms_before': None,
            'update_rms': None,
            'update_to_param_rms': None,
            'zero_delta_fraction': None,
        }

    dedup = deduplicate_parameters(params)
    if 'total_elements' in snapshot:
        expected_total = int(snapshot['total_elements'])
        actual_total = sum(p.numel() for p in dedup)
        if actual_total != expected_total:
            raise ValueError(
                f'Parameter total_elements mismatch: snapshot={expected_total}, params={actual_total}'
            )

    after = _gather_at_indices(dedup, indices)
    if after.shape != before.shape:
        raise ValueError(f'Snapshot shape mismatch: before={before.shape}, after={after.shape}')

    delta = after - before
    finite_mask = torch.isfinite(before) & torch.isfinite(after) & torch.isfinite(delta)
    nonfinite_count = int((~finite_mask).sum().item())
    if nonfinite_count > 0:
        return {
            'status': 'nonfinite',
            'sampled_coords': sampled_coords,
            'nonfinite_count': nonfinite_count,
            'param_rms_before': None,
            'update_rms': None,
            'update_to_param_rms': None,
            'zero_delta_fraction': None,
        }

    before_f64 = before.to(torch.float64)
    delta_f64 = delta.to(torch.float64)
    param_rms_before = math.sqrt(float(torch.mean(before_f64 * before_f64).item()))
    update_rms = math.sqrt(float(torch.mean(delta_f64 * delta_f64).item()))
    update_to_param_rms = float(update_rms / max(param_rms_before, eps_val))
    zero_delta_fraction = float((delta == 0).mean(dtype=torch.float64).item())

    return {
        'status': 'ok',
        'sampled_coords': sampled_coords,
        'nonfinite_count': 0,
        'param_rms_before': param_rms_before,
        'update_rms': update_rms,
        'update_to_param_rms': update_to_param_rms,
        'zero_delta_fraction': zero_delta_fraction,
    }


def compute_legal_token_entropy(legal_logits_list: Sequence[torch.Tensor]) -> dict[str, Any]:
    """Compute legal successor distribution entropy and logit scale metrics, excluding K<=1 forced actions."""
    forced_count = 0
    non_forced_tensors: list[torch.Tensor] = []
    lengths_list: list[int] = []
    target_device: torch.device | None = None

    for tensor in legal_logits_list:
        logits = tensor.detach().to(torch.float32).reshape(-1)
        num_legal = int(logits.numel())
        if num_legal <= 1:
            forced_count += 1
            continue
        if target_device is None:
            target_device = logits.device
        elif logits.device != target_device:
            logits = logits.to(device=target_device)
        non_forced_tensors.append(logits)
        lengths_list.append(num_legal)

    non_forced_count = len(non_forced_tensors)
    if non_forced_count == 0:
        return {
            'status': 'not_applicable',
            'non_forced_count': 0,
            'forced_count': forced_count,
            'legal_token_entropy': None,
            'normalized_token_entropy': None,
            'legal_top1_probability': None,
            'legal_abs_max': None,
            'legal_std': None,
            'nonfinite_count': 0,
        }

    assert target_device is not None
    lengths_t = torch.tensor(lengths_list, dtype=torch.int64, device=target_device)
    padded = torch.nn.utils.rnn.pad_sequence(
        non_forced_tensors,
        batch_first=True,
        padding_value=float('-inf'),
    )
    max_k = int(padded.shape[1])
    valid_mask = torch.arange(max_k, device=target_device).unsqueeze(0) < lengths_t.unsqueeze(1)
    nonfinite_count = int(((~torch.isfinite(padded)) & valid_mask).sum().item())

    if nonfinite_count > 0:
        return {
            'status': 'nonfinite',
            'non_forced_count': non_forced_count,
            'forced_count': forced_count,
            'legal_token_entropy': None,
            'normalized_token_entropy': None,
            'legal_top1_probability': None,
            'legal_abs_max': None,
            'legal_std': None,
            'nonfinite_count': nonfinite_count,
        }

    log_p = torch.log_softmax(padded, dim=-1)
    p = torch.exp(log_p)
    entropies_t = torch.where(p > 0, -p * log_p, torch.zeros_like(p)).sum(dim=-1)
    if not bool(torch.isfinite(entropies_t).all()):
        return {
            'status': 'nonfinite',
            'non_forced_count': non_forced_count,
            'forced_count': forced_count,
            'legal_token_entropy': None,
            'normalized_token_entropy': None,
            'legal_top1_probability': None,
            'legal_abs_max': None,
            'legal_std': None,
            'nonfinite_count': 1,
        }

    norm_entropies_t = entropies_t / torch.log(lengths_t.to(torch.float32))
    top1_probs_t = p.max(dim=-1).values
    pooled_f64 = padded[valid_mask].to(torch.float64)

    legal_token_entropy, normalized_token_entropy, legal_top1_probability = (
        torch.stack([entropies_t.mean(), norm_entropies_t.mean(), top1_probs_t.mean()]).to(torch.float64).tolist()
    )
    legal_abs_max = float(torch.max(torch.abs(pooled_f64)).item())
    legal_std = float(torch.std(pooled_f64, unbiased=False).item())

    if not all(
        math.isfinite(val)
        for val in (
            legal_token_entropy,
            normalized_token_entropy,
            legal_top1_probability,
            legal_abs_max,
            legal_std,
        )
    ):
        return {
            'status': 'nonfinite',
            'non_forced_count': non_forced_count,
            'forced_count': forced_count,
            'legal_token_entropy': None,
            'normalized_token_entropy': None,
            'legal_top1_probability': None,
            'legal_abs_max': None,
            'legal_std': None,
            'nonfinite_count': 1,
        }

    return {
        'status': 'ok',
        'non_forced_count': non_forced_count,
        'forced_count': forced_count,
        'legal_token_entropy': legal_token_entropy,
        'normalized_token_entropy': normalized_token_entropy,
        'legal_top1_probability': legal_top1_probability,
        'legal_abs_max': legal_abs_max,
        'legal_std': legal_std,
        'nonfinite_count': 0,
    }


def sanitize_json_health(record: Any) -> Any:
    """Recursively replace non-finite float values (NaN, +-Inf) with None for strict JSON safety."""
    if isinstance(record, float):
        return record if math.isfinite(record) else None
    if isinstance(record, dict):
        return {key: sanitize_json_health(val) for key, val in record.items()}
    if isinstance(record, list):
        return [sanitize_json_health(val) for val in record]
    if isinstance(record, tuple):
        return tuple(sanitize_json_health(val) for val in record)
    return record


class InternalHealthAccumulator:
    """Window accumulator using sample-weighted averages, true global extrema, and worst-case severity."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._grad_updates = 0
        self._grad_nonfinite_count = 0
        self._grad_saw_nonfinite = False
        self._grad_l2_sum = 0.0
        self._grad_l2_count = 0
        self._grad_l2_max: float | None = None

        self._param_updates = 0
        self._param_nonfinite_count = 0
        self._param_saw_nonfinite = False
        self._param_update_rms_sum = 0.0
        self._param_update_rms_count = 0
        self._param_ratio_sum = 0.0
        self._param_ratio_count = 0
        self._param_ratio_max: float | None = None

    def update_grad(self, record: dict[str, Any]) -> None:
        self._grad_updates += 1
        nonfinite_count = int(record.get('nonfinite_count') or 0)
        self._grad_nonfinite_count += nonfinite_count
        if record.get('status') == 'nonfinite' or nonfinite_count > 0:
            self._grad_saw_nonfinite = True

        val = record.get('grad_l2_pre_clip')
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            fval = float(val)
            self._grad_l2_sum += fval
            self._grad_l2_count += 1
            self._grad_l2_max = fval if self._grad_l2_max is None else max(self._grad_l2_max, fval)

    def update_param(self, record: dict[str, Any]) -> None:
        self._param_updates += 1
        nonfinite_count = int(record.get('nonfinite_count') or 0)
        self._param_nonfinite_count += nonfinite_count
        if record.get('status') == 'nonfinite' or nonfinite_count > 0:
            self._param_saw_nonfinite = True

        upd_rms = record.get('update_rms')
        if isinstance(upd_rms, (int, float)) and not isinstance(upd_rms, bool) and math.isfinite(float(upd_rms)):
            self._param_update_rms_sum += float(upd_rms)
            self._param_update_rms_count += 1

        ratio = record.get('update_to_param_rms')
        if isinstance(ratio, (int, float)) and not isinstance(ratio, bool) and math.isfinite(float(ratio)):
            fval = float(ratio)
            self._param_ratio_sum += fval
            self._param_ratio_count += 1
            self._param_ratio_max = fval if self._param_ratio_max is None else max(self._param_ratio_max, fval)

    def summarize(self) -> dict[str, Any]:
        if self._grad_saw_nonfinite or self._grad_nonfinite_count > 0:
            grad_status = 'nonfinite'
        elif self._grad_l2_count > 0:
            grad_status = 'ok'
        else:
            grad_status = 'not_applicable'

        grad_summary: dict[str, Any] = {
            'status': grad_status,
            'updates': self._grad_updates,
            'nonfinite_count': self._grad_nonfinite_count,
            'grad_l2_pre_clip_mean': (self._grad_l2_sum / self._grad_l2_count) if self._grad_l2_count > 0 else None,
            'grad_l2_pre_clip_max': self._grad_l2_max,
        }

        if self._param_saw_nonfinite or self._param_nonfinite_count > 0:
            param_status = 'nonfinite'
        elif self._param_update_rms_count > 0:
            param_status = 'ok'
        else:
            param_status = 'not_applicable'

        param_summary: dict[str, Any] = {
            'status': param_status,
            'updates': self._param_updates,
            'nonfinite_count': self._param_nonfinite_count,
            'update_rms_mean': (
                (self._param_update_rms_sum / self._param_update_rms_count)
                if self._param_update_rms_count > 0
                else None
            ),
            'update_to_param_rms_mean': (
                (self._param_ratio_sum / self._param_ratio_count)
                if self._param_ratio_count > 0
                else None
            ),
            'update_to_param_rms_max': self._param_ratio_max,
        }

        return sanitize_json_health(
            {
                'schema': HEALTH_SCHEMA,
                'grad': grad_summary,
                'param': param_summary,
            }
        )


def _subsample_activation_rows(
    tensor: torch.Tensor,
    *,
    max_tokens: int,
    seed: int,
) -> torch.Tensor:
    t = tensor.detach()
    if t.ndim >= 2:
        flat = t.reshape(-1, t.shape[-1])
    else:
        flat = t.reshape(-1, 1)
    n_rows = int(flat.shape[0])
    if n_rows == 0 or max_tokens <= 0:
        return torch.empty((0, flat.shape[1] if flat.ndim == 2 else 1), dtype=torch.float32)
    if n_rows <= max_tokens:
        return flat.to(dtype=torch.float32)
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))
    idx = torch.randperm(n_rows, generator=gen, dtype=torch.int64)[:max_tokens].sort().values
    if flat.device.type != 'cpu':
        idx = idx.to(device=flat.device)
    return flat.index_select(0, idx).to(dtype=torch.float32)


def compute_activation_stats(
    tensor: torch.Tensor,
    *,
    max_tokens: int = 128,
    seed: int = 20261026,
    near_zero_threshold: float = 1e-4,
) -> dict[str, Any]:
    """Compute bounded FP32 activation summary on a deterministic token subsample."""
    dtype_name = str(tensor.dtype).removeprefix('torch.')
    sub = _subsample_activation_rows(tensor, max_tokens=max_tokens, seed=seed)
    numel = int(sub.numel())
    if numel == 0:
        return {
            'status': 'not_applicable',
            'dtype': dtype_name,
            'sampled_elements': 0,
            'nonfinite_count': 0,
            'mean': None,
            'rms': None,
            'std': None,
            'abs_max': None,
            'near_zero_fraction': None,
        }
    nonfinite_count = int((~torch.isfinite(sub)).sum().item())
    if nonfinite_count > 0:
        return {
            'status': 'nonfinite',
            'dtype': dtype_name,
            'sampled_elements': numel,
            'nonfinite_count': nonfinite_count,
            'mean': None,
            'rms': None,
            'std': None,
            'abs_max': None,
            'near_zero_fraction': None,
        }
    sub64 = sub.to(torch.float64)
    mean_val = float(sub64.mean().item())
    rms_val = math.sqrt(float((sub64 * sub64).mean().item()))
    std_val = float(torch.std(sub64, unbiased=False).item())
    abs_max_val = float(torch.max(torch.abs(sub64)).item())
    near_zero_frac = float((sub.abs() <= float(near_zero_threshold)).float().mean().item())
    return {
        'status': 'ok',
        'dtype': dtype_name,
        'sampled_elements': numel,
        'nonfinite_count': 0,
        'mean': mean_val,
        'rms': rms_val,
        'std': std_val,
        'abs_max': abs_max_val,
        'near_zero_fraction': near_zero_frac,
    }


def compute_residual_branch_ratio(
    pre_residual: torch.Tensor,
    branch_delta: torch.Tensor,
    *,
    max_tokens: int = 128,
    seed: int = 20261026,
    eps: float = 1e-12,
) -> float | None:
    """Compute RMS(branch_delta) / max(RMS(pre_residual), eps) on a bounded subsample."""
    pre_sub = _subsample_activation_rows(pre_residual, max_tokens=max_tokens, seed=seed)
    delta_sub = _subsample_activation_rows(branch_delta, max_tokens=max_tokens, seed=seed)
    if pre_sub.numel() == 0 or delta_sub.numel() == 0:
        return None
    if not (bool(torch.isfinite(pre_sub).all()) and bool(torch.isfinite(delta_sub).all())):
        return None
    pre_rms = math.sqrt(float((pre_sub.to(torch.float64) ** 2).mean().item()))
    delta_rms = math.sqrt(float((delta_sub.to(torch.float64) ** 2).mean().item()))
    return float(delta_rms / max(pre_rms, float(eps)))


def compute_logits_health(
    logits: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute legal successor distribution entropy and logit scale metrics for pretraining."""
    detached = logits.detach()
    if detached.ndim == 1:
        detached = detached.unsqueeze(0)
    if detached.shape[0] == 0:
        out = compute_legal_token_entropy([])
        out['total_positions'] = 0
        out['forced_token_fraction'] = None
        return out
    if legal_mask is not None:
        legal_list = [detached[i, legal_mask[i]] for i in range(detached.shape[0])]
    else:
        legal_list = [detached[i] for i in range(detached.shape[0])]
    out = compute_legal_token_entropy(legal_list)
    total_pos = int(detached.shape[0])
    out['total_positions'] = total_pos
    out['forced_token_fraction'] = (out['forced_count'] / total_pos) if total_pos > 0 else None
    return out


class PretrainingActivationProbe:
    """Scoped, zero-leakage activation sampler for pretraining forward passes."""

    def __init__(
        self,
        raw_model: nn.Module,
        *,
        max_tokens: int = 128,
        seed: int = 20261026,
        near_zero_threshold: float = 1e-4,
    ) -> None:
        self.raw_model = raw_model
        self.max_tokens = int(max_tokens)
        self.seed = int(seed)
        self.near_zero_threshold = float(near_zero_threshold)
        self.sites: dict[str, dict[str, Any]] = {}
        self.layer_indices: tuple[int, ...] = ()
        self._handles: list[Any] = []
        self._shared_attached = False

        backbone = getattr(getattr(raw_model, 'causal_lm', None), 'model', None)
        layers = getattr(backbone, 'layers', None)
        if layers is not None and len(layers) > 0:
            n = len(layers)
            self.layer_indices = tuple(dict.fromkeys((0, n // 2, n - 1)))

    def _stats(self, tensor: torch.Tensor, offset: int = 0) -> dict[str, Any]:
        return compute_activation_stats(
            tensor,
            max_tokens=self.max_tokens,
            seed=self.seed + offset,
            near_zero_threshold=self.near_zero_threshold,
        )

    def record_site(self, name: str, tensor: torch.Tensor, *, offset: int = 0) -> None:
        self.sites[name] = self._stats(tensor, offset=offset)

    def record_shared_layer(
        self,
        layer_idx: int,
        pre_attn: torch.Tensor,
        attn_delta: torch.Tensor,
        pre_mlp: torch.Tensor,
        mlp_delta: torch.Tensor,
    ) -> None:
        if layer_idx not in self.layer_indices:
            return
        post_mlp = pre_mlp + mlp_delta
        stats = self._stats(post_mlp, offset=layer_idx + 1)
        stats['attn_branch_ratio'] = compute_residual_branch_ratio(
            pre_attn, attn_delta, max_tokens=self.max_tokens, seed=self.seed + layer_idx + 1,
        )
        stats['mlp_branch_ratio'] = compute_residual_branch_ratio(
            pre_mlp, mlp_delta, max_tokens=self.max_tokens, seed=self.seed + layer_idx + 101,
        )
        self.sites[f'layer_{layer_idx}'] = stats

    def __enter__(self) -> 'PretrainingActivationProbe':
        self.sites.clear()
        backbone = getattr(getattr(self.raw_model, 'causal_lm', None), 'model', None)
        if hasattr(self.raw_model, '_hidden') and backbone is not None:
            self.raw_model._activation_probe = self
            self._shared_attached = True
            return self
        if backbone is not None and hasattr(backbone, 'layers'):
            for idx in self.layer_indices:
                layer = backbone.layers[idx]

                def _make_layer_hook(layer_idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            self.record_site(f'layer_{layer_idx}', t, offset=layer_idx + 1)

                    return _hook

                self._handles.append(layer.register_forward_hook(_make_layer_hook(idx)))
            norm = getattr(backbone, 'norm', None)
            if norm is not None:
                def _norm_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    if isinstance(out, torch.Tensor):
                        self.record_site('final_norm', out, offset=999)

                self._handles.append(norm.register_forward_hook(_norm_hook))
        else:
            def _root_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                if isinstance(out, torch.Tensor):
                    self.record_site('output', out, offset=1)

            self._handles.append(self.raw_model.register_forward_hook(_root_hook))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._shared_attached:
            self.raw_model._activation_probe = None
            self._shared_attached = False
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()

    def summary(self) -> dict[str, Any]:
        if not self.sites:
            return {'status': 'not_applicable', 'sites': {}}
        has_nonfinite = any(site.get('status') == 'nonfinite' for site in self.sites.values())
        return {
            'status': 'nonfinite' if has_nonfinite else 'ok',
            'sites': dict(self.sites),
        }
