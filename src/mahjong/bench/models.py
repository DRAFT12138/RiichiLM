"""Model spec parsing, device resolution, unified policy loading, and atomic I/O."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import uuid

from mahjong.contracts import MahjongError

__all__ = [
    'LoadedBenchPolicy',
    'ParsedSpec',
    'atomic_write_json',
    'atomic_write_text',
    'default_label_for_spec',
    'load_bench_policy',
    'parse_model_spec',
    'resolve_device',
]


@dataclass(frozen=True)
class ParsedSpec:
    """Normalized model/participant specification with optional display label."""

    label: str
    arena_spec: str
    kind: str
    target: str


@dataclass(frozen=True)
class LoadedBenchPolicy:
    """Loaded PolicyInference plus canonical benchmark identity."""

    label: str
    arena_spec: str
    policy: Any
    identity: dict[str, Any]


def default_label_for_spec(arena_spec: str) -> str:
    if arena_spec == 'random':
        return 'random'
    if ':' not in arena_spec:
        return arena_spec
    kind, rest = arena_spec.split(':', 1)
    if kind in ('llm', 'mjai'):
        return f'{kind}:{rest}'
    p = Path(rest)
    return p.name or rest


def parse_model_spec(raw: str) -> ParsedSpec:
    """Parse '[label=]<kind>:<target>' or '[label=]random'."""
    text = str(raw).strip()
    if not text:
        raise MahjongError('CONFIG_INVALID', '模型规格不能为空')
    label: str | None = None
    body = text
    eq_pos = text.find('=')
    colon_pos = text.find(':')
    if eq_pos > 0 and (colon_pos == -1 or eq_pos < colon_pos):
        label = text[:eq_pos].strip()
        body = text[eq_pos + 1 :].strip()
        if not label:
            raise MahjongError('CONFIG_INVALID', f'无效的模型标签: {raw}')

    if body == 'random':
        return ParsedSpec(label=label or 'random', arena_spec='random', kind='random', target='random')

    if ':' not in body:
        raise MahjongError(
            'CONFIG_INVALID',
            f'玩家/模型规格须为 weights:<文件>、checkpoint:<目录>、actor:<目录>、mjai:<id>、llm:<id> 或 random: {raw}',
        )
    kind, target = body.split(':', 1)
    if kind not in ('weights', 'checkpoint', 'actor', 'mjai', 'llm') or not target:
        raise MahjongError('CONFIG_INVALID', f'不支持的模型规格: {raw}')

    if kind in ('weights', 'checkpoint', 'actor'):
        resolved = str(Path(target).resolve())
        arena_spec = f'{kind}:{resolved}'
        auto_label = Path(target).name or resolved
    else:
        arena_spec = f'{kind}:{target}'
        auto_label = arena_spec
    return ParsedSpec(label=label or auto_label, arena_spec=arena_spec, kind=kind, target=target)


def resolve_device(requested: str) -> str:
    if requested != 'auto':
        return requested
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return 'cuda:0'
    return 'cpu'


def load_bench_policy(parsed: ParsedSpec, *, device: str, memory_budget: Any = None) -> LoadedBenchPolicy:
    """Load weights:/checkpoint:/actor: into PolicyInference and build identity metadata."""
    from mahjong.arena.players import load_model_policy
    from mahjong.policy.execution import policy_precision

    if parsed.kind not in ('weights', 'checkpoint', 'actor'):
        raise MahjongError('CONFIG_INVALID', f'离线/分布评测仅支持本地模型 (weights/checkpoint/actor)，收到: {parsed.arena_spec}')

    path = Path(parsed.arena_spec.split(':', 1)[1]).resolve()
    policy = load_model_policy(path, kind=parsed.kind, device=device, memory_budget=memory_budget)
    identity: dict[str, Any] = {
        'label': parsed.label,
        'spec': parsed.arena_spec,
        'kind': 'model',
        'source_kind': parsed.kind,
        'path': str(path),
        'precision': policy_precision(policy.model),
        'model_binding_digest': policy.binding_digest,
    }
    if parsed.kind == 'weights':
        with path.open('rb') as stream:
            identity['state_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        identity['checkpoint_id'] = path.name
    elif parsed.kind == 'checkpoint':
        src = policy.source or {}
        for k in ('run_id', 'attempt_id', 'checkpoint_id', 'manifest_hash', 'global_step'):
            if k in src:
                identity[k] = src[k]
    elif parsed.kind == 'actor':
        src = policy.source or {}
        ref = src.get('actor_ref', {})
        identity['checkpoint_id'] = path.name
        identity['artifact_id'] = ref.get('artifact_id', path.name)
        identity['weights_sha256'] = ref.get('weights_sha256')
        identity['provenance'] = src.get('provenance')

    return LoadedBenchPolicy(label=parsed.label, arena_spec=parsed.arena_spec, policy=policy, identity=identity)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.tmp-{path.name}-{uuid.uuid4().hex}'
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
