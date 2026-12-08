"""Bounded headless matches using exactly the same players and loop as Web."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from mahjong.contracts import MahjongError
from mahjong.inference.sampling import (
    DEFAULT_INFERENCE_TEMPERATURE,
    DEFAULT_INFERENCE_TOP_P,
    validate_sampling_params,
)
from .llm import LLMPlayer, PROMPT_VERSION, SYSTEM_PROMPT, load_llm_configs
from .loop import DecisionLoop
from .mjai_bot import MjaiBotPlayer, load_mjai_bot_configs
from .players import ModelPlayer, RandomPlayer, load_model_policy


def run_match(bridge, players, *, seed, single_round=False, decision_timeout=120,
              max_windows=20000, cancel=None, export_mjai_path=None):
    """The caller binds four controllers before reset. No Web/session/IPC required."""
    if any(p is None for p in players) or type(max_windows) is not int or max_windows <= 0:
        raise MahjongError("CONFIG_INVALID", "离线评估需要四席自动玩家及正数窗口上限")
    loop = DecisionLoop(bridge, players, decision_timeout=decision_timeout)
    started = time.monotonic()
    rounds, windows = 0, 0
    status, error, scores, ranks, pool = "failed", None, None, None, None
    try:
        bridge.reset(seed=seed)
        while True:
            if cancel is not None and cancel():
                raise MahjongError("CANCELLED", "评估已取消")
            pending = loop.collect(cancel=cancel)
            if not pending.views:
                rounds += 1
                result = bridge.round_result()
                if single_round:
                    scores, pool = result["scores"], result["kyotaku"]
                    status = "complete"
                    break
                if bridge.next_round().status == "game_ended":
                    final = bridge.public_table(0)["final"]
                    scores, ranks, pool = final["scores"], final["ranks"], 0
                    status = "complete"
                    break
                continue
            if windows >= max_windows:
                raise MahjongError("EVALUATION_FAILED", "对局超过窗口预算")
            loop.apply(pending)
            windows += 1
        if export_mjai_path is not None and status == "complete":
            out_path = Path(export_mjai_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
            lines = [json.dumps(ev, ensure_ascii=False, separators=(",", ":")) for ev in bridge.export_mjai_log()]
            tmp_path.write_text("\n".join(lines) + "\n")
            os.replace(tmp_path, out_path)
    except MahjongError as exc:
        status = "cancelled" if exc.code == "CANCELLED" else "failed"
        error = dict(code=exc.code, message=exc.message, phase=exc.phase,
                     details=deepcopy(exc.details), traceback=traceback.format_exc())
    except Exception as exc:
        error = dict(code="EVALUATION_FAILED", message=f"评估执行失败（{type(exc).__name__}）",
                     exception_type=type(exc).__name__, traceback=traceback.format_exc())
    finally:
        for player in players:
            close_fn = getattr(player, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
    style_stats = None
    if status == "complete":
        try:
            from mahjong.bench.metrics import extract_match_style_stats

            style_stats = extract_match_style_stats(bridge.export_mjai_log())
        except Exception:
            style_stats = None
    return dict(status=status, error=error, seed=seed, rounds=rounds, windows=windows,
                seconds=time.monotonic() - started, scores=scores, ranks=ranks,
                unclaimed_kyotaku=pool, decisions=loop.decisions,
                llm_stats=[deepcopy(p.stats) if isinstance(p, LLMPlayer) else None for p in players],
                bot_stats=[deepcopy(p.stats) if isinstance(p, MjaiBotPlayer) else None for p in players],
                style_stats=style_stats)


_ORIGINAL_RUN_MATCH = run_match


def _resolve_arena_device(requested_device, player_specs):
    if requested_device != "auto":
        return requested_device
    if any(spec.startswith(("checkpoint:", "weights:", "actor:")) for spec in player_specs):
        import torch

        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return "cuda:0"
    return "cpu"


def _compute_auto_num_tables(memory_budget, player_specs, num_unique_models, total_matches):
    import torch

    if memory_budget.device != "cuda:0" or not torch.cuda.is_available():
        return 1
    memory_budget.refresh()
    limit = memory_budget.limit_bytes
    if limit is None:
        free, _ = torch.cuda.mem_get_info("cuda:0")
        reserved = torch.cuda.memory_reserved("cuda:0")
        limit = free + reserved
    allocated = torch.cuda.memory_allocated("cuda:0")
    headroom = int(2.0 * 2**30) + num_unique_models * 220 * 2**20
    avail_for_kv = max(0, int(limit) - int(allocated) - headroom)
    model_seats = max(1, sum(1 for s in player_specs if s.startswith(("checkpoint:", "weights:", "actor:"))))
    per_table_bytes = model_seats * 128 * 2**20
    max_safe = max(1, min(24, avail_for_kv // per_table_bytes))
    return max(1, min(total_matches, max_safe))


def evaluate_cli(options, *, cancel=None, on_match=None):
    from .bridge import ArenaDecisionBridge, profile_for
    from mahjong.inference.policy import digest
    from mahjong.policy.execution import policy_precision
    from .memory import ModelMemoryBudget

    if (not math.isfinite(options.decision_timeout) or options.decision_timeout <= 0
            or options.max_windows <= 0 or len(set(options.seeds)) != len(options.seeds)
            or any(not 0 <= seed < 2**32 for seed in options.seeds)):
        raise MahjongError("CONFIG_INVALID", "评估需要有限正数时限、窗口预算及不重复的32位无符号种子")
    num_tables_opt = getattr(options, "num_tables", None)
    max_batch_opt = getattr(options, "max_batch_size", None)
    batch_wait_opt = getattr(options, "batch_wait_ms", 2.0)
    env_workers_opt = getattr(options, "env_workers", None)
    if num_tables_opt is not None and (type(num_tables_opt) is not int or num_tables_opt < 1):
        raise MahjongError("CONFIG_INVALID", "num_tables 必须为正整数")
    if max_batch_opt is not None and (type(max_batch_opt) is not int or max_batch_opt < 1):
        raise MahjongError("CONFIG_INVALID", "max_batch_size 必须为正整数")
    if (isinstance(batch_wait_opt, bool) or not isinstance(batch_wait_opt, (int, float))
            or not math.isfinite(batch_wait_opt) or batch_wait_opt < 0):
        raise MahjongError("CONFIG_INVALID", "batch_wait_ms 必须为非负有限数字")
    if env_workers_opt is not None and (type(env_workers_opt) is not int or env_workers_opt < 0):
        raise MahjongError("CONFIG_INVALID", "env_workers 必须为非负整数")
    temperature, top_p = validate_sampling_params(
        getattr(options, "temperature", DEFAULT_INFERENCE_TEMPERATURE),
        getattr(options, "top_p", DEFAULT_INFERENCE_TOP_P),
    )

    output = Path(options.output)
    if output.exists():
        raise MahjongError("CONFIG_INVALID", "评估报告已存在，请使用新路径")
    device = _resolve_arena_device(getattr(options, "device", "auto"), options.players)
    memory_budget = ModelMemoryBudget(device, getattr(options, 'gpu_memory_gib', 16.))
    configs = load_llm_configs(options.llm_config)
    mjai_configs = load_mjai_bot_configs(getattr(options, "mjai_bot_config", None))
    export_mjai_dir = getattr(options, "export_mjai_dir", None)
    export_dir_path = None if export_mjai_dir is None else Path(export_mjai_dir)
    policies, identities = {}, []
    sources, source_identities = {}, {}
    for spec in options.players:
        if spec == "random":
            identities.append(dict(kind="random"))
        elif spec in configs:
            identities.append(dict(kind="llm", **configs[spec].public(),
                                   config=asdict(configs[spec])))
        elif spec in mjai_configs:
            identities.append(dict(kind="mjai_bot", **mjai_configs[spec].public()))
        elif spec.startswith("mjai:"):
            raise MahjongError("CONFIG_INVALID", f"MJAI Bot 策略未配置: {spec}")
        elif spec.startswith(("checkpoint:", "weights:", "actor:")):
            prefix, path = spec.split(':', 1)
            kind = prefix
            if not path:
                raise MahjongError('CONFIG_INVALID', 'model player path is empty')
            path = Path(path).resolve()
            key = (kind, str(path))
            if key not in sources:
                policy = load_model_policy(path, kind=kind, device=device, memory_budget=memory_budget)
                if kind == 'checkpoint':
                    policy.verify_training_profile(profile_for("hanchan"))
                    source = policy.source
                    identity = {k: source[k] for k in (
                        'run_id', 'attempt_id', 'checkpoint_id', 'manifest_hash', 'global_step')}
                elif kind == 'actor':
                    source = policy.source or {}
                    ref = source.get('actor_ref', {})
                    identity = dict(
                        checkpoint_id=path.name,
                        artifact_id=ref.get('artifact_id', path.name),
                        weights_sha256=ref.get('weights_sha256'),
                    )
                else:
                    with path.open('rb') as stream:
                        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                    identity = dict(checkpoint_id=path.name, state_sha256=sha)
                sources[key] = policy
                source_identities[key] = dict(kind='model', source_kind=kind, **identity,
                                             precision=policy_precision(policy.model),
                                             model_binding_digest=policy.binding_digest)
            policies[spec] = sources[key]
            identities.append(deepcopy(source_identities[key]))
        else:
            raise MahjongError("CONFIG_INVALID", "玩家必须为 random、已配置的 llm:<id>、mjai:<id>、checkpoint:<目录>、weights:<文件> 或 actor:<目录>")

    total_matches = len(options.seeds) * (4 if options.rotate else 1)
    use_batched = (
        run_match is _ORIGINAL_RUN_MATCH
        and total_matches > 0
        and (
            (device == "cuda:0" and bool(policies))
            or (num_tables_opt is not None and num_tables_opt > 1)
            or (env_workers_opt is not None and env_workers_opt >= 1)
        )
    )

    eval_started = time.monotonic()
    backend_stats = {}
    if use_batched:
        try:
            from .batched_eval import run_arena_matches
        except ImportError:
            use_batched = False

    if use_batched:
        if num_tables_opt is not None:
            effective_tables = min(total_matches, num_tables_opt)
        elif device == "cuda:0" and policies:
            effective_tables = _compute_auto_num_tables(memory_budget, options.players, len(sources), total_matches)
        else:
            effective_tables = min(total_matches, max(1, (os.cpu_count() or 4) // 2))
        effective_max_batch = max_batch_opt if max_batch_opt is not None else min(32, max(8, effective_tables * 2))
        if env_workers_opt is not None:
            effective_env_workers = env_workers_opt
        elif effective_tables >= 2 and not configs and not mjai_configs:
            effective_env_workers = min(effective_tables, max(2, (os.cpu_count() or 4) // 2), 8)
        else:
            effective_env_workers = 0

        print(
            f"arena-evaluate batched: device={device} matches={total_matches} "
            f"tables={effective_tables} max_batch={effective_max_batch} env_workers={effective_env_workers}",
            flush=True,
        )

        def _wrapped_on_match(outcome, idents):
            print(
                f"seed={outcome['seed']} rotation={outcome['rotation']} {outcome['status']} "
                f"windows={outcome['windows']} scores={outcome['scores']}",
                flush=True,
            )
            if outcome['error'] is not None:
                print(json.dumps(dict(seed=outcome['seed'], rotation=outcome['rotation'], error=outcome['error']),
                                 ensure_ascii=False), flush=True)
            if on_match is not None:
                on_match(outcome, idents)

        outcomes, backend_stats = run_arena_matches(
            seeds=options.seeds,
            rotate=options.rotate,
            player_specs=options.players,
            llm_configs=configs,
            mjai_configs=mjai_configs,
            policies=policies,
            identities=identities,
            mode=options.mode,
            device=device,
            decision_timeout=options.decision_timeout,
            max_windows=options.max_windows,
            num_tables=effective_tables,
            max_batch_size=effective_max_batch,
            batch_wait_ms=float(batch_wait_opt),
            env_workers=effective_env_workers,
            memory_budget=memory_budget,
            temperature=temperature,
            top_p=top_p,
            export_mjai_dir=export_dir_path,
            cancel=cancel,
            on_match=_wrapped_on_match,
        )
    else:
        outcomes = []
        for seed in options.seeds:
            for rotation in range(4 if options.rotate else 1):
                order = [(seat - rotation) % 4 for seat in range(4)]
                bridge = ArenaDecisionBridge(profile_for(options.mode), model_binding_digest="arena-non-model")
                players, controllers = [], []
                for seat, index in enumerate(order):
                    spec = options.players[index]
                    if spec == "random":
                        derived = int.from_bytes(hashlib.sha256(f"arena/random/v1:{seed}:{seat}".encode()).digest(), "big")
                        players.append(RandomPlayer(derived))
                        controllers.append(("random", None))
                    elif spec in configs:
                        players.append(LLMPlayer(configs[spec]))
                        controllers.append(("llm", None))
                    elif spec in mjai_configs:
                        players.append(MjaiBotPlayer(mjai_configs[spec], bridge=bridge, seat=seat))
                        controllers.append(("mjai_bot", None))
                    else:
                        derived = int.from_bytes(hashlib.sha256(f"arena/model-sampling/v1:{seed}:{seat}".encode()).digest()[:8], "big")
                        players.append(ModelPlayer(policies[spec], seed=derived, memory_budget=memory_budget,
                                                   temperature=temperature, top_p=top_p))
                        controllers.append(("model", policies[spec]))
                bridge.bind_controllers(controllers)
                print(f"seed={seed} rotation={rotation} started", flush=True)
                mjai_path = None if export_dir_path is None else export_dir_path / f"seed-{seed}-rot-{rotation}.jsonl"
                outcome = run_match(bridge, players, seed=seed, single_round=options.mode == "single",
                                    decision_timeout=options.decision_timeout,
                                    max_windows=options.max_windows, cancel=cancel,
                                    export_mjai_path=mjai_path)
                outcome.update(rotation=rotation, player_indices=order,
                               prefix_cache=[p.prefix_cache.snapshot() if isinstance(p, ModelPlayer) else None for p in players],
                               model_sampling_seeds=[p.generator.initial_seed() if isinstance(p, ModelPlayer) else None for p in players])
                outcomes.append(outcome)
                print(f"seed={seed} rotation={rotation} {outcome['status']} windows={outcome['windows']} scores={outcome['scores']}", flush=True)
                if outcome['error'] is not None:
                    print(json.dumps(dict(seed=seed, rotation=rotation, error=outcome['error']),
                                     ensure_ascii=False), flush=True)
                if on_match is not None:
                    on_match(deepcopy(outcome), deepcopy(identities))
                if outcome["status"] == "cancelled":
                    break
            if outcomes[-1]["status"] == "cancelled":
                break

    elapsed = max(1e-6, time.monotonic() - eval_started)
    tot_dec = sum(sum(o.get("decisions") or ()) for o in outcomes)
    batches = backend_stats.get("batches", 0)
    avg_b = (backend_stats["batched_items"] / batches) if batches else 0.0
    print(
        f"吞吐统计: games={len(outcomes)} wall={elapsed:.2f}s "
        f"({elapsed / max(1, len(outcomes)):.2f}s/game, {tot_dec / elapsed:.1f} dec/s"
        + (f", avg_batch={avg_b:.1f}, max_batch={backend_stats.get('max_batch_observed', 0)}" if batches else "")
        + ")",
        flush=True,
    )
    # Only complete seed groups enter summaries. Four rotations of one seed do
    # not become four independent observations, and failed matches do not vanish.
    groups = []
    for seed in options.seeds:
        matches = [o for o in outcomes if o["seed"] == seed]
        if len(matches) != (4 if options.rotate else 1) or any(o["status"] != "complete" for o in matches):
            continue
        scores, ranks = [[] for _ in range(4)], [[] for _ in range(4)]
        for match in matches:
            for seat, index in enumerate(match["player_indices"]):
                scores[index].append(match["scores"][seat])
                if match["ranks"] is not None:
                    ranks[index].append(match["ranks"][seat])
        groups.append(dict(seed=seed, scores=[sum(v) / len(v) for v in scores],
                           ranks=None if options.mode == "single" else [sum(v) / len(v) for v in ranks]))
    report = dict(schema="mahjong-arena-evaluation/1", mode=options.mode,
                  profile_digest=digest(profile_for(options.mode)), players=identities,
                  prompt_version=PROMPT_VERSION, prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                  seeds=options.seeds, rotate=options.rotate, decision_timeout=options.decision_timeout,
                  max_windows=options.max_windows, outcomes=outcomes, seed_groups=groups,
                  completed_seed_groups=len(groups), failed_matches=sum(o["status"] != "complete" for o in outcomes),
                  model_sampling="categorical", model_temperature=temperature, model_top_p=top_p,
                  strength_claim=False,
                  gpu_memory=memory_budget.snapshot(),
                  model_summaries=model_summaries(identities, outcomes, groups,
                                                 profile_for(options.mode)['initial_scores']),
                  bot_summaries=_kind_summaries('mjai_bot', identities, outcomes, groups,
                                                profile_for(options.mode)['initial_scores']))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"评估报告：{output}", flush=True)
    return 0 if report["failed_matches"] == 0 else 1


def _kind_summaries(target_kind, identities, outcomes, groups, initial_scores):
    """Group repeated seats by identity for one participant kind."""
    from mahjong.bench.metrics import aggregate_style_stats, seed_group_bootstrap_ci
    from mahjong.inference.policy import digest

    entries = {}
    for index, identity in enumerate(identities):
        if identity['kind'] != target_kind:
            continue
        key = digest(identity)
        if key not in entries:
            entries[key] = dict(identity=deepcopy(identity), player_indices=[],
                                appearances=0, total_score=0, net_points=0, ranks=[],
                                seat_style_stats=[], group_ranks={}, group_nets={})
        entries[key]['player_indices'].append(index)
    complete_seeds = {g['seed'] for g in groups}
    for match in outcomes:
        if match['seed'] not in complete_seeds or match['status'] != 'complete':
            continue
        match_style = match.get('style_stats')
        seed = match['seed']
        for seat, index in enumerate(match['player_indices']):
            identity = identities[index]
            if identity['kind'] != target_kind:
                continue
            row = entries[digest(identity)]
            net = match['scores'][seat] - initial_scores[seat]
            row['appearances'] += 1
            row['total_score'] += match['scores'][seat]
            row['net_points'] += net
            row['group_nets'].setdefault(seed, []).append(net)
            if match['ranks'] is not None:
                r = match['ranks'][seat]
                row['ranks'].append(r)
                row['group_ranks'].setdefault(seed, []).append(r)
            if isinstance(match_style, list) and seat < len(match_style) and isinstance(match_style[seat], dict):
                row['seat_style_stats'].append(match_style[seat])
    result = []
    for row in entries.values():
        ranks = row.pop('ranks')
        seat_style = row.pop('seat_style_stats')
        group_ranks = row.pop('group_ranks')
        group_nets = row.pop('group_nets')
        count = row['appearances']
        rank_counts = [ranks.count(pos) for pos in range(1, 5)] if ranks else [0, 0, 0, 0]
        avoid_fourth = (1.0 - (rank_counts[3] / len(ranks))) if ranks else None
        rank_utils = [(3.0, 1.0, -1.0, -3.0)[r - 1] for r in ranks] if ranks else []
        mean_util = (sum(rank_utils) / len(rank_utils)) if rank_utils else None
        rank_group_means = [sum(vals) / len(vals) for vals in group_ranks.values() if vals]
        net_group_means = [sum(vals) / len(vals) for vals in group_nets.values() if vals]
        row.update(
            mean_score=row['total_score'] / count if count else None,
            mean_net_points=row['net_points'] / count if count else None,
            mean_rank=sum(ranks) / len(ranks) if ranks else None,
            rank_counts=rank_counts,
            avoid_fourth_rate=avoid_fourth,
            mean_rank_utility=mean_util,
            style=aggregate_style_stats(seat_style, ranks=ranks or None) if seat_style else None,
            seed_group_ci={
                'mean_rank': seed_group_bootstrap_ci(rank_group_means),
                'mean_net_points': seed_group_bootstrap_ci(net_group_means),
            },
        )
        result.append(row)
    return result


def model_summaries(identities, outcomes, groups, initial_scores):
    """Group repeated model seats; only fully completed seed groups count."""
    return _kind_summaries('model', identities, outcomes, groups, initial_scores)
