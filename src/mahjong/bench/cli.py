"""CLI parser and dispatcher for `python -m mahjong bench ...`."""
from __future__ import annotations

from typing import Any

from mahjong.inference.sampling import DEFAULT_INFERENCE_TEMPERATURE, DEFAULT_INFERENCE_TOP_P

__all__ = ['dispatch_bench_cli', 'register_bench_cli']


def register_bench_cli(parser: Any) -> None:
    sub = parser.add_subparsers(dest='bench_command', required=True)

    # 1. Nanikiru 601
    p_nan = sub.add_parser('nanikiru', help='Benchmark 1: 何切 601 精确分布、校准、牌效与错题导出')
    p_nan.add_argument('--models', nargs='+', required=True, help='待测模型列表 ([label=]weights:<file>|checkpoint:<dir>|actor:<dir>)')
    p_nan.add_argument('--dataset-dir', required=True, help='Nanikiru 评估题集目录（需含 manifest.json 与 questions.jsonl）')
    p_nan.add_argument('--device', choices=('auto', 'cpu', 'cuda:0'), default='auto')
    p_nan.add_argument('--max-questions', type=int, default=None)
    p_nan.add_argument('--no-mistakes', action='store_true', help='不导出错题 JSONL')
    p_nan.add_argument('--output', required=True)

    # 2. Pure Rule-Engine Tile Efficiency
    p_eff = sub.add_parser('efficiency', help='Benchmark 2: 纯规则引擎客观牌效基准 (Shanten & Ukeire)')
    p_eff.add_argument('--models', nargs='+', required=True)
    p_eff.add_argument('--source', choices=('nanikiru', 'corpus', 'mjai-dir'), default='nanikiru')
    p_eff.add_argument('--dataset-dir', default=None)
    p_eff.add_argument('--corpus', default=None)
    p_eff.add_argument('--mjai-dir', default=None)
    p_eff.add_argument('--source-prefix', default=None)
    p_eff.add_argument('--mode', choices=('single', 'tonpuu', 'hanchan'), default='hanchan')
    p_eff.add_argument('--max-games', type=int, default=None)
    p_eff.add_argument('--max-samples', type=int, default=None)
    p_eff.add_argument('--sample-seed', type=int, default=20261202)
    p_eff.add_argument('--device', choices=('auto', 'cpu', 'cuda:0'), default='auto')
    p_eff.add_argument('--no-prefix-cache', action='store_true')
    p_eff.add_argument('--output', required=True)

    # 3. Offline Multi-Scenario & 6-Axis Style Fingerprint
    p_off = sub.add_parser('offline', help='Benchmark 3: 离线专家多场景对齐、校准与六维客观风格指纹')
    p_off.add_argument('--models', nargs='+', required=True)
    src_group = p_off.add_mutually_exclusive_group(required=True)
    src_group.add_argument('--corpus', default=None, help='text/3 语料目录（严格使用 validation 划分）')
    src_group.add_argument('--mjai-dir', default=None, help='MJAI JSONL 牌谱目录')
    p_off.add_argument('--source-prefix', default=None, help='可选：仅评估指定 source_key/shard 前缀')
    p_off.add_argument('--mode', choices=('single', 'tonpuu', 'hanchan'), default='hanchan')
    p_off.add_argument('--seats', default='all', help='MJAI 目录评估席位: all 或逗号分隔 0,1,2,3')
    p_off.add_argument('--max-games', type=int, default=None)
    p_off.add_argument('--max-samples', type=int, default=2000)
    p_off.add_argument('--sample-seed', type=int, default=20261202)
    p_off.add_argument('--device', choices=('auto', 'cpu', 'cuda:0'), default='auto')
    p_off.add_argument('--no-prefix-cache', action='store_true')
    p_off.add_argument('--output', required=True)

    # 4A. Multi-Model 4P Plackett-Luce Ladder
    p_lad = sub.add_parser('ladder', help='Benchmark 4B: 多模型 4 人原生 Plackett-Luce 天梯与风格雷达')
    p_lad.add_argument('--models', nargs='+', required=True, help='至少 4 个参与者 ([label=]weights:/checkpoint:/actor:/mjai:/random)')
    p_lad.add_argument('--mode', choices=('tonpuu', 'hanchan'), default='hanchan')
    p_lad.add_argument('--seeds-per-table', type=int, default=8)
    p_lad.add_argument('--root-seed', type=int, default=20261202)
    p_lad.add_argument('--max-tables', type=int, default=None)
    p_lad.add_argument('--anchor', default=None, help='锚定 Elo=1500 的基准参与者标签或规格')
    p_lad.add_argument('--device', choices=('auto', 'cpu', 'cuda:0'), default='auto')
    p_lad.add_argument('--gpu-memory-gib', type=float, default=16.0)
    p_lad.add_argument('--num-tables', type=int, default=None)
    p_lad.add_argument('--max-batch-size', type=int, default=None)
    p_lad.add_argument('--batch-wait-ms', type=float, default=2.0)
    p_lad.add_argument('--env-workers', type=int, default=None)
    p_lad.add_argument('--temperature', type=float, default=DEFAULT_INFERENCE_TEMPERATURE)
    p_lad.add_argument('--top-p', type=float, default=DEFAULT_INFERENCE_TOP_P)
    p_lad.add_argument('--decision-timeout', type=float, default=120.0)
    p_lad.add_argument('--max-windows', type=int, default=20000)
    p_lad.add_argument('--llm-config', default=None)
    p_lad.add_argument('--mjai-bot-config', default=None)
    p_lad.add_argument('--export-mjai-dir', default=None)
    p_lad.add_argument('--bootstrap-samples', type=int, default=500)
    p_lad.add_argument('--resume', action='store_true')
    p_lad.add_argument('--output', required=True)

    # 4B. 1v3 Duplicate Paired Evaluation
    p_pair = sub.add_parser('paired', help='Benchmark 4A: 1v3 同牌山四席换座复式显著性配对评测')
    p_pair.add_argument('--candidate', required=True)
    p_pair.add_argument('--baseline', required=True)
    p_pair.add_argument('--opponent', default=None, help='默认与 --baseline 相同；可填外部 mjai:<id> 等')
    p_pair.add_argument('--mode', choices=('tonpuu', 'hanchan'), default='hanchan')
    p_pair.add_argument('--seed-groups', type=int, default=32)
    p_pair.add_argument('--seed-plan', choices=('monitor', 'heldout'), default='heldout')
    p_pair.add_argument('--root-seed', type=int, default=None)
    p_pair.add_argument('--device', choices=('auto', 'cpu', 'cuda:0'), default='auto')
    p_pair.add_argument('--gpu-memory-gib', type=float, default=16.0)
    p_pair.add_argument('--num-tables', type=int, default=None)
    p_pair.add_argument('--max-batch-size', type=int, default=None)
    p_pair.add_argument('--batch-wait-ms', type=float, default=2.0)
    p_pair.add_argument('--env-workers', type=int, default=None)
    p_pair.add_argument('--temperature', type=float, default=DEFAULT_INFERENCE_TEMPERATURE)
    p_pair.add_argument('--top-p', type=float, default=DEFAULT_INFERENCE_TOP_P)
    p_pair.add_argument('--decision-timeout', type=float, default=120.0)
    p_pair.add_argument('--max-windows', type=int, default=20000)
    p_pair.add_argument('--llm-config', default=None)
    p_pair.add_argument('--mjai-bot-config', default=None)
    p_pair.add_argument('--export-mjai-dir', default=None)
    p_pair.add_argument('--bootstrap-samples', type=int, default=4000)
    p_pair.add_argument('--resume', action='store_true')
    p_pair.add_argument('--output', required=True)

    # 5. Suite & Unified Evaluation Card
    p_suite = sub.add_parser('suite', help='一键运行综合基准预设 (fast/standard/release) 并生成模型评估卡')
    p_suite.add_argument('--candidate', required=True)
    p_suite.add_argument('--baseline', default=None)
    p_suite.add_argument('--opponent', default=None)
    p_suite.add_argument('--profile', choices=('fast', 'standard', 'release'), default='fast')
    p_suite.add_argument('--device', choices=('auto', 'cpu', 'cuda:0'), default='auto')
    p_suite.add_argument('--dataset-dir', default=None)
    p_suite.add_argument('--corpus', default=None)
    p_suite.add_argument('--source-prefix', default=None)
    p_suite.add_argument('--mjai-dir', default=None)
    p_suite.add_argument('--skip-nanikiru', action='store_true')
    p_suite.add_argument('--skip-efficiency', action='store_true')
    p_suite.add_argument('--skip-offline', action='store_true')
    p_suite.add_argument('--skip-paired', action='store_true')
    p_suite.add_argument('--output', required=True)

    p_rep = sub.add_parser('report', help='聚合多份 bench 报告 JSON 生成统一模型评估卡')
    p_rep.add_argument('--inputs', nargs='+', required=True, help='各 bench 子报告 JSON 路径或输出目录')
    p_rep.add_argument('--output', required=True)


def _parse_seats(raw: str) -> tuple[int, ...]:
    if raw == 'all':
        return (0, 1, 2, 3)
    return tuple(int(part.strip()) for part in raw.split(',') if part.strip())


def dispatch_bench_cli(options: Any, *, cancel: Any = None) -> int:
    cmd = options.bench_command
    if cmd == 'nanikiru':
        from mahjong.bench.nanikiru import run_nanikiru_benchmark

        rep = run_nanikiru_benchmark(
            options.models,
            dataset_dir=options.dataset_dir,
            output_dir=options.output,
            device=options.device,
            max_questions=options.max_questions,
            export_mistakes=not options.no_mistakes,
            cancel=cancel,
        )
        print(f"Nanikiru 评测完成: questions={rep['total_questions']} output={options.output}", flush=True)
        return 0

    if cmd == 'efficiency':
        from mahjong.bench.efficiency import run_efficiency_benchmark

        rep = run_efficiency_benchmark(
            options.models,
            source=options.source,
            dataset_dir=options.dataset_dir,
            corpus_dir=options.corpus,
            mjai_dir=options.mjai_dir,
            source_prefix=options.source_prefix,
            mode=options.mode,
            max_games=options.max_games,
            max_samples=options.max_samples,
            sample_seed=options.sample_seed,
            output_dir=options.output,
            device=options.device,
            use_prefix_cache=not options.no_prefix_cache,
            cancel=cancel,
        )
        print(f"牌效评测完成: decisions={rep['source']['decisions']} output={options.output}", flush=True)
        return 0

    if cmd == 'offline':
        from mahjong.bench.offline import run_offline_benchmark

        rep = run_offline_benchmark(
            options.models,
            corpus_dir=options.corpus,
            mjai_dir=options.mjai_dir,
            source_prefix=options.source_prefix,
            mode=options.mode,
            seats=_parse_seats(options.seats),
            max_games=options.max_games,
            max_samples=options.max_samples,
            sample_seed=options.sample_seed,
            output_dir=options.output,
            device=options.device,
            use_prefix_cache=not options.no_prefix_cache,
            cancel=cancel,
        )
        print(f"离线多场景评测完成: decisions={rep['source']['decisions']} output={options.output}", flush=True)
        return 0

    if cmd == 'ladder':
        from mahjong.bench.ladder import run_ladder_benchmark

        rep = run_ladder_benchmark(
            options.models,
            output_dir=options.output,
            mode=options.mode,
            seeds_per_table=options.seeds_per_table,
            root_seed=options.root_seed,
            max_tables=options.max_tables,
            anchor=options.anchor,
            device=options.device,
            gpu_memory_gib=options.gpu_memory_gib,
            num_tables=options.num_tables,
            max_batch_size=options.max_batch_size,
            batch_wait_ms=options.batch_wait_ms,
            env_workers=options.env_workers,
            temperature=options.temperature,
            top_p=options.top_p,
            decision_timeout=options.decision_timeout,
            max_windows=options.max_windows,
            llm_config=options.llm_config,
            mjai_bot_config=options.mjai_bot_config,
            export_mjai_dir=options.export_mjai_dir,
            resume=bool(options.resume),
            bootstrap_samples=options.bootstrap_samples,
            cancel=cancel,
        )
        print(
            f"天梯赛完成: groups={rep['completed_seed_groups']} matches={rep['counted_matches']} output={options.output}",
            flush=True,
        )
        return 0 if rep['failed_matches'] == 0 else 1

    if cmd == 'paired':
        from mahjong.bench.ladder import run_paired_benchmark

        rep = run_paired_benchmark(
            candidate=options.candidate,
            baseline=options.baseline,
            opponent=options.opponent,
            output_dir=options.output,
            mode=options.mode,
            seed_groups=options.seed_groups,
            seed_plan=options.seed_plan,
            root_seed=options.root_seed,
            device=options.device,
            gpu_memory_gib=options.gpu_memory_gib,
            num_tables=options.num_tables,
            max_batch_size=options.max_batch_size,
            batch_wait_ms=options.batch_wait_ms,
            env_workers=options.env_workers,
            temperature=options.temperature,
            top_p=options.top_p,
            decision_timeout=options.decision_timeout,
            max_windows=options.max_windows,
            llm_config=options.llm_config,
            mjai_bot_config=options.mjai_bot_config,
            export_mjai_dir=options.export_mjai_dir,
            resume=bool(options.resume),
            bootstrap_samples=options.bootstrap_samples,
            cancel=cancel,
        )
        print(
            f"复式配对完成: completed_groups={rep['completed_groups']}/{rep['target_groups']} "
            f"strength_claim={rep['strength_claim']} output={options.output}",
            flush=True,
        )
        return 0 if rep['failed_matches'] == 0 else 1

    if cmd == 'suite':
        from mahjong.bench.suite import run_bench_suite

        rep = run_bench_suite(
            candidate=options.candidate,
            baseline=options.baseline,
            opponent=options.opponent,
            profile=options.profile,
            output_dir=options.output,
            device=options.device,
            nanikiru_dir=options.dataset_dir,
            corpus_dir=options.corpus,
            source_prefix=options.source_prefix,
            mjai_dir=options.mjai_dir,
            skip_nanikiru=bool(options.skip_nanikiru),
            skip_efficiency=bool(options.skip_efficiency),
            skip_offline=bool(options.skip_offline),
            skip_paired=bool(options.skip_paired),
            cancel=cancel,
        )
        print(f"综合评估套件完成: sections={len(rep['sections'])} output={options.output}", flush=True)
        return 0

    from mahjong.bench.suite import render_suite_report

    rep = render_suite_report(options.inputs, output_dir=options.output)
    print(f"评估卡生成完成: sections={len(rep['sections'])} output={options.output}", flush=True)
    return 0
