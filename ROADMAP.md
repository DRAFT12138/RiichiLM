[English](ROADMAP.md) · [简体中文](docs/i18n/zh-CN/ROADMAP.md) · [日本語](docs/i18n/ja/ROADMAP.md)

# Roadmap

RiichiLM's current capabilities and next priorities. Priorities may change; playing strength and long-run training quality require separate evaluation.

## Available

- [x] Mahjong tokenizer, legal-action trie, Qwen3 policies, and Rust rules engine.
- [x] Action-token supervision, shared-context training, and full checkpoint recovery.
- [x] Self-play collection, Oracle Critic, KL-anchored PPO, frozen-opponent pool, and RL round-boundary recovery.
- [x] Human-vs-AI play, four-AI spectating, and concurrent multi-table headless matches with local NTP checkpoints, custom weights, external LLMs, external `mjai:<id>` bots, or random players (plus `actor:<dir>` RL Actor snapshots in CLI `arena-evaluate` and `mahjong bench`), configurable `temperature`/`top-p` inference sampling, and post-game MJAI export.
- [x] Fullscreen Kyoto dark-lacquer Web arena with Moonlit Parlor 4-seat lobby, tenpai/wait & furiten hints, offline paipu review & multi-model distribution comparison (`mahjong review`, `mahjong review-convert`, Web **Paipu Review**), and **Benchmarks** visualization (`Web Bench`).
- [x] Bidirectional MJAI protocol interoperability (`mahjong serve-mjai` stdin/stdout bot and `mjai:<id>` external bot seats) and pretraining internal health probes (`observability.internal_health_level`).
- [x] Multi-benchmark evaluation suite (`mahjong bench`): Nanikiru distribution & calibration, rule-engine tile efficiency, held-out/MJAI tactical scenarios & 6-axis style fingerprinting, 1v3 duplicate paired testing, and 4-player Plackett-Luce Elo ladder with 18-metric match style statistics.
- [x] English, Chinese, and Japanese interfaces and documentation; public repository and CI.

These items describe implementation. Recorded CPU/browser and AMD GPU checks have their own scope; independent CUDA runtime validation remains open.

## Pretrained base weights

**Both the 500K and 1M supervised pretrained base weights are published on Hugging Face at [`Draft12138/RiichiLM-Base`](https://huggingface.co/Draft12138/RiichiLM-Base)** (`riichilm-base-500k.pt` and `riichilm-base-1m.pt`, **CC-BY-NC-4.0**). Open-weight releases are strictly limited to these two supervised pretrained base checkpoints (`500K` and `1M`); subsequent RL-stage artifacts (RL policy weights and related auxiliary models) will not be released as open weights, and future RL roadmap/design plans are not publicly disclosed at this time.

- [x] Publish the 500K pretrained base model weights (`riichilm-base-500k.pt`), SHA-256 checksums, `CC-BY-NC-4.0` license, model configuration, and loading instructions at [`Draft12138/RiichiLM-Base`](https://huggingface.co/Draft12138/RiichiLM-Base).
- [x] Verify the downloaded 500K Hugging Face artifact via SHA-256 checksum, `weights_only=True` loading, Web catalog resolution, and a single-round GPU (`cuda:0`) headless `arena-evaluate` run.
- [x] Complete **1M-step** pretraining, publish `riichilm-base-1m.pt` and the 1M model card to `Draft12138/RiichiLM-Base`, and verify the published artifact.

See the [README](README.md), [1M model card](docs/model-card-1m.md), and [500K model card](docs/model-card-500k.md) for usage details. Training and evaluation datasets remain outside the release. Inference weights alone do not provide the optimizer, RNG, data cursor, and compatible corpus required for full training recovery.

## Next priorities

### Evaluation & training diagnostics

- [x] Add standalone Nanikiru evaluation for exported weights and multi-checkpoint Elo/style benchmarking (`mahjong bench`).
- [ ] Report statistically powered four-seat-rotated comparisons (≥250 complete groups with 0 failures, 95% confidence intervals, style diagnostics, and compute cost) and reproducible evaluation procedures.
- [x] Add pretraining-health metrics for gradients, activations, legal-token entropy, and actual parameter updates (`observability.internal_health_level`, default `off`); benchmark overhead in long runs.
- [ ] Evaluate long-run shared-context throughput, numerical behavior, and training quality with reproducible inputs.

### Inference, interoperability & runtime

- [ ] Support read-only RL Actor snapshot loading in the Web model picker and direct `.pt` weight export from RL Actor directories via `export-weights`.
- [x] Add a standard offline stdin/stdout MJAI bot adapter (`mahjong serve-mjai` and `mjai:<id>`) so RiichiLM policies can interoperate with external offline evaluation and review harnesses (research and offline evaluation only).
- [ ] Explore quantized and CPU-friendly inference options, and measure Web model latency and memory across workloads.
- [ ] Broaden independent CUDA installation/runtime validation and native-build CI coverage.

### Arena experience & rule generalization

- [ ] Improve three-language terminology, keyboard accessibility, and narrow-screen layouts.
- [ ] Explore native multi-format and rule-variant support (such as East-only games and configurable rule/rank-utility profiles).

## Distribution

For learning and research. Training datasets, evaluation datasets, and private game records are not distributed. Open-weight releases are limited to the `500K` and `1M` supervised pretrained base models under **CC-BY-NC-4.0** and exclude subsequent RL-stage artifacts (RL policy weights and related auxiliary models); the codebase remains **Apache-2.0**. Use compatible, appropriately licensed inputs for training.

[Get started](README.md) · [Contribute](CONTRIBUTING.md)
