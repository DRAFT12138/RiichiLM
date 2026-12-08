![RiichiLM — Large Language Models & Reinforcement Learning for Riichi Mahjong](assets/brand/riichilm.png)

[English](README.md) · [简体中文](docs/i18n/zh-CN/README.md) · [日本語](docs/i18n/ja/README.md)

# RiichiLM

[Official website · www.riichilm.top](https://www.riichilm.top)

**Teaching Machines to Play Riichi Mahjong with LLMs and RL**

Build a Mahjong policy, train it on your own data, improve it through self-play, and watch its decisions at a real table. RiichiLM connects Qwen3-based sequence models, a Rust rules engine, reinforcement learning, and an illustrated browser arena in one research codebase.

> ### 🎉 RiichiLM-Base 1M & 500K Pretrained Weights Are Now Open Source!
>
> 🎉 **Download on Hugging Face: [`Draft12138/RiichiLM-Base`](https://huggingface.co/Draft12138/RiichiLM-Base)** (**CC-BY-NC-4.0**):
> - **1M base (`riichilm-base-1m.pt`)**: `1,000,000` optimizer updates (`303,755,010` examples updated), SHA-256 `521b374e0804fe0a251c760ece3e41bc164ca5e702dd2259c8b065e2a4a1ae1e` ([1M model card](docs/model-card-1m.md))
> - **500K base (`riichilm-base-500k.pt`)**: `500,000` optimizer updates (`151,877,118` examples updated), SHA-256 `1ed015d480b90790cd843c871f8162bbaae3019a408c4a082432b7e5e24a9b86` ([500K model card](docs/model-card-500k.md))
>
> 📌 **Open-weight scope**: Releases are limited to these two supervised pretrained base models (`500K` and `1M`); subsequent RL-stage artifacts (RL policy weights and related auxiliary models) will not be released as open weights, and detailed RL roadmap/design plans are not publicly disclosed at this time.

For learning and research. Training data, evaluation datasets, and private game records are not distributed. To train or fully resume a run, supply appropriately licensed, compatible inputs. Random opponents work without weights; external LLM players use a service you configure.

## Why RiichiLM?

| Feature | What you can explore |
| --- | --- |
| **Mahjong as a sequence** | A Mahjong tokenizer and Qwen3-based autoregressive policy; 8,192-token context with the current round and up to three previous rounds from the same game. Models initialize with random weights, without downloading a pretrained Qwen model. |
| **Legal actions by construction** | Rust-backed rules and a legal-action trie constrain complete actions, including call combinations and discard details. The actor sees only its own projected information. |
| **Train, then self-play** | Action-token supervision, KL-anchored PPO, a training-only Oracle Critic, and a bounded frozen-opponent pool. Privileged Critic inputs are separate from actor observations. |
| **Reuse shared context** | Up to eight decisions share a training trunk within the same round and view. Eligible GPU BF16 runs use compiled layers, fused Adam, merged projections, and CPU lookahead. |
| **Train on one GPU** | The default 101.48M-parameter model trains on a single GPU. A measured BF16 training sample peaked at 4.12 GiB allocated / 6.45 GiB reserved; see the reference setup and throughput below. |
| **Resume the actual run** | Checkpoints retain model, optimizer, RNG, progress, and data cursor. RL supports READY/PREPARED round boundaries and recomputation of interrupted work. |
| **See the policy play** | Kyoto dark-lacquer & jade React/TypeScript arena for human vs AI and four-AI spectating, featuring a Moonlit Parlor lobby with a 4-seat table diagram, Model Library, **Paipu Review**, and **Benchmarks** tabs. Mix local NTP checkpoints, custom `.pt` weights, external LLMs, external `mjai:<id>` bots, and random players independently per seat or fill all seats at once, tune `temperature` and `top-p` sampling, and inspect live moves, tenpai/wait & furiten hints, and turn sounds. |
| **An arena in three languages** | English, Simplified Chinese, and Japanese with persistent manual switching, fullscreen `100dvh` table layout, dora glints, last-discard highlight, tsumogiri contrast, relative sideways melds, score-diff view (`D` or click center plate), hover tile counts (`x/4`), call cut-in banners, and full keyboard/spectator controls. |
| **Review & benchmark offline** | Replay MJAI logs or Tenhou JSON (`mahjong review`, `mahjong review-convert`) for exact legal-distribution diagnostics and side-by-side two-model TV/JS divergence comparison, run the 4-axis `mahjong bench` suite, and interoperate with external MJAI harnesses via `mahjong serve-mjai`. |

## A look at the arena

![RiichiLM lobby](assets/screenshots/lobby-en.png)

Choose a single round, East-only game, or hanchan, switch between playing as East or watching four AIs, assign policies per seat or across all seats on the four-wind table diagram, and switch to Model Library, Paipu Review, or Benchmarks from the top bar. Illustrated characters are cosmetic; policies are selected independently, and no account is needed for the local arena.

![RiichiLM AI spectator table](assets/screenshots/spectator-en.png)

Watch committed moves with a tactile felt table, pause/step/speed/viewing-seat controls, legal-choice counts, sampling probability bars, and short summaries when supplied by an LLM. Summaries are model output, not an internal reasoning trace. A human player does not receive opponents' summaries. These screenshots use random opponents; they do not demonstrate trained playing strength.

## Train with your own inputs

Set up the Python environment and rules engine in [Install and play](#install-and-play) before running these commands. The frontend is only needed for the browser arena.

The training interfaces consume compatible **processed** policy corpora, not arbitrary raw logs. Supply the corpus manifest, indexes, compressed records, action supervision, and matching tokenizer/rule bindings; the generic reader supports `mahjong-policy-corpus/1` and compatible text/3 builds. Source-specific downloads, raw-log parsers, and private processing pipelines are outside the public scope.

The public configuration disables the optional Nanikiru benchmark. To evaluate on your own compatible question set, pass `evaluation.nanikiru_dir=/absolute/path/to/your/evaluation`. Pass `evaluation.nanikiru_dir=null` to use only the held-out corpus. No evaluation dataset is bundled. Full resume retains the saved choice; checkpoints created before this option retain their original evaluation input requirement.

Once you have supplied all required inputs:

```bash
.venv/bin/python -m mahjong pretrain \
  data.build_dir=/absolute/path/to/your/compatible-corpus \
  training.max_updates=200 data.validation_max_samples=32

.venv/bin/python -m mahjong resume \
  --run outputs/YOUR_RUN_ID --checkpoint latest training.max_updates=10000

.venv/bin/python -m mahjong rl train \
  --init-checkpoint /absolute/path/to/your/compatible-ntp-checkpoint \
  --device cpu --output outputs/rl
```

`training.max_updates` is an **absolute total**, including on resume. New pretraining defaults to GPU BF16; `runtime.device=cpu runtime.precision=32-true` selects CPU FP32 for a suitable small configuration. Full resume preserves the saved precision/device and requires compatible model, data, configuration, and state formats. Changing the runtime environment may change numerical results. For pretraining diagnostics, pass `observability.internal_health_level=basic` or `sampled` (default: `off`) to log gradient norms, parameter update magnitudes, legal-token entropy, and layer activation statistics.

RL initialization currently requires your compatible NTP checkpoint **and its corresponding processed training corpus** for identity verification. An arbitrary standalone Actor file is not an interchangeable initialization input. CLI `arena-evaluate` and `mahjong bench` can load read-only RL Actor snapshots via `actor:<directory>`, whereas the Web model picker currently loads NTP checkpoints and custom `.pt`/`.pth` weights only.

### Reference hardware and compute throughput

The current development machine uses the following setup, checked on 2026-10-31:

| Component | Reference setup |
| --- | --- |
| GPU | One AMD Radeon RX 7900 XTX, 24 GB VRAM, `gfx1100` |
| CPU / memory | Intel Core i9-9900KF, 16 logical CPUs; 23.4 GiB RAM visible to WSL |
| OS | Ubuntu 22.04.5 LTS on WSL2 |
| Python / GPU runtime | Python 3.14.7; PyTorch `2.14.0+rocm10.1.0`; HIP `7.16.26385` |
| Model libraries | Transformers 5.19.0; Lightning Fabric 2.6.6 |
| Training configuration | Default 16-layer, 101,477,120-parameter Qwen3 policy; 8,192-token limit; up to eight decisions per shared group; BF16 computation with FP32 parameters, gradients, and Adam state |

A bounded training-throughput measurement on 2026-10-30 used this GPU/runtime and default model with compiled layers, fused Adam, merged projections, and CPU lookahead. Two measured passes covered 378 updates, 2,510 decisions, and 9,370 supervised action tokens:

| Compute metric | Measured value |
| --- | ---: |
| Mean update time | 101.19 ms |
| Update throughput | 9.88 updates/s |
| Decision throughput | 65.62 decisions/s |
| Supervised action-token throughput | 244.96 tokens/s |
| Peak allocated / reserved GPU memory | 4.12 / 6.45 GiB |

Timing includes data preparation and transfers, forward/backward computation, gradient checks, Adam, synchronization, and per-update reporting. It excludes startup, warmup, evaluation, and checkpoint saves. Tokens here are supervised action tokens, not all context tokens processed. These are sampled compute-throughput results; memory varies with input lengths, grouping, validation, and backend. The measured footprint does not establish a minimum supported GPU capacity.

## Install and play

Use Linux/WSL, Python 3.14, and **one** dependency variant. The existing ROCm baseline targets AMD RX 7900 XTX / gfx1100. For NVIDIA, replace `requirements-rocm.txt` below with `requirements-cuda.txt` (CUDA 13.0). CUDA execution still needs independent validation; a dependency file is not a GPU test.

```bash
uv venv --python 3.14.7 .venv
uv pip install --python .venv/bin/python -r requirements-rocm.txt
uv pip install --python .venv/bin/python --no-deps -e .
uv pip check --python .venv/bin/python
```

Build the bundled rules engine with Rust 1.92.0 and maturin. The build below omits source-specific replay adapters:

```bash
.venv/bin/python -m maturin build --release --locked --no-default-features \
  --manifest-path envs/riichienv/riichienv-python/Cargo.toml \
  --interpreter .venv/bin/python --out outputs/wheels
uv pip install --python .venv/bin/python --no-deps outputs/wheels/riichienv-*.whl
```

Build the frontend with Node.js 20.19+ or 22.12+, then start the local server:

```bash
(cd web && npm ci && npm run build)
.venv/bin/python -m mahjong web-play --device cpu
```

Open the printed loopback URL. Start with random opponents; no data, model download, or API key is needed. Once built, production serving needs only Python. The server is intended for local use. Games live in the current session; refreshing or exiting starts over.

For GPU model players, start with `--device cuda:0` (also used by ROCm). Web inference uses BF16 computation with FlashAttention and keeps FP32 model parameters; CPU inference uses FP32. GPU model inference requires BF16 and FlashAttention support and fails explicitly when unavailable. Half-precision execution can change probabilities and sampled actions relative to FP32.

Web and CLI model players keep separate prefix KV caches for each seat, reuse matching history, and recompute changed tails. `--gpu-memory-gib 16` sets the shared process budget (default: 16 GiB); allocations grow on demand, and the effective cap adapts to free VRAM with driver headroom. Under pressure, older prefix caches are evicted first. GPU prefill uses chunks of at most 2,048 tokens while retaining the full context. CPU inference ignores the GPU cap. BF16 rounding may differ between full and incremental computation.

For custom Qwen3 policy weights, place `.pt` or `.pth` files directly in `weights/` and refresh the model list, or pass `--weights-root /path/to/weights`. To try the released base models, download `riichilm-base-1m.pt` (or `riichilm-base-500k.pt`) from [Hugging Face](https://huggingface.co/Draft12138/RiichiLM-Base) into `weights/` (`hf download Draft12138/RiichiLM-Base riichilm-base-1m.pt --local-dir weights`). This entry accepts training `state.pt`, inference exports and plain state dictionaries without run metadata, training data or fingerprint checks; model tensors must fit the network. Plain state dictionaries default to the current v2 input, 8,192-token context and RoPE theta 1,000,000; override these with a same-stem `.json` model configuration. Export a smaller file without optimizer or recovery state using `.venv/bin/python -m mahjong export-weights --checkpoint /path/to/state.pt --output weights/my-policy.pt`; tensor precision and the original file are preserved.

Run four AI players without a browser using `arena-evaluate`. Players accept `weights:<file>`, `checkpoint:<directory>`, `actor:<directory>`, `llm:<id>`, `mjai:<id>`, or `random`. GPU models use the same BF16/FlashAttention execution as Web, support multi-table concurrent evaluation (`--num-tables`, `--max-batch-size`, `--env-workers`), and both `web-play` and `arena-evaluate` support configurable `temperature` and `top-p` sampling (`0` for greedy, default `0.7` / `0.9`) as well as post-game MJAI export (`--export-mjai-dir` or Web `/api/table/mjai`). Repeated model seats share weights and keep independent sampling RNGs. Reports include scores, net points, rank counts, avoid-4th rate, rank utility, 18-metric match style statistics, and seed-group Bootstrap confidence intervals grouped by model.

```bash
.venv/bin/python -m mahjong arena-evaluate \
  --players weights:weights/riichilm-base-1m.pt weights:weights/riichilm-base-1m.pt random random \
  --mode hanchan --device cuda:0 --seeds 42 43 \
  --output outputs/arena/two-hanchan.json
```

For multi-dimensional evaluation across `weights:`, `checkpoint:`, `actor:`, `llm:`, `mjai:`, and `random`, use `python -m mahjong bench` (reports placed in `outputs/bench/` can also be browsed visually in the Web **Benchmarks** tab):

- `bench nanikiru`: exact legal-distribution Top-1/2/3, NLL, ECE/Brier calibration, turn/kind breakdowns, and mistake export on a user-supplied Nanikiru dataset.
- `bench efficiency`: rule-engine shanten & visible-aware ukeire efficiency (`max_ukeire_rate`, shanten regression rate, ukeire loss, missed tenpai rate) on Nanikiru, processed corpora, or MJAI logs (`--source mjai-dir`).
- `bench offline`: multi-scenario evaluation (free discard, riichi/call F1, defense vs. riichi, all-last) and a 6-axis fixed-situation style fingerprint on held-out corpora or MJAI directories (`--mjai-dir`).
- `bench paired` & `bench ladder`: resumable four-seat-rotated 1v3 duplicate paired evaluation (seed-group 95% Bootstrap CI + permutation test; formal strength claims require ≥250 complete groups with 0 failures) and 4-player Plackett-Luce Elo ladder with 18-metric style and score/stage adaptation profiles.
- `bench suite` & `bench report`: preset pipelines (`fast`, `standard`, `release`) and unified Markdown/JSON evaluation card aggregation.

```bash
.venv/bin/python -m mahjong bench paired \
  --candidate 1m=weights:weights/riichilm-base-1m.pt \
  --baseline 500k=weights:weights/riichilm-base-500k.pt \
  --seed-groups 32 --device cuda:0 \
  --output outputs/bench/paired-1m-vs-500k
```

For offline paipu review, format conversion, and bidirectional MJAI interoperability:

- `mahjong review` / Web **Paipu Review**: replay MJAI JSONL, MJAI JSON arrays, or public Tenhou JSON (`mahjong review-convert`), compute exact legal-action probabilities, entropy, and key decisions, or compare two models side-by-side (`--compare-model`) with exact TV distance and JS divergence.
- `mahjong serve-mjai` & `--mjai-bot-config`: run any RiichiLM checkpoint/weights/actor as a standard non-clairvoyant stdin/stdout MJAI bot (`mjai-can-act` or `mjai-standard`), or connect external MJAI bots as `mjai:<id>` seats in `web-play`, `arena-evaluate`, and `mahjong bench` (see `configs/mjai-bots.example.json`).

```bash
.venv/bin/python -m mahjong review \
  --mjai outputs/arena/match.jsonl \
  --model weights:weights/riichilm-base-1m.pt \
  --compare-model weights:weights/riichilm-base-500k.pt \
  --output outputs/review/1m-vs-500k
```

To add external LLM players, create a local JSON configuration using this structure, then add `--llm-config /path/to/players.json` to `web-play`:

```json
[
  {
    "id": "local",
    "name": "My local LLM",
    "model": "your-served-model",
    "base_url": "http://127.0.0.1:8000/v1",
    "max_tokens": 512,
    "max_attempts": 2,
    "request_timeout": 60
  }
]
```

For an authenticated endpoint, add `"api_key_env": "YOUR_LLM_API_KEY"` and set that variable in the **server's** environment. Keys stay on the server. Each external LLM receives its own visible state and legal choices; its service handles generation and sampling. Service access, costs, latency, and compatibility depend on your provider. Free-text model summaries retain the language returned by that model.

## Research status and scope

The code includes supervised training, inference, self-play collection, PPO updates, checkpoint recovery, and the browser arena. Bounded CPU and AMD BF16 checks exist; these do not establish competitive strength, long-term training quality, or equivalent behavior on every GPU. Public-export installation and regression are tracked separately in the [roadmap](ROADMAP.md).

This project is intended for studying decision-making and learning systems. Do not use it for cheating, live-game assistance, or unauthorized interaction with online services. This research-use statement describes project intent; the code license remains Apache-2.0.

## Contribute and license

See [CONTRIBUTING](CONTRIBUTING.md) and the [roadmap](ROADMAP.md), also available in Chinese and Japanese. Please submit minimal synthetic examples rather than private game records or weights.

Code: [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution. The bundled rules engine derives from [smly/RiichiEnv](https://github.com/smly/RiichiEnv); its [license](envs/riichienv/LICENSE) is retained. Qwen3 model code comes through Hugging Face Transformers. Tile art is by [FluffyStuff](https://github.com/FluffyStuff/riichi-mahjong-tiles), with its [CC0 dedication](web/src/assets/tiles/LICENSE.md) and [source notes](web/src/assets/tiles/SOURCE.md) retained. The README logo was AI-generated using the existing Web mascot as a reference. Data and model rights are separate from the code license.
