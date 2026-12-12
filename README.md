![RiichiLM — Large Language Models & Reinforcement Learning for Riichi Mahjong](assets/brand/riichilm.png)

[English](README.md) · [简体中文](docs/i18n/zh-CN/README.md) · [日本語](docs/i18n/ja/README.md)

# RiichiLM

[Website](https://www.riichilm.top) · [Training](#train-with-your-own-inputs) · [Installation](#install-and-play)

**Teaching Machines to Play Riichi Mahjong with LLMs and RL**

RiichiLM is an open-source project for four-player riichi mahjong AI. Train a policy on your own processed game records, improve it through self-play, and compare two checkpoints on the same replay.

> ### 🎉 RiichiLM-Base weights · [Hugging Face](https://huggingface.co/Draft12138/RiichiLM-Base)
>
> - **[1M weights](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-1m.pt)** · 1,000,000 updates · 303,755,010 examples · [Model card](docs/model-card-1m.md)
> - **[500K weights](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-500k.pt)** · 500,000 updates · 151,877,118 examples · [Model card](docs/model-card-500k.md)
>
> Both checkpoints come from the same supervised training run. Each FP32 file is about 409 MB. The weights are licensed under **CC-BY-NC-4.0**.

<details>
<summary>Download the weights and verify SHA-256</summary>

Run these commands from the repository root after [setting up Python](#install-and-play).

```bash
.venv/bin/hf download Draft12138/RiichiLM-Base riichilm-base-1m.pt --local-dir weights
.venv/bin/hf download Draft12138/RiichiLM-Base riichilm-base-500k.pt --local-dir weights
sha256sum weights/riichilm-base-{1m,500k}.pt
```

```text
521b374e0804fe0a251c760ece3e41bc164ca5e702dd2259c8b065e2a4a1ae1e  weights/riichilm-base-1m.pt
1ed015d480b90790cd843c871f8162bbaae3019a408c4a082432b7e5e24a9b86  weights/riichilm-base-500k.pt
```

</details>

The code includes training and evaluation for reinforcement learning. Only the two supervised base models are available for download. Training data, evaluation sets and game records are not distributed.

## Why RiichiLM?

| Feature | What you can explore |
| --- | --- |
| **Mahjong as a sequence** | A Mahjong tokenizer and Qwen3-based autoregressive policy; 8,192-token context with the current round and up to three previous rounds from the same game. Models initialize with random weights, without downloading a pretrained Qwen model. |
| **Legal actions by construction** | Rust-backed rules and a legal-action trie constrain complete actions, including call combinations and discard details. The actor sees only its own projected information. |
| **Train, then self-play** | Action-token supervision, KL-anchored PPO, a training-only Oracle Critic, and a bounded frozen-opponent pool. Privileged Critic inputs are separate from actor observations. |
| **Reuse shared context** | Up to eight decisions share a training trunk within the same round and view. Eligible GPU BF16 runs use compiled layers, fused Adam, merged projections, and CPU lookahead. |
| **Train on one GPU** | The default 101.48M-parameter model trains on a single GPU. A measured BF16 training sample peaked at 4.12 GiB allocated / 6.45 GiB reserved; see the reference setup and throughput below. |
| **Resume the actual run** | Checkpoints retain model, optimizer, RNG, progress, and data cursor. RL supports READY/PREPARED round boundaries and recomputation of interrupted work. |
| **3D local arena** | Assign a separate model, MJAI bot, external LLM or random policy to each seat. Play as East or watch four agents. |
| **Replay analysis** | Load MJAI or Tenhou JSON. Inspect legal action probabilities and compare two policies at each decision. |
| **Evaluation** | Measure tile efficiency, test on your own discard problems or rotate seats on identical deals with `mahjong bench`. |

## A look at the arena

![RiichiLM lobby with a choice of opponents for each seat](assets/screenshots/lobby-en.png)

Play a single round, an East-only game or a hanchan. The arena, model library, replay viewer and benchmark reports are available in English, Chinese and Japanese. The AI seats in these examples use random policies.

![All four 7 Man tiles highlighted in the hand, discards and open melds on the 3D table](assets/screenshots/table-en.webp)

- **Count visible tiles.** Hover over the 7 Man in your hand. One copy is in the discards across the table, and the players on your left and right each have one in a meld. All four light up. A called tile leaves a translucent copy in the discards that does not count twice. Hover over a tile with a gold dot to preview your waits and remaining copies.
- **Follow each turn.** See who calls a discard, which meld it completes and what the caller discards next. After riichi, each automatic discard appears beside your hand first. Choose a pace in the table settings. With WebGL 2, the tiles reflect light as they turn. Press `M` for sound.
- **[Watch four AIs play](assets/screenshots/spectator-en.png).** Pause, step through the game or switch seats to see the same turn from another player's perspective.
- **[Check the result](assets/screenshots/result-en.webp).** The winning discard lights up on ron. On tsumo, the winning tile spins and lands beside the winner's hand. The tiles tip over one by one, followed by the yaku and score changes. On an exhaustive draw, players in tenpai reveal their hands and waits. Choose **View table** to inspect the final position.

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

The following setup was recorded on 2026-10-31 for the single-GPU benchmark. The [1M model card](docs/model-card-1m.md) covers the separate six-GPU pretraining run.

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
git clone https://github.com/DRAFT12138/RiichiLM.git
cd RiichiLM
```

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

For custom Qwen3 policy weights, place `.pt` or `.pth` files directly in `weights/` and refresh the model list, or pass `--weights-root /path/to/weights`. This entry accepts training `state.pt`, inference exports and plain state dictionaries without run metadata, training data or fingerprint checks; model tensors must fit the network. Plain state dictionaries default to the current v2 input, 8,192-token context and RoPE theta 1,000,000; override these with a same-stem `.json` model configuration. Export a smaller file without optimizer or recovery state using `.venv/bin/python -m mahjong export-weights --checkpoint /path/to/state.pt --output weights/my-policy.pt`; tensor precision and the original file are preserved.

Run four AI players without a browser using `arena-evaluate`. Players accept `weights:<file>`, `checkpoint:<directory>`, `actor:<directory>`, `llm:<id>`, `mjai:<id>`, or `random`. GPU models use the same BF16/FlashAttention execution as Web, support multi-table concurrent evaluation (`--num-tables`, `--max-batch-size`, `--env-workers`), and both `web-play` and `arena-evaluate` support configurable `temperature` and `top-p` sampling (`0` for greedy, default `0.7` / `0.9`) as well as post-game MJAI export (`--export-mjai-dir` or Web `/api/table/mjai`). Repeated model seats share weights and keep independent sampling RNGs. Reports include scores, net points, rank counts, avoid-4th rate, rank utility, 18-metric match style statistics, and seed-group Bootstrap confidence intervals grouped by model.

The following command runs one round of greedy self-play with the 1M model on CPU. It saves the game as MJAI for the replay example below. Use a fresh output path for each run.

```bash
model=weights:weights/riichilm-base-1m.pt
.venv/bin/python -m mahjong arena-evaluate \
  --players "$model" "$model" "$model" "$model" \
  --mode single --seeds 42 --device cpu --temperature 0 \
  --export-mjai-dir outputs/demo --output outputs/demo/match.json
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

With both weights in `weights/`, replay the same round and compare the two models at each decision.

```bash
.venv/bin/python -m mahjong review \
  --mjai outputs/demo/seed-42-rot-0.jsonl --mode single --device cpu \
  --model weights:weights/riichilm-base-1m.pt --model-label 1M \
  --compare-model weights:weights/riichilm-base-500k.pt --compare-label 500K \
  --output outputs/demo/review
```

Open `outputs/demo/review/report.html` to inspect the comparison. The same folder contains `report.json` and `summary.md`.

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
