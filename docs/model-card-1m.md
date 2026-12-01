# RiichiLM 1M Model Card

## Overview

| Field | Details |
| --- | --- |
| Model | RiichiLM legal-action policy model |
| Training stage | Supervised next-action training from randomly initialized weights |
| Optimizer updates | 1,000,000 |
| Parameters | 101,477,120 (about 101.5 million) |
| Architecture | Qwen3-style decoder, 16 layers, hidden size 768, 12 attention heads, 4 key/value heads |
| Vocabulary | 1,024 tokens |
| Maximum context | 8,192 tokens |
| Task | Predict the next legal Mahjong action from the visible game history and legal-action set |

This checkpoint is a task-specific Riichi Mahjong policy model. It is not a general-purpose chat model.

## Release & Download

- **Hugging Face repository**: [`Draft12138/RiichiLM-Base`](https://huggingface.co/Draft12138/RiichiLM-Base) (released 2026-12-01)
- **Weight file**: `riichilm-base-1m.pt` (FP32, 409,112,985 bytes / ~390 MiB, with sidecar `riichilm-base-1m.json` and `SHA256SUMS.txt`)
- **SHA-256**: `521b374e0804fe0a251c760ece3e41bc164ca5e702dd2259c8b065e2a4a1ae1e`
- **Weights license**: **CC-BY-NC-4.0** (codebase remains Apache-2.0)
- **Open-weight scope**: Open-weight releases are limited to the [`500K`](model-card-500k.md) (`riichilm-base-500k.pt`) and this `1M` (`riichilm-base-1m.pt`) base checkpoints. Subsequent RL-stage artifacts (RL policy weights and related auxiliary models) are not released as open weights, while RL training and evaluation code remains open source.

## Training volume

The corpus snapshot recorded on 2026-10-24 contained 4,585,517 games, 2,439,932,818 supervised actions, and 9,024,927,373 supervised target tokens.

By the end of the 1,000,000-update run, the training progress record counted **303,755,010 examples updated** across 48,000,000 batches, with gradient accumulation set to 8 (continuing from 151,877,118 examples across 24,000,000 batches at 500,000 updates).

The model is trained to predict supervised action targets. The legal-action set is supplied separately from the token sequence and constrains the policy output to actions valid in the current state.

## Compute and software

- Accelerators: 6 × NVIDIA GeForce RTX 3090 (24 GB each)
- Parallelism: Distributed Data Parallel (DDP), 6 ranks; no NVLink was available in the recorded host setup
- Precision: BF16 mixed precision; FP32 parameters, gradients, and Adam states
- Accumulation: 8 microbatches per optimizer update
- Software environment: NVIDIA driver 515.105.01, CUDA 11.7 toolchain, PyTorch 2.5.1, BF16 support (identical to the 500,000-update run)
- Recorded training time reference: the first 500,000 updates recorded approximately 318.1 accelerator-active wall-clock hours (~1,909 GPU-hours, excluding initialization, validation, and checkpointing); the 1,000,000-update run continued through saved training states in the same six-GPU DDP setup.

The run reached 1,000,000 optimizer updates on 2026-12-01. It began from random initialization (via the 500K checkpoint trajectory) and continued through saved training states; it did not start from a pretrained Qwen checkpoint.

## Intended use

Use this model for Riichi Mahjong policy inference in the project’s compatible tokenizer, rule engine, and legal-action interface. It can select among legal actions based on the current player’s observation and prior visible game history.

## Limitations

The model’s behavior reflects the coverage and biases of the training records and preprocessing. Its outputs should be consumed with the matching legal-action constraints and game-state implementation. Standalone inference weights (`riichilm-base-1m.pt`) are distributed on Hugging Face under CC-BY-NC-4.0; training data, evaluation datasets, optimizer states, RNG states, and data cursors are not distributed.

## Record dates

The run reached 1,000,000 updates on 2026-12-01. Corpus-size figures reflect a snapshot dated 2026-10-24.
