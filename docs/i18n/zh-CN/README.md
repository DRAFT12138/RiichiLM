[English](../../../README.md) · [简体中文](README.md) · [日本語](../ja/README.md)

[![RiichiLM — Large Language Models & Reinforcement Learning for Riichi Mahjong](../../../assets/brand/riichilm-table.jpg)](https://www.riichilm.top/)

**[下载 1M 模型](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-1m.pt) · [本地开桌](#安装与体验) · [在线试五手牌](https://www.riichilm.top/)**

# 这手牌，你打哪张？

东一局，你坐庄。宝牌指示牌是六万，刚摸到九筒。练到 50 万步时，RiichiLM 选了一张。又练了 50 万步，再给它看这手牌，它改主意了。

起手牌 · `35677899m 307p 77s + 9p` · `0p` 表示赤五筒

<details>
<summary>展开看看两版 AI 各打了什么</summary>

练到 **50 万步**时，AI 最想打的是**九筒**（36.7%）。到了 **100 万步**，它选了**九万**（36.0%）。括号里是模型给这张牌的出牌概率，和这局能不能和牌是两码事。

[去官网选一张牌 →](https://www.riichilm.top/)

</details>

RiichiLM 是能陪你打立直麻将的 AI。你可以在自己电脑上跟它打个半庄，也可以翻出上次的牌谱，看看那几巡让你纠结的牌，两版模型会怎么打。有自己的数据，也可以从头训练一个模型。

## 预训练基座模型

想打牌，先下 **1M**。想用一份牌谱对比两版模型，再下 **500K**。把文件放进 `weights/`，刷新竞技场里的模型列表就能选。

| Hugging Face 权重文件 | 模型卡 | 累计更新样本数 |
| --- | --- | ---: |
| [`riichilm-base-1m.pt`](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-1m.pt) | [100 万步](model-card-1m.md) | 303,755,010 |
| [`riichilm-base-500k.pt`](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-500k.pt) | [50 万步](model-card-500k.md) | 151,877,118 |

<details>
<summary>用 Hugging Face 命令行下载并核对 SHA-256</summary>

```bash
hf download Draft12138/RiichiLM-Base riichilm-base-1m.pt --local-dir weights
hf download Draft12138/RiichiLM-Base riichilm-base-500k.pt --local-dir weights
sha256sum weights/riichilm-base-*.pt
```

```text
521b374e0804fe0a251c760ece3e41bc164ca5e702dd2259c8b065e2a4a1ae1e  riichilm-base-1m.pt
1ed015d480b90790cd843c871f8162bbaae3019a408c4a082432b7e5e24a9b86  riichilm-base-500k.pt
```

</details>

这两个监督预训练模型各约 409 MB（FP32），权重按 **CC-BY-NC-4.0** 发布，条款见 [Hugging Face 模型仓库](https://huggingface.co/Draft12138/RiichiLM-Base)。代码采用 [Apache-2.0](../../../LICENSE)。

## 与随机对手打一局

首次使用时，先按[安装与体验](#安装与体验)构建规则引擎和浏览器牌桌。然后在仓库根目录运行以下命令，启动 CPU 服务。

```bash
.venv/bin/python -m mahjong web-play --device cpu
```

打开终端显示的本机地址。选择**单局练习**，三名对手保留默认的**纯随机策略**，点击**开始对局**即可坐东开打。随机对局无需模型权重、牌谱或 API 密钥。

## 界面预览

单局练习、东风战、半庄战都能开。你坐东家，另外三席可以各用一个模型，也可以让同一个模型包办。点击头像能换 13 位角色，换人不影响打法。

![RiichiLM 对局大厅](../../../assets/screenshots/lobby-en.png)

想看 AI 自己打？把四家都交给它们。哪一巡没看懂就暂停，换个视角，逐手看每个动作的概率。外接大模型还可以给观众写几句打牌说明。真人上桌时看不到对手的说明。两张截图里的对手用的都是随机策略。

![RiichiLM AI 观战牌桌](../../../assets/screenshots/spectator-en.png)

## 安装与体验

还没拿到代码的话，先在 Linux 或 WSL 的终端里运行下面两行。

```bash
git clone https://github.com/DRAFT12138/RiichiLM.git
cd RiichiLM
```

准备好 Python 3.14、`uv`、Rust 1.92.0 和 Node.js 20.19+ 或 22.12+。依赖只装**一套**。示例使用 AMD RX 7900 XTX / gfx1100 对应的 ROCm 环境。NVIDIA 用户把 `requirements-rocm.txt` 换成 `requirements-cuda.txt`（CUDA 13.0）。这套配置的 CUDA 运行效果还需单独验证。

```bash
uv venv --python 3.14.7 .venv
uv pip install --python .venv/bin/python -r requirements-rocm.txt
uv pip install --python .venv/bin/python --no-deps -e .
uv pip check --python .venv/bin/python
```

使用 Rust 1.92.0 与 maturin 编译仓库附带的规则引擎；以下构建不包含具体来源的回放解析器：

```bash
.venv/bin/python -m maturin build --release --locked --no-default-features \
  --manifest-path envs/riichienv/riichienv-python/Cargo.toml \
  --interpreter .venv/bin/python --out outputs/wheels
uv pip install --python .venv/bin/python --no-deps outputs/wheels/riichienv-*.whl
```

使用 Node.js 20.19+ 或 22.12+ 构建前端。

```bash
(cd web && npm ci && npm run build)
```

现在可以[与随机对手打一局](#与随机对手打一局)。构建完成后，用 Python 即可在本机运行牌桌。对局保留在当前浏览器会话中，刷新或退出后需重新开局。

模型玩家使用 GPU 时，传入 `--device cuda:0`（ROCm 也使用此名称）。Web 推理采用 BF16 计算与 FlashAttention，模型参数保留 FP32；CPU 推理使用 FP32。GPU 模型推理需要 BF16 与 FlashAttention 支持，不可用时明确报错。半精度计算的概率和采样结果可能与 FP32 不同。

Web 与 CLI 模型玩家按席位保留前缀 KV，复用相同历史并重算变化的尾部。`--gpu-memory-gib 16` 设置所有模型和席位共享的进程预算，默认16GiB；显存按需分配，实际额度根据空闲显存动态调整并为驱动预留余量。显存紧张时先淘汰较旧的前缀缓存。GPU 预填充每块最多2048 token，保留全部上下文。CPU 忽略 GPU 预算；完整与增量计算的 BF16 舍入可能不同。

自定义 Qwen3 策略权重：将 `.pt`／`.pth` 直接放入 `weights/` 并刷新模型列表，或传入 `--weights-root /path/to/weights`。如需直接体验已发布的基座模型，可从 [Hugging Face](https://huggingface.co/Draft12138/RiichiLM-Base) 下载 `riichilm-base-1m.pt`（或 `riichilm-base-500k.pt`）至 `weights/`（`hf download Draft12138/RiichiLM-Base riichilm-base-1m.pt --local-dir weights`）。支持训练 `state.pt`、精简推理文件和裸 `state_dict`，不要求 run 元数据、训练数据或指纹一致；模型张量须与网络结构相容。裸权重默认当前 v2 输入、8192 token 和 RoPE theta 1000000，可通过同名 `.json` 模型配置覆盖。使用 `.venv/bin/python -m mahjong export-weights --checkpoint /path/to/state.pt --output weights/my-policy.pt` 去掉优化器及恢复状态，保留张量精度和原文件。

使用 `arena-evaluate` 可在无浏览器环境运行四 AI 对局，玩家支持 `weights:<file>`、`checkpoint:<directory>`、`actor:<directory>`、`llm:<id>`、`mjai:<id>` 或 `random`。GPU 模型与 Web 使用相同的 BF16／FlashAttention 路径，支持多桌并发评测（`--num-tables`、`--max-batch-size`、`--env-workers`），`web-play` 与 `arena-evaluate` 均支持配置 `temperature` 与 `top-p` 采样（`0` 为贪心，默认 `0.7` / `0.9`）及局后 MJAI 牌谱导出（`--export-mjai-dir` 或 Web `/api/table/mjai`）；同模型多席共享权重、采样 RNG 独立。报告按模型汇总最终点数、净得失点、顺位分布、避四率、顺位效用、18 项实战风格统计与按种子组计算的 Bootstrap 置信区间。

```bash
.venv/bin/python -m mahjong arena-evaluate \
  --players weights:weights/riichilm-base-1m.pt weights:weights/riichilm-base-1m.pt random random \
  --mode hanchan --device cuda:0 --seeds 42 43 \
  --output outputs/arena/two-hanchan.json
```

如需对 `weights:`、`checkpoint:`、`actor:`、`llm:`、`mjai:` 与 `random` 做多维度对比评估，可使用 `python -m mahjong bench`（输出到 `outputs/bench/` 的报告可在 Web「评测基准」页直观浏览）：

- `bench nanikiru`：在自备 Nanikiru 题集上计算精确合法分布 Top-1/2/3、NLL、ECE/Brier 校准、按巡目和题型统计的准确率与错题导出。
- `bench efficiency`：基于规则引擎实时计算向听与有效进张（最大进张一致率 `max_ukeire_rate`、向听倒退率、进张损失与漏听率），支持 Nanikiru、处理语料与 `--source mjai-dir`。
- `bench offline`：在自备兼容语料的 held-out validation 划分或 `--mjai-dir` 牌谱目录上评测六种场景（自由舍牌、立直、副露、对立直防守、最后一局及关键决策），并计算固定局面的六维风格指纹。
- `bench paired` 与 `bench ladder`：支持 `--resume` 断点续跑的 1v3 四席换座复式配对（种子组级 95% Bootstrap CI + 置换检验；正式棋力声明需 ≥250 组零失败）及 4 人原生 Plackett-Luce Elo 天梯、18 项实战风格雷达与场况自适应统计。
- `bench suite` 与 `bench report`：提供 `fast` / `standard` / `release` 预设流水线并聚合生成统一模型评估卡。

```bash
.venv/bin/python -m mahjong bench paired \
  --candidate 1m=weights:weights/riichilm-base-1m.pt \
  --baseline 500k=weights:weights/riichilm-base-500k.pt \
  --seed-groups 32 --device cuda:0 \
  --output outputs/bench/paired-1m-vs-500k
```

离线牌谱复盘、格式转换与双向 MJAI 互操作：

- `mahjong review` / Web「牌谱复盘」：支持 MJAI JSONL、MJAI JSON 数组及公开天凤 JSON（`mahjong review-convert`），精确计算合法动作概率、熵与关键局面，并支持 `--compare-model` 双模型并排分布对比（TV 距离与 JS 散度）。
- `mahjong serve-mjai` 与 `--mjai-bot-config`：将任意 RiichiLM checkpoint/权重/Actor 作为标准非全知 stdin/stdout MJAI Bot 运行（支持 `mjai-can-act` 与 `mjai-standard`），或在 `web-play`、`arena-evaluate` 与 `mahjong bench` 中通过 `mjai:<id>` 接入外部 MJAI Bot（配置示例见 `configs/mjai-bots.example.json`）。

```bash
.venv/bin/python -m mahjong review \
  --mjai outputs/arena/match.jsonl \
  --model weights:weights/riichilm-base-1m.pt \
  --compare-model weights:weights/riichilm-base-500k.pt \
  --output outputs/review/1m-vs-500k
```

外接 LLM：自行创建以下结构的 JSON 配置，在 `web-play` 后追加 `--llm-config /path/to/players.json`：

```json
[
  {
    "id": "local",
    "name": "我的本地 LLM",
    "model": "your-served-model",
    "base_url": "http://127.0.0.1:8000/v1",
    "max_tokens": 512,
    "max_attempts": 2,
    "request_timeout": 60
  }
]
```

需要认证时，增加 `"api_key_env": "YOUR_LLM_API_KEY"`，并在**服务端**设置对应环境变量。密钥留在服务端。外接 LLM 只接收本席可见状态及合法候选，生成和采样由其服务完成。服务访问、费用、延迟与兼容性取决于你的提供方。模型自由文本说明保留其返回的语言。

## 策略如何选择动作

```mermaid
flowchart LR
    table["Rust 立直麻将规则引擎"] --> view["当前玩家的可见状态与合法候选动作"]
    view --> tokenizer["序列分词器"]
    tokenizer --> policy["Qwen3 为合法动作前缀树评分"]
    policy -->|"在牌桌上执行所选动作"| table
```

## 项目亮点

<details>
<summary>展开看模型架构、训练和牌桌操作</summary>

| 能力 | 可以研究什么 |
| --- | --- |
| **把麻将建模为序列** | 专用 Tokenizer 与 Qwen3 自回归策略；8,192 token 上下文包含当前局及同场最多三个已结束局。模型从随机权重构造，不下载预训练 Qwen 权重。 |
| **完整合法动作约束** | Rust 规则与合法动作 trie 共同约束吃碰组合、舍牌细节等完整动作；Actor 只接收自己的可见投影。 |
| **监督学习到自我对弈** | 动作 token 监督、KL 约束 PPO、仅训练使用的 Oracle Critic，以及有界冻结对手池。Critic 的特权信息与 Actor 观测分离。 |
| **共享长上下文** | 同局同视角最多八个决策共享训练主干；合资格 GPU BF16 路径接入整层编译、fused Adam、合并投影和 CPU 前瞻准备。 |
| **单卡即可训练** | 默认的 Qwen3 策略模型有 16 层、101,477,120 个参数，支持单 GPU 训练。 |
| **保留完整训练状态** | checkpoint 保存模型、优化器、RNG、进度及数据游标；RL 支持 READY/PREPARED 轮边界恢复及中断工作的重算。 |
| **看得见的 AI 对局** | 采用京都黑漆翠玉视觉的 React/TypeScript 牌桌，集成对局大厅（月夜牌馆立绘与四张席位卡）、模型库、**牌谱复盘**与**评测基准**四页架构；支持真人对战与四 AI 观战，每席独立混搭自备 NTP checkpoint、自定义 `.pt` 权重、外接 LLM、外部 `mjai:<id>` Bot 与随机策略，支持「全席」一键指派、`temperature`/`top-p` 推理采样调节、听牌/振听提示与合成音效。 |
| **中英日三语全屏牌桌** | 支持自动检测与手动持久切换中/英/日三语及 `100dvh` 全屏适配；内置宝牌光泽、最后打出与摸切区分、按来源旋转的副露牌、点击或按 `D` 切换点差、悬停 已见枚数（`x/4`）、鸣牌特写横幅及完整键盘与观战控制。 |
| **离线复盘与多维基准** | 支持解析 MJAI JSONL / JSON 数组与公开天凤 JSON（`mahjong review`、`mahjong review-convert`），进行单模型诊断或双模型精确分布对比（TV 距离 / JS 散度），运行 `mahjong bench` 四维基准，并通过 `mahjong serve-mjai` 与外部 MJAI 评测工具双向互通。 |

</details>

## 使用自备数据训练

执行下列命令前，先按[安装与体验](#安装与体验)配置 Python 环境和规则引擎。只有使用浏览器牌桌时才需要构建前端。

训练或完整续训需要自行提供有权使用的**已处理策略语料**。需要提供语料 manifest、索引、压缩正文、动作监督，以及匹配的 Tokenizer／规则绑定；通用 reader 支持 `mahjong-policy-corpus/1` 和兼容 text/3 build。具体来源的下载、原始牌谱解析和私有处理流水线不在开源范围。

公开配置默认不启用可选的何切评测。若有自备兼容题集，可设置 `evaluation.nanikiru_dir=/absolute/path/to/your/evaluation`；`evaluation.nanikiru_dir=null` 仅验证留出语料。项目不分发评测数据集。完整续训沿用保存的选择；新增该选项前的旧 checkpoint 保持原评测输入要求。

提供完整输入后，可使用：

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

`training.max_updates` 始终表示**绝对总目标**，续训也一样。新建预训练默认 GPU BF16；小配置可使用 `runtime.device=cpu runtime.precision=32-true` 选择 CPU FP32。完整恢复保留原精度／设备约定，要求模型、数据、配置和状态格式兼容；更换环境后数值轨迹可能变化。预训练可传 `observability.internal_health_level=basic` 或 `sampled`（默认 `off`）采集梯度范数、参数更新幅、合法 token 熵与分层激活统计。

当前 RL 初始化仍需提供兼容的 NTP checkpoint **及其对应的已处理训练语料**以验证来源身份，任意独立 Actor 文件不能互换作为初始化输入。CLI `arena-evaluate` 与 `mahjong bench` 已支持通过 `actor:<directory>` 加载只读 RL Actor 快照；Web 模型选择器目前仅支持 NTP checkpoint 和自定义 `.pt`/`.pth` 权重，暂不加载 RL Actor 快照。

## 研究状态与使用范围

现有代码包含监督训练、推理、自我对弈采集、PPO 更新、checkpoint 恢复与浏览器牌桌。已有有界 CPU 和 AMD BF16 验证，但不代表竞技棋力、长期训练质量或全部 GPU 上的等价行为。公开导出版本的独立安装与回归在[路线图](ROADMAP.md)中单独跟踪。

项目用于学习决策与机器学习系统。请勿用于作弊、实时对局辅助或未经授权接入在线服务。研究用途声明表达项目意图，代码许可保持 Apache-2.0。

## 贡献与许可

请阅读[贡献指南](CONTRIBUTING.md)及[路线图](ROADMAP.md)，均提供中英日版本。复现问题请使用最小合成样例，不提交私有牌谱或权重。

代码采用 [Apache-2.0](../../../LICENSE)，归属见 [NOTICE](../../../NOTICE)。规则引擎基于 [smly/RiichiEnv](https://github.com/smly/RiichiEnv)，保留其[许可](../../../envs/riichienv/LICENSE)。Qwen3 实现来自 Hugging Face Transformers。牌面由 [FluffyStuff](https://github.com/FluffyStuff/riichi-mahjong-tiles) 提供，保留 [CC0 声明](../../../web/src/assets/tiles/LICENSE.md)及[来源说明](../../../web/src/assets/tiles/SOURCE.md)。README Logo 使用现有 Web 角色为参考，由 AI 生成。数据与模型的权利不因代码许可自动取得。
