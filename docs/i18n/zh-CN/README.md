![RiichiLM — Large Language Models & Reinforcement Learning for Riichi Mahjong](../../../assets/brand/riichilm.png)

[English](../../../README.md) · [简体中文](README.md) · [日本語](../ja/README.md)

# RiichiLM

[官方网站](https://www.riichilm.top) · [训练](#使用自备数据训练) · [安装](#安装与体验)

**通过大语言模型与强化学习，让机器学打立直麻将**

RiichiLM 是一个开源的四人立直麻将 AI 项目。你可以用处理好的牌谱训练模型，通过自我对弈改进策略，也可以把同一份牌谱交给两个模型，逐巡比较它们的选择。

> ### 🎉 RiichiLM-Base 预训练权重 · [Hugging Face](https://huggingface.co/Draft12138/RiichiLM-Base)
>
> - **[1M 权重](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-1m.pt)** · 1,000,000 步，累计训练 303,755,010 个样本 · [模型卡](model-card-1m.md)
> - **[500K 权重](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-500k.pt)** · 500,000 步，累计训练 151,877,118 个样本 · [模型卡](model-card-500k.md)
>
> 两个模型来自同一次监督预训练。每份权重约 409 MB（FP32），按 **CC-BY-NC-4.0** 发布。

<details>
<summary>用命令行下载权重并校验 SHA-256</summary>

按[安装说明](#安装与体验)建好 Python 环境后，在仓库根目录运行以下命令。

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

强化学习的训练和评测代码已开源。公开权重仅限这两个监督预训练基座。训练数据、评测集和原始牌谱不随仓库分发。

## 项目亮点

| 能力 | 可以研究什么 |
| --- | --- |
| **把麻将建模为序列** | 专用 Tokenizer 与 Qwen3 自回归策略；8,192 token 上下文包含当前局及同场最多三个已结束局。模型从随机权重构造，不下载预训练 Qwen 权重。 |
| **完整合法动作约束** | Rust 规则与合法动作 trie 共同约束吃碰组合、舍牌细节等完整动作；Actor 只接收自己的可见投影。 |
| **监督学习到自我对弈** | 动作 token 监督、KL 约束 PPO、仅训练使用的 Oracle Critic，以及有界冻结对手池。Critic 的特权信息与 Actor 观测分离。 |
| **共享长上下文** | 同局同视角最多八个决策共享训练主干；在支持 BF16 的适配环境中，可整层编译、合并投影、使用 fused Adam，并由 CPU 提前准备下一批数据。 |
| **单卡即可训练** | 默认 1.0148 亿参数模型支持单 GPU 训练；一组 BF16 训练实测峰值为 4.12 GiB 活跃分配／6.45 GiB 分配器保留显存，参考设备与吞吐见下文。 |
| **保留完整训练状态** | checkpoint 保存模型、优化器、RNG、进度及数据游标；RL 支持 READY/PREPARED 轮边界恢复及中断工作的重算。 |
| **本地 3D 牌桌** | 每个席位可以单独指定本地模型、MJAI 机器人、外接大语言模型或随机策略。支持真人坐东和四家 AI 观战。 |
| **牌谱复盘** | 导入 MJAI 或天凤 JSON，查看每个合法动作的概率，逐巡比较两个模型的选择。 |
| **模型评测** | 用 `mahjong bench` 分析牌效、在自备何切题上测试，或让模型在同一批牌山上轮换座位对战。 |

## 界面预览

![RiichiLM 对局大厅，可为每个席位选择对手](../../../assets/screenshots/lobby-zh.webp)

可以练习单局，也可以打东风战或半庄战。牌桌、模型库、牌谱复盘与评测报告均支持中文、英文和日文。图中的 AI 席位使用随机策略。

![3D 牌桌上，手牌、牌河和两家副露中的四张七万同时亮起](../../../assets/screenshots/table-zh.webp)

- **数一数七万。** 指向手里的七万，对家牌河里的一张、上家和下家副露里的各一张也会亮起，正好四张。被鸣走的牌在原处保留半透明的牌身，不会重复计数。指向带金点的手牌，还能预览打出后听什么牌、各剩几张。
- **跟上每一巡。** 先看弃牌落桌，再看谁吃碰、接着打出哪张。立直后，每张自动摸切的牌都会先停在手边。可在牌桌设置中调整节奏。支持 WebGL 2 时，牌面和圆角的反光会随翻转而变化。按 `M` 开启音效。
- **[旁观四家 AI 对局](../../../assets/screenshots/spectator-zh.webp)。** 暂停、单步推进，或换个座位看同一巡，确认当时那一席能看到哪些牌。
- **[查看单局结算](../../../assets/screenshots/result-zh.webp)。** 荣和时放铳牌亮起，自摸牌翻转后落回和牌者手边。手牌逐张倒下，结算页依次展示役种和点数变化。荒牌流局时，听牌者亮出手牌和待牌。点「查看牌桌」可回看局末牌面。

## 使用自备数据训练

执行下列命令前，先按[安装与体验](#安装与体验)配置 Python 环境和规则引擎。只有使用浏览器牌桌时才需要构建前端。

训练入口读取格式兼容的**已处理策略语料**，不直接接收任意原始牌谱。需要提供语料 manifest、索引、压缩正文、动作监督，以及匹配的 Tokenizer／规则绑定；通用 reader 支持 `mahjong-policy-corpus/1` 和兼容 text/3 build。具体来源的下载、原始牌谱解析和私有处理流水线不在开源范围。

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

当前 RL 初始化仍需提供兼容的 NTP checkpoint **及其对应的已处理训练语料**以验证来源身份，任意独立 Actor 文件不能互换作为初始化输入。CLI `arena-evaluate` 与 `mahjong bench` 已支持通过 `actor:<目录>` 加载只读 RL Actor 快照；Web 模型选择器目前仅支持 NTP checkpoint 和自定义 `.pt`/`.pth` 权重，暂不加载 RL Actor 快照。

### 参考硬件与计算吞吐

下表记录了 2026-10-31 核对的单卡测试环境。公开权重使用的六卡预训练配置见 [100 万步模型卡](model-card-1m.md)。

| 组件 | 参考环境 |
| --- | --- |
| GPU | 单张 AMD Radeon RX 7900 XTX，24 GB 显存，`gfx1100` |
| CPU／内存 | Intel Core i9-9900KF，16 个逻辑 CPU；WSL 可见内存 23.4 GiB |
| 操作系统 | WSL2 上的 Ubuntu 22.04.5 LTS |
| Python／GPU 运行时 | Python 3.14.7；PyTorch `2.14.0+rocm10.1.0`；HIP `7.16.26385` |
| 模型库 | Transformers 5.19.0；Lightning Fabric 2.6.6 |
| 训练配置 | 默认 16 层、101,477,120 参数 Qwen3 策略；8,192 token 上限；共享组最多八个决策；BF16 计算，FP32 参数、梯度及 Adam 状态 |

2026-10-30 的有界训练吞吐实测使用上述 GPU／运行时和默认模型，启用整层编译、fused Adam、合并投影及 CPU 前瞻。两轮计时共覆盖 378 次更新、2,510 个决策和 9,370 个受监督动作 token：

| 计算指标 | 实测值 |
| --- | ---: |
| 平均更新时间 | 101.19 ms |
| 更新吞吐 | 9.88 次更新／秒 |
| 决策吞吐 | 65.62 决策／秒 |
| 受监督动作 token 吞吐 | 244.96 token／秒 |
| 活跃分配／分配器保留显存峰值 | 4.12／6.45 GiB |

计时包含数据准备与搬运、前反向计算、梯度检查、Adam、同步及逐步状态发布，排除启动、预热、评测和 checkpoint 保存。这里的 token 仅指受监督动作 token，并非全部参与计算的上下文 token。以上是本批计算吞吐，显存随输入长度、分组、验证及后端变化；实测占用不等于已验证的最低显卡容量。

## 安装与体验

使用 Linux/WSL、Python 3.14，并选择**一种**依赖环境。既有 ROCm 基线面向 AMD RX 7900 XTX / gfx1100；NVIDIA 用户将下方的 `requirements-rocm.txt` 替换为 `requirements-cuda.txt`（CUDA 13.0）。CUDA 仍需独立运行验证，依赖清单不代表 GPU 已验收。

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

使用 Rust 1.92.0 与 maturin 编译仓库附带的规则引擎；以下构建不包含具体来源的回放解析器：

```bash
.venv/bin/python -m maturin build --release --locked --no-default-features \
  --manifest-path envs/riichienv/riichienv-python/Cargo.toml \
  --interpreter .venv/bin/python --out outputs/wheels
uv pip install --python .venv/bin/python --no-deps outputs/wheels/riichienv-*.whl
```

使用 Node.js 20.19+ 或 22.12+ 构建前端，再启动本地服务：

```bash
(cd web && npm ci && npm run build)
.venv/bin/python -m mahjong web-play --device cpu
```

打开终端打印的本机地址，选择随机对手即可开始，无需数据、模型下载或 API 密钥。构建完成后，生产服务只需 Python。服务用于本机访问；对局只保留在当前会话中，刷新或退出后重新开始。

模型玩家使用 GPU 时，传入 `--device cuda:0`（ROCm 也使用此名称）。Web 推理采用 BF16 计算与 FlashAttention，模型参数保留 FP32；CPU 推理使用 FP32。GPU 模型推理需要 BF16 与 FlashAttention 支持，不可用时明确报错。半精度计算的概率和采样结果可能与 FP32 不同。

Web 与 CLI 模型玩家按席位保留前缀 KV，复用相同历史并重算变化的尾部。`--gpu-memory-gib 16` 设置所有模型和席位共享的进程预算，默认16GiB；显存按需分配，实际额度根据空闲显存动态调整并为驱动预留余量。显存紧张时先淘汰较旧的前缀缓存。GPU 预填充每块最多2048 token，保留全部上下文。CPU 忽略 GPU 预算；完整与增量计算的 BF16 舍入可能不同。

自定义 Qwen3 策略权重：将 `.pt`／`.pth` 直接放入 `weights/` 并刷新模型列表，或传入 `--weights-root /path/to/weights`。支持训练 `state.pt`、精简推理文件和裸 `state_dict`，不要求 run 元数据、训练数据或指纹一致；模型张量须与网络结构相容。裸权重默认当前 v2 输入、8192 token 和 RoPE theta 1000000，可通过同名 `.json` 模型配置覆盖。使用 `.venv/bin/python -m mahjong export-weights --checkpoint /path/to/state.pt --output weights/my-policy.pt` 去掉优化器及恢复状态，保留张量精度和原文件。

使用 `arena-evaluate` 可在无浏览器环境运行四 AI 对局，玩家支持 `weights:<文件>`、`checkpoint:<目录>`、`actor:<目录>`、`llm:<id>`、`mjai:<id>` 或 `random`。GPU 模型与 Web 使用相同的 BF16／FlashAttention 路径，支持多桌并发评测（`--num-tables`、`--max-batch-size`、`--env-workers`），`web-play` 与 `arena-evaluate` 均支持配置 `temperature` 与 `top-p` 采样（`0` 为贪心，默认 `0.7` / `0.9`）及局后 MJAI 牌谱导出（`--export-mjai-dir` 或 Web `/api/table/mjai`）；同模型多席共享权重、采样 RNG 独立。报告按模型汇总最终点数、净得失点、顺位分布、避四率、顺位效用、18 项实战风格统计与种子组级置信区间。

下面用 100 万步模型在 CPU 上自对弈一局，四家均采用贪心策略。命令会导出 MJAI 牌谱，供后面的复盘示例使用。再次运行时请换一个输出路径。

```bash
model=weights:weights/riichilm-base-1m.pt
.venv/bin/python -m mahjong arena-evaluate \
  --players "$model" "$model" "$model" "$model" \
  --mode single --seeds 42 --device cpu --temperature 0 \
  --export-mjai-dir outputs/demo --output outputs/demo/match.json
```

如需对 `weights:`、`checkpoint:`、`actor:`、`llm:`、`mjai:` 与 `random` 做多维度对比评估，可使用 `python -m mahjong bench`（输出到 `outputs/bench/` 的报告可在 Web「评测基准」页直观浏览）：

- `bench nanikiru`：在自备 Nanikiru 题集上计算精确合法分布 Top-1/2/3、NLL、ECE/Brier 校准、分层准确率与错题导出。
- `bench efficiency`：基于规则引擎实时计算向听与有效进张（最大进张一致率、向听倒退率、进张损失与漏听率），支持 Nanikiru、处理语料与 `--source mjai-dir`。
- `bench offline`：在自备兼容语料的 held-out validation 划分或 `--mjai-dir` 牌谱目录上评测六大战术子场景与受控同局面六维风格指纹。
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

把两份权重放进 `weights/`，就可以用刚才导出的牌谱逐巡对比两个模型。

```bash
.venv/bin/python -m mahjong review \
  --mjai outputs/demo/seed-42-rot-0.jsonl --mode single --device cpu \
  --model weights:weights/riichilm-base-1m.pt --model-label 1M \
  --compare-model weights:weights/riichilm-base-500k.pt --compare-label 500K \
  --output outputs/demo/review
```

打开 `outputs/demo/review/report.html` 查看对比结果。同一目录下还有 `report.json` 和 `summary.md`。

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

## 研究状态与使用范围

现有代码包含监督训练、推理、自我对弈采集、PPO 更新、checkpoint 恢复与浏览器牌桌。已有有界 CPU 和 AMD BF16 验证，但不代表竞技棋力、长期训练质量或全部 GPU 上的等价行为。公开导出版本的独立安装与回归在[路线图](ROADMAP.md)中单独跟踪。

项目用于学习决策与机器学习系统。请勿用于作弊、实时对局辅助或未经授权接入在线服务。研究用途声明表达项目意图，代码许可保持 Apache-2.0。

## 贡献与许可

请阅读[贡献指南](CONTRIBUTING.md)及[路线图](ROADMAP.md)，均提供中英日版本。复现问题请使用最小合成样例，不提交私有牌谱或权重。

代码采用 [Apache-2.0](../../../LICENSE)，归属见 [NOTICE](../../../NOTICE)。规则引擎基于 [smly/RiichiEnv](https://github.com/smly/RiichiEnv)，保留其[许可](../../../envs/riichienv/LICENSE)。Qwen3 实现来自 Hugging Face Transformers。牌面由 [FluffyStuff](https://github.com/FluffyStuff/riichi-mahjong-tiles) 提供，保留 [CC0 声明](../../../web/src/assets/tiles/LICENSE.md)及[来源说明](../../../web/src/assets/tiles/SOURCE.md)。README Logo 使用现有 Web 角色为参考，由 AI 生成。数据与模型的权利不因代码许可自动取得。
