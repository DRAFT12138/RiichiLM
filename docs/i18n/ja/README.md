[English](../../../README.md) · [简体中文](../zh-CN/README.md) · [日本語](README.md)

[![RiichiLM — Large Language Models & Reinforcement Learning for Riichi Mahjong](../../../assets/brand/riichilm-table.jpg)](https://www.riichilm.top/)

**[1M モデルを入手](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-1m.pt) · [PC で対局](#インストールと体験) · [5 問に挑戦](https://www.riichilm.top/)**

# この手、何切る？

東一局、あなたは親。ドラ表示牌は六萬、ツモは九筒。RiichiLM に同じ配牌で二度打ってもらいました。さらに 50 万ステップ学習した後、第一打が変わりました。

配牌 · `35677899m 307p 77s + 9p` · `0p` は赤五筒

<details>
<summary>二つのモデルの第一打を見る</summary>

**50 万ステップ**の時点では **九筒**（36.7%）が第一候補でした。**100 万ステップ**になると **九萬**（36.0%）が第一候補に。数字はモデルがその打牌に割り当てた確率です。和了率とは異なります。

[公式サイトで第一打を選ぶ →](https://www.riichilm.top/)

</details>

RiichiLM は自分の PC で対局できるリーチ麻雀 AI です。半荘を打っても、手元の牌譜で迷った一打を二つのモデルと見比べても楽しめます。自分のデータでゼロから学習させることもできます。

## 事前学習済みベースモデル

対局するなら、まずは **1M** を。牌譜検討で両者を比べるなら **500K** もどうぞ。ファイルを `weights/` に置き、対局画面のモデル一覧を更新してください。

| Hugging Face の重み | モデルカード | 累計学習サンプル数 |
| --- | --- | ---: |
| [`riichilm-base-1m.pt`](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-1m.pt) | [100 万ステップ](model-card-1m.md) | 303,755,010 |
| [`riichilm-base-500k.pt`](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-500k.pt) | [50 万ステップ](model-card-500k.md) | 151,877,118 |

<details>
<summary>Hugging Face CLI でダウンロードして SHA-256 を確認する</summary>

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

二つの教師あり事前学習モデルは各約 409 MB（FP32）です。重みのライセンスは **CC-BY-NC-4.0** です。詳しくは [Hugging Face のモデルページ](https://huggingface.co/Draft12138/RiichiLM-Base)をご覧ください。コードには [Apache-2.0](../../../LICENSE) が適用されます。

## ランダムな相手と一局打つ

初回は[インストールと体験](#インストールと体験)の手順でルールエンジンとブラウザー対局画面をビルドします。リポジトリのルートで次のコマンドを実行すると、CPU でサーバーが起動します。

```bash
.venv/bin/python -m mahjong web-play --device cpu
```

ターミナルに表示されたローカル URL を開きます。**一局練習**を選び、対戦相手 3 人は既定の**ランダム戦略**のまま、**対局開始**を押すと東家で打てます。ランダム対局にはモデルの重み、牌譜、API キーは不要です。

## 画面紹介

一局練習、東風戦、半荘戦から選んで東家で対局。三席それぞれに別のモデルを設定しても、同じモデルをまとめて指定しても構いません。アイコンから 13 人のキャラクターを選べます。見た目を変えても打ち筋は変わりません。

![RiichiLM 対局ロビー](../../../assets/screenshots/lobby-en.png)

観戦するなら四席とも AI に任せてみてください。気になったところで止めて視点を切り替えると、一手ごとの選択確率を確認できます。外部の大規模言語モデルが返す短いコメントは観戦時のみ表示され、対局中のプレイヤーには見えません。画面例の対戦相手はランダムに打牌しています。

![RiichiLM AI 観戦卓](../../../assets/screenshots/spectator-en.png)

## インストールと体験

まだコードを取得していない場合は、Linux または WSL の端末で次の 2 行を実行してください。

```bash
git clone https://github.com/DRAFT12138/RiichiLM.git
cd RiichiLM
```

Python 3.14、`uv`、Rust 1.92.0、Node.js 20.19+ または 22.12+ を用意します。依存パッケージの構成は**どちらか一方**を選びます。例は AMD RX 7900 XTX / gfx1100 向けの ROCm 構成です。NVIDIA では `requirements-rocm.txt` を `requirements-cuda.txt`（CUDA 13.0）に置き換えてください。この構成での CUDA 実行は別途検証が必要です。

```bash
uv venv --python 3.14.7 .venv
uv pip install --python .venv/bin/python -r requirements-rocm.txt
uv pip install --python .venv/bin/python --no-deps -e .
uv pip check --python .venv/bin/python
```

Rust 1.92.0 と maturin で同梱のルールエンジンをビルドします。以下の構成にはデータソース固有のリプレイ解析器を含めません。

```bash
.venv/bin/python -m maturin build --release --locked --no-default-features \
  --manifest-path envs/riichienv/riichienv-python/Cargo.toml \
  --interpreter .venv/bin/python --out outputs/wheels
uv pip install --python .venv/bin/python --no-deps outputs/wheels/riichienv-*.whl
```

Node.js 20.19+ または 22.12+ でフロントエンドをビルドします。

```bash
(cd web && npm ci && npm run build)
```

これで[ランダムな相手と一局打つ](#ランダムな相手と一局打つ)準備ができました。ビルド後は Python だけでローカルの卓を起動できます。対局は現在のブラウザーセッション内で保持され、再読み込みや退出後は新しい対局になります。

GPU でモデルを使う場合は `--device cuda:0` を指定します（ROCm も同じ名称です）。Web 推論は BF16 計算と FlashAttention を使い、モデルパラメータは FP32 を保持します。CPU 推論は FP32 です。GPU モデル推論には BF16 と FlashAttention の対応が必要で、利用できない場合は明示的にエラーになります。半精度計算では FP32 と確率やサンプリング結果が異なる場合があります。

Web と CLI のモデルプレイヤーは席ごとに prefix KV を保持し、一致する履歴を再利用して変化した末尾を再計算します。`--gpu-memory-gib 16` は全モデル・全席で共有するプロセス予算で、既定値は16GiBです。必要に応じて割り当て、空き VRAM とドライバー用の余裕に合わせて上限を調整し、逼迫時は古いキャッシュから破棄します。GPU の prefill は最大2048 tokenずつ処理し、コンテキスト全体を保持します。CPU は GPU 予算を使用しません。全体計算と増分計算では BF16 の丸めが異なる場合があります。

自前の Qwen3 方策重みは `.pt`／`.pth` を `weights/` に置いてモデル一覧を更新するか、`--weights-root /path/to/weights` で指定します。公開済みのベースモデルを試す場合は、[Hugging Face](https://huggingface.co/Draft12138/RiichiLM-Base) から `riichilm-base-1m.pt`（または `riichilm-base-500k.pt`）を `weights/` にダウンロードしてください（`hf download Draft12138/RiichiLM-Base riichilm-base-1m.pt --local-dir weights`）。学習用 `state.pt`、推論用エクスポート、裸の `state_dict` に対応し、run メタデータ・学習データ・指紋の一致を要求しません。テンソルとネットワーク構造の互換性は必要です。裸の重みは現在の v2 入力、8192 token、RoPE theta 1000000 を既定とし、同名の `.json` モデル設定で変更できます。`.venv/bin/python -m mahjong export-weights --checkpoint /path/to/state.pt --output weights/my-policy.pt` で optimizer と復帰状態を除去し、テンソル精度と元ファイルを保持します。

`arena-evaluate` でブラウザーを使わずに四 AI 対局を実行できます。プレイヤーは `weights:<file>`、`checkpoint:<directory>`、`actor:<directory>`、`llm:<id>`、`mjai:<id>`、`random` に対応します。GPU モデルは Web と同じ BF16／FlashAttention を使い、複数卓の同時並列評価（`--num-tables`、`--max-batch-size`、`--env-workers`）に対応します。`web-play`・`arena-evaluate` ともに `temperature` と `top-p` サンプリング（`0` で貪欲法、既定 `0.7` / `0.9`）および対局後の MJAI 出力（`--export-mjai-dir` または Web `/api/table/mjai`）を設定できます。同一モデルの複数席は重みを共有し、サンプリング RNG は独立します。レポートはモデル別に最終点数、純増減、順位分布、ラス回避率、順位効用、18 項目の打牌スタイル統計、シード群 Bootstrap 信頼区間を集計します。

```bash
.venv/bin/python -m mahjong arena-evaluate \
  --players weights:weights/riichilm-base-1m.pt weights:weights/riichilm-base-1m.pt random random \
  --mode hanchan --device cuda:0 --seeds 42 43 \
  --output outputs/arena/two-hanchan.json
```

`weights:`、`checkpoint:`、`actor:`、`llm:`、`mjai:`、`random` を横断評価するには `python -m mahjong bench` を利用できます（`outputs/bench/` のレポートは Web の**ベンチマーク**タブで視覚的に閲覧できます）：

- `bench nanikiru`：用意した何切るデータセット上で厳密な合法分布 Top-1/2/3、NLL、ECE/Brier 較正、巡目・問題種別ごとの正解率、誤答エクスポートを算出。
- `bench efficiency`：ルールエンジンによる向聴数・受け入れ枚数評価（最大受け入れ一致率 `max_ukeire_rate`、向聴後退率、受け入れ損失、聴牌逃し率）。何切る・処理済みコーパス・`--source mjai-dir` に対応。
- `bench offline`：互換コーパスの held-out 検証分割または `--mjai-dir` 上での 6 つの場面（自由打牌、リーチ、鳴き、対リーチ守備、オーラス、重要な選択を伴う局面）を評価し、同一局面で打ち筋を 6 軸で集計します。
- `bench paired`・`bench ladder`：中断再開（`--resume`）に対応する 4 席入替 1v3 重複対戦比較（シード群 95% Bootstrap CI + 置換検定；正式な強さ主張には失敗 0 で ≥250 組が必要）および 4 人 Plackett-Luce Elo ラダー・18 項目打ち筋指標・局況適応統計。
- `bench suite`・`bench report`：`fast` / `standard` / `release` プリセット実行と統合評価カード生成。

```bash
.venv/bin/python -m mahjong bench paired \
  --candidate 1m=weights:weights/riichilm-base-1m.pt \
  --baseline 500k=weights:weights/riichilm-base-500k.pt \
  --seed-groups 32 --device cuda:0 \
  --output outputs/bench/paired-1m-vs-500k
```

オフライン牌譜検討・形式変換・双方向 MJAI 連携：

- `mahjong review` / Web **牌譜検討**：MJAI JSONL、MJAI JSON 配列、公開天鳳 JSON（`mahjong review-convert`）を読み込み、合法行動確率・エントロピー・重要局面を解析し、`--compare-model` で 2 モデルの TV 距離・JS ダイバージェンスを並置比較します。
- `mahjong serve-mjai` と `--mjai-bot-config`：任意の RiichiLM checkpoint・重み・Actor を非全知な標準 stdin/stdout MJAI ボット（`mjai-can-act` / `mjai-standard`）として起動し、`web-play`、`arena-evaluate`、`mahjong bench` から外部 MJAI ボットを `mjai:<id>` として接続できます（例：`configs/mjai-bots.example.json`）。

```bash
.venv/bin/python -m mahjong review \
  --mjai outputs/arena/match.jsonl \
  --model weights:weights/riichilm-base-1m.pt \
  --compare-model weights:weights/riichilm-base-500k.pt \
  --output outputs/review/1m-vs-500k
```

外部 LLM を追加するには、次の構造の JSON 設定を作成し、`web-play` に `--llm-config /path/to/players.json` を追加します。

```json
[
  {
    "id": "local",
    "name": "ローカル LLM",
    "model": "your-served-model",
    "base_url": "http://127.0.0.1:8000/v1",
    "max_tokens": 512,
    "max_attempts": 2,
    "request_timeout": 60
  }
]
```

認証が必要なら `"api_key_env": "YOUR_LLM_API_KEY"` を追加し、**サーバー側**の環境変数を設定します。キーはサーバーに保持します。各 LLM に渡すのはその席の可視状態と合法候補だけで、生成とサンプリングは接続先が行います。利用条件・費用・遅延・互換性は提供元に依存します。自由記述の判断要約はモデルが返した言語を保ちます。

## 方策が次の一手を選ぶ仕組み

```mermaid
flowchart LR
    table["Rust 製リーチ麻雀ルールエンジン"] --> view["手番のプレイヤーに見える局面と合法手の候補"]
    view --> tokenizer["系列トークナイザー"]
    tokenizer --> policy["Qwen3 が合法手のトライ木を評価"]
    policy -->|"選んだ手を卓に反映"| table
```

## 特徴

<details>
<summary>モデルの構成、学習方法、卓の操作を見る</summary>

| 機能 | 研究できること |
| --- | --- |
| **麻雀を系列としてモデル化** | 麻雀専用 Tokenizer と Qwen3 ベースの自己回帰方策。8,192 token の文脈に現在の局と同じ対局の過去最大三局を含みます。モデルはランダム重みから構築し、事前学習済み Qwen の重みは取得しません。 |
| **完全な合法行動の制約** | Rust のルールと合法行動 trie で鳴きの組合せや打牌の詳細まで制約。Actor には自身から見える情報だけを渡します。 |
| **教師あり学習から自己対戦へ** | 行動 token の教師あり学習、KL 制御付き PPO、学習専用 Oracle Critic、容量を制限した凍結対戦相手プール。Critic の特権情報は Actor の観測と分離します。 |
| **長い文脈の共有** | 同じ局・視点の最大八つの判断で学習の幹を共有。条件を満たす GPU BF16 実行では、層全体のコンパイル、fused Adam、投影の統合、CPU 先読みを使います。 |
| **GPU 1 枚で学習** | 既定の Qwen3 方策モデルは 16 層、101,477,120 パラメータで、単一 GPU で学習できます。 |
| **学習状態を保って再開** | checkpoint にモデル、optimizer、RNG、進捗、データ位置を保存。RL は READY/PREPARED のラウンド境界から復帰し、中断した処理を再計算できます。 |
| **動く方策を観察** | 京都漆黒と翡翠を基調とした React/TypeScript の対局・四 AI 観戦卓（対局ロビーの 4 枚の座席カード、モデルライブラリ、**牌譜検討**、**ベンチマーク**の 4 タブ構成）。各席で自前 NTP checkpoint、カスタム `.pt` 重み、外部 LLM、外部 `mjai:<id>` Bot、ランダム戦略を組み合わせ、全席一括設定、`temperature`・`top-p` 調整、聴牌・フリテン表示、効果音に対応します。 |
| **英・中・日のフルスクリーン卓** | ブラウザー言語の自動検出・手動保存と `100dvh` フルスクリーン表示に加え、ドラ光沢、直近打牌・ツモ切り区別、鳴き元の向き反映、中央クリック／`D` での点差表示、ホバー枚数表示（`x/4`）、鳴きカットイン、キーボード・観戦操作を備えます。 |
| **オフライン検討・ベンチマーク** | MJAI ログや天鳳 JSON を再生・変換し（`mahjong review`、`mahjong review-convert`）、厳密な合法行動確率診断や 2 モデル並置比較（TV 距離・JS ダイバージェンス）、4 系統の `mahjong bench` 評価、`mahjong serve-mjai` による外部 MJAI 連携を実行できます。 |

</details>

## 自分のデータで学習する

次のコマンドを実行する前に、[インストールと体験](#インストールと体験)に従って Python 環境とルールエンジンを設定してください。フロントエンドのビルドはブラウザー対局を使う場合に必要です。

学習や完全な再開には、利用権のある**処理済みの方策コーパス**を用意してください。manifest、索引、圧縮レコード、行動の教師情報、対応する Tokenizer・ルールの識別情報が必要です。汎用 reader は `mahjong-policy-corpus/1` と互換 text/3 build に対応します。ソース固有のダウンロード・生牌譜解析・非公開処理パイプラインは公開範囲に含めません。

公開設定では任意の何切る評価を既定で無効にします。自前の互換問題セットを使う場合は `evaluation.nanikiru_dir=/absolute/path/to/your/evaluation`、検証用コーパスのみの場合は `evaluation.nanikiru_dir=null` を指定します。評価データセットは配布しません。完全な再開では保存時の設定を引き継ぎ、この項目の導入前の checkpoint は元の評価入力条件を保ちます。

必要な入力をすべて用意した後の例：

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

`training.max_updates` は再開時も**絶対的な総更新数**です。新規事前学習の既定値は GPU BF16 です。適切な小規模設定では `runtime.device=cpu runtime.precision=32-true` で CPU FP32 を選べます。完全な再開では保存時の精度・デバイス条件を引き継ぎ、モデル・データ・設定・状態形式の互換性が必要です。実行環境の変更で数値結果が変わる場合があります。事前学習の診断には `observability.internal_health_level=basic` または `sampled`（既定 `off`）を指定し、勾配ノルム・更新幅・合法行動エントロピー・各層活性値を記録できます。

現在の RL 初期化には互換 NTP checkpoint と、その識別情報の検証に使う元の処理済み学習コーパスが必要です。任意の単独 Actor ファイルで代用できるわけではありません。CLI の `arena-evaluate` および `mahjong bench` では `actor:<directory>` で読込専用 RL Actor スナップショットを読み込めますが、Web のモデル選択画面は現在 NTP checkpoint とカスタム `.pt`/`.pth` 重みのみ対応しており、RL Actor スナップショットには未対応です。

## 研究段階と利用範囲

コードには教師あり学習、推論、自己対戦収集、PPO 更新、checkpoint 復帰、ブラウザー対局を含みます。範囲を限定した CPU・AMD BF16 検証はありますが、競技的な強さ、長期学習の品質、すべての GPU での同等動作を保証するものではありません。公開用エクスポートの独立インストール・回帰検証は[ロードマップ](ROADMAP.md)で追跡します。

意思決定と機械学習システムの学習・研究を目的としています。不正行為、対局中のリアルタイム支援、オンラインサービスへの無断接続には使用しないでください。これはプロジェクトの利用意図の表明であり、コードのライセンスは Apache-2.0 のままです。

## 貢献とライセンス

[貢献ガイド](CONTRIBUTING.md)と[ロードマップ](ROADMAP.md)をご覧ください。英語・中国語・日本語を用意しています。不具合報告には非公開牌譜や重みではなく、最小の合成例を使用してください。

コードは [Apache-2.0](../../../LICENSE)、帰属は [NOTICE](../../../NOTICE) を参照。ルールエンジンは [smly/RiichiEnv](https://github.com/smly/RiichiEnv) を基にし、[ライセンス](../../../envs/riichienv/LICENSE)を保持しています。Qwen3 実装は Hugging Face Transformers 経由です。牌画像は [FluffyStuff](https://github.com/FluffyStuff/riichi-mahjong-tiles) によるもので、[CC0 表明](../../../web/src/assets/tiles/LICENSE.md)と[出典](../../../web/src/assets/tiles/SOURCE.md)を保持しています。README のロゴは既存の Web キャラクターを参照して AI で生成しました。データ・モデルの権利はコードのライセンスとは別です。
