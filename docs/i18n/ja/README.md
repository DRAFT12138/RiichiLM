![RiichiLM — Large Language Models & Reinforcement Learning for Riichi Mahjong](../../../assets/brand/riichilm.png)

[English](../../../README.md) · [简体中文](../zh-CN/README.md) · [日本語](README.md)

# RiichiLM

[公式サイト](https://www.riichilm.top) · [学習](#自分のデータで学習する) · [インストール](#インストールと体験)

**大規模言語モデルと強化学習で、機械にリーチ麻雀を教える**

RiichiLM は四人打ちのリーチ麻雀 AI を開発するためのオープンソースプロジェクトです。前処理済みの牌譜で方策を学習し、自己対戦で改善できます。同じ牌譜を使って二つのモデルの判断を一手ずつ比較することもできます。

> ### 🎉 RiichiLM-Base の学習済み重み · [Hugging Face](https://huggingface.co/Draft12138/RiichiLM-Base)
>
> - **[1M の重み](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-1m.pt)** · 1,000,000 ステップ、延べ 303,755,010 サンプル · [モデルカード](model-card-1m.md)
> - **[500K の重み](https://huggingface.co/Draft12138/RiichiLM-Base/blob/main/riichilm-base-500k.pt)** · 500,000 ステップ、延べ 151,877,118 サンプル · [モデルカード](model-card-500k.md)
>
> どちらも同じ教師あり事前学習の異なる時点で保存したモデルです。各ファイルは約 409 MB（FP32）で、重みのライセンスは **CC-BY-NC-4.0** です。

<details>
<summary>コマンドラインで重みをダウンロードして SHA-256 を検証する</summary>

[インストール手順](#インストールと体験)に沿って Python 環境を用意し、リポジトリのルートで実行します。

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

強化学習の訓練・評価コードも公開しています。配布する重みは上記の二つの事前学習モデルに限ります。学習データ、評価用データ、元の牌譜は配布していません。

## 特徴

| 機能 | 研究できること |
| --- | --- |
| **麻雀を系列としてモデル化** | 麻雀専用 Tokenizer と Qwen3 ベースの自己回帰方策。8,192 token の文脈に現在の局と同じ対局の過去最大三局を含みます。モデルはランダム重みから構築し、事前学習済み Qwen の重みは取得しません。 |
| **完全な合法行動の制約** | Rust のルールと合法行動 trie で鳴きの組合せや打牌の詳細まで制約。Actor には自身から見える情報だけを渡します。 |
| **教師あり学習から自己対戦へ** | 行動 token の教師あり学習、KL 制御付き PPO、学習専用 Oracle Critic、容量を制限した凍結対戦相手プール。Critic の特権情報は Actor の観測と分離します。 |
| **長い文脈の共有** | 同じ局・視点の最大八つの判断で学習の幹を共有。条件を満たす GPU BF16 実行では、層全体のコンパイル、fused Adam、投影の統合、CPU 先読みを使います。 |
| **GPU 1枚で学習** | 既定の約1.0148億パラメータのモデルは単一GPUで学習できます。BF16学習の実測ピークは割り当て4.12 GiB／予約6.45 GiB。参考環境とスループットは下記をご覧ください。 |
| **学習状態を保って再開** | checkpoint にモデル、optimizer、RNG、進捗、データ位置を保存。RL は READY/PREPARED のラウンド境界から復帰し、中断した処理を再計算できます。 |
| **ローカルの 3D 卓** | 各席にローカルモデル、MJAI ボット、外部 LLM、ランダム方策を個別に指定できます。東家として対局するほか、AI 四人の対局を観戦できます。 |
| **牌譜検討** | MJAI や天鳳 JSON の牌譜を読み込み、各局面で合法手の確率や二つのモデルの判断の違いを確認できます。 |
| **評価** | `mahjong bench` で牌効率の分析、手元の何切る問題での評価、同じ牌山で席を入れ替える対戦ができます。 |

## 画面紹介

![席ごとに対戦相手を選べる RiichiLM のロビー](../../../assets/screenshots/lobby-ja.webp)

一局練習、東風戦、半荘戦から選べます。対局画面、モデル一覧、牌譜検討、ベンチマークは日本語・英語・中国語に対応しています。画面例の AI はランダムに打牌します。

![3D 卓で手牌、河、両隣の副露にある七萬が 4 枚とも光っている様子](../../../assets/screenshots/table-ja.webp)

- **見えている牌を数える。** 手牌の七萬にカーソルを合わせると、対面の河に 1 枚、上家と下家の副露に 1 枚ずつ、手牌と合わせて 4 枚が光ります。鳴かれた牌は河に半透明で残りますが、重複して数えません。金色の点が付いた牌に合わせると、切った後の待ちと残り枚数も確認できます。
- **一巡の流れを追う。** 打牌、鳴き、次の打牌を順に表示します。リーチ後の自動ツモ切りでも、ツモ牌が手元に来てから河に移ります。卓の設定でテンポを調整できます。WebGL 2 対応環境では牌の向きに合わせて光の反射も変わります。`M` キーで効果音をオンにできます。
- **[AI 4 人の対局を観戦する](../../../assets/screenshots/spectator-ja.webp)。** 一時停止して一手ずつ進めたり、違う席から同じ局面を見たりできます。
- **[局の結果を見る](../../../assets/screenshots/result-ja.webp)。** ロンなら放銃牌が光り、ツモなら和了牌が回転して手元に着地します。手牌が一枚ずつ倒れ、役と点数の増減が順に表示されます。荒牌流局では聴牌者の手牌と待ち牌が分かります。「卓を見る」で局終了時の牌姿も確認できます。

## 自分のデータで学習する

次のコマンドを実行する前に、[インストールと体験](#インストールと体験)に従って Python 環境とルールエンジンを設定してください。フロントエンドのビルドはブラウザー対局を使う場合に必要です。

学習入口が読むのは互換形式に**処理済みの方策コーパス**であり、任意の生牌譜ではありません。manifest、索引、圧縮レコード、行動の教師情報、対応する Tokenizer・ルールの識別情報が必要です。汎用 reader は `mahjong-policy-corpus/1` と互換 text/3 build に対応します。ソース固有のダウンロード・生牌譜解析・非公開処理パイプラインは公開範囲に含めません。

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

現在の RL 初期化には互換 NTP checkpoint と、その識別情報の検証に使う元の処理済み学習コーパスが必要です。任意の単独 Actor ファイルで代用できるわけではありません。CLI の `arena-evaluate` および `mahjong bench` では `actor:<ディレクトリ>` で読込専用 RL Actor スナップショットを読み込めますが、Web のモデル選択画面は現在 NTP checkpoint とカスタム `.pt`/`.pth` 重みのみ対応しており、RL Actor スナップショットには未対応です。

### 参考ハードウェアと計算スループット

下表は 2026-10-31 に確認した単一 GPU での測定環境です。公開モデルの事前学習に使った GPU 6 枚の構成は [100 万ステップのモデルカード](model-card-1m.md) に記載しています。

| 項目 | 参考環境 |
| --- | --- |
| GPU | AMD Radeon RX 7900 XTX 1枚、VRAM 24 GB、`gfx1100` |
| CPU／メモリ | Intel Core i9-9900KF、論理CPU 16個；WSLから利用可能なRAM 23.4 GiB |
| OS | WSL2上のUbuntu 22.04.5 LTS |
| Python／GPUランタイム | Python 3.14.7；PyTorch `2.14.0+rocm10.1.0`；HIP `7.16.26385` |
| モデルライブラリ | Transformers 5.19.0；Lightning Fabric 2.6.6 |
| 学習設定 | 既定の16層・101,477,120パラメータのQwen3方策；上限8,192 token；共有グループは最大8判断；BF16計算、パラメータ・勾配・Adam状態はFP32 |

2026-10-30の限定的な学習スループット測定では、このGPU／ランタイムと既定モデルで、層全体のコンパイル、fused Adam、投影の統合、CPU先読みを使用しました。計時した2回の実行は合計378更新・2,510判断・9,370教師信号の行動tokenです。

| 計算指標 | 実測値 |
| --- | ---: |
| 平均更新時間 | 101.19 ms |
| 更新スループット | 9.88 更新／秒 |
| 判断スループット | 65.62 判断／秒 |
| 教師信号の行動tokenスループット | 244.96 token／秒 |
| GPUメモリの割り当て／予約ピーク | 4.12／6.45 GiB |

計時にはデータ準備・転送、順伝播・逆伝播、勾配検査、Adam、同期、更新ごとの状態出力を含み、起動・ウォームアップ・評価・checkpoint保存を除きます。token数は教師信号の行動tokenのみで、計算する全文脈token数ではありません。この値は測定区間の計算スループットです。メモリ使用量は入力長・グループ分け・検証・バックエンドで変わり、実測使用量は動作確認済みの最小GPU容量を示しません。

## インストールと体験

Linux/WSL、Python 3.14 と、**いずれか一つ**の依存関係構成を使います。既存の ROCm 基準環境は AMD RX 7900 XTX / gfx1100 向けです。NVIDIA では、以下の `requirements-rocm.txt` を `requirements-cuda.txt`（CUDA 13.0）に置き換えてください。CUDA 実行は別途検証が必要で、依存一覧の存在は GPU 検証済みを意味しません。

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

Rust 1.92.0 と maturin で同梱のルールエンジンをビルドします。以下の構成にはデータソース固有のリプレイ解析器を含めません。

```bash
.venv/bin/python -m maturin build --release --locked --no-default-features \
  --manifest-path envs/riichienv/riichienv-python/Cargo.toml \
  --interpreter .venv/bin/python --out outputs/wheels
uv pip install --python .venv/bin/python --no-deps outputs/wheels/riichienv-*.whl
```

Node.js 20.19+ または 22.12+ でフロントエンドをビルドし、ローカルサーバーを起動します。

```bash
(cd web && npm ci && npm run build)
.venv/bin/python -m mahjong web-play --device cpu
```

表示されたループバック URL を開きます。ランダム戦略ならデータ・モデルのダウンロード・API キーは不要です。ビルド後の配信には Python のみ必要です。サーバーはローカル利用向けで、対局は現在のセッション内だけに保持され、再読み込み・退出後は最初からになります。

GPU でモデルを使う場合は `--device cuda:0` を指定します（ROCm も同じ名称です）。Web 推論は BF16 計算と FlashAttention を使い、モデルパラメータは FP32 を保持します。CPU 推論は FP32 です。GPU モデル推論には BF16 と FlashAttention の対応が必要で、利用できない場合は明示的にエラーになります。半精度計算では FP32 と確率やサンプリング結果が異なる場合があります。

Web と CLI のモデルプレイヤーは席ごとに prefix KV を保持し、一致する履歴を再利用して変化した末尾を再計算します。`--gpu-memory-gib 16` は全モデル・全席で共有するプロセス予算で、既定値は16GiBです。必要に応じて割り当て、空き VRAM とドライバー用の余裕に合わせて上限を調整し、逼迫時は古いキャッシュから破棄します。GPU の prefill は最大2048 tokenずつ処理し、コンテキスト全体を保持します。CPU は GPU 予算を使用しません。全体計算と増分計算では BF16 の丸めが異なる場合があります。

自前の Qwen3 方策重みは `.pt`／`.pth` を `weights/` に置いてモデル一覧を更新するか、`--weights-root /path/to/weights` で指定します。学習用 `state.pt`、推論用エクスポート、裸の `state_dict` に対応し、run メタデータ・学習データ・指紋の一致を要求しません。テンソルとネットワーク構造の互換性は必要です。裸の重みは現在の v2 入力、8192 token、RoPE theta 1000000 を既定とし、同名の `.json` モデル設定で変更できます。`.venv/bin/python -m mahjong export-weights --checkpoint /path/to/state.pt --output weights/my-policy.pt` で optimizer と復帰状態を除去し、テンソル精度と元ファイルを保持します。

`arena-evaluate` でブラウザーを使わずに四 AI 対局を実行できます。プレイヤーは `weights:<ファイル>`、`checkpoint:<ディレクトリ>`、`actor:<ディレクトリ>`、`llm:<id>`、`mjai:<id>`、`random` に対応します。GPU モデルは Web と同じ BF16／FlashAttention を使い、複数卓の同時並列評価（`--num-tables`、`--max-batch-size`、`--env-workers`）に対応します。`web-play`・`arena-evaluate` ともに `temperature` と `top-p` サンプリング（`0` で貪欲法、既定 `0.7` / `0.9`）および対局後の MJAI 出力（`--export-mjai-dir` または Web `/api/table/mjai`）を設定できます。同一モデルの複数席は重みを共有し、サンプリング RNG は独立します。レポートはモデル別に最終点数、純増減、順位分布、ラス回避率、順位効用、18 項目の打牌スタイル統計、シード群 Bootstrap 信頼区間を集計します。

次のコマンドでは、100 万ステップのモデルを四席に割り当て、CPU 上で貪欲法による自己対戦を一局行います。後の検討に使う MJAI 牌譜も保存します。再実行時は出力先を変えてください。

```bash
model=weights:weights/riichilm-base-1m.pt
.venv/bin/python -m mahjong arena-evaluate \
  --players "$model" "$model" "$model" "$model" \
  --mode single --seeds 42 --device cpu --temperature 0 \
  --export-mjai-dir outputs/demo --output outputs/demo/match.json
```

`weights:`、`checkpoint:`、`actor:`、`llm:`、`mjai:`、`random` を横断評価するには `python -m mahjong bench` を利用できます（`outputs/bench/` のレポートは Web の**ベンチマーク**タブで視覚的に閲覧できます）：

- `bench nanikiru`：用意した何切るデータセット上で厳密な合法分布 Top-1/2/3、NLL、ECE/Brier 較正、誤答エクスポートを算出。
- `bench efficiency`：ルールエンジンによる向聴数・受け入れ枚数評価（最大受け入れ一致率、向聴後退率、受け入れ損失、聴牌逃し率）。何切る・処理済みコーパス・`--source mjai-dir` に対応。
- `bench offline`：互換コーパスの held-out 検証分割または `--mjai-dir` 上での 6 つの戦術シナリオ評価および同一局面 6 軸打ち筋指紋。
- `bench paired`・`bench ladder`：中断再開対応の 4 席入替 1v3 重複対戦比較（シード群 95% Bootstrap CI + 置換検定；正式な強さ主張には失敗 0 で ≥250 組が必要）および 4 人 Plackett-Luce Elo ラダー・18 項目打ち筋指標・局況適応統計。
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

二つの重みを `weights/` に置き、先ほど保存した牌譜で両モデルの判断を一手ずつ比較します。

```bash
.venv/bin/python -m mahjong review \
  --mjai outputs/demo/seed-42-rot-0.jsonl --mode single --device cpu \
  --model weights:weights/riichilm-base-1m.pt --model-label 1M \
  --compare-model weights:weights/riichilm-base-500k.pt --compare-label 500K \
  --output outputs/demo/review
```

`outputs/demo/review/report.html` を開くと比較結果を確認できます。同じディレクトリに `report.json` と `summary.md` も出力されます。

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

## 研究段階と利用範囲

コードには教師あり学習、推論、自己対戦収集、PPO 更新、checkpoint 復帰、ブラウザー対局を含みます。範囲を限定した CPU・AMD BF16 検証はありますが、競技的な強さ、長期学習の品質、すべての GPU での同等動作を保証するものではありません。公開用エクスポートの独立インストール・回帰検証は[ロードマップ](ROADMAP.md)で追跡します。

意思決定と機械学習システムの学習・研究を目的としています。不正行為、対局中のリアルタイム支援、オンラインサービスへの無断接続には使用しないでください。これはプロジェクトの利用意図の表明であり、コードのライセンスは Apache-2.0 のままです。

## 貢献とライセンス

[貢献ガイド](CONTRIBUTING.md)と[ロードマップ](ROADMAP.md)をご覧ください。英語・中国語・日本語を用意しています。不具合報告には非公開牌譜や重みではなく、最小の合成例を使用してください。

コードは [Apache-2.0](../../../LICENSE)、帰属は [NOTICE](../../../NOTICE) を参照。ルールエンジンは [smly/RiichiEnv](https://github.com/smly/RiichiEnv) を基にし、[ライセンス](../../../envs/riichienv/LICENSE)を保持しています。Qwen3 実装は Hugging Face Transformers 経由です。牌画像は [FluffyStuff](https://github.com/FluffyStuff/riichi-mahjong-tiles) によるもので、[CC0 表明](../../../web/src/assets/tiles/LICENSE.md)と[出典](../../../web/src/assets/tiles/SOURCE.md)を保持しています。README のロゴは既存の Web キャラクターを参照して AI で生成しました。データ・モデルの権利はコードのライセンスとは別です。
