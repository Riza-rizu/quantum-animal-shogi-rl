# Quantum Animal Shogi RL（量子どうぶつしょうぎ 強化学習AI）

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-MLP-FF6F00?logo=tensorflow&logoColor=white)
![Self-Play RL](https://img.shields.io/badge/Method-Self--Play%20RL-23373B)

> **インタラクティブ盤面ビューア（関連リポジトリ / ブラウザ動作）**：
> ルールや波束収縮の挙動はブラウザ上でそのまま試せます → [quantum-shogi-viewer](https://github.com/Riza-rizu/quantum-shogi-viewer) / [Live Demo (GitHub Pages)](https://riza-rizu.github.io/quantum-shogi-viewer/)

---

## 概要（Overview）

**量子どうぶつしょうぎ**は、$3 \times 4$ 盤面の簡易将棋「どうぶつしょうぎ」に量子力学の**重ね合わせ（Superposition）**・**波束収縮（State Collapse）**・**量子的もつれ（Entanglement）**を導入したボードゲームです。

開始時はすべての駒が等しい可能性（4駒の順列 $4! = 24$ 通りの重ね合わせ）を持つため、通常のボードゲームのような静的な駒価値や定石が通用しません。

本リポジトリでは、量子どうぶつしょうぎの**ルールエンジン・状態表現・世代更新型セルフプレイ強化学習パイプライン**を Python / TensorFlow でゼロから実装しました。事前のドメイン知識を与えずに 12 世代（計 1,200 万局）の自己対戦を実行し、評価精度の向上と量子ゲーム特有の戦術獲得を実現しています。

---

## システム全体像・主な設計の工夫（Architecture & Design）

ランダム初期化モデル（Gen 0）から開始し、1 世代あたり **100 万局の自己対戦** を収集して次世代モデルを学習するサイクルを **12 世代** 回すパイプラインを構築しました。

<p align="center">
  <img src="assets/rl_pipeline_flow.png" alt="強化学習パイプライン全体像" width="90%">
</p>

### 実装上のポイント

1. **決定論的制約充足による量子ルールエンジン（`src/board.py`, `src/engine.py`）**
   * 乱数抽選を使わず、各陣営 4 駒の生存順列集合（最大 24 通り）を直接追跡する Belief State 方式を採用。
   * 移動ベクトルと矛盾する順列を逐次除外することで、波束収縮・量子的もつれ・公式トライ／キャッチ判定を高速かつ整合的に実装。
2. **量子的もつれを明示する 187 次元状態表現と MLP（`src/board.py`, `src/train.py`）**
   * 盤面の駒種存在確率（132次元）・持ち駒期待枚数（6次元）・手番（1次元）に加え、両陣営の**残存順列ビットベクトル（$24 \times 2 = 48$ 次元）**を結合した **187 次元ベクトル**を入力。
   * MLP（`187 → 512 (ReLU) → 256 (ReLU) → 1 (tanh)`、パラメータ数 227,841）で先手目線の局面評価値 $V(\mathbf{x}_i) \in (-1, +1)$ を MSE 損失で学習。

<p align="center">
  <img src="assets/mlp_structure.png" alt="MLPモデル構造" width="75%">
</p>

3. **幾何減衰型ペナルティによる千日手防止（`src/player.py`）**
   * 対局中の同一局面出現回数 $k$ に応じて評価値を $-1.0$ へ漸近させるペナルティ $V_{\text{pen}} = -1.0 + (V_0 + 1.0)\gamma^k\ (\gamma = 0.6)$ を導入。下限が $-1.0$ に保証されるため、即死自滅を防ぎつつループを打開（詳細：[docs/repetition_penalty.md](docs/repetition_penalty.md)）。
4. **評価値混合と低頻度ノイズ局面の剪定（`src/make_dataset.py`）**
   * 過去世代データの重みを毎世代 $\lambda = 0.80$ で減衰させて加重平均し、古い世代のバイアスを抑制。
   * Gen 6 以降、累積訪問重み $N_t < 0.70$ の低頻度ノイズ局面を除外して高品質局面のみを全件学習する設計を導入。

---

## クイックスタート（Quick Start）

### 1. 環境構築
```bash
pip install -r requirements.txt
```

### 2. ルールエンジンの自動テスト実行
```bash
python tests/test_quantum.py
```
初期 24 順列の生成、移動による波束収縮・もつれ、捕獲時のライオン否定、187 次元ベクトル化、公式トライ／キャッチ判定など**全 6 項目のユニットテスト**を実行・検証します。

### 3. 自己対戦・強化学習サイクルの実行（小規模デモ）
```bash
# 初期モデル (Gen 0) の作成から 3 世代分の自己対戦 → 学習 → 評価を自動実行
python src/run_loop.py --start_gen 0 --num_gens 3 --games_per_gen 200 --epochs 6
```

---

## 学習結果・ベンチマーク（Benchmarks）

### 1. 世代更新による評価精度（$R^2$・MSE）の推移
事前知識なしの自己対戦により、Gen 1 → Gen 12 にかけて決定係数 $R^2$ は `0.203 → 0.697`（約 3.4 倍）へ向上し、平均二乗誤差 MSE は `0.268 → 0.102` へ低下しました。

<p align="center">
  <img src="assets/r2_mse_progression.png" alt="R2とMSEの世代推移" width="65%">
</p>

### 2. 改良手法の定量比較（同世代 Gen 6・各 1,000 局直接対決）
先後 500 局交代（Depth 0、$\beta = 10.0$）の対戦および同一学習ログ条件で、各設計変更の効果を計測しました。

| 比較項目 | 対戦カード（同世代 Gen 6・各 1,000 局） | 勝率 | $R^2$ 変化 |
| :--- | :--- | :---: | :---: |
| **ノイズ剪定＋全件学習の効果** | **剪定あり Gen 6** vs 剪定なし Gen 6 *(同一対局ログ)* | **73.4%** *(734勝 266敗)* | `0.479 → 0.576` |
| **187 次元拡張（＋剪定）の効果** | **187次元 Gen 6** vs 139次元ベースライン Gen 6 | **66.6%** *(666勝 334敗)* | `0.500 → 0.576` |

### 3. 量子特有戦術（5手速攻）の獲得と防御対応
学習済みモデルの棋譜を分析したところ、**持ち駒を盤上に打って動かすことで相手側の順列を収束させ、5手目で相手ライオンを確定・捕獲する量子特有の速攻戦術**を AI が自律的に獲得しました。さらに後続世代では、その仕掛けに対する的確な防御手筋まで獲得しています。

* **速攻戦術の獲得（Gen 0 → Gen 5）**：Gen 0 では 10 手以内決着の `0.34%` だった 5 手速攻が、Gen 4〜5 では **22,887〜32,022 局 / 100 万局（10 手以内決着の最大 23.3%）** へ増加。
* **防御手筋の獲得（Gen 6 → Gen 11）**：3 手目仕掛けに対する後手 4 手目の評価値を比較すると、Gen 11 では即死悪手への評価が大きく下がり、防御手の選択率が大幅に向上しました。

| 後手 4 手目の対応（全 4 パターン平均） | **Gen 5** *(評価値 / 選択率)* | **Gen 11** *(評価値 / 選択率)* |
| :--- | :---: | :---: |
| ① `(1,1)` で先手の打ち駒を捕獲（最善） | `-0.186` *(36.1%)* | **`-0.023`** *(**74.4%**)* |
| ② `(1,1)` を元の角へ戻す（安全退避） | `-0.295` *(12.0%)* | `-0.174` *(16.9%)* |
| ③ `(1,1)` を動かさず即死する悪手群（計 28 手平均） | `-0.401` *(**33.2%**)* | **`-0.789`** *(**1.9%**)* |

---

## ディレクトリ構成（Directory Structure）

```text
quantum-animal-shogi-rl/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/                          # README 用図表
│   ├── rl_pipeline_flow.png
│   ├── mlp_structure.png
│   └── r2_mse_progression.png
├── docs/                            # 詳細仕様ドキュメント
│   ├── specification.md             # ルール・状態表現・学習仕様書
│   └── repetition_penalty.md        # 千日手防止ペナルティ設計仕様書
├── src/                             # コア実装
│   ├── constants.py                 # 定数・24順列定義・移動ベクトルマップ
│   ├── board.py                     # QuantumBoard（順列追跡・187次元ベクトル化・状態ハッシュ）
│   ├── engine.py                    # GameEngine（合法手生成・波束収縮・キャッチ/公式トライ判定）
│   ├── player.py                    # ModelPlayer（Depth 0/2 推論・ペナルティ・Softmax選択）
│   ├── train.py                     # MLP モデル生成・学習スクリプト
│   ├── battle.py                    # 対戦・自己対局データ収集スクリプト
│   ├── make_dataset.py              # 対局ログ統合・評価値混合・ノイズ剪定スクリプト
│   └── run_loop.py                  # 世代交代自動実行ループ
└── tests/
    └── test_quantum.py              # 量子ルール・187次元表現・勝敗判定の単体テスト
```

---

## 詳細ドキュメント（Docs）
* [docs/specification.md](docs/specification.md) — 量子どうぶつしょうぎのルール定義・187次元状態表現・学習仕様
* [docs/repetition_penalty.md](docs/repetition_penalty.md) — 幾何減衰型レピティション・ペナルティの設計と性質
