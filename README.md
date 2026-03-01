# SumijiReviver-GPT

> 和紙に書かれた墨字（古文書・表具資料等）の「かすれ」と「裏写り」を深層学習で復元する Windows スタンドアローンアプリ

---

## 目次

- [プロジェクト概要](#プロジェクト概要)
- [インストール](#インストール)
- [ディレクトリ構成](#ディレクトリ構成)
- [学習データの準備](#学習データの準備)
- [学習スクリプトの使い方](#学習スクリプトの使い方)
  - [1. 領域抽出モデル（Segmentation）](#1-領域抽出モデルsegmentation)
  - [2. 墨字復元モデル A（SwinIR）](#2-墨字復元モデル-aswinir)
  - [3. 欠損補完モデル B（Diffusion）](#3-欠損補完モデル-bdiffusion)
- [学習 GUI ツールの使い方](#学習-gui-ツールの使い方)
- [推論アプリの使い方](#推論アプリの使い方)
- [設定ファイル](#設定ファイル)

---

## プロジェクト概要

| 出力 | 目的 | 強調点 |
|------|------|--------|
| **出力 A（保守的強調）** | 残存墨の可視化・裏写り抑制・コントラスト改善 | 画素改変を最小化 |
| **出力 B（推定補完）** | 欠損筆画を生成復元の「候補」として提示 | 不確実性マップ・差分表示付き |

---

## インストール

```bash
# 1. リポジトリをクローン
git clone https://github.com/Tolgo13/SUMIJIReviver_GPT.git
cd SUMIJIReviver_GPT

# 2. 仮想環境を作成（推奨）
conda create -n sumijiGPT python=3.11
conda activate sumijiGPT

# 3. 依存ライブラリをインストール
pip install -r requirements.txt

# 4. PyTorch（GPU版）を別途インストール（CUDA 12.x の場合）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## ディレクトリ構成

```
SumijiReviver-GPT/
├── src/
│   ├── app.py               ← 推論アプリのエントリーポイント
│   ├── train_app.py         ← 学習 GUI のエントリーポイント
│   ├── data/
│   │   ├── dataset.py       ← PyTorch Dataset / DataLoader
│   │   └── synthetic.py     ← 合成劣化データ生成
│   ├── models/              ← 各モデル定義
│   └── gui/
│       ├── train_window.py  ← 学習 GUI メインウィンドウ
│       └── utils/
│           └── process_runner.py ← 非同期プロセス実行
├── scripts/
│   ├── train_segmentation.py   ← 領域抽出モデル学習
│   ├── train_restore_a.py      ← 復元 A モデル学習
│   └── train_restore_b.py      ← 復元 B モデル学習
├── configs/
│   └── default.yaml         ← デフォルト設定
├── data/
│   └── train/               ← 学習データ（下記参照）
├── weights/                 ← 学習済み重みの保存先
├── docs/                    ← 開発ドキュメント
└── requirements.txt
```

---

## 学習データの準備

3つの学習スクリプト共通のデータセット構成です。

### フォルダ構成

```
data/
└── train/
    ├── clean/       ← 劣化のない参照画像（PNG / TIFF 推奨）
    ├── verso/       ← 裏面スキャン画像（裏写り生成に使用）
    ├── train/       ← DataLoader が split="train" で参照
    └── val/         ← DataLoader が split="val" で参照
```

> `train/` と `val/` の中には、さらに `clean/`・`verso/` などのサブディレクトリが必要です（`src/data/dataset.py` の `create_dataloader` の実装に依存）。

### 画像仕様

| 項目 | 推奨仕様 |
|------|----------|
| 形式 | PNG / TIFF（非可逆圧縮は避ける） |
| 解像度 | 400 DPI 以上 |
| チャンネル | RGB（3ch） |
| ビット深度 | 8bit または 16bit |

### 合成劣化データの自動生成

実画像ペアが少ない場合、`src/data/synthetic.py` で合成劣化を自動生成できます。

```bash
python -c "from src.data.synthetic import generate_dataset; generate_dataset('data/train')"
```

---

### 必要データ量の目安

> **注意**: 以下はパッチサイズ 512 px・GPU 学習を前提とした実用的な目安です。実データが少ない場合は合成劣化で補うことを強く推奨します。

#### モデル別の推奨データ量

| モデル | 実スキャン画像（clean/verso ペア） | 実効パッチ数（512 px） | 文字数の目安 | 最低ライン |
|--------|-----------------------------------|-----------------------|-------------|-----------|
| **Segmentation** | **50〜100 枚以上** | 5,000〜20,000 | 約 3,000〜10,000 文字分 | 20〜30 枚（合成ありなら可） |
| **復元 A (SwinIR)** | **100〜300 枚以上** | 10,000〜50,000 | 約 10,000 文字分以上 | 50 枚（合成ありなら可） |
| **復元 B (Diffusion)** | **200〜500 枚以上** | 20,000〜100,000 | 約 20,000 文字分以上 | 100 枚（合成多用で可） |

> - 1 枚の古文書スキャン（A4・400 DPI ≈ 4,680 × 6,600 px）からは約 50〜150 パッチが抽出できます。
> - 「文字数」は目安であり、**文字密度・書体・劣化度の多様性**のほうが枚数よりも重要です。

#### データ量が不足する場合

実画像が少ない段階でも以下のアプローチで品質を確保できます。

1. **合成劣化データで補う（強く推奨）**
   - `src/data/synthetic.py` が自動生成するかすれ・裏写り・染み等の合成劣化を大量に活用する
   - 実データ 20〜50 枚 ＋ 合成 10,000 パッチ以上で最低限の学習が可能

2. **データ拡張（albumentations）**
   - 回転・反転・色調変換・ノイズ付加などで実効データ量を 5〜10 倍に増やす

3. **転移学習**
   - SwinIR は ImageNet 事前学習済みウェイトから Fine-tuning することで実データ 50 枚以下でも動作可能
   - Diffusion は安定学習に一定量を要するため、合成データを先に学習させてから実データで微調整する

4. **段階的な品質向上**
   - まず少量データで動作確認 → データを増やしながら再学習 → 評価指標（PSNR / SSIM / IoU）で収束を確認

---

## 学習スクリプトの使い方

**前提**: プロジェクトルートから実行すること。

---

### 1. 領域抽出モデル（Segmentation）

`MultiTaskSegNet` を学習します。墨字・裏写り・欠損のマスクを同時出力するマルチタスクモデルです。

```bash
python scripts/train_segmentation.py \
    --data_dir   data/train \
    --output_dir weights/segmentation \
    --epochs     300 \
    --batch_size 8 \
    --lr         1e-4 \
    --base_filters 64 \
    --patch_size 512 \
    --val_interval  10 \
    --save_interval 50
```

| 引数 | デフォルト | 説明 |
|------|-----------|------|
| `--data_dir` | `data/train` | 学習データルート |
| `--output_dir` | `weights/segmentation` | 重みの保存先 |
| `--epochs` | `300` | 学習エポック数 |
| `--batch_size` | `8` | バッチサイズ |
| `--lr` | `1e-4` | 初期学習率 |
| `--base_filters` | `64` | U-Net 基底フィルタ数 |
| `--patch_size` | `512` | 学習パッチサイズ (px) |
| `--val_interval` | `10` | 検証を行うエポック間隔 |
| `--save_interval` | `50` | チェックポイント保存間隔 |
| `--resume` | `None` | 再開する `.pth` ファイルのパス |

**出力ファイル**:
- `weights/segmentation/best_multitask_seg.pth` — 最良検証損失時のモデル
- `weights/segmentation/seg_epoch{N:04d}.pth` — 定期チェックポイント

---

### 2. 墨字復元モデル A（SwinIR）

`SwinIRRestore` を学習します。裏写り抑制・コントラスト改善を行う保守的復元モデルです。

```bash
python scripts/train_restore_a.py \
    --data_dir   data/train \
    --output_dir weights/restore_a \
    --epochs     500 \
    --batch_size 4 \
    --lr         2e-4 \
    --embed_dim  180 \
    --patch_size 512 \
    --val_interval  10 \
    --save_interval 50
```

| 引数 | デフォルト | 説明 |
|------|-----------|------|
| `--data_dir` | `data/train` | 学習データルート |
| `--output_dir` | `weights/restore_a` | 重みの保存先 |
| `--epochs` | `500` | 学習エポック数 |
| `--batch_size` | `4` | バッチサイズ |
| `--lr` | `2e-4` | 初期学習率 |
| `--embed_dim` | `180` | SwinIR 埋め込み次元数 |
| `--patch_size` | `512` | 学習パッチサイズ (px) |
| `--val_interval` | `10` | 検証を行うエポック間隔 |
| `--save_interval` | `50` | チェックポイント保存間隔 |
| `--resume` | `None` | 再開する `.pth` ファイルのパス |
| `--seg_weights` | `None` | 事前学習済み Seg 重み（マスク生成用） |

**出力ファイル**:
- `weights/restore_a/best_restore_a.pth`
- `weights/restore_a/restore_a_epoch{N:04d}.pth`

---

### 3. 欠損補完モデル B（Diffusion）

`ConditionalDiffusionRestore` を学習します。欠損筆画を確率的に補完する生成モデルです。

```bash
python scripts/train_restore_b.py \
    --data_dir      data/train \
    --output_dir    weights/restore_b \
    --epochs        300 \
    --batch_size    4 \
    --lr            1e-4 \
    --model_channels  128 \
    --diffusion_steps 1000 \
    --inference_steps 50 \
    --patch_size    512 \
    --val_interval  10 \
    --save_interval 50
```

| 引数 | デフォルト | 説明 |
|------|-----------|------|
| `--data_dir` | `data/train` | 学習データルート |
| `--output_dir` | `weights/restore_b` | 重みの保存先 |
| `--epochs` | `300` | 学習エポック数 |
| `--batch_size` | `4` | バッチサイズ |
| `--lr` | `1e-4` | 初期学習率 |
| `--model_channels` | `128` | U-Net チャンネル数 |
| `--diffusion_steps` | `1000` | 学習時の拡散ステップ数 |
| `--inference_steps` | `50` | 推論時のサンプリングステップ数 |
| `--patch_size` | `512` | 学習パッチサイズ (px) |
| `--val_interval` | `10` | 検証を行うエポック間隔 |
| `--save_interval` | `50` | チェックポイント保存間隔 |
| `--resume` | `None` | 再開する `.pth` ファイルのパス |

**出力ファイル**:
- `weights/restore_b/best_restore_b.pth`
- `weights/restore_b/restore_b_epoch{N:04d}.pth`

---

## 学習 GUI ツールの使い方

コマンドラインの代わりに、GUI 上でパラメータを設定して学習スクリプトを実行できます。

```bash
python src/train_app.py
```

### 基本操作

1. **タブを選択** — 「領域抽出 (Seg)」「墨字復元 A」「欠損補完 B」から対象モデルを選択
2. **パラメータを設定** — データディレクトリ、エポック数、バッチサイズなどを入力（`…` ボタンでフォルダ選択ダイアログが開く）
3. **学習開始** — 「▶ 学習開始」ボタンをクリック。別プロセスで学習スクリプトが起動する
4. **ログ確認** — 画面下部の「実行ログ」エリアに標準出力がリアルタイムで表示される
5. **停止** — 「■ 停止」ボタンでプロセスを強制終了できる

> **注意**: 学習中にタブを切り替えても、ログ表示は継続されます。複数モデルの同時学習はできません。

---

## 推論アプリの使い方

```bash
python src/app.py
```

GUI から画像ファイルを読み込み、学習済みモデルを使って復元処理を行います。

---

## 設定ファイル

`configs/default.yaml` でデフォルト挙動を変更できます。

```yaml
input:
  default_dpi: 400
  patch_size: 512
  overlap: 64

segmentation:
  model: "unet"
  threshold: 0.5

restoration_a:
  model: "swinir"
  use_gpu: true

restoration_b:
  model: "diffusion"
  num_candidates: 3
  use_gpu: true
```

---

## 開発・学習フロー

```
Phase 1: データ準備
  → data/train/ に clean/ と verso/ を配置

Phase 2: Segmentation 学習
  → scripts/train_segmentation.py を実行
  → weights/segmentation/best_multitask_seg.pth を取得

Phase 3: 復元 A 学習
  → scripts/train_restore_a.py --seg_weights weights/segmentation/best_multitask_seg.pth

Phase 4: 復元 B 学習
  → scripts/train_restore_b.py を実行

Phase 5: 推論アプリで確認
  → python src/app.py
```
