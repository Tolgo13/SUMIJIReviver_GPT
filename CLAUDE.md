# CLAUDE.md — 和紙墨字復元アプリ プロジェクト統括

## プロジェクト概要

和紙に書かれた墨字（古文書・表具資料等）の「かすれ」と「裏写り」を深層学習で復元する
Windowsスタンドアローンアプリを開発する。

### 核心設計思想：二層出力

- **出力A（保守的強調）**：残存墨の可視化・裏写り抑制・コントラスト改善。画素改変を最小化する。
- **出力B（推定補完）**：欠損筆画を生成復元の「候補」として提示。不確実性マップ・差分表示・処理ログを必須化する。

この二層は**UIレベル・出力形式レベル・評価指標レベル**すべてで明確に分離すること。

---

## ディレクトリ構成

```
sumi-restore/
├── CLAUDE.md                    ← このファイル（プロジェクト統括）
├── agents/                      ← 各エージェントの役割定義
│   ├── agent0_orchestrator.md
│   ├── agent1_preprocessing.md
│   ├── agent2_segmentation.md
│   ├── agent3_restoration_a.md
│   ├── agent4_restoration_b.md
│   ├── agent5_gui.md
│   ├── agent6_evaluation.md
│   └── agent7_packaging.md
├── src/
│   ├── preprocess/              ← Agent 1 担当
│   │   ├── __init__.py
│   │   ├── geometric.py         （幾何補正）
│   │   ├── color_norm.py        （色正規化）
│   │   └── patch_manager.py     （パッチ分割・統合）
│   ├── data/                    ← Agent 1 担当
│   │   ├── __init__.py
│   │   ├── synthetic.py         （合成劣化データ生成）
│   │   └── dataset.py           （PyTorch Dataset/DataLoader）
│   ├── models/                  ← Agent 2,3,4 担当
│   │   ├── __init__.py
│   │   ├── roi_unet.py          （ROI検出 U-Net）
│   │   ├── multitask_seg.py     （マルチタスクセグメンテーション）
│   │   ├── restore_a.py         （復元A: Uformer/SwinIR）
│   │   └── restore_b.py         （復元B: Diffusion/GAN）
│   ├── postprocess/             ← Agent 3,4 共同
│   │   ├── __init__.py
│   │   ├── blend.py             （筆致保持合成）
│   │   ├── diff_layer.py        （差分レイヤ生成）
│   │   └── uncertainty.py       （不確実性マップ）
│   ├── evaluation/              ← Agent 6 担当
│   │   ├── __init__.py
│   │   ├── metrics.py           （PSNR/SSIM/IoU/Dice/F1）
│   │   ├── ocr_eval.py          （OCR改善量測定）
│   │   └── audit.py             （監査指標）
│   ├── gui/                     ← Agent 5 担当
│   │   ├── __init__.py
│   │   ├── main_window.py       （メインウィンドウ）
│   │   ├── viewer_panel.py      （画像表示パネル）
│   │   ├── controls.py          （操作パネル）
│   │   └── metadata_panel.py    （メタデータ表示）
│   ├── utils/                   ← 共通ユーティリティ
│   │   ├── __init__.py
│   │   ├── config.py            （設定管理 YAML）
│   │   ├── logger.py            （処理ログ）
│   │   └── metadata.py          （メタデータスキーマ）
│   └── app.py                   ← エントリポイント
├── configs/
│   └── default.yaml             （デフォルト設定）
├── tests/                       ← Agent 6 担当
├── scripts/                     ← 学習・評価スクリプト
├── weights/                     ← 学習済みモデル格納
└── requirements.txt
```

---

## Agent間インターフェース仕様

### 画像データの受け渡し

```python
# 全Agentで統一するテンソル規約
# 内部処理: torch.Tensor, shape=(B, C, H, W), dtype=float32, range=[0.0, 1.0]
# B=バッチ, C=チャンネル(RGB=3, Gray=1), H=高さ, W=幅

# パッチサイズ: 512x512 を基本単位とする（設定で変更可能）
# オーバーラップ: 64px（パッチ境界のアーティファクト防止）
```

### モデル出力の型定義

```python
from dataclasses import dataclass
import torch

@dataclass
class SegmentationResult:
    """Agent 2 → Agent 3,4 へ渡すセグメンテーション結果"""
    ink_mask: torch.Tensor        # 残存墨マスク (B,1,H,W) [0-1]
    showthrough_mask: torch.Tensor # 裏写りマスク (B,1,H,W) [0-1]
    damage_map: torch.Tensor      # 欠損度マップ (B,1,H,W) [0-1]
    background: torch.Tensor      # 紙地推定 (B,3,H,W) [0-1]

@dataclass
class RestorationResultA:
    """Agent 3 の出力"""
    restored: torch.Tensor        # 復元画像 (B,3,H,W)
    diff_layer: torch.Tensor      # 差分レイヤ (B,3,H,W)

@dataclass
class RestorationResultB:
    """Agent 4 の出力"""
    candidates: list[torch.Tensor] # 復元候補（複数） (B,3,H,W) × N
    uncertainty: torch.Tensor      # 不確実性マップ (B,1,H,W) [0-1]
    diff_layer: torch.Tensor       # 差分レイヤ (B,3,H,W)

@dataclass
class ProcessingLog:
    """Agent 7 が管理する処理ログ"""
    model_id: str                  # モデル識別名
    weight_hash: str               # 重みファイルのSHA256
    parameters: dict               # 使用パラメータ
    timestamp: str                 # ISO 8601 形式
    input_hash: str                # 入力画像のSHA256
    pipeline_version: str          # パイプラインバージョン
```

### 設定ファイル構造（configs/default.yaml）

```yaml
input:
  default_dpi: 400
  patch_size: 512
  overlap: 64
  color_mode: "rgb"  # "rgb" or "gray"

segmentation:
  model: "unet"      # "unet" or "attention_unet"
  threshold: 0.5

restoration_a:
  model: "swinir"    # "swinir" or "uformer"
  use_gpu: true

restoration_b:
  model: "diffusion"  # "diffusion" or "pix2pix" or "cyclegan"
  num_candidates: 3
  use_gpu: true

postprocess:
  preserve_stroke: true
  blend_alpha: 0.7

output:
  save_original: true
  save_diff: true
  save_log: true
  metadata_format: "json"
```

---

## 開発フェーズ

```
Phase 1 — 骨格構築（Agent 0 + 1 + 5）
  ├── プロジェクト構造・設定管理の確立
  ├── 前処理パイプライン完成
  └── GUIスケルトン（ダミーモデルで画面遷移確認）

Phase 2 — モデル開発（Agent 2 + 3 + 4）並行
  ├── ROI・セグメンテーション学習
  ├── 復元Aモデル学習・微調整
  └── 復元Bモデル学習・不確実性出力

Phase 3 — 統合・評価（Agent 5 + 6）
  ├── GUI ← モデル統合
  └── 評価パイプライン実行・ベースライン比較

Phase 4 — パッケージング（Agent 7）
  ├── exe化・インストーラ作成
  ├── メタデータ・来歴管理の最終検証
  └── GPU/CPUフォールバックテスト
```

---

## 全Agent共通ルール

1. **筆画を勝手に増やさない**（復元Bでも「候補」扱い）
2. **処理ログは必ず生成する**（モデルID・重みハッシュ・日時・パラメータ）
3. **型ヒント（type hints）を全関数に付与する**
4. **docstringは日本語で記述する**（関数名・効果・引数・戻り値を明記）
5. **テストを書く**（各モジュールに対応するtestファイルを作成）
