# Agent 2：ROI検出・セグメンテーション担当

## 役割

文字領域（ROI）の検出と、前景（残存墨）／裏写り／紙地の分離マスク推定を担当する。
後段の復元モデル（Agent 3, 4）に「どこを処理すべきか」の情報を提供する中枢的な役割。

---

## 担当ファイル

```
src/models/
├── roi_unet.py          （ROI検出用 U-Net）
├── multitask_seg.py     （マルチタスクセグメンテーション CNN）
└── seg_losses.py        （セグメンテーション用損失関数群）

scripts/
├── train_segmentation.py   （学習スクリプト）
└── eval_segmentation.py    （評価スクリプト）
```

---

## 実装仕様

### 1. roi_unet.py — ROI検出用 U-Net

```python
class ROIUNet(nn.Module):
    """行ブロック単位で文字領域を検出する U-Net モデル。

    U-Net はエンコーダ（収縮パス）とデコーダ（拡張パス）を
    スキップ接続で結んだ構造で、画像の「どこに何があるか」を
    ピクセル単位で推定するセグメンテーションに適している。

    本モデルは文書画像から「文字が書かれている行ブロック領域」を
    検出し、後段の復元モデルが処理すべき範囲を限定する。
    これにより推論の高速化と、文字以外の領域を改変するリスクの低減を図る。

    入力: RGB画像パッチ (B, 3, 512, 512)
    出力: ROIマスク (B, 1, 512, 512) — 値は0〜1の確率

    Architecture:
        Encoder: 4段の畳み込みブロック（各段で解像度が半分になる）
                 conv(3x3) → BatchNorm → ReLU → conv(3x3) → BatchNorm → ReLU → MaxPool(2x2)
        Bottleneck: 最深部の畳み込みブロック
        Decoder: 4段のアップサンプル＋スキップ接続
                 UpConv(2x2) → concat(skip) → conv(3x3) → BN → ReLU → conv(3x3) → BN → ReLU
        出力層: conv(1x1) → Sigmoid
    """

    def __init__(self, in_channels: int = 3, base_filters: int = 64):
        """
        Args:
            in_channels: 入力チャンネル数。RGB=3、グレースケール=1。
            base_filters: 最初の畳み込み層のフィルタ数。
                          段が深くなるごとに2倍（64→128→256→512）。
        """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """順伝播。

        Args:
            x: 入力パッチ。shape=(B, in_channels, 512, 512), range=[0,1]。

        Returns:
            ROIマスク。shape=(B, 1, 512, 512), range=[0,1]。
            0.5以上が「文字領域あり」と判定される。
        """
```

### 2. multitask_seg.py — マルチタスクセグメンテーション

```python
class MultiTaskSegNet(nn.Module):
    """前景・裏写り・欠損度・紙地を同時推定するマルチタスクCNN。

    ROI内のピクセルを以下の4つに分類・推定する：
    1. 残存墨マスク (ink_mask): 表面の墨が残っている確率
    2. 裏写りマスク (showthrough_mask): 裏面の墨が透けている確率
    3. 欠損度マップ (damage_map): 筆画が欠損・かすれている度合い
    4. 紙地推定 (background): 墨・裏写りを除去した背景

    裏写り除去研究では、前景と裏写りの強度（濃さ）が近いことが
    識別の最大の難点とされる。本モデルではマルチタスク学習により
    「墨」と「裏写り」の微妙な差異を区別する特徴を獲得する。

    構造はU-Netベースで、デコーダの末端が4つのヘッドに分岐する。
    共有エンコーダで画像特徴を抽出し、各ヘッドがタスク固有の
    出力を生成する。

    入力: RGB画像パッチ (B, 3, 512, 512)
    出力: SegmentationResult（4つのテンソルをまとめたデータクラス）
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_filters: int = 64,
        use_attention: bool = True
    ):
        """
        Args:
            in_channels: 入力チャンネル数。
            base_filters: 基底フィルタ数。
            use_attention: Attention Gate を使用するか。
                           Trueにすると、スキップ接続で「重要な領域」に
                           注意を集中させ、細かい筆画の検出精度が向上する。
        """

    def forward(self, x: torch.Tensor) -> "SegmentationResult":
        """順伝播。4つのマスク・マップを同時に出力する。

        Args:
            x: 入力パッチ。shape=(B, 3, 512, 512), range=[0,1]。

        Returns:
            SegmentationResult:
                ink_mask: (B, 1, 512, 512) 残存墨確率
                showthrough_mask: (B, 1, 512, 512) 裏写り確率
                damage_map: (B, 1, 512, 512) 欠損度
                background: (B, 3, 512, 512) 紙地推定
        """
```

### 3. seg_losses.py — 損失関数群

```python
class SegmentationLoss(nn.Module):
    """セグメンテーション用の複合損失関数。

    以下の3つの損失を組み合わせる：

    1. Dice損失 (DiceLoss):
       予測マスクと正解マスクの重なり具合を測る。
       IoU（Intersection over Union）に似た指標で、
       クラス不均衡（墨の領域は画像の一部だけ）に強い。

    2. BCE損失 (Binary Cross Entropy) または Focal損失:
       各ピクセルが「墨か否か」の二値分類の精度を測る。
       Focalは「簡単なピクセル」の損失を下げ、
       「難しいピクセル（境界付近等）」に集中する。

    3. 境界損失 (BoundaryLoss):
       筆画の輪郭部分の精度を重視する損失。
       文字の細い線（ハネ・ハライ等）の検出に寄与する。

    Args:
        dice_weight: Dice損失の重み（デフォルト: 1.0）
        bce_weight: BCE損失の重み（デフォルト: 1.0）
        boundary_weight: 境界損失の重み（デフォルト: 0.5）
        use_focal: TrueならBCEの代わりにFocal損失を使用
    """

def dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Dice損失を計算する。

    Dice係数 = 2 * |A ∩ B| / (|A| + |B|)
    Dice損失 = 1 - Dice係数

    値が0に近いほど予測と正解が一致していることを意味する。

    Args:
        pred: 予測マスク。shape=(B, 1, H, W), range=[0,1]。
        target: 正解マスク。shape=(B, 1, H, W), values={0, 1}。

    Returns:
        スカラーのDice損失値。
    """
```

---

## 学習戦略

### データ

| データソース | 用途 | 備考 |
|---|---|---|
| Agent 1 の合成劣化データ | 主要学習データ | 裏写り混合比を0.1〜0.8で変化 |
| 実資料＋少量ラベル | 微調整・検証 | 専門家によるピクセルアノテーション |
| 日本古典籍データセット | 事前学習の補助 | 字形の構造特徴を獲得 |

### 学習ハイパーパラメータ（初期値）

```yaml
segmentation:
  optimizer: AdamW
  learning_rate: 1.0e-4
  weight_decay: 1.0e-4
  scheduler: CosineAnnealingLR
  epochs: 300
  batch_size: 8
  patch_size: 512
  loss:
    dice_weight: 1.0
    focal_weight: 1.0
    boundary_weight: 0.5
```

---

## 出力仕様

このAgentの出力は `SegmentationResult` dataclass に厳密に従う。
Agent 0 が定義した `src/utils/types.py` をimportして使用すること。

```python
# 推論時の使用例
from src.utils.types import SegmentationResult

model = MultiTaskSegNet()
result: SegmentationResult = model(image_patch)

# Agent 3 (復元A) への受け渡し
restore_a_model(image_patch, result.ink_mask, result.showthrough_mask)

# Agent 4 (復元B) への受け渡し
restore_b_model(image_patch, result.damage_map, result.ink_mask)
```

---

## 品質基準

- 合成データでの墨マスク IoU ≧ 0.80
- 合成データでの裏写りマスク IoU ≧ 0.70
- **前景の細線（ハネ・ハライ）を裏写りと誤分類する率 < 5%**（最重要）
- 推論速度：512×512パッチあたり < 100ms（GPU）

---

## 他Agentとの関係

- **Agent 0 から受け取る**：型定義（SegmentationResult）
- **Agent 1 から受け取る**：合成学習データ、DataLoader
- **Agent 3 に提供する**：ink_mask, showthrough_mask（復元Aの入力補助）
- **Agent 4 に提供する**：damage_map, ink_mask（復元Bのinpaintingマスク）
- **Agent 6 に提供する**：セグメンテーション精度の数値
