# Agent 3：復元A（保守的強調）担当

## 役割

入力画像に忠実な画像復元を担当する。裏写り抑制・コントラスト改善・かすれ補正を行うが、
**筆画を新たに生成しない**ことが絶対原則。「見えやすくする」ことだけが目的。

PDF設計での位置付け：**最優先モデル**（学術利用ではこの出力のみを「閲覧補助画像」として扱える）。

---

## 絶対原則

> ⚠️ **このAgentが生成する出力は「改変最小」が最優先要件である。**
>
> - 存在しない筆画を追加してはならない
> - 紙地のテクスチャを不自然に変えてはならない
> - 裏写り除去で前景の細線を消してはならない
> - 出力は常に元画像との差分レイヤを同時生成する

---

## 担当ファイル

```
src/models/
├── restore_a.py          （復元Aモデル本体：SwinIR / Uformer）
└── restore_a_losses.py   （復元A用損失関数群）

src/postprocess/
├── blend.py              （筆致保持合成）
└── diff_layer.py         （差分レイヤ生成）

scripts/
├── train_restore_a.py    （学習スクリプト）
└── eval_restore_a.py     （評価スクリプト）
```

---

## 実装仕様

### 1. restore_a.py — 復元Aモデル

```python
class SwinIRRestore(nn.Module):
    """SwinIR ベースの保守的画像復元モデル。

    SwinIR は Swin Transformer を画像復元に応用したモデルで、
    超解像・デノイズ・圧縮アーティファクト除去で強い性能を持つ。
    GANベースのモデルと異なり、学習が安定しやすく、
    「入力から大きく逸脱しない」復元が得やすいのが最大の利点。

    Swin Transformer の特徴：
    - 画像をウィンドウ（小領域）に分割して注意機構を適用
    - シフトウィンドウでウィンドウ間の情報交換を行う
    - これにより長距離の依存関係（筆画の連続性など）を効率的に捕捉

    本モデルでは、Agent 2 のセグメンテーション結果を条件入力として受け取り、
    「裏写り成分を抑制」「かすれた墨のコントラストを強調」を行う。

    入力:
        image: 元画像パッチ (B, 3, 512, 512)
        ink_mask: 残存墨マスク (B, 1, 512, 512) — Agent 2 から
        showthrough_mask: 裏写りマスク (B, 1, 512, 512) — Agent 2 から

    出力:
        RestorationResultA（restored + diff_layer）
    """

    def __init__(
        self,
        in_channels: int = 5,   # RGB(3) + ink_mask(1) + showthrough_mask(1)
        embed_dim: int = 180,
        depths: list[int] = [6, 6, 6, 6, 6, 6],
        num_heads: list[int] = [6, 6, 6, 6, 6, 6],
        window_size: int = 8
    ):
        """
        Args:
            in_channels: 入力チャンネル数。
                         画像RGB(3) + 墨マスク(1) + 裏写りマスク(1) = 5。
            embed_dim: Transformer内部の特徴次元数。
                       大きいほど表現力が高いが計算コストも増える。
            depths: 各Swin Transformer Blockの層数のリスト。
                    [6,6,6,6,6,6] は6ブロック×各6層。
            num_heads: 各ブロックの注意ヘッド数。
                       マルチヘッド注意により異なる種類の特徴を同時に捕捉。
            window_size: ウィンドウのサイズ（ピクセル単位）。
                         8は8×8ピクセルの局所ウィンドウを意味する。
        """

    def forward(
        self,
        image: torch.Tensor,
        ink_mask: torch.Tensor,
        showthrough_mask: torch.Tensor
    ) -> "RestorationResultA":
        """順伝播。復元画像と差分レイヤを出力する。

        処理の流れ：
        1. image, ink_mask, showthrough_mask をチャンネル方向に結合 → (B, 5, H, W)
        2. Swin Transformer で特徴抽出・復元
        3. 残差学習：出力 = 入力 + 予測された残差（変化分のみ学習する）
        4. 差分レイヤ = 出力 - 入力 （改変箇所の可視化用）

        Args:
            image: 元画像パッチ。shape=(B, 3, 512, 512), range=[0,1]。
            ink_mask: 残存墨マスク。shape=(B, 1, 512, 512)。
            showthrough_mask: 裏写りマスク。shape=(B, 1, 512, 512)。

        Returns:
            RestorationResultA:
                restored: 復元画像 (B, 3, 512, 512)
                diff_layer: 差分 (B, 3, 512, 512) — 正値=明るくした、負値=暗くした
        """
```

### 2. restore_a_losses.py — 損失関数

```python
class RestorationALoss(nn.Module):
    """復元Aの複合損失関数。

    3つの損失を組み合わせて、「見た目の改善」と「改変の抑制」を
    バランスさせる：

    1. L1損失（またはCharbonnier損失）:
       ピクセル単位の差の絶対値の平均。
       「復元画像がGround Truthにどれだけ近いか」を直接測る。
       Charbonnierは L1 を微分可能にした滑らかな変種。

    2. SSIM損失:
       構造類似性（Structural Similarity）を測る指標。
       人間の視覚に近い評価で、「構造・コントラスト・輝度」の
       3要素を組み合わせる。値が1に近いほど元画像と似ている。
       SSIM損失 = 1 - SSIM値。

    3. テクスチャ抑制正則化:
       紙地テクスチャの不自然な変化を抑えるための正則化項。
       背景領域（紙地）のピクセル変化量にペナルティをかける。
       → 裏写り除去で紙の風合いが消えてしまうことを防ぐ。
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        texture_weight: float = 0.1
    ):
        """
        Args:
            l1_weight: L1損失の重み。
            ssim_weight: SSIM損失の重み。
            texture_weight: テクスチャ抑制の重み。
                            大きくするほど紙地の保存を優先する。
        """
```

### 3. blend.py — 筆致保持合成

```python
def stroke_preserving_blend(
    original: torch.Tensor,
    restored: torch.Tensor,
    ink_mask: torch.Tensor,
    blend_alpha: float = 0.7
) -> torch.Tensor:
    """復元結果を筆致を保持しつつ元画像と合成する。

    復元モデルの出力をそのまま使うのではなく、
    元画像の高周波成分（筆の質感・繊維の模様）を混ぜることで
    「筆致を損なわない」復元結果を作る。

    合成式：
        output = restored * blend_alpha + original * (1 - blend_alpha)
    ただし墨領域（ink_mask > 0.5）では元画像の高周波成分を追加保存する。

    Args:
        original: 元画像。shape=(B, 3, H, W)。
        restored: 復元画像。shape=(B, 3, H, W)。
        ink_mask: 残存墨マスク。shape=(B, 1, H, W)。
        blend_alpha: 復元結果の混合比率。
                     1.0=復元結果のみ、0.0=元画像のみ。

    Returns:
        合成画像。shape=(B, 3, H, W)。
    """
```

---

## 学習戦略

### 3段階のドメイン適応

```
Stage 1: 一般画像復元で事前学習
  ├── データ: ImageNet or DIV2K（一般的な自然画像）
  ├── タスク: デノイズ・超解像
  └── 目的: 画像の構造特徴を獲得

Stage 2: 文書画像復元に適応
  ├── データ: 文書画像データセット（DocRes等）
  ├── タスク: 裏写り除去・コントラスト改善
  └── 目的: 文書特有のパターン（文字・背景の区別）を学習

Stage 3: 和紙墨字に微調整
  ├── データ: Agent 1 の合成劣化データ + 実資料（少量）
  ├── タスク: 墨かすれ補正 + 裏写り抑制
  └── 目的: 和紙の紙地テクスチャ・墨の滲みに特化
```

### ハイパーパラメータ（初期値）

```yaml
restoration_a:
  optimizer: AdamW
  learning_rate: 2.0e-4
  weight_decay: 1.0e-4
  scheduler: CosineAnnealingWarmRestarts
  epochs: 500
  batch_size: 4          # SwinIRはメモリを多く使うため小さめ
  patch_size: 512
  loss:
    l1_weight: 1.0
    ssim_weight: 0.5
    texture_weight: 0.1
```

---

## 軽量化（CPU推論対応）

Windows スタンドアローンではGPU非搭載PCもターゲットとなるため、
以下の軽量化をAgent 7 と連携して実施する：

- **動的量子化** (torch.quantization): float32 → int8 で推論速度を向上
- **知識蒸留**: 大きなSwinIRから小さなU-Net系モデルに知識を転写
- **ONNX変換**: PyTorchモデルをONNX形式に変換し、ONNX Runtimeで推論

---

## 品質基準

- 合成データでの PSNR ≧ 30dB
- 合成データでの SSIM ≧ 0.90
- **差分レイヤの非ゼロ領域が、裏写り領域＋かすれ領域の外に漏れない**（最重要）
- 推論速度：512×512パッチあたり < 500ms（GPU）、< 5s（CPU量子化後）

---

## 他Agentとの関係

- **Agent 0 から受け取る**：型定義（RestorationResultA）、モデル選定結果
- **Agent 1 から受け取る**：合成学習データ、前処理済みパッチ
- **Agent 2 から受け取る**：ink_mask, showthrough_mask
- **Agent 5 に提供する**：復元A画像、差分レイヤ
- **Agent 6 に提供する**：PSNR/SSIM等の数値、復元画像
- **Agent 7 に提供する**：軽量化済みモデルファイル
