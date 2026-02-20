# Agent 4：復元B（推定補完・生成）担当

## 役割

欠損した筆画を生成モデルで補完し、「復元候補」として提示する。
出力は常に**推定であり事実ではない**ことをUI・メタデータで明示する義務がある。

PDF設計での位置付け：「仮説提示」。学術利用では復元Aと必ず併記し、出力Bのみでの使用は推奨しない。

---

## 絶対原則

> ⚠️ **このAgentの出力は「推定候補」であり「復元結果」ではない。**
>
> - 残存墨（ink_mask > 0.5）の領域は**コピー制約**で元画像をそのまま保持する
> - 生成は**欠損推定領域（damage_map > 閾値）に限定**する（inpaintingマスク）
> - 不確実性マップを**必ず同時出力**する
> - 複数候補（例：3案）を生成し、「唯一の正解」を主張しない

---

## 担当ファイル

```
src/models/
├── restore_b.py            （復元Bモデル本体）
├── restore_b_diffusion.py  （条件付きDiffusionモデル）
├── restore_b_cyclegan.py   （CycleGAN実装 ※比較用）
└── restore_b_losses.py     （復元B用損失関数群）

src/postprocess/
└── uncertainty.py           （不確実性マップ生成）

scripts/
├── train_restore_b.py      （学習スクリプト）
└── eval_restore_b.py       （評価スクリプト）
```

---

## 実装仕様

### 1. restore_b_diffusion.py — 条件付きDiffusionモデル

```python
class ConditionalDiffusionRestore(nn.Module):
    """条件付き拡散モデル（DDPM）による欠損筆画補完。

    拡散モデル（Diffusion Model）の仕組み：
    - 「きれいな画像にノイズを段階的に加える過程（拡散過程）」と
      「ノイズから段階的に画像を復元する過程（逆拡散過程）」を学習する
    - GANと異なり学習が安定しやすく、高品質な画像を生成できる
    - 欠点は推論が遅いこと（ノイズ除去を数十〜数百ステップ繰り返すため）

    本モデルでの条件付き生成：
    - 条件1: 元画像（劣化した状態）
    - 条件2: 残存墨マスク（ここは変えてはいけない領域）
    - 条件3: 欠損マップ（ここを補完してほしい領域）
    これらの条件を与えた上で、欠損領域のみを生成する。

    文書強調でcycle-consistent diffusionを用いるDECDM研究の方向性に準拠し、
    ペアデータなしでも学習可能な構成を目指す。

    入力:
        image: 元画像 (B, 3, 512, 512)
        ink_mask: 残存墨マスク (B, 1, 512, 512)
        damage_map: 欠損度マップ (B, 1, 512, 512)

    出力:
        RestorationResultB（candidates + uncertainty + diff_layer）
    """

    def __init__(
        self,
        in_channels: int = 7,      # RGB(3) + ink(1) + damage(1) + noisy(2相当)
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions: list[int] = [16, 8],
        diffusion_steps: int = 1000,
        inference_steps: int = 50   # DDIM高速サンプリング
    ):
        """
        Args:
            in_channels: 条件入力のチャンネル数。
            model_channels: U-Netバックボーンの基底チャンネル数。
            num_res_blocks: 各解像度での残差ブロック数。
            attention_resolutions: 注意機構を適用する解像度。
                                   [16, 8] は解像度が1/16, 1/8の段で注意を使う。
            diffusion_steps: 学習時の拡散ステップ数（1000が標準）。
            inference_steps: 推論時のステップ数。DDIMにより50程度に削減可能。
                            少ないほど速いが、品質がやや低下する。
        """

    def forward(
        self,
        image: torch.Tensor,
        ink_mask: torch.Tensor,
        damage_map: torch.Tensor,
        num_candidates: int = 3
    ) -> "RestorationResultB":
        """順伝播（推論時）。複数の復元候補を生成する。

        処理の流れ：
        1. 欠損領域（damage_map > 0.5）をinpaintingマスクとする
        2. マスク外（残存墨領域）はコピー制約で元画像を強制保持
        3. num_candidates 回の独立サンプリングで複数候補を生成
        4. 候補間のばらつきから不確実性マップを算出

        Args:
            image: 元画像。shape=(B, 3, 512, 512)。
            ink_mask: 残存墨マスク。shape=(B, 1, 512, 512)。
            damage_map: 欠損度マップ。shape=(B, 1, 512, 512)。
            num_candidates: 生成する候補数。デフォルト3。

        Returns:
            RestorationResultB:
                candidates: 復元候補リスト（各 (B,3,512,512)）× num_candidates
                uncertainty: 不確実性マップ (B,1,512,512)
                             候補間の分散から算出。値が大きいほど不確実。
                diff_layer: 平均候補と元画像の差分 (B,3,512,512)
        """
```

### 2. restore_b_cyclegan.py — CycleGAN（比較用）

```python
class CycleGANRestore(nn.Module):
    """CycleGANによるペアなし画像変換（比較用実装）。

    CycleGAN の仕組み：
    - 2つのドメイン（劣化画像 ↔ きれいな画像）間の変換を、
      対応するペアデータなしで学習する
    - 「劣化→きれい→劣化」と戻したとき元に戻る制約（cycle consistency）で
      無意味な変換を防ぐ
    - 古文書のshow-through除去でCycleGAN系の研究実績あり

    ⚠️ リスク：
    - GANは学習が不安定になりやすい
    - cycle consistencyだけでは「文字の内容が変わらない」保証がない
    - → このモデルの出力は復元B（候補提示）用途に限定する

    入力: 劣化画像 (B, 3, 512, 512)
    出力: 復元候補 (B, 3, 512, 512)
    """
```

### 3. uncertainty.py — 不確実性マップ生成

```python
def compute_uncertainty_from_candidates(
    candidates: list[torch.Tensor]
) -> torch.Tensor:
    """複数の復元候補からピクセル単位の不確実性を算出する。

    方法：各ピクセル位置で候補間の分散（ばらつき）を計算する。
    分散が大きい = モデルの出力が安定しない = 不確実性が高い。

    直感的な意味：
    - 不確実性が低い領域 → 候補がほぼ一致 → 信頼できる補完
    - 不確実性が高い領域 → 候補がバラバラ → 複数解釈が可能

    Args:
        candidates: 復元候補のリスト。
                    各要素は shape=(B, 3, H, W), range=[0,1]。

    Returns:
        不確実性マップ。shape=(B, 1, H, W), range=[0,1]。
        0=確実（候補が一致）、1=最大不確実（候補がバラバラ）。
    """

def compute_uncertainty_mc_dropout(
    model: nn.Module,
    image: torch.Tensor,
    n_samples: int = 10
) -> torch.Tensor:
    """Monte Carlo Dropout による不確実性推定。

    学習時に使うDropout（ランダムにニューロンを無効化する正則化）を
    推論時にも有効にしたまま、同じ入力に対して複数回推論する。
    出力のばらつきがそのまま不確実性の指標になる。

    Dropoutが毎回異なるニューロンを無効化するため、
    モデルが「自信のない」領域ほど出力がぶれる。

    Args:
        model: Dropout層を含むモデル。
        image: 入力画像。shape=(B, C, H, W)。
        n_samples: サンプリング回数。多いほど安定するが遅くなる。

    Returns:
        不確実性マップ。shape=(B, 1, H, W)。
    """
```

---

## くずし字事前学習の活用

### データソース

- **Kuzushiji-MNIST** (10文字種 × 約7万枚, 28×28)：基礎的な字形構造
- **Kuzushiji-Kanji** (3,832文字種, 64×64)：幅広い字種の構造パターン
- **日本古典籍くずし字データセット** (4,328文字種, 約108万文字)：実際の筆跡多様性

### 事前学習戦略

```
1. くずし字字形データで「筆画構造エンコーダ」を学習
   - 自己教師あり（マスク予測、コントラスト学習）
   - 目的：筆画の「ありそうな形」の事前知識を獲得

2. このエンコーダを Diffusion の条件付けネットワークに組み込む
   - 欠損領域の補完時に「漢字としてありそうな筆画」を優先的に生成
   - ⚠️ 同時に幻覚リスクも高まるため、不確実性出力を強制

3. ドメインずれへの注意
   - くずし字データは低解像度（28×28, 64×64）
   - 実物の和紙墨字は高解像度（512×512パッチ）で紙地テクスチャあり
   - → 「字形の粗い構造」のみを転移し、細部は微調整で対応
```

---

## コピー制約の実装

```python
def apply_copy_constraint(
    generated: torch.Tensor,
    original: torch.Tensor,
    ink_mask: torch.Tensor,
    threshold: float = 0.5
) -> torch.Tensor:
    """コピー制約：残存墨領域では元画像を強制的に保持する。

    生成モデルが「残っている線を変えてしまう」リスクを物理的に排除する。
    文化財用途では「復元のうまさ」より「改変の制御」が主要要件。

    具体的な処理：
        output[ink_mask > threshold] = original[ink_mask > threshold]
        output[ink_mask <= threshold] = generated[ink_mask <= threshold]

    Args:
        generated: 生成モデルの出力。shape=(B, 3, H, W)。
        original: 元画像。shape=(B, 3, H, W)。
        ink_mask: 残存墨マスク。shape=(B, 1, H, W)。Agent 2 の出力。
        threshold: マスクの閾値。これ以上の確率の領域を「残存墨」とする。

    Returns:
        コピー制約適用後の画像。shape=(B, 3, H, W)。
    """
    mask = (ink_mask > threshold).float()
    return original * mask + generated * (1.0 - mask)
```

---

## 品質基準

- 合成データでの文字単位F1 ≧ 0.70（補完箇所を含む）
- **コピー制約が100%守られている**こと（残存墨領域のピクセル差 = 0）
- 不確実性マップが欠損領域に集中している（背景の不確実性 < 0.1）
- 複数候補間の妥当な多様性（同じものが3つ出ないこと）

---

## 他Agentとの関係

- **Agent 0 から受け取る**：型定義（RestorationResultB）、モデル選定結果
- **Agent 1 から受け取る**：合成学習データ（筆画マスクによる欠損合成）
- **Agent 2 から受け取る**：ink_mask, damage_map
- **Agent 3 とは独立**：復元Aと復元Bは並行して推論（直列依存なし）
- **Agent 5 に提供する**：候補画像・不確実性マップ・差分レイヤ
- **Agent 6 に提供する**：文字F1、候補の妥当性評価用データ
