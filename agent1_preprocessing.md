# Agent 1：前処理・データパイプライン担当

## 役割

入力画像の正規化、パッチ管理、および学習用合成劣化データの生成を担当する。
「情報を増やす」のではなく「情報を失わない」前処理を最優先原則とする。

---

## 担当ファイル

```
src/preprocess/
├── __init__.py
├── geometric.py        （幾何補正：傾き補正・射影変換・デワープ）
├── color_norm.py       （色正規化：カラーチャート基準 or 紙地推定基準）
├── patch_manager.py    （パッチ分割・オーバーラップ統合）
└── io_handler.py       （画像読み込み・保存・フォーマット変換）

src/data/
├── __init__.py
├── synthetic.py        （合成劣化データ生成エンジン）
├── dataset.py          （PyTorch Dataset / DataLoader）
└── augmentation.py     （学習時データ拡張）
```

---

## 実装仕様

### 1. geometric.py — 幾何補正モジュール

```python
def correct_skew(image: np.ndarray, max_angle: float = 5.0) -> tuple[np.ndarray, float]:
    """画像の傾きを検出して補正する。

    Hough変換で文字列の主軸方向を推定し、逆回転で水平に補正する。
    国文学研究資料館マニュアルの「傾き2%（3.6度）未満」に対応。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, BGR形式。
               OpenCVのimread()で読み込んだそのままの形式。
        max_angle: 補正する最大角度（度）。これを超える傾きは補正しない。

    Returns:
        tuple: (補正後画像, 検出された傾き角度)
               補正後画像は元と同じ shape・dtype。
               角度は反時計回りが正（度単位）。
    """

def dewarp_document(image: np.ndarray) -> np.ndarray:
    """文書画像のページ湾曲（歪み）を補正する。

    撮影時の紙面の湾曲や、綴じ部分の歪みを射影変換で平坦化する。
    DocRes系の文書復元タスクにおける幾何補正に相当。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8。

    Returns:
        補正後画像。shape=(H', W', 3)。サイズが変わる場合がある。
    """
```

### 2. color_norm.py — 色正規化モジュール

```python
def normalize_with_chart(
    image: np.ndarray,
    chart_region: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    """カラーチャートを基準にホワイトバランスとガンマを補正する。

    画像内にX-Rite/Kodakカラーチャートがある場合、チャート領域の
    既知色パッチと実測値の差分から、画像全体の色を校正する。
    デジタルアーカイブ構築ガイドラインの色管理要件に対応。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, RGB形式。
        chart_region: カラーチャートの矩形領域 (x, y, w, h)。
                      Noneの場合、自動検出を試みる。

    Returns:
        色補正後の画像。同じ shape・dtype。
    """

def normalize_by_background(image: np.ndarray) -> np.ndarray:
    """紙地（背景）領域の推定に基づいてロバストに色正規化する。

    カラーチャートがない場合のフォールバック手法。
    紙の地色を推定し、それを基準にコントラストと明度を正規化する。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, RGB形式。

    Returns:
        正規化後の画像。同じ shape・dtype。
    """
```

### 3. patch_manager.py — パッチ分割・統合モジュール

```python
def split_to_patches(
    image: torch.Tensor,
    patch_size: int = 512,
    overlap: int = 64
) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
    """画像をオーバーラップ付きパッチに分割する。

    大きな文書画像（400-600dpi全体）はGPUメモリに載らないため、
    小さなパッチに分割して推論し、後で統合する。
    オーバーラップはパッチ境界のアーティファクト（つなぎ目の不連続）を防ぐ。

    Args:
        image: 入力テンソル。shape=(1, C, H, W), dtype=float32, range=[0,1]。
        patch_size: パッチの一辺のピクセル数。512が標準。
        overlap: 隣接パッチとの重なりピクセル数。64が標準。

    Returns:
        tuple: (パッチのリスト, 各パッチの元画像上の座標(y, x)のリスト)
               各パッチは shape=(1, C, patch_size, patch_size)。
    """

def merge_patches(
    patches: list[torch.Tensor],
    positions: list[tuple[int, int]],
    original_size: tuple[int, int],
    overlap: int = 64
) -> torch.Tensor:
    """パッチを元の画像サイズに統合する。

    オーバーラップ領域は線形ブレンドで滑らかに接続する。
    これにより、パッチ境界の不自然な線が防止される。

    Args:
        patches: 推論済みパッチのリスト。各 shape=(1, C, patch_size, patch_size)。
        positions: 各パッチの元画像上の座標 (y, x)。split_to_patchesの出力に対応。
        original_size: 元画像のサイズ (H, W)。
        overlap: オーバーラップ幅。split_to_patchesと同じ値を使うこと。

    Returns:
        統合後のテンソル。shape=(1, C, H, W)。
    """
```

### 4. synthetic.py — 合成劣化データ生成

```python
def generate_faded_ink(
    clean_image: np.ndarray,
    fade_ratio: float = 0.5,
    local_variation: bool = True
) -> np.ndarray:
    """墨のかすれ（退色・欠損）を合成する。

    筆画に沿って局所的にコントラストを低下させ、
    実際の経年劣化に近い「かすれ」パターンを生成する。

    Args:
        clean_image: 劣化のない元画像。shape=(H, W, 3)。
        fade_ratio: 退色の強さ。0.0=退色なし、1.0=完全消失。
        local_variation: Trueなら筆画方向に沿った不均一な退色を適用。

    Returns:
        かすれを合成した画像。同じ shape。
    """

def generate_showthrough(
    recto: np.ndarray,
    verso: np.ndarray,
    mixing_ratio: float = 0.3,
    offset: tuple[int, int] = (0, 0)
) -> np.ndarray:
    """裏写り（show-through）を合成する。

    表面画像(recto)に裏面画像(verso)を混合して裏写りを再現する。
    先行研究では混合比（mixing_ratio）を変えたデータセット構築が行われている。

    Args:
        recto: 表面の画像。shape=(H, W, 3)。
        verso: 裏面の画像（左右反転済み）。shape=(H, W, 3)。
        mixing_ratio: 裏写りの強さ。0.0=裏写りなし、1.0=完全混合。
        offset: 裏面画像のずれ (dy, dx) ピクセル。版ずれを再現。

    Returns:
        裏写りを合成した画像。表面画像と同じ shape。
    """

def generate_paper_texture(
    image: np.ndarray,
    paper_type: str = "kozo"
) -> np.ndarray:
    """和紙の紙地テクスチャ（繊維・地合ムラ・黄変）を合成する。

    楮(kozo)・三椏(mitsumata)・雁皮(gampi)のそれぞれで
    繊維パターンや地合いの特性が異なるため、紙種に応じた
    テクスチャを生成する。

    Args:
        image: 元画像。shape=(H, W, 3)。
        paper_type: 和紙の種類。"kozo"（楮）/ "mitsumata"（三椏）/ "gampi"（雁皮）。

    Returns:
        紙地テクスチャを合成した画像。同じ shape。
    """
```

---

## 品質基準

- 前処理の各ステップは**可逆または記録付き**とする（変換パラメータをログに記録）
- パッチ統合後の画像に**境界アーティファクトが視認できない**こと
- 合成データは**実資料と視覚的に区別しにくい品質**を目標とする
- 全関数に**型ヒント + 日本語docstring**を付与

---

## 使用ライブラリ

- `opencv-python` (cv2): 画像の読み書き・幾何変換・色変換
- `numpy`: 配列演算
- `torch`: テンソル操作（モデルへの受け渡し用）
- `Pillow` (PIL): 画像フォーマット変換の補助
- `albumentations`: 学習時データ拡張（回転・フリップ・色ジッター等）

---

## 他Agentとの関係

- **Agent 0 から受け取る**：インターフェース仕様（テンソル形状・設定構造）
- **Agent 2,3,4 に提供する**：前処理済みパッチ、合成学習データ、Dataset/DataLoader
- **Agent 5 に提供する**：GUI用の画像I/O関数（読み込み・表示用変換）
- **Agent 7 に提供する**：前処理パラメータのログ情報
