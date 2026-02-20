# Agent 6：評価・テスト担当

## 役割

復元パイプライン全体の定量評価・定性評価・監査評価を担当する。
合成データでの客観指標と、実資料でのOCR改善・専門家評価の二段構えで
モデルの有効性を検証する。

---

## 担当ファイル

```
src/evaluation/
├── __init__.py
├── metrics.py            （画像品質指標：PSNR/SSIM/IoU/Dice/F1）
├── ocr_eval.py           （OCR認識率の改善量測定）
├── audit.py              （監査指標：差分面積率・ログ再現性）
├── expert_eval.py        （専門家評価支援ツール）
└── report_generator.py   （評価レポート自動生成）

tests/
├── test_preprocess.py     （Agent 1 のユニットテスト）
├── test_segmentation.py   （Agent 2 のテスト）
├── test_restore_a.py      （Agent 3 のテスト）
├── test_restore_b.py      （Agent 4 のテスト）
├── test_gui.py            （Agent 5 のテスト）
└── test_integration.py    （統合テスト）

scripts/
├── run_evaluation.py      （全評価パイプライン実行）
└── generate_report.py     （レポート生成）
```

---

## 実装仕様

### 1. metrics.py — 画像品質指標

```python
def compute_psnr(
    pred: np.ndarray,
    target: np.ndarray
) -> float:
    """PSNR（Peak Signal-to-Noise Ratio）を計算する。

    ピーク信号対雑音比。復元画像と正解画像のピクセル差から算出する。
    値が大きいほど画質が良い。一般に30dB以上で「良好」とされる。

    計算式：PSNR = 10 * log10(MAX² / MSE)
    MAX = 画素値の最大（255 for uint8）
    MSE = 平均二乗誤差

    Args:
        pred: 予測画像。shape=(H, W, 3), dtype=uint8。
        target: 正解画像。同じ shape・dtype。

    Returns:
        PSNR値（dB単位）。
    """

def compute_ssim(
    pred: np.ndarray,
    target: np.ndarray
) -> float:
    """SSIM（Structural Similarity Index）を計算する。

    構造類似性。人間の視覚特性に近い画質評価指標で、
    「構造」「コントラスト」「輝度」の3つの要素を組み合わせる。
    値は-1〜1で、1に近いほど原画像に構造的に似ている。
    一般に0.9以上で「高品質」とされる。

    Wang et al. (2004) により提案された指標。

    Args:
        pred: 予測画像。shape=(H, W, 3), dtype=uint8。
        target: 正解画像。同じ shape・dtype。

    Returns:
        SSIM値（0〜1）。
    """

def compute_iou(
    pred_mask: np.ndarray,
    target_mask: np.ndarray
) -> float:
    """IoU（Intersection over Union）を計算する。

    予測マスクと正解マスクの重なり具合を測る指標。
    IoU = (重なり部分の面積) / (合計面積 - 重なり部分)
    値は0〜1で、1に近いほどマスクが一致している。

    セグメンテーション（Agent 2）の評価に使用。

    Args:
        pred_mask: 予測マスク。shape=(H, W), values={0, 1}。
        target_mask: 正解マスク。同じ shape・値域。

    Returns:
        IoU値（0〜1）。
    """

def compute_dice(
    pred_mask: np.ndarray,
    target_mask: np.ndarray
) -> float:
    """Dice係数を計算する。

    IoUに似た指標だが、重なりをより重視する。
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    医療画像セグメンテーションで標準的に使用される。

    Args:
        pred_mask: 予測マスク。shape=(H, W), values={0, 1}。
        target_mask: 正解マスク。同じ shape・値域。

    Returns:
        Dice値（0〜1）。
    """

def compute_char_f1(
    pred_chars: list[str],
    target_chars: list[str]
) -> dict[str, float]:
    """文字単位のF1スコアを計算する。

    精度(Precision) = 正しく復元できた文字数 / 復元した文字数
    再現率(Recall)  = 正しく復元できた文字数 / 正解の文字数
    F1 = 2 * Precision * Recall / (Precision + Recall)

    筆画補完（復元B）の評価に使用。

    Args:
        pred_chars: 復元結果からOCRで読み取った文字列。
        target_chars: 正解の翻刻テキスト。

    Returns:
        {"precision": float, "recall": float, "f1": float}
    """
```

### 2. ocr_eval.py — OCR改善量測定

```python
def evaluate_ocr_improvement(
    original: np.ndarray,
    restored_a: np.ndarray,
    restored_b: np.ndarray | None,
    ground_truth_text: str,
    ocr_engines: list[str] = ["tesseract", "ndl_ocr"]
) -> dict:
    """復元前後のOCR認識率の改善量を測定する。

    同一画像の「原画像」「復元A」「復元B」をそれぞれOCRにかけ、
    翻刻テキスト（正解）との一致率を比較する。

    複数のOCRエンジンで測定し、特定エンジンへの偏りを防ぐ。
    くずし字OCRの実証試験でも、作品・ジャンルにより精度差があるため
    頑健性の確認が重要。

    Args:
        original: 原画像。shape=(H, W, 3)。
        restored_a: 復元A画像。
        restored_b: 復元B画像（候補の1つ）。Noneなら省略。
        ground_truth_text: 正解の翻刻テキスト。
        ocr_engines: 使用するOCRエンジンのリスト。

    Returns:
        {
            "original": {"tesseract": {CER, F1}, "ndl_ocr": {CER, F1}},
            "restored_a": {"tesseract": {CER, F1}, "ndl_ocr": {CER, F1}},
            "restored_b": {"tesseract": {CER, F1}, "ndl_ocr": {CER, F1}},
            "improvement_a": {delta_CER, delta_F1},
            "improvement_b": {delta_CER, delta_F1}
        }
    """
```

### 3. audit.py — 監査指標

```python
def compute_diff_area_ratio(
    original: np.ndarray,
    restored: np.ndarray,
    threshold: float = 5.0
) -> dict:
    """差分面積率を計算する。

    元画像と復元画像の差分のうち、閾値を超えるピクセルの割合を算出。
    「どのくらいの面積が改変されたか」を定量化する。
    文化財保存では改変範囲が小さいほど望ましい。

    さらに、改変が文字領域内に収まっているか、
    文字領域外に漏れていないかを検出する。

    Args:
        original: 元画像。shape=(H, W, 3)。
        restored: 復元画像。shape=(H, W, 3)。
        threshold: 差分の検出閾値（0-255スケールで）。

    Returns:
        {
            "diff_area_ratio": float,      （全体の差分面積率）
            "in_roi_ratio": float,         （ROI内の差分率）
            "outside_roi_ratio": float,    （ROI外への漏れ率 → 0が理想）
            "max_pixel_diff": float        （最大ピクセル差）
        }
    """

def verify_log_reproducibility(
    log: dict,
    image: np.ndarray
) -> bool:
    """処理ログの再現可能性を検証する。

    ログに記録されたモデルID・重みハッシュ・パラメータで
    同じ入力画像を処理し、同一の出力が得られるか確認する。
    科学的再現性の担保に必須。

    Args:
        log: 処理ログ（ProcessingLog相当のdict）。
        image: 入力画像。

    Returns:
        True=再現できた、False=出力が異なった。
    """
```

---

## 実験プロトコル

PDFに記載の6つの実験をスクリプト化する：

| 実験 | 評価対象 | 主要指標 | スクリプト |
|---|---|---|---|
| ROI検出比較 | U-Net vs CRAFT vs 伝統法 | IoU / 検出漏れ率 | `scripts/exp_roi.py` |
| 裏写りマスク推定 | マルチタスクU-Net | IoU / 混同行列 | `scripts/exp_showthrough.py` |
| 復元A（入力忠実） | Uformer/SwinIR | PSNR/SSIM + 専門家 | `scripts/exp_restore_a.py` |
| 復元B（推定補完） | Diffusion（候補） | 文字F1 + 妥当性 | `scripts/exp_restore_b.py` |
| OCR改善 | 復元A/B → OCR | CER / 文字F1 | `scripts/exp_ocr.py` |
| 監査・透明性 | 全手法 | 差分面積率 / ログ再現 | `scripts/exp_audit.py` |

### 交差検証設計

```python
def create_cv_splits(
    data_dir: str,
    split_unit: str = "document"
) -> list[dict]:
    """文献単位のクロスバリデーション分割を作成する。

    同一文書の近傍パッチが train と test に混入すると
    過大な精度評価になる（データリーク）ため、
    文献（巻）単位または書き手推定単位で分割する。

    Args:
        data_dir: データディレクトリのパス。
        split_unit: 分割単位。"document"（文献単位）or "writer"（書き手単位）。

    Returns:
        [{"train": [paths], "val": [paths], "test": [paths]}, ...] × K fold
    """
```

---

## 品質基準

- 全指標関数が**既知の入力に対して正しい値**を返す（ユニットテスト必須）
- 評価レポートに**数値・グラフ・代表画像**が含まれる
- 監査指標で**ROI外への漏れ率 = 0** を復元Aに対して検証
- 交差検証で**データリークがない**ことを確認

---

## 他Agentとの関係

- **Agent 0 から受け取る**：評価プロトコル・実験計画の承認
- **Agent 2 から受け取る**：セグメンテーション結果（IoU/Dice評価用）
- **Agent 3 から受け取る**：復元A画像（PSNR/SSIM/差分評価用）
- **Agent 4 から受け取る**：復元B候補（文字F1/妥当性評価用）
- **Agent 5 から受け取る**：専門家評価用ブラインド比較UIの利用
- **Agent 7 に提供する**：評価レポート（パッケージに同梱可能）
