"""色正規化モジュール。

カラーチャートまたは紙地推定基準によるホワイトバランス・ガンマ補正を行う。
デジタルアーカイブ構築ガイドラインの色管理要件に対応する。
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def normalize_with_chart(
    image: np.ndarray,
    chart_region: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    """カラーチャートを基準にホワイトバランスとガンマを補正する。

    画像内に X-Rite/Kodak カラーチャートがある場合、チャート領域の
    既知色パッチと実測値の差分から、画像全体の色を校正する。
    デジタルアーカイブ構築ガイドラインの色管理要件に対応する。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, RGB形式。
        chart_region: カラーチャートの矩形領域 (x, y, w, h)。
                      None の場合、自動検出を試みる。
                      自動検出に失敗した場合は normalize_by_background にフォールバックする。

    Returns:
        色補正後の画像。同じ shape・dtype。
    """
    if chart_region is not None:
        x, y, w, h = chart_region
        roi = image[y:y + h, x:x + w]
        return _apply_chart_correction(image, roi)

    # 自動検出を試みる（簡易実装：白パッチ検出）
    detected = _detect_chart_region(image)
    if detected is not None:
        roi = image[detected[1]:detected[1] + detected[3], detected[0]:detected[0] + detected[2]]
        return _apply_chart_correction(image, roi)

    logger.warning("カラーチャートを検出できませんでした。紙地基準の正規化にフォールバックします")
    return normalize_by_background(image)


def _detect_chart_region(
    image: np.ndarray
) -> tuple[int, int, int, int] | None:
    """カラーチャート領域を自動検出する（簡易実装）。

    チャートの白パッチを基準に検出を試みる。
    精度は限定的であり、本格利用には専用チャート検出モデルの統合を推奨する。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, RGB形式。

    Returns:
        検出された矩形 (x, y, w, h)。検出できない場合は None。
    """
    # グレースケール変換して明度が高い均質な矩形領域を探す
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, bright = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(cnt)
        if area < 500:
            break
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)
        # カラーチャートは横長の矩形（縦横比 1.2〜2.5 程度）
        if 1.2 <= aspect <= 2.5:
            return (x, y, w, h)

    return None


def _apply_chart_correction(image: np.ndarray, chart_roi: np.ndarray) -> np.ndarray:
    """チャートROIを参照して画像全体の色を補正する。

    チャートの最明パッチ（白）と最暗パッチ（黒）を基準にリニアスケーリングする。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, RGB形式。
        chart_roi: カラーチャートの ROI 領域。shape=(h, w, 3)。

    Returns:
        補正後の画像。同じ shape・dtype。
    """
    # 最明・最暗パッチの実測値を取得
    chart_float = chart_roi.astype(np.float32)
    white_val = np.percentile(chart_float, 95, axis=(0, 1))  # 最明部（白パッチ）
    black_val = np.percentile(chart_float, 5, axis=(0, 1))   # 最暗部（黒パッチ）

    target_white = np.array([255.0, 255.0, 255.0])
    target_black = np.array([0.0, 0.0, 0.0])

    # リニアスケーリング
    img_float = image.astype(np.float32)
    scale = (target_white - target_black) / np.where(
        (white_val - black_val) != 0, white_val - black_val, 1.0
    )
    corrected = (img_float - black_val) * scale + target_black
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)

    logger.debug("チャート補正: white=%.1f, black=%.1f", white_val.mean(), black_val.mean())
    return corrected


def normalize_by_background(image: np.ndarray) -> np.ndarray:
    """紙地（背景）領域の推定に基づいてロバストに色正規化する。

    カラーチャートがない場合のフォールバック手法。
    紙の地色を推定し、それを基準にコントラストと明度を正規化する。

    墨字画像では明度の高い領域が紙地であると仮定し、
    上位 5% の明度値を「白」として正規化する。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, RGB形式。

    Returns:
        正規化後の画像。同じ shape・dtype。
    """
    img_float = image.astype(np.float32)

    # 各チャンネルで上位 5% を紙地（白）として取る
    for c in range(3):
        channel = img_float[:, :, c]
        white_ref = np.percentile(channel, 95)
        if white_ref > 0:
            img_float[:, :, c] = channel * (255.0 / white_ref)

    normalized = np.clip(img_float, 0, 255).astype(np.uint8)
    logger.debug("紙地基準の色正規化を適用しました")
    return normalized


def apply_gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """ガンマ補正を適用する。

    ガンマ値 < 1.0 で暗部を持ち上げ（かすれた墨を見やすくする）、
    ガンマ値 > 1.0 で明部を抑制する。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8。
        gamma: ガンマ値。1.0 で補正なし。0.5 程度でかすれ補正に有効。

    Returns:
        ガンマ補正後の画像。同じ shape・dtype。
    """
    if gamma == 1.0:
        return image

    # ルックアップテーブルを用いて高速に適用
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, table)
