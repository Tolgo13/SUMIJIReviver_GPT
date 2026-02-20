"""幾何補正モジュール。

文書画像の傾き補正とデワープ（歪み補正）を行う。
「情報を失わない」補正を最優先とし、変換パラメータをログに記録する。
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def correct_skew(
    image: np.ndarray,
    max_angle: float = 5.0
) -> tuple[np.ndarray, float]:
    """画像の傾きを検出して補正する。

    Hough変換で文字列の主軸方向を推定し、逆回転で水平に補正する。
    国文学研究資料館マニュアルの「傾き2%（3.6度）未満」に対応する。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8, BGR形式。
               OpenCVのimread()で読み込んだそのままの形式。
        max_angle: 補正する最大角度（度）。これを超える傾きは補正しない。
                   デフォルトは5.0度。

    Returns:
        tuple: (補正後画像, 検出された傾き角度)
               補正後画像は元と同じ shape・dtype。
               角度は反時計回りが正（度単位）。
               max_angle を超える場合は (元画像, 0.0) を返す。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)  # 白地黒文字 → 黒地白文字

    # 二値化でノイズ除去
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Hough変換で線分を検出
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 100:
        logger.debug("傾き検出に十分なピクセルがありません（%d点）", len(coords))
        return image, 0.0

    # 最小外接矩形から傾き角を算出
    angle = cv2.minAreaRect(coords)[2]

    # OpenCV の minAreaRect の角度を標準的な傾き角に変換
    if angle < -45:
        angle += 90.0

    detected_angle = angle

    if abs(detected_angle) > max_angle:
        logger.info(
            "検出傾き角 %.2f° が最大補正角 %.2f° を超えるため補正をスキップします",
            detected_angle, max_angle
        )
        return image, 0.0

    # アフィン変換で回転補正
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    rot_mat = cv2.getRotationMatrix2D(center, detected_angle, 1.0)
    corrected = cv2.warpAffine(
        image,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    logger.info("傾き補正: %.2f°", detected_angle)
    return corrected, detected_angle


def dewarp_document(image: np.ndarray) -> np.ndarray:
    """文書画像のページ湾曲（歪み）を補正する。

    撮影時の紙面の湾曲や、綴じ部分の歪みを射影変換で平坦化する。
    DocRes系の文書復元タスクにおける幾何補正に相当する。

    現在の実装は簡易版（コーナー検出ベース）。
    実資料での精度向上には専用デワープモデルの統合を推奨する。

    Args:
        image: 入力画像。shape=(H, W, 3), dtype=uint8。

    Returns:
        補正後画像。shape=(H', W', 3)。サイズが変わる場合がある。
        コーナー検出に失敗した場合は元画像をそのまま返す。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # 輪郭検出でページ境界を取得
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        logger.debug("デワープ: 輪郭を検出できませんでした")
        return image

    # 最大面積の輪郭をページ境界と仮定
    largest = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * perimeter, True)

    if len(approx) != 4:
        logger.debug("デワープ: 4点コーナーを検出できませんでした（%d点）", len(approx))
        return image

    src_pts = approx.reshape(4, 2).astype(np.float32)

    # 出力サイズを元画像の高さ・幅に合わせる
    h, w = image.shape[:2]
    dst_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

    # コーナーを時計回りに並べ替え
    src_pts = _order_points(src_pts)

    transform = cv2.getPerspectiveTransform(src_pts, dst_pts)
    dewarped = cv2.warpPerspective(image, transform, (w, h), flags=cv2.INTER_LINEAR)

    logger.info("デワープ補正を適用しました")
    return dewarped


def _order_points(pts: np.ndarray) -> np.ndarray:
    """4点を時計回り（左上・右上・右下・左下）に並べ替える。

    Args:
        pts: 4点の座標配列。shape=(4, 2)。

    Returns:
        並べ替えた座標配列。shape=(4, 2)。
    """
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # 左上
    rect[2] = pts[np.argmax(s)]   # 右下
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # 右上
    rect[3] = pts[np.argmax(diff)]  # 左下
    return rect
