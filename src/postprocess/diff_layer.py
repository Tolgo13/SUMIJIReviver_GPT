"""差分レイヤ生成・可視化モジュール。

復元前後の差分を生成し、改変箇所を可視化する。
差分レイヤは復元A・復元B の両方で使用する。
"""

from __future__ import annotations

import numpy as np
import torch


def create_diff_layer(
    original: torch.Tensor,
    restored: torch.Tensor,
) -> torch.Tensor:
    """元画像と復元画像の差分レイヤを生成する。

    正値（明るくなった箇所）と負値（暗くなった箇所）を
    そのまま保持した差分テンソルを返す。

    Args:
        original: 元画像。shape=(B, 3, H, W), range=[0, 1]。
        restored: 復元画像。shape=(B, 3, H, W), range=[0, 1]。

    Returns:
        差分レイヤ。shape=(B, 3, H, W), range=[-1, 1]。
        正値=明るくした（裏写り除去・コントラスト強調）、
        負値=暗くした（ほぼ発生しないが記録する）。
    """
    return restored - original


def visualize_diff_as_rgb(
    diff_layer: torch.Tensor,
    amplify: float = 5.0,
) -> torch.Tensor:
    """差分レイヤを RGB 可視化画像に変換する。

    正値（明るくした箇所）を青、負値（暗くした箇所）を赤で表示する。
    差分が小さいと見えにくいため amplify で拡大表示する。

    Args:
        diff_layer: 差分レイヤ。shape=(B, 3, H, W), range=[-1, 1]。
        amplify: 差分を可視化する際の拡大係数。

    Returns:
        可視化 RGB 画像。shape=(B, 3, H, W), range=[0, 1]。
        灰色 (0.5) が変化なし、青が正方向変化、赤が負方向変化。
    """
    # グレースケール差分（チャンネル平均）
    diff_gray = diff_layer.mean(dim=1, keepdim=True)  # (B, 1, H, W)
    diff_amp = (diff_gray * amplify).clamp(-1.0, 1.0)

    # 正: 青チャンネルに、負: 赤チャンネルに
    positive = diff_amp.clamp(min=0.0)  # 正方向変化
    negative = (-diff_amp).clamp(min=0.0)  # 負方向変化（符号反転）

    # 背景は灰色 (0.5, 0.5, 0.5)
    B, _, H, W = diff_layer.shape
    vis = torch.ones(B, 3, H, W, device=diff_layer.device) * 0.5

    # 正方向: 青 (0, 0, 1) + 灰色ベース
    vis[:, 0:1, :, :] -= positive  # R を下げる
    vis[:, 1:2, :, :] -= positive  # G を下げる
    vis[:, 2:3, :, :] += positive  # B を上げる

    # 負方向: 赤 (1, 0, 0) + 灰色ベース
    vis[:, 0:1, :, :] += negative  # R を上げる
    vis[:, 1:2, :, :] -= negative  # G を下げる
    vis[:, 2:3, :, :] -= negative  # B を下げる

    return vis.clamp(0.0, 1.0)


def compute_change_ratio(
    diff_layer: torch.Tensor,
    threshold: float = 0.02,
) -> float:
    """差分が閾値を超えるピクセルの割合を計算する。

    改変最小原則の品質チェックに使用する。
    差分が小さいほど保守的な復元と言える。

    Args:
        diff_layer: 差分レイヤ。shape=(B, 3, H, W), range=[-1, 1]。
        threshold: 「変化あり」とみなす差分の絶対値の閾値。

    Returns:
        変化ありとみなされたピクセルの割合（0.0〜1.0）。
    """
    diff_abs = diff_layer.abs().mean(dim=1)  # (B, H, W)
    changed = (diff_abs > threshold).float()
    return changed.mean().item()


def mask_diff_outside_roi(
    diff_layer: torch.Tensor,
    roi_mask: torch.Tensor,
) -> torch.Tensor:
    """ROI 外の差分をゼロにマスクする。

    復元の影響が文字領域外に漏れていないかを確認するため、
    ROI マスク外の差分を除去したレイヤを返す。

    Args:
        diff_layer: 差分レイヤ。shape=(B, 3, H, W)。
        roi_mask: 文字領域マスク。shape=(B, 1, H, W), range=[0, 1]。

    Returns:
        ROI 内のみの差分レイヤ。shape=(B, 3, H, W)。
    """
    return diff_layer * roi_mask
