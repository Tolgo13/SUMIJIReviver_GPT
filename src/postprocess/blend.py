"""筆致保持合成モジュール。

復元モデルの出力を元画像と合成し、
筆の質感・紙繊維の模様などの高周波成分を保持する。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def stroke_preserving_blend(
    original: torch.Tensor,
    restored: torch.Tensor,
    ink_mask: torch.Tensor,
    blend_alpha: float = 0.7,
) -> torch.Tensor:
    """復元結果を筆致を保持しつつ元画像と合成する。

    復元モデルの出力をそのまま使うのではなく、
    元画像の高周波成分（筆の質感・繊維の模様）を混ぜることで
    「筆致を損なわない」復元結果を作る。

    合成式:
        background_blend = restored * alpha + original * (1 - alpha)
        ink_region = background_blend + HF(original) * ink_mask

    ここで HF(original) は元画像の高周波成分（ガウシアンぼかしとの差分）。
    墨領域（ink_mask が高い部分）では筆致テクスチャを重畳する。

    Args:
        original: 元画像。shape=(B, 3, H, W), range=[0, 1]。
        restored: 復元画像。shape=(B, 3, H, W), range=[0, 1]。
        ink_mask: 残存墨マスク。shape=(B, 1, H, W), range=[0, 1]。
        blend_alpha: 復元結果の混合比率。
                     1.0=復元結果のみ、0.0=元画像のみ。

    Returns:
        合成画像。shape=(B, 3, H, W), range=[0, 1]。
    """
    # ベースライン合成
    blended = restored * blend_alpha + original * (1.0 - blend_alpha)

    # 元画像の高周波成分（筆致テクスチャ）を抽出
    hf = _extract_high_freq(original, kernel_size=5)

    # 墨領域に高周波成分を重畳（筆致保持）
    ink_weight = ink_mask.clamp(0.0, 1.0) * (1.0 - blend_alpha)
    blended = blended + hf * ink_weight

    return blended.clamp(0.0, 1.0)


def _extract_high_freq(
    image: torch.Tensor,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> torch.Tensor:
    """画像から高周波成分を抽出する。

    ガウシアンぼかしを引き算することで
    エッジ・テクスチャなどの高周波成分を取り出す。

    Args:
        image: 入力画像。shape=(B, C, H, W)。
        kernel_size: ガウシアンカーネルサイズ（奇数）。
        sigma: ガウシアンの標準偏差。

    Returns:
        高周波成分。shape=(B, C, H, W)。
    """
    B, C, H, W = image.shape

    # ガウシアンカーネルを生成
    k = torch.arange(kernel_size, dtype=image.dtype, device=image.device)
    k = k - kernel_size // 2
    gauss_1d = torch.exp(-k ** 2 / (2 * sigma ** 2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    gauss_2d = gauss_1d.unsqueeze(0) * gauss_1d.unsqueeze(1)  # (ks, ks)
    kernel = gauss_2d.unsqueeze(0).unsqueeze(0).expand(C, 1, -1, -1).contiguous()

    pad = kernel_size // 2
    smoothed = F.conv2d(image, kernel, padding=pad, groups=C)
    return image - smoothed


def alpha_blend(
    base: torch.Tensor,
    overlay: torch.Tensor,
    alpha: float | torch.Tensor,
) -> torch.Tensor:
    """2 枚の画像を alpha ブレンドする。

    Args:
        base: ベース画像。shape=(B, C, H, W)。
        overlay: 上乗せ画像。shape=(B, C, H, W)。
        alpha: ブレンド係数。float または shape=(B, 1, H, W) のテンソル。
               1.0=overlay のみ、0.0=base のみ。

    Returns:
        ブレンド画像。shape=(B, C, H, W), range=[0, 1]。
    """
    return (overlay * alpha + base * (1.0 - alpha)).clamp(0.0, 1.0)
