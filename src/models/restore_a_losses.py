"""復元A（保守的強調）用の損失関数群。

L1/Charbonnier 損失・SSIM 損失・テクスチャ抑制正則化を
組み合わせた複合損失関数を提供する。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Charbonnier 損失（微分可能な L1 変種）を計算する。

    L1 損失の |x| は 0 で微分不可能だが、Charbonnier は
    sqrt(x^2 + eps^2) で置き換えることで滑らかにする。
    L1 に近い挙動で外れ値に頑健。

    Args:
        pred: 予測画像。shape=(B, C, H, W), range=[0, 1]。
        target: 正解画像。shape=(B, C, H, W), range=[0, 1]。
        eps: 数値安定化のための微小量。

    Returns:
        スカラーの Charbonnier 損失値。
    """
    diff = pred - target
    return torch.sqrt(diff ** 2 + eps ** 2).mean()


def ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    """SSIM 損失（1 - SSIM 値）を計算する。

    SSIM（Structural Similarity）は輝度・コントラスト・構造の
    3 要素を組み合わせて視覚的類似度を測る指標。
    SSIM = 1 が完全一致、0 が完全不一致。
    SSIM 損失 = 1 - SSIM で最小化問題に変換する。

    Args:
        pred: 予測画像。shape=(B, C, H, W), range=[0, 1]。
        target: 正解画像。shape=(B, C, H, W), range=[0, 1]。
        window_size: ガウシアンウィンドウのサイズ（奇数推奨）。
        k1, k2: SSIM の安定化定数。

    Returns:
        スカラーの SSIM 損失値（range: [0, 1]）。
    """
    C1 = k1 ** 2
    C2 = k2 ** 2

    # 1D ガウスカーネルを作成して 2D に拡張
    sigma = 1.5
    gauss_1d = torch.arange(window_size, dtype=pred.dtype, device=pred.device)
    gauss_1d = gauss_1d - window_size // 2
    gauss_1d = torch.exp(-gauss_1d ** 2 / (2 * sigma ** 2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    gauss_2d = gauss_1d.unsqueeze(0) * gauss_1d.unsqueeze(1)  # (ws, ws)
    gauss_2d = gauss_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, ws, ws)

    # チャンネルごとに適用するためデプスワイズ畳み込みに変換
    B, C, H, W = pred.shape
    weight = gauss_2d.expand(C, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    def conv(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, weight, padding=pad, groups=C)

    mu1 = conv(pred)
    mu2 = conv(target)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12 = mu1 * mu2

    sigma1_sq = conv(pred ** 2) - mu1_sq
    sigma2_sq = conv(target ** 2) - mu2_sq
    sigma12 = conv(pred * target) - mu12

    ssim_map = (
        (2 * mu12 + C1) * (2 * sigma12 + C2)
    ) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return 1.0 - ssim_map.mean()


def texture_suppression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    background_mask: torch.Tensor,
) -> torch.Tensor:
    """テクスチャ抑制正則化損失を計算する。

    紙地（背景）領域での予測変化量にペナルティをかける。
    裏写り除去で「紙の風合いが消えてしまう」ことを防ぐ。

    背景領域（background_mask が高い領域）では
    pred と target の差分を小さくするよう学習させる。

    Args:
        pred: 予測画像。shape=(B, C, H, W)。
        target: 正解画像。shape=(B, C, H, W)。
        background_mask: 紙地領域マスク。shape=(B, 1, H, W), range=[0, 1]。
                         1 に近いほど背景（紙地）、0 に近いほど墨領域。

    Returns:
        スカラーのテクスチャ抑制損失値。
    """
    diff = (pred - target) ** 2  # (B, C, H, W)
    # 背景マスクで重み付け
    weighted_diff = diff * background_mask
    if weighted_diff.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    return weighted_diff.mean()


class RestorationALoss(nn.Module):
    """復元A の複合損失関数。

    3 つの損失を組み合わせて「見た目の改善」と「改変の抑制」を
    バランスさせる:

    1. Charbonnier 損失（L1 相当）:
       ピクセル単位で正解との差を最小化する。

    2. SSIM 損失:
       構造・コントラスト・輝度の視覚的類似度を保つ。

    3. テクスチャ抑制正則化:
       紙地テクスチャの不自然な変化を抑える。
       → 裏写り除去で紙の風合いが消えることを防ぐ。
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        texture_weight: float = 0.1,
    ) -> None:
        """
        Args:
            l1_weight: Charbonnier（L1）損失の重み。
            ssim_weight: SSIM 損失の重み。
            texture_weight: テクスチャ抑制の重み。
                            大きくするほど紙地の保存を優先する。
        """
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.texture_weight = texture_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        background_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """複合損失を計算する。

        Args:
            pred: 復元予測画像。shape=(B, 3, H, W), range=[0, 1]。
            target: Ground Truth 画像（劣化なし）。shape=(B, 3, H, W), range=[0, 1]。
            background_mask: 紙地マスク。shape=(B, 1, H, W)。
                             None の場合はテクスチャ損失をスキップ。

        Returns:
            損失辞書:
                "total": 重み付き合計損失
                "l1": Charbonnier 損失
                "ssim": SSIM 損失
                "texture": テクスチャ抑制損失（mask が None なら 0）
        """
        loss_l1 = charbonnier_loss(pred, target) * self.l1_weight
        loss_ssim = ssim_loss(pred, target) * self.ssim_weight

        if background_mask is not None:
            loss_tex = texture_suppression_loss(pred, target, background_mask) * self.texture_weight
        else:
            loss_tex = torch.tensor(0.0, device=pred.device)

        total = loss_l1 + loss_ssim + loss_tex

        return {
            "total": total,
            "l1": loss_l1,
            "ssim": loss_ssim,
            "texture": loss_tex,
        }
