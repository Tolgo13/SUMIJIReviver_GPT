"""セグメンテーション用損失関数群。

Dice 損失・Focal 損失・境界損失を組み合わせた複合損失関数を提供する。
マルチタスクセグメンテーション (MultiTaskSegNet) の学習に使用する。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.types import SegmentationResult


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Dice 損失を計算する。

    Dice 係数 = 2 * |A ∩ B| / (|A| + |B|)
    Dice 損失 = 1 - Dice 係数

    値が 0 に近いほど予測と正解が一致していることを意味する。
    クラス不均衡（墨の領域は画像の一部だけ）に強い。

    Args:
        pred: 予測マスク。shape=(B, 1, H, W), range=[0, 1]。
        target: 正解マスク。shape=(B, 1, H, W), values={0, 1}。
        smooth: ゼロ除算防止の平滑化係数。

    Returns:
        スカラーの Dice 損失値。
    """
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1).float()

    intersection = (pred_flat * target_flat).sum()
    dice = (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    return 1.0 - dice


def focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal 損失を計算する。

    BCE 損失に「難しいピクセル（境界付近、予測が不確かな領域）」に
    フォーカスするための重みを掛けた損失関数。
    簡単なピクセルの損失を小さくし、難しいピクセルに学習を集中させる。

    Args:
        pred: 予測マスク。shape=(B, 1, H, W), range=[0, 1]。
        target: 正解マスク。shape=(B, 1, H, W), values={0, 1}。
        alpha: 正例クラスの重み係数。0.25 が標準。
        gamma: フォーカスパラメータ。2.0 が標準。高いほど難しいピクセルに集中。

    Returns:
        スカラーの Focal 損失値。
    """
    bce = F.binary_cross_entropy(pred, target.float(), reduction="none")
    pt = torch.exp(-bce)
    focal = alpha * (1 - pt) ** gamma * bce
    return focal.mean()


def boundary_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """境界損失を計算する。

    筆画の輪郭部分の精度を重視する損失。
    Sobel フィルタで目標マスクの輪郭を検出し、
    輪郭近傍ピクセルの予測精度を強調する。
    文字の細い線（ハネ・ハライ等）の検出精度向上に寄与する。

    Args:
        pred: 予測マスク。shape=(B, 1, H, W), range=[0, 1]。
        target: 正解マスク。shape=(B, 1, H, W), values={0, 1}。

    Returns:
        スカラーの境界損失値。
    """
    # Sobel フィルタで輪郭を抽出
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=torch.float32,
        device=target.device,
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        dtype=torch.float32,
        device=target.device,
    ).view(1, 1, 3, 3)

    target_f = target.float()
    edge_x = F.conv2d(target_f, sobel_x, padding=1)
    edge_y = F.conv2d(target_f, sobel_y, padding=1)
    boundary = (torch.sqrt(edge_x ** 2 + edge_y ** 2) > 0.1).float()

    # 輪郭ピクセルが存在しない場合は BCE 損失で代替
    if boundary.sum() == 0:
        return F.binary_cross_entropy(pred, target_f)

    # 輪郭領域の BCE 損失
    boundary_pred = pred * boundary
    boundary_target = target_f * boundary
    return F.binary_cross_entropy(
        boundary_pred.clamp(1e-7, 1 - 1e-7),
        boundary_target,
    )


class SegmentationLoss(nn.Module):
    """セグメンテーション用の複合損失関数。

    以下の 3 つの損失を組み合わせる：

    1. Dice 損失:
       予測マスクと正解マスクの重なり具合を測る。
       クラス不均衡（墨の領域は画像の一部だけ）に強い。

    2. BCE または Focal 損失:
       各ピクセルの二値分類精度を測る。
       Focal は「難しいピクセル（境界付近等）」に集中する。

    3. 境界損失:
       筆画の輪郭部分の精度を重視する。
       文字の細い線（ハネ・ハライ等）の検出に寄与する。
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        boundary_weight: float = 0.5,
        use_focal: bool = True,
    ) -> None:
        """
        Args:
            dice_weight: Dice 損失の重み。
            bce_weight: BCE（または Focal）損失の重み。
            boundary_weight: 境界損失の重み。
            use_focal: True なら BCE の代わりに Focal 損失を使用。
        """
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.boundary_weight = boundary_weight
        self.use_focal = use_focal

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """1 つのマスクに対する複合損失を計算する。

        Args:
            pred: 予測マスク。shape=(B, 1, H, W), range=[0, 1]。
            target: 正解マスク。shape=(B, 1, H, W), values={0, 1}。

        Returns:
            スカラーの複合損失値。
        """
        loss_dice = dice_loss(pred, target) * self.dice_weight

        if self.use_focal:
            loss_bce = focal_loss(pred, target) * self.bce_weight
        else:
            loss_bce = F.binary_cross_entropy(pred, target.float()) * self.bce_weight

        loss_bound = boundary_loss(pred, target) * self.boundary_weight

        return loss_dice + loss_bce + loss_bound


class MultiTaskLoss(nn.Module):
    """マルチタスクセグメンテーションの統合損失関数。

    ink_mask・showthrough_mask・damage_map の各ヘッドに SegmentationLoss を適用する。
    background（紙地推定）は L1 損失で画素値の再構成精度を測る。

    タスクごとに独立した重みで損失を集計する。
    """

    def __init__(
        self,
        ink_weight: float = 1.0,
        showthrough_weight: float = 1.0,
        damage_weight: float = 0.8,
        background_weight: float = 0.5,
        use_focal: bool = True,
    ) -> None:
        """
        Args:
            ink_weight: 残存墨マスク損失の重み。
            showthrough_weight: 裏写りマスク損失の重み。
            damage_weight: 欠損度マップ損失の重み。
            background_weight: 紙地再構成損失の重み。
            use_focal: Focal 損失を使用するか。
        """
        super().__init__()
        self.ink_weight = ink_weight
        self.showthrough_weight = showthrough_weight
        self.damage_weight = damage_weight
        self.background_weight = background_weight

        seg_loss = SegmentationLoss(use_focal=use_focal)
        self.seg_loss_ink = seg_loss
        self.seg_loss_showthrough = SegmentationLoss(use_focal=use_focal)
        self.seg_loss_damage = SegmentationLoss(use_focal=use_focal)

    def forward(
        self,
        pred: SegmentationResult,
        target_ink: torch.Tensor,
        target_showthrough: torch.Tensor,
        target_damage: torch.Tensor,
        target_background: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """マルチタスク損失を計算する。

        Args:
            pred: MultiTaskSegNet の出力 SegmentationResult。
            target_ink: 正解墨マスク。shape=(B, 1, H, W)。
            target_showthrough: 正解裏写りマスク。shape=(B, 1, H, W)。
            target_damage: 正解欠損度マップ。shape=(B, 1, H, W)。
            target_background: 正解紙地 RGB。shape=(B, 3, H, W)。

        Returns:
            損失辞書:
                "total": 重み付き合計損失（バックプロパゲーション用）
                "ink": 墨マスク損失
                "showthrough": 裏写りマスク損失
                "damage": 欠損度マップ損失
                "background": 紙地再構成損失
        """
        loss_ink = self.seg_loss_ink(pred.ink_mask, target_ink) * self.ink_weight
        loss_st = self.seg_loss_showthrough(pred.showthrough_mask, target_showthrough) * self.showthrough_weight
        loss_dm = self.seg_loss_damage(pred.damage_map, target_damage) * self.damage_weight
        loss_bg = F.l1_loss(pred.background, target_background.float()) * self.background_weight

        total = loss_ink + loss_st + loss_dm + loss_bg

        return {
            "total": total,
            "ink": loss_ink,
            "showthrough": loss_st,
            "damage": loss_dm,
            "background": loss_bg,
        }
