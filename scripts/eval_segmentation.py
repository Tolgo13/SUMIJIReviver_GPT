"""セグメンテーションモデル評価スクリプト。

学習済みモデルの IoU・Dice・境界精度を計算する。

使用例:
    py scripts/eval_segmentation.py --weights weights/segmentation/best_multitask_seg.pth
                                    --data_dir data/test
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import numpy as np

from src.models.multitask_seg import MultiTaskSegNet
from src.utils.logger import setup_app_logger

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="セグメンテーション評価")
    parser.add_argument("--weights", type=str, required=True,
                        help="評価する重みファイルのパス")
    parser.add_argument("--data_dir", type=str, default="data/test",
                        help="評価データディレクトリ")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="マスク二値化の閾値")
    return parser.parse_args()


def _compute_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """IoU（Intersection over Union）を計算する。"""
    pred_bin = (pred >= threshold).float()
    target_bin = target.float()
    intersection = (pred_bin * target_bin).sum().item()
    union = (pred_bin + target_bin).clamp(0, 1).sum().item()
    if union == 0:
        return 1.0
    return intersection / union


def _compute_dice(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Dice 係数を計算する。"""
    pred_bin = (pred >= threshold).float()
    target_bin = target.float()
    intersection = (pred_bin * target_bin).sum().item()
    denom = pred_bin.sum().item() + target_bin.sum().item()
    if denom == 0:
        return 1.0
    return 2.0 * intersection / denom


@torch.no_grad()
def evaluate(
    model: MultiTaskSegNet,
    loader,
    device: torch.device,
    threshold: float,
) -> dict[str, float]:
    """評価データセット全体のメトリクスを計算する。"""
    model.eval()
    metrics: dict[str, list[float]] = {
        "ink_iou": [], "ink_dice": [],
        "showthrough_iou": [], "showthrough_dice": [],
        "damage_iou": [], "damage_dice": [],
    }

    for batch in loader:
        degraded = batch["degraded"].to(device)
        target_ink = batch["ink_mask"].to(device)
        target_st = batch["showthrough_mask"].to(device)
        target_damage = batch["damage_map"].to(device)

        pred = model(degraded)

        for b in range(degraded.shape[0]):
            metrics["ink_iou"].append(_compute_iou(pred.ink_mask[b], target_ink[b], threshold))
            metrics["ink_dice"].append(_compute_dice(pred.ink_mask[b], target_ink[b], threshold))
            metrics["showthrough_iou"].append(_compute_iou(pred.showthrough_mask[b], target_st[b], threshold))
            metrics["showthrough_dice"].append(_compute_dice(pred.showthrough_mask[b], target_st[b], threshold))
            metrics["damage_iou"].append(_compute_iou(pred.damage_map[b], target_damage[b], threshold))
            metrics["damage_dice"].append(_compute_dice(pred.damage_map[b], target_damage[b], threshold))

    return {k: float(np.mean(v)) for k, v in metrics.items()}


def main() -> None:
    args = _parse_args()
    setup_app_logger("eval_seg", level=logging.INFO)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("使用デバイス: %s", device)

    model = MultiTaskSegNet(in_channels=3, base_filters=64, use_attention=True).to(device)
    state_dict = torch.load(args.weights, map_location=device)
    # チェックポイント形式に対応
    if "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict)
    logger.info("重みロード完了: %s", args.weights)

    from src.data.dataset import create_dataloader
    test_loader = create_dataloader(
        data_dir=args.data_dir,
        split="test",
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=2,
        shuffle=False,
    )

    results = evaluate(model, test_loader, device, args.threshold)

    logger.info("=== 評価結果 ===")
    logger.info("墨マスク         IoU=%.4f  Dice=%.4f", results["ink_iou"], results["ink_dice"])
    logger.info("裏写りマスク      IoU=%.4f  Dice=%.4f", results["showthrough_iou"], results["showthrough_dice"])
    logger.info("欠損度マップ      IoU=%.4f  Dice=%.4f", results["damage_iou"], results["damage_dice"])

    # 品質基準チェック
    print("\n=== 品質基準チェック ===")
    ink_ok = results["ink_iou"] >= 0.80
    st_ok = results["showthrough_iou"] >= 0.70
    print(f"  墨マスク IoU ≧ 0.80: {'OK' if ink_ok else 'NG'} ({results['ink_iou']:.4f})")
    print(f"  裏写り IoU ≧ 0.70:   {'OK' if st_ok else 'NG'} ({results['showthrough_iou']:.4f})")


if __name__ == "__main__":
    main()
