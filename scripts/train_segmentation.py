"""セグメンテーションモデル学習スクリプト。

MultiTaskSegNet を合成劣化データで学習する。

使用例:
    py scripts/train_segmentation.py --data_dir data/train --epochs 300 --batch_size 8
    py scripts/train_segmentation.py --config configs/seg_train.yaml
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.models.multitask_seg import MultiTaskSegNet
from src.models.seg_losses import MultiTaskLoss
from src.utils.config import Config
from src.utils.logger import setup_app_logger

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="セグメンテーションモデル学習")
    parser.add_argument("--data_dir", type=str, default="data/train",
                        help="学習データディレクトリ（clean/ と verso/ を含む）")
    parser.add_argument("--output_dir", type=str, default="weights/segmentation",
                        help="重みファイルの保存先ディレクトリ")
    parser.add_argument("--config", type=str, default=None,
                        help="設定 YAML ファイルのパス")
    parser.add_argument("--epochs", type=int, default=300,
                        help="学習エポック数")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="バッチサイズ")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="初期学習率")
    parser.add_argument("--base_filters", type=int, default=64,
                        help="U-Net 基底フィルタ数")
    parser.add_argument("--patch_size", type=int, default=512,
                        help="学習パッチサイズ")
    parser.add_argument("--resume", type=str, default=None,
                        help="再開するチェックポイントのパス")
    parser.add_argument("--val_interval", type=int, default=10,
                        help="検証を実行するエポック間隔")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="チェックポイントを保存するエポック間隔")
    return parser.parse_args()


def _build_dataloaders(data_dir: str, batch_size: int, patch_size: int):
    """DataLoader を作成する。"""
    from src.data.dataset import create_dataloader
    train_loader = create_dataloader(
        data_dir=data_dir,
        split="train",
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=4,
        shuffle=True,
    )
    val_loader = create_dataloader(
        data_dir=data_dir,
        split="val",
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=2,
        shuffle=False,
    )
    return train_loader, val_loader


def _train_one_epoch(
    model: MultiTaskSegNet,
    loader,
    optimizer: optim.Optimizer,
    criterion: MultiTaskLoss,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    """1 エポックの学習を実行する。"""
    model.train()
    total_losses: dict[str, float] = {
        "total": 0.0, "ink": 0.0, "showthrough": 0.0,
        "damage": 0.0, "background": 0.0,
    }
    n_batches = 0

    for batch in loader:
        degraded = batch["degraded"].to(device)
        target_ink = batch["ink_mask"].to(device)
        target_st = batch["showthrough_mask"].to(device)
        target_damage = batch["damage_map"].to(device)
        target_bg = batch["background"].to(device)

        optimizer.zero_grad()
        pred = model(degraded)
        losses = criterion(pred, target_ink, target_st, target_damage, target_bg)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for k, v in losses.items():
            total_losses[k] += v.item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in total_losses.items()}


@torch.no_grad()
def _validate(
    model: MultiTaskSegNet,
    loader,
    criterion: MultiTaskLoss,
    device: torch.device,
) -> dict[str, float]:
    """検証損失を計算する。"""
    model.eval()
    total_losses: dict[str, float] = {
        "total": 0.0, "ink": 0.0, "showthrough": 0.0,
        "damage": 0.0, "background": 0.0,
    }
    n_batches = 0

    for batch in loader:
        degraded = batch["degraded"].to(device)
        target_ink = batch["ink_mask"].to(device)
        target_st = batch["showthrough_mask"].to(device)
        target_damage = batch["damage_map"].to(device)
        target_bg = batch["background"].to(device)

        pred = model(degraded)
        losses = criterion(pred, target_ink, target_st, target_damage, target_bg)

        for k, v in losses.items():
            total_losses[k] += v.item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in total_losses.items()}


def main() -> None:
    args = _parse_args()
    setup_app_logger("train_seg", level=logging.INFO)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("使用デバイス: %s", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # モデル・損失・最適化
    model = MultiTaskSegNet(
        in_channels=3,
        base_filters=args.base_filters,
        use_attention=True,
    ).to(device)

    criterion = MultiTaskLoss(
        ink_weight=1.0,
        showthrough_weight=1.0,
        damage_weight=0.8,
        background_weight=0.5,
        use_focal=True,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        logger.info("チェックポイント再開: epoch=%d (%s)", start_epoch, args.resume)

    # データローダー
    train_loader, val_loader = _build_dataloaders(
        args.data_dir, args.batch_size, args.patch_size
    )

    best_val_loss = float("inf")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_losses = _train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            "Epoch %d/%d | train_total=%.4f ink=%.4f st=%.4f dm=%.4f bg=%.4f | %.1fs",
            epoch + 1, args.epochs,
            train_losses["total"], train_losses["ink"],
            train_losses["showthrough"], train_losses["damage"],
            train_losses["background"], elapsed,
        )

        # 検証
        if (epoch + 1) % args.val_interval == 0:
            val_losses = _validate(model, val_loader, criterion, device)
            logger.info(
                "  Val | total=%.4f ink=%.4f st=%.4f dm=%.4f bg=%.4f",
                val_losses["total"], val_losses["ink"],
                val_losses["showthrough"], val_losses["damage"],
                val_losses["background"],
            )
            if val_losses["total"] < best_val_loss:
                best_val_loss = val_losses["total"]
                best_path = output_dir / "best_multitask_seg.pth"
                torch.save(model.state_dict(), best_path)
                logger.info("  ベストモデル保存: %s (val_total=%.4f)", best_path, best_val_loss)

        # チェックポイント保存
        if (epoch + 1) % args.save_interval == 0:
            ckpt_path = output_dir / f"seg_epoch{epoch + 1:04d}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "val_loss": best_val_loss,
                },
                ckpt_path,
            )
            logger.info("チェックポイント保存: %s", ckpt_path)

    logger.info("学習完了。最良検証損失: %.4f", best_val_loss)


if __name__ == "__main__":
    main()
