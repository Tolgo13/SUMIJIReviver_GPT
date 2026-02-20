"""復元Aモデル（SwinIR）学習スクリプト。

SwinIRRestore を合成劣化データで学習する。
3 段階ドメイン適応のうち Stage 2-3（文書・和紙墨字）に対応。

使用例:
    py scripts/train_restore_a.py --data_dir data/train --epochs 500
    py scripts/train_restore_a.py --data_dir data/train --resume weights/restore_a/ckpt_latest.pth
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from src.models.restore_a import SwinIRRestore
from src.models.restore_a_losses import RestorationALoss
from src.utils.logger import setup_app_logger

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="復元Aモデル (SwinIR) 学習")
    parser.add_argument("--data_dir", type=str, default="data/train")
    parser.add_argument("--output_dir", type=str, default="weights/restore_a")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--embed_dim", type=int, default=180)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seg_weights", type=str, default=None,
                        help="事前学習済みセグメンテーション重み（マスク生成用）")
    parser.add_argument("--val_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=50)
    return parser.parse_args()


def _build_dataloaders(data_dir: str, batch_size: int, patch_size: int):
    from src.data.dataset import create_dataloader
    train_loader = create_dataloader(
        data_dir=data_dir, split="train",
        batch_size=batch_size, patch_size=patch_size,
        num_workers=4, shuffle=True,
    )
    val_loader = create_dataloader(
        data_dir=data_dir, split="val",
        batch_size=batch_size, patch_size=patch_size,
        num_workers=2, shuffle=False,
    )
    return train_loader, val_loader


def _train_one_epoch(
    model: SwinIRRestore,
    loader,
    optimizer: optim.Optimizer,
    criterion: RestorationALoss,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {"total": 0.0, "l1": 0.0, "ssim": 0.0, "texture": 0.0}
    n = 0

    for batch in loader:
        degraded = batch["degraded"].to(device)
        clean = batch["clean"].to(device)
        ink_mask = batch.get("ink_mask", torch.zeros_like(degraded[:, :1]))
        showthrough_mask = batch.get("showthrough_mask", torch.zeros_like(degraded[:, :1]))
        background = batch.get("background", None)
        ink_mask = ink_mask.to(device)
        showthrough_mask = showthrough_mask.to(device)

        optimizer.zero_grad()
        result = model(degraded, ink_mask, showthrough_mask)
        losses = criterion(result.restored, clean, background_mask=background)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        for k, v in losses.items():
            totals[k] += v.item()
        n += 1

    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def _validate(
    model: SwinIRRestore,
    loader,
    criterion: RestorationALoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {"total": 0.0, "l1": 0.0, "ssim": 0.0, "texture": 0.0}
    psnr_sum = 0.0
    n = 0

    for batch in loader:
        degraded = batch["degraded"].to(device)
        clean = batch["clean"].to(device)
        ink_mask = batch.get("ink_mask", torch.zeros_like(degraded[:, :1])).to(device)
        st_mask = batch.get("showthrough_mask", torch.zeros_like(degraded[:, :1])).to(device)

        result = model(degraded, ink_mask, st_mask)
        losses = criterion(result.restored, clean)
        for k, v in losses.items():
            totals[k] += v.item()

        # PSNR 計算
        mse = ((result.restored - clean) ** 2).mean().item()
        if mse > 0:
            psnr_sum += 10.0 * (-(mse + 1e-10).__class__.__mro__[0].__name__ and 0) + 10.0 * (-torch.log10(torch.tensor(mse + 1e-10)).item())
        else:
            psnr_sum += 100.0
        n += 1

    result_dict = {k: v / max(n, 1) for k, v in totals.items()}
    result_dict["psnr"] = psnr_sum / max(n, 1)
    return result_dict


def main() -> None:
    args = _parse_args()
    setup_app_logger("train_restore_a", level=logging.INFO)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("デバイス: %s", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = SwinIRRestore(
        in_channels=5,
        embed_dim=args.embed_dim,
        depths=[6, 6, 6, 6, 6, 6],
        num_heads=[6, 6, 6, 6, 6, 6],
        window_size=8,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("パラメータ数: %d (%.1fM)", total_params, total_params / 1e6)

    criterion = RestorationALoss(l1_weight=1.0, ssim_weight=0.5, texture_weight=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        logger.info("再開: epoch=%d", start_epoch)

    train_loader, val_loader = _build_dataloaders(args.data_dir, args.batch_size, args.patch_size)
    best_val_loss = float("inf")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_losses = _train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            "Epoch %d/%d | total=%.4f l1=%.4f ssim=%.4f tex=%.4f | %.1fs",
            epoch + 1, args.epochs,
            train_losses["total"], train_losses["l1"],
            train_losses["ssim"], train_losses["texture"], elapsed,
        )

        if (epoch + 1) % args.val_interval == 0:
            val = _validate(model, val_loader, criterion, device)
            logger.info(
                "  Val | total=%.4f l1=%.4f ssim=%.4f | PSNR=%.2fdB",
                val["total"], val["l1"], val["ssim"], val.get("psnr", 0),
            )
            if val["total"] < best_val_loss:
                best_val_loss = val["total"]
                torch.save(model.state_dict(), output_dir / "best_restore_a.pth")
                logger.info("  ベストモデル保存 (val=%.4f)", best_val_loss)

        if (epoch + 1) % args.save_interval == 0:
            ckpt_path = output_dir / f"restore_a_epoch{epoch + 1:04d}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                ckpt_path,
            )

    logger.info("学習完了。最良検証損失: %.4f", best_val_loss)


if __name__ == "__main__":
    main()
