"""復元B モデル（Diffusion）学習スクリプト。

ConditionalDiffusionRestore を合成劣化データで学習する。

使用例:
    py scripts/train_restore_b.py --data_dir data/train --epochs 300
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.models.restore_b_diffusion import ConditionalDiffusionRestore
from src.utils.logger import setup_app_logger

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="復元B モデル（Diffusion）学習")
    parser.add_argument("--data_dir", type=str, default="data/train")
    parser.add_argument("--output_dir", type=str, default="weights/restore_b")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model_channels", type=int, default=128)
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--inference_steps", type=int, default=50)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--resume", type=str, default=None)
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
    model: ConditionalDiffusionRestore,
    loader,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0

    for batch in loader:
        clean = batch["clean"].to(device)
        degraded = batch["degraded"].to(device)
        ink_mask = batch.get("ink_mask", torch.zeros_like(degraded[:, :1])).to(device)
        damage_map = batch.get("damage_map", torch.zeros_like(degraded[:, :1])).to(device)

        # 条件テンソル: degraded(3) + ink_mask(1) + damage_map(1)
        cond = torch.cat([degraded, ink_mask, damage_map], dim=1)

        optimizer.zero_grad()
        loss = model.compute_loss(clean, cond)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n += 1

    return total_loss / max(n, 1)


@torch.no_grad()
def _validate(
    model: ConditionalDiffusionRestore,
    loader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n = 0

    for batch in loader:
        clean = batch["clean"].to(device)
        degraded = batch["degraded"].to(device)
        ink_mask = batch.get("ink_mask", torch.zeros_like(degraded[:, :1])).to(device)
        damage_map = batch.get("damage_map", torch.zeros_like(degraded[:, :1])).to(device)
        cond = torch.cat([degraded, ink_mask, damage_map], dim=1)
        total_loss += model.compute_loss(clean, cond).item()
        n += 1

    return total_loss / max(n, 1)


def main() -> None:
    args = _parse_args()
    setup_app_logger("train_restore_b", level=logging.INFO)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("デバイス: %s", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = ConditionalDiffusionRestore(
        model_channels=args.model_channels,
        num_res_blocks=2,
        diffusion_steps=args.diffusion_steps,
        inference_steps=args.inference_steps,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("パラメータ数: %d (%.1fM)", total_params, total_params / 1e6)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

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
        train_loss = _train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            "Epoch %d/%d | train_loss=%.6f | %.1fs",
            epoch + 1, args.epochs, train_loss, elapsed,
        )

        if (epoch + 1) % args.val_interval == 0:
            val_loss = _validate(model, val_loader, device)
            logger.info("  Val | loss=%.6f", val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), output_dir / "best_restore_b.pth")
                logger.info("  ベストモデル保存 (val=%.6f)", best_val_loss)

        if (epoch + 1) % args.save_interval == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                output_dir / f"restore_b_epoch{epoch + 1:04d}.pth",
            )

    logger.info("学習完了。最良検証損失: %.6f", best_val_loss)


if __name__ == "__main__":
    main()
