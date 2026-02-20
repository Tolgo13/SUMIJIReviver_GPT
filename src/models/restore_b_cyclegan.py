"""CycleGAN による裏写り除去・画像変換モデル（比較用実装）。

CycleGAN の仕組み:
    - 2 つのドメイン（劣化 ↔ きれいな画像）間の変換を
      ペアデータなしで学習する。
    - cycle consistency 損失: 「劣化→きれい→劣化」で元に戻ることを保証。
    - 古文書の show-through 除去で研究実績あり。

⚠️ リスク:
    - GAN は学習が不安定になりやすい
    - cycle consistency だけでは文字内容の保証がない
    - このモデルの出力は復元B（候補提示）用途に限定する

参照:
    Zhu et al., "Unpaired Image-to-Image Translation using Cycle-Consistent
    Adversarial Networks", ICCV 2017
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Generator: ResNet ベース
# ---------------------------------------------------------------------------

class _ResNetBlock(nn.Module):
    """ResNet の残差ブロック（生成器用）。"""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3),
            nn.InstanceNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CycleGANGenerator(nn.Module):
    """CycleGAN の生成器（ResNet ベース）。

    エンコーダ → n_res_blocks 個の残差ブロック → デコーダ の構造。
    Instance Normalization により小バッチでも安定して学習できる。

    入力: (B, 3, H, W)
    出力: (B, 3, H, W)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_filters: int = 64,
        n_res_blocks: int = 9,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []

        # エンコーダ
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_filters, 7),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True),
        ]
        ch = base_filters
        for _ in range(2):
            layers += [
                nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1),
                nn.InstanceNorm2d(ch * 2),
                nn.ReLU(inplace=True),
            ]
            ch *= 2

        # 変換ブロック
        for _ in range(n_res_blocks):
            layers.append(_ResNetBlock(ch))

        # デコーダ
        for _ in range(2):
            layers += [
                nn.ConvTranspose2d(ch, ch // 2, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(ch // 2),
                nn.ReLU(inplace=True),
            ]
            ch //= 2

        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ch, 3, 7),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 入力画像。shape=(B, 3, H, W), range=[0, 1]（→ [-1, 1] に変換）。

        Returns:
            変換画像。shape=(B, 3, H, W), range=[0, 1]。
        """
        # [0,1] → [-1,1]
        x_norm = x * 2.0 - 1.0
        out = self.model(x_norm)
        # [-1,1] → [0,1]
        return (out + 1.0) / 2.0


# ---------------------------------------------------------------------------
# Discriminator: PatchGAN
# ---------------------------------------------------------------------------

class CycleGANDiscriminator(nn.Module):
    """CycleGAN の識別器（PatchGAN）。

    PatchGAN は画像全体ではなく局所パッチが「本物か偽物か」を判定する。
    局所テクスチャの判定に特化しており、文書画像に適している。

    最終層は sigmoid を通さず Hinge 損失または LSGAN 損失で学習する。
    """

    def __init__(self, in_channels: int = 3, base_filters: int = 64) -> None:
        super().__init__()

        def _block(in_ch: int, out_ch: int, stride: int = 2, norm: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, 4, stride, 1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *_block(in_channels, base_filters, norm=False),
            *_block(base_filters, base_filters * 2),
            *_block(base_filters * 2, base_filters * 4),
            *_block(base_filters * 4, base_filters * 8, stride=1),
            nn.Conv2d(base_filters * 8, 1, 4, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 入力画像。shape=(B, 3, H, W), range=[0, 1]。

        Returns:
            パッチスコアマップ。shape=(B, 1, H', W')。
            高いほど「本物」に近いと判定。
        """
        x_norm = x * 2.0 - 1.0
        return self.model(x_norm)


# ---------------------------------------------------------------------------
# CycleGAN 損失関数
# ---------------------------------------------------------------------------

class CycleGANLoss(nn.Module):
    """CycleGAN の複合損失（GAN 損失 + Cycle 損失 + Identity 損失）。

    GAN 損失: 生成器が識別器を騙せるか（LSGAN を使用）
    Cycle 損失: A→B→A で元に戻れるか（L1）
    Identity 損失: B→B で変わらないか（正則化）
    """

    def __init__(
        self,
        lambda_cycle: float = 10.0,
        lambda_identity: float = 5.0,
    ) -> None:
        super().__init__()
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity

    def generator_loss(
        self,
        disc_fake: torch.Tensor,
    ) -> torch.Tensor:
        """生成器の GAN 損失（LSGAN）。"""
        return F.mse_loss(disc_fake, torch.ones_like(disc_fake))

    def discriminator_loss(
        self,
        disc_real: torch.Tensor,
        disc_fake: torch.Tensor,
    ) -> torch.Tensor:
        """識別器の損失（LSGAN）。"""
        loss_real = F.mse_loss(disc_real, torch.ones_like(disc_real))
        loss_fake = F.mse_loss(disc_fake, torch.zeros_like(disc_fake))
        return (loss_real + loss_fake) * 0.5

    def cycle_loss(
        self,
        real: torch.Tensor,
        recovered: torch.Tensor,
    ) -> torch.Tensor:
        """Cycle consistency 損失（L1）。"""
        return F.l1_loss(recovered, real) * self.lambda_cycle

    def identity_loss(
        self,
        real: torch.Tensor,
        same: torch.Tensor,
    ) -> torch.Tensor:
        """Identity 損失（L1）。"""
        return F.l1_loss(same, real) * self.lambda_identity


# ---------------------------------------------------------------------------
# CycleGANRestore（ラッパー）
# ---------------------------------------------------------------------------

class CycleGANRestore(nn.Module):
    """CycleGAN による裏写り除去・比較用実装。

    G_A: 劣化画像 → きれいな画像
    G_B: きれいな画像 → 劣化画像（Cycle 学習用）
    D_A: きれいな画像の識別器
    D_B: 劣化画像の識別器

    推論時は G_A のみ使用する。
    """

    def __init__(
        self,
        base_filters: int = 64,
        n_res_blocks: int = 9,
    ) -> None:
        super().__init__()
        self.G_A = CycleGANGenerator(n_res_blocks=n_res_blocks, base_filters=base_filters)
        self.G_B = CycleGANGenerator(n_res_blocks=n_res_blocks, base_filters=base_filters)
        self.D_A = CycleGANDiscriminator(base_filters=base_filters)
        self.D_B = CycleGANDiscriminator(base_filters=base_filters)
        self.criterion = CycleGANLoss()

    def forward(self, degraded: torch.Tensor) -> torch.Tensor:
        """推論: 劣化画像 → きれいな画像。

        Args:
            degraded: 劣化画像。shape=(B, 3, H, W), range=[0, 1]。

        Returns:
            復元候補画像。shape=(B, 3, H, W), range=[0, 1]。
        """
        return self.G_A(degraded)

    def compute_generator_losses(
        self,
        real_A: torch.Tensor,
        real_B: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """生成器の学習損失を計算する。

        Args:
            real_A: 劣化画像。shape=(B, 3, H, W)。
            real_B: きれいな画像。shape=(B, 3, H, W)。

        Returns:
            損失辞書: G_A, G_B, cycle_A, cycle_B, identity_A, identity_B, total
        """
        fake_B = self.G_A(real_A)
        fake_A = self.G_B(real_B)
        recovered_A = self.G_B(fake_B)
        recovered_B = self.G_A(fake_A)
        same_B = self.G_A(real_B)
        same_A = self.G_B(real_A)

        loss_G_A = self.criterion.generator_loss(self.D_A(fake_B))
        loss_G_B = self.criterion.generator_loss(self.D_B(fake_A))
        loss_cycle_A = self.criterion.cycle_loss(real_A, recovered_A)
        loss_cycle_B = self.criterion.cycle_loss(real_B, recovered_B)
        loss_idt_A = self.criterion.identity_loss(real_B, same_B)
        loss_idt_B = self.criterion.identity_loss(real_A, same_A)

        total = loss_G_A + loss_G_B + loss_cycle_A + loss_cycle_B + loss_idt_A + loss_idt_B

        return {
            "G_A": loss_G_A, "G_B": loss_G_B,
            "cycle_A": loss_cycle_A, "cycle_B": loss_cycle_B,
            "identity_A": loss_idt_A, "identity_B": loss_idt_B,
            "total": total,
        }

    def compute_discriminator_losses(
        self,
        real_A: torch.Tensor,
        real_B: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """識別器の学習損失を計算する。"""
        with torch.no_grad():
            fake_B = self.G_A(real_A)
            fake_A = self.G_B(real_B)

        loss_D_A = self.criterion.discriminator_loss(self.D_A(real_B), self.D_A(fake_B.detach()))
        loss_D_B = self.criterion.discriminator_loss(self.D_B(real_A), self.D_B(fake_A.detach()))

        return {
            "D_A": loss_D_A,
            "D_B": loss_D_B,
            "total": loss_D_A + loss_D_B,
        }
