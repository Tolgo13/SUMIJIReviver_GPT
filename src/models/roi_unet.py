"""ROI検出用 U-Net モジュール。

文書画像パッチから「文字が書かれている行ブロック領域」を
ピクセル単位で検出する U-Net モデル。
後段の復元モデルが処理すべき範囲を限定することで
推論の高速化と余白への不要な改変を防ぐ。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    """U-Net の基本畳み込みブロック。

    conv(3×3) → BN → ReLU → conv(3×3) → BN → ReLU のシーケンス。
    エンコーダ・デコーダ双方で共通して使用する。
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock(nn.Module):
    """U-Net デコーダの 1 段分（アップサンプル + スキップ接続 + 畳み込み）。"""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = _ConvBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # スキップ接続のサイズ差をパディングで吸収
        diff_h = skip.shape[2] - x.shape[2]
        diff_w = skip.shape[3] - x.shape[3]
        x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2,
                      diff_h // 2, diff_h - diff_h // 2))
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class ROIUNet(nn.Module):
    """行ブロック単位で文字領域を検出する U-Net モデル。

    U-Net はエンコーダ（収縮パス）とデコーダ（拡張パス）を
    スキップ接続で結んだ構造で、画像の「どこに何があるか」を
    ピクセル単位で推定するセグメンテーションに適している。

    本モデルは文書画像から「文字が書かれている行ブロック領域」を
    検出し、後段の復元モデルが処理すべき範囲を限定する。
    これにより推論の高速化と、文字以外の領域を改変するリスクの低減を図る。

    入力: RGB 画像パッチ (B, 3, 512, 512)
    出力: ROI マスク (B, 1, 512, 512) — 値は 0〜1 の確率

    Architecture:
        Encoder: 4 段の畳み込みブロック（各段で解像度が半分になる）
                 conv(3×3) → BN → ReLU → conv(3×3) → BN → ReLU → MaxPool(2×2)
        Bottleneck: 最深部の畳み込みブロック
        Decoder: 4 段のアップサンプル＋スキップ接続
                 UpConv(2×2) → concat(skip) → conv(3×3) → BN → ReLU → conv(3×3) → BN → ReLU
        出力層: conv(1×1) → Sigmoid
    """

    def __init__(self, in_channels: int = 3, base_filters: int = 64) -> None:
        """
        Args:
            in_channels: 入力チャンネル数。RGB=3、グレースケール=1。
            base_filters: 最初の畳み込み層のフィルタ数。
                          段が深くなるごとに 2 倍（64→128→256→512）。
        """
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = _ConvBlock(in_channels, f)
        self.enc2 = _ConvBlock(f, f * 2)
        self.enc3 = _ConvBlock(f * 2, f * 4)
        self.enc4 = _ConvBlock(f * 4, f * 8)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = _ConvBlock(f * 8, f * 16)

        # Decoder
        self.dec4 = _UpBlock(f * 16, f * 8, f * 8)
        self.dec3 = _UpBlock(f * 8, f * 4, f * 4)
        self.dec2 = _UpBlock(f * 4, f * 2, f * 2)
        self.dec1 = _UpBlock(f * 2, f, f)

        # 出力層
        self.out_conv = nn.Conv2d(f, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """順伝播。

        Args:
            x: 入力パッチ。shape=(B, in_channels, 512, 512), range=[0, 1]。

        Returns:
            ROI マスク。shape=(B, 1, 512, 512), range=[0, 1]。
            0.5 以上が「文字領域あり」と判定される。
        """
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        return torch.sigmoid(self.out_conv(d1))

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """確率マスクをバイナリマスクに変換して返す。

        Args:
            x: 入力パッチ。
            threshold: 二値化の閾値。

        Returns:
            バイナリ ROI マスク。shape=(B, 1, H, W), dtype=bool。
        """
        with torch.no_grad():
            prob = self.forward(x)
        return prob >= threshold
