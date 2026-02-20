"""マルチタスクセグメンテーション CNNモジュール。

前景（残存墨）・裏写り・欠損度・紙地を同時に推定する
4 ヘッド構成の U-Net ベースモデル。

裏写り除去研究では前景と裏写りの濃度が近いことが
最大の難点とされるため、マルチタスク学習により
両者の微妙な差異を学習させる。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.types import SegmentationResult


class _ConvBlock(nn.Module):
    """基本畳み込みブロック: conv→BN→ReLU→conv→BN→ReLU"""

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


class _AttentionGate(nn.Module):
    """Attention Gate。

    スキップ接続に注意機構を加え、デコーダが重要な領域に
    集中できるようにする。
    細い筆画（ハネ・ハライ）の検出精度向上に寄与する。

    参照: Attention U-Net (Oktay et al. 2018)
    """

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g: ゲート信号（デコーダ側）。
            x: スキップ接続特徴マップ（エンコーダ側）。

        Returns:
            注意重み付きスキップ特徴マップ。
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # サイズを合わせる
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        alpha = self.psi(self.relu(g1 + x1))
        return x * alpha


class _UpBlock(nn.Module):
    """デコーダの 1 段分（アップサンプル + Attention Gate + スキップ接続 + 畳み込み）。"""

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.use_attention = use_attention
        if use_attention:
            self.att = _AttentionGate(in_ch // 2, skip_ch, skip_ch // 2)
        self.conv = _ConvBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_h = skip.shape[2] - x.shape[2]
        diff_w = skip.shape[3] - x.shape[3]
        x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2,
                      diff_h // 2, diff_h - diff_h // 2))
        if self.use_attention:
            skip = self.att(x, skip)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class _SegHead(nn.Module):
    """セグメンテーション出力ヘッド。

    conv(3×3) → BN → ReLU → conv(1×1) → Sigmoid/Tanh で
    タスク固有の出力マップを生成する。
    """

    def __init__(self, in_ch: int, out_ch: int, activation: str = "sigmoid") -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 2, out_ch, kernel_size=1),
        )
        if activation == "sigmoid":
            self.act: nn.Module = nn.Sigmoid()
        elif activation == "tanh":
            self.act = nn.Tanh()
        else:
            self.act = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class MultiTaskSegNet(nn.Module):
    """前景・裏写り・欠損度・紙地を同時推定するマルチタスク CNN。

    ROI 内のピクセルを以下の 4 つに分類・推定する：
        1. 残存墨マスク (ink_mask): 表面の墨が残っている確率
        2. 裏写りマスク (showthrough_mask): 裏面の墨が透けている確率
        3. 欠損度マップ (damage_map): 筆画が欠損・かすれている度合い
        4. 紙地推定 (background): 墨・裏写りを除去した背景（RGB）

    裏写り除去研究では、前景と裏写りの強度（濃さ）が近いことが
    識別の最大の難点とされる。本モデルではマルチタスク学習により
    「墨」と「裏写り」の微妙な差異を区別する特徴を獲得する。

    構造は U-Net ベースで、デコーダの末端が 4 つのヘッドに分岐する。
    共有エンコーダで画像特徴を抽出し、各ヘッドがタスク固有の出力を生成する。

    入力: RGB 画像パッチ (B, 3, 512, 512)
    出力: SegmentationResult（4 つのテンソルをまとめたデータクラス）
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_filters: int = 64,
        use_attention: bool = True,
    ) -> None:
        """
        Args:
            in_channels: 入力チャンネル数。
            base_filters: 基底フィルタ数。
            use_attention: Attention Gate を使用するか。
                           True にすると、スキップ接続で「重要な領域」に
                           注意を集中させ、細かい筆画の検出精度が向上する。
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

        # Shared decoder
        self.dec4 = _UpBlock(f * 16, f * 8, f * 8, use_attention)
        self.dec3 = _UpBlock(f * 8, f * 4, f * 4, use_attention)
        self.dec2 = _UpBlock(f * 4, f * 2, f * 2, use_attention)
        self.dec1 = _UpBlock(f * 2, f, f, use_attention)

        # 4 つのタスクヘッド
        self.head_ink = _SegHead(f, 1, activation="sigmoid")           # 残存墨マスク
        self.head_showthrough = _SegHead(f, 1, activation="sigmoid")   # 裏写りマスク
        self.head_damage = _SegHead(f, 1, activation="sigmoid")        # 欠損度マップ
        self.head_background = _SegHead(f, 3, activation="sigmoid")    # 紙地推定（RGB）

    def forward(self, x: torch.Tensor) -> SegmentationResult:
        """順伝播。4 つのマスク・マップを同時に出力する。

        Args:
            x: 入力パッチ。shape=(B, 3, 512, 512), range=[0, 1]。

        Returns:
            SegmentationResult:
                ink_mask: (B, 1, 512, 512) 残存墨確率
                showthrough_mask: (B, 1, 512, 512) 裏写り確率
                damage_map: (B, 1, 512, 512) 欠損度
                background: (B, 3, 512, 512) 紙地推定
        """
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Shared decoder
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        return SegmentationResult(
            ink_mask=self.head_ink(d1),
            showthrough_mask=self.head_showthrough(d1),
            damage_map=self.head_damage(d1),
            background=self.head_background(d1),
        )
