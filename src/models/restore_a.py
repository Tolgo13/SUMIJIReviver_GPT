"""SwinIR ベースの保守的画像復元モデル（復元A）。

裏写り抑制・コントラスト改善・かすれ補正を行うが
「筆画を新たに生成しない」ことが絶対原則。

SwinIR 参照実装:
    Liang et al., "SwinIR: Image Restoration Using Swin Transformer", ICCV 2021
    https://arxiv.org/abs/2108.10257
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.types import RestorationResultA


# ---------------------------------------------------------------------------
# ウィンドウ操作ユーティリティ
# ---------------------------------------------------------------------------

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """特徴マップをウィンドウに分割する。

    Args:
        x: shape=(B, H, W, C)。
        window_size: ウィンドウの一辺のサイズ。

    Returns:
        shape=(num_windows * B, window_size, window_size, C)。
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


def window_reverse(
    windows: torch.Tensor,
    window_size: int,
    H: int,
    W: int,
) -> torch.Tensor:
    """分割したウィンドウを元の特徴マップに戻す。

    Args:
        windows: shape=(num_windows * B, window_size, window_size, C)。
        window_size: ウィンドウの一辺のサイズ。
        H, W: 元の特徴マップのサイズ。

    Returns:
        shape=(B, H, W, C)。
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ---------------------------------------------------------------------------
# Window Attention with Relative Position Bias
# ---------------------------------------------------------------------------

class WindowAttention(nn.Module):
    """ウィンドウ内マルチヘッド自己注意（相対位置バイアス付き）。

    Swin Transformer の核心。各ウィンドウ内でのみ注意を計算するため
    計算量が画像サイズに対して線形になる。
    相対位置バイアスにより位置情報を保持する。
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = (window_size, window_size)
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        # 相対位置バイアステーブル: (2W-1)^2 × num_heads
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * window_size - 1) * (2 * window_size - 1),
                num_heads,
            )
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # 相対位置インデックスを事前計算
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, Wh, Ww)
        coords_flat = coords.flatten(1)  # (2, N)
        relative = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, N, N)
        relative = relative.permute(1, 2, 0).contiguous()  # (N, N, 2)
        relative[:, :, 0] += window_size - 1
        relative[:, :, 1] += window_size - 1
        relative[:, :, 0] *= 2 * window_size - 1
        idx = relative.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index", idx)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: shape=(num_windows*B, N, C) where N=window_size^2。
            mask: シフトウィンドウのアテンションマスク。
                  shape=(num_windows, N, N) または None。

        Returns:
            shape=(num_windows*B, N, C)。
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # 相対位置バイアスを加算
        bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1).permute(2, 0, 1).contiguous()  # (nH, N, N)
        attn = attn + bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------------------------------------------------------
# Swin Transformer Block (STL)
# ---------------------------------------------------------------------------

class _MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class SwinTransformerBlock(nn.Module):
    """Swin Transformer Layer (STL)。

    W-MSA（通常ウィンドウ）と SW-MSA（シフトウィンドウ）を交互に使用する。
    シフトウィンドウにより隣接ウィンドウ間の情報交換を行う。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio, drop)

    def _compute_attn_mask(self, H: int, W: int, device: torch.device) -> torch.Tensor | None:
        """SW-MSA 用のアテンションマスクを計算する。"""
        if self.shift_size == 0:
            return None

        img_mask = torch.zeros(1, H, W, 1, device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # (nW, ws, ws, 1)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        return attn_mask

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: shape=(B, H*W, C)。
            H, W: 特徴マップのサイズ。

        Returns:
            shape=(B, H*W, C)。
        """
        B, L, C = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # パディング（window_sizeの倍数に）
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, Hp, Wp, _ = x.shape

        # サイクリックシフト（SW-MSA）
        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted = x

        # ウィンドウ分割 → アテンション → 統合
        windows = window_partition(shifted, self.window_size)  # (nW*B, ws, ws, C)
        windows = windows.view(-1, self.window_size * self.window_size, C)

        attn_mask = self._compute_attn_mask(Hp, Wp, x.device)
        attn_out = self.attn(windows, mask=attn_mask)

        attn_out = attn_out.view(-1, self.window_size, self.window_size, C)
        shifted_out = window_reverse(attn_out, self.window_size, Hp, Wp)

        # 逆シフト
        if self.shift_size > 0:
            x = torch.roll(shifted_out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_out

        # パディング除去
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Residual Swin Transformer Block (RSTB)
# ---------------------------------------------------------------------------

class RSTB(nn.Module):
    """Residual Swin Transformer Block。

    複数の Swin Transformer Layer と残差接続で構成される。
    W-MSA と SW-MSA を交互に使用し、局所・広域の特徴を統合する。
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
            )
            for i in range(depth)
        ])
        # RSTB 末尾の畳み込み（残差精度向上）
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: shape=(B, H*W, C)。

        Returns:
            shape=(B, H*W, C)。
        """
        residual = x
        for layer in self.layers:
            x = layer(x, H, W)

        # Conv で空間構造を保持
        B, _, C = x.shape
        x_2d = x.transpose(1, 2).view(B, C, H, W)
        x_2d = self.conv(x_2d)
        x = x_2d.flatten(2).transpose(1, 2)
        return x + residual


# ---------------------------------------------------------------------------
# SwinIR 復元Aモデル
# ---------------------------------------------------------------------------

class SwinIRRestore(nn.Module):
    """SwinIR ベースの保守的画像復元モデル。

    SwinIR は Swin Transformer を画像復元に応用したモデルで、
    超解像・デノイズ・圧縮アーティファクト除去で強い性能を持つ。
    GANベースのモデルと異なり学習が安定しやすく、
    「入力から大きく逸脱しない」復元が得やすい。

    本モデルでは Agent 2 のセグメンテーション結果を条件入力として受け取り、
    「裏写り成分を抑制」「かすれた墨のコントラストを強調」を行う。
    残差学習（出力 = 入力 + 予測残差）により改変を最小限に抑える。

    入力:
        image: 元画像パッチ (B, 3, 512, 512)
        ink_mask: 残存墨マスク (B, 1, 512, 512)
        showthrough_mask: 裏写りマスク (B, 1, 512, 512)
    出力:
        RestorationResultA（restored + diff_layer）
    """

    def __init__(
        self,
        in_channels: int = 5,
        embed_dim: int = 180,
        depths: list[int] | None = None,
        num_heads: list[int] | None = None,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: 入力チャンネル数（RGB=3 + ink_mask=1 + showthrough=1 = 5）。
            embed_dim: Transformer 内部の特徴次元数。
            depths: 各 RSTB の Swin Transformer Layer 数。
            num_heads: 各 RSTB の注意ヘッド数。
            window_size: ウィンドウサイズ（ピクセル）。
            mlp_ratio: MLP の隠れ層倍率。
            drop_rate: ドロップアウト率。
            attn_drop_rate: アテンションドロップアウト率。
        """
        super().__init__()
        self.window_size = window_size
        self.embed_dim = embed_dim

        if depths is None:
            depths = [6, 6, 6, 6, 6, 6]
        if num_heads is None:
            num_heads = [6, 6, 6, 6, 6, 6]

        assert len(depths) == len(num_heads), "depths と num_heads の長さが一致しません"

        # 浅い特徴抽出（入力を embed_dim 次元に射影）
        self.conv_first = nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1)

        # 深い特徴抽出（RSTB スタック）
        self.rstb_blocks = nn.ModuleList([
            RSTB(
                dim=embed_dim,
                depth=d,
                num_heads=h,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
            )
            for d, h in zip(depths, num_heads)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # 深い特徴の結合畳み込み
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)

        # 再構成ヘッド（embed_dim → 3チャンネル残差）
        self.conv_last = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(embed_dim // 2, 3, kernel_size=3, padding=1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _pad_to_window_multiple(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, int, int]:
        """H, W を window_size の倍数にパディングする。"""
        _, _, H, W = x.shape
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, pad_r, 0, pad_b))
        return x, pad_b, pad_r

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """RSTB スタックで深い特徴を抽出する。"""
        _, _, H, W = x.shape

        # (B, C, H, W) → (B, H*W, C)
        feat = x.flatten(2).transpose(1, 2)

        for block in self.rstb_blocks:
            feat = block(feat, H, W)

        feat = self.norm(feat)

        # (B, H*W, C) → (B, C, H, W)
        return feat.transpose(1, 2).view(-1, self.embed_dim, H, W)

    def forward(
        self,
        image: torch.Tensor,
        ink_mask: torch.Tensor,
        showthrough_mask: torch.Tensor,
    ) -> RestorationResultA:
        """順伝播。復元画像と差分レイヤを出力する。

        処理の流れ:
        1. image, ink_mask, showthrough_mask をチャンネル方向に結合 → (B, 5, H, W)
        2. 浅い特徴抽出（3×3 conv）
        3. Swin Transformer（RSTB スタック）で深い特徴を抽出
        4. 残差学習: 出力 = 元画像RGB + 予測された残差（変化分のみ学習）
        5. 差分レイヤ = 出力 - 入力

        Args:
            image: 元画像パッチ。shape=(B, 3, H, W), range=[0, 1]。
            ink_mask: 残存墨マスク。shape=(B, 1, H, W)。
            showthrough_mask: 裏写りマスク。shape=(B, 1, H, W)。

        Returns:
            RestorationResultA:
                restored: 復元画像 (B, 3, H, W)
                diff_layer: 差分 (B, 3, H, W) 正値=明るくした、負値=暗くした
        """
        _, _, H_orig, W_orig = image.shape

        # 5 チャンネル入力を構成
        x = torch.cat([image, ink_mask, showthrough_mask], dim=1)  # (B, 5, H, W)

        # window_size の倍数にパディング
        x, pad_b, pad_r = self._pad_to_window_multiple(x)
        _, _, Hp, Wp = x.shape

        # 浅い特徴抽出
        feat_shallow = self.conv_first(x)  # (B, embed_dim, Hp, Wp)

        # 深い特徴抽出（RSTB）
        feat_deep = self.forward_features(feat_shallow)  # (B, embed_dim, Hp, Wp)
        feat_deep = self.conv_after_body(feat_deep) + feat_shallow  # 残差

        # 残差予測（変化分のみ学習）
        residual = self.conv_last(feat_deep)  # (B, 3, Hp, Wp)

        # パディング除去
        if pad_b > 0 or pad_r > 0:
            residual = residual[:, :, :H_orig, :W_orig]

        # 出力 = 元画像 + 残差（改変最小原則）
        restored = (image + residual).clamp(0.0, 1.0)
        diff_layer = restored - image  # 正=明るくした、負=暗くした

        return RestorationResultA(
            restored=restored,
            diff_layer=diff_layer,
        )
