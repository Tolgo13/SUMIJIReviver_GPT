"""パッチ分割・統合モジュール。

大きな文書画像を GPU メモリに収まるパッチに分割し、
推論後に元の画像サイズに統合する。
オーバーラップ領域は線形ブレンドでアーティファクトを防止する。
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


def split_to_patches(
    image: "torch.Tensor",
    patch_size: int = 512,
    overlap: int = 64,
) -> "tuple[list[torch.Tensor], list[tuple[int, int]]]":
    """画像をオーバーラップ付きパッチに分割する。

    大きな文書画像（400-600dpi 全体）は GPU メモリに載らないため、
    小さなパッチに分割して推論し、後で統合する。
    オーバーラップはパッチ境界のアーティファクト（つなぎ目の不連続）を防ぐ。

    Args:
        image: 入力テンソル。shape=(1, C, H, W), dtype=float32, range=[0,1]。
               バッチサイズ B=1 を前提とする（文書1枚を処理する場合）。
        patch_size: パッチの一辺のピクセル数。512 が標準。
        overlap: 隣接パッチとの重なりピクセル数。64 が標準。
                 パッチサイズより小さくなければならない。

    Returns:
        tuple:
            - patches: パッチのリスト。各要素は shape=(1, C, patch_size, patch_size)。
              画像端で patch_size に満たない場合はパディングする。
            - positions: 各パッチの元画像上の左上座標 (y, x) のリスト。
              merge_patches に渡す際に必要。

    Raises:
        ValueError: overlap が patch_size 以上の場合。
    """
    import torch  # 遅延インポート
    if overlap >= patch_size:
        raise ValueError(f"overlap ({overlap}) は patch_size ({patch_size}) より小さくなければなりません")

    _, C, H, W = image.shape
    stride = patch_size - overlap

    patches: list[torch.Tensor] = []
    positions: list[tuple[int, int]] = []

    # 画像を余すことなく覆うパッチ数を計算
    n_h = max(1, math.ceil((H - overlap) / stride))
    n_w = max(1, math.ceil((W - overlap) / stride))

    for i in range(n_h):
        for j in range(n_w):
            y = min(i * stride, max(0, H - patch_size))
            x = min(j * stride, max(0, W - patch_size))

            patch = image[:, :, y:y + patch_size, x:x + patch_size]

            # 画像端でサイズが足りない場合はゼロパディング
            pad_h = patch_size - patch.shape[2]
            pad_w = patch_size - patch.shape[3]
            if pad_h > 0 or pad_w > 0:
                patch = torch.nn.functional.pad(patch, (0, pad_w, 0, pad_h))

            patches.append(patch)
            positions.append((y, x))

    logger.debug(
        "パッチ分割: 画像 (%d, %d) → %d パッチ (patch_size=%d, overlap=%d)",
        H, W, len(patches), patch_size, overlap
    )
    return patches, positions


def merge_patches(
    patches: "list[torch.Tensor]",
    positions: list[tuple[int, int]],
    original_size: tuple[int, int],
    overlap: int = 64,
) -> "torch.Tensor":
    """パッチを元の画像サイズに統合する。

    オーバーラップ領域は線形ブレンドで滑らかに接続する。
    これにより、パッチ境界の不自然な線が防止される。

    実装の仕組み:
        各ピクセルに対して、そのピクセルが含まれる全パッチの値を
        ウェイトの合計で割る（重み付き平均）。
        ウェイトは中心に近いほど高くなる線形ランプを使用する。

    Args:
        patches: 推論済みパッチのリスト。各 shape=(1, C, patch_size, patch_size)。
        positions: 各パッチの元画像上の左上座標 (y, x)。split_to_patches の出力に対応。
        original_size: 元画像のサイズ (H, W)。
        overlap: オーバーラップ幅。split_to_patches と同じ値を使うこと。

    Returns:
        統合後のテンソル。shape=(1, C, H, W)。

    Raises:
        ValueError: patches と positions の長さが異なる場合。
    """
    import torch  # 遅延インポート
    if len(patches) != len(positions):
        raise ValueError(
            f"patches ({len(patches)}) と positions ({len(positions)}) の長さが一致しません"
        )

    H, W = original_size
    _, C, patch_h, patch_w = patches[0].shape
    device = patches[0].device

    output = torch.zeros(1, C, H, W, device=device)
    weight_sum = torch.zeros(1, 1, H, W, device=device)

    # パッチ内のウェイトマップ（中心が高い線形ランプ）
    weight_map = _create_weight_map(patch_h, patch_w, overlap, device)

    for patch, (y, x) in zip(patches, positions):
        # パッチが画像境界をはみ出す場合はクリップ
        actual_h = min(patch_h, H - y)
        actual_w = min(patch_w, W - x)

        output[:, :, y:y + actual_h, x:x + actual_w] += (
            patch[:, :, :actual_h, :actual_w] * weight_map[:, :, :actual_h, :actual_w]
        )
        weight_sum[:, :, y:y + actual_h, x:x + actual_w] += (
            weight_map[:, :, :actual_h, :actual_w]
        )

    # ゼロ除算を防ぎつつ正規化
    weight_sum = torch.clamp(weight_sum, min=1e-8)
    output = output / weight_sum

    logger.debug("パッチ統合: %d パッチ → 画像 (%d, %d)", len(patches), H, W)
    return output


def _create_weight_map(
    h: int,
    w: int,
    overlap: int,
    device: "torch.device",
) -> "torch.Tensor":
    """パッチ内の重み付きマップを生成する。

    中心付近が 1.0、端付近がほぼ 0.0 になる線形ランプ。
    オーバーラップ領域でのブレンドを滑らかにするために使用する。

    Args:
        h: パッチの高さ。
        w: パッチの幅。
        overlap: オーバーラップ幅。ランプの傾きに使用する。
        device: テンソルを置くデバイス。

    Returns:
        重みマップ。shape=(1, 1, h, w)、range=[0, 1]。
    """
    import torch  # 遅延インポート
    ramp_h = torch.ones(h, device=device)
    ramp_w = torch.ones(w, device=device)

    if overlap > 0:
        for i in range(min(overlap, h)):
            ramp_h[i] = (i + 1) / (overlap + 1)
            ramp_h[h - 1 - i] = (i + 1) / (overlap + 1)
        for j in range(min(overlap, w)):
            ramp_w[j] = (j + 1) / (overlap + 1)
            ramp_w[w - 1 - j] = (j + 1) / (overlap + 1)

    weight_map = torch.outer(ramp_h, ramp_w)
    return weight_map.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
