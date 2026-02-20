"""不確実性マップ生成モジュール。

復元B の複数候補から不確実性マップを算出する。
不確実性が高い領域 = 候補間で解釈が分かれる = 推定に自信がない領域。
"""

from __future__ import annotations

import torch
import torch.nn as nn


def compute_uncertainty_from_candidates(
    candidates: list[torch.Tensor],
) -> torch.Tensor:
    """複数の復元候補からピクセル単位の不確実性を算出する。

    方法: 各ピクセル位置で候補間の分散（ばらつき）を計算する。
    分散が大きい = モデルの出力が安定しない = 不確実性が高い。

    直感的な意味:
        不確実性が低い領域 → 候補がほぼ一致 → 信頼できる補完
        不確実性が高い領域 → 候補がバラバラ → 複数解釈が可能

    Args:
        candidates: 復元候補のリスト。
                    各要素は shape=(B, 3, H, W), range=[0, 1]。

    Returns:
        不確実性マップ。shape=(B, 1, H, W), range=[0, 1]。
        0=確実（候補が一致）、1=最大不確実（候補がバラバラ）。

    Raises:
        ValueError: candidates が空の場合。
    """
    if not candidates:
        raise ValueError("candidates は空にできません")
    if len(candidates) == 1:
        # 候補が 1 つなら分散は 0（不確実性なし）
        B, _, H, W = candidates[0].shape
        return torch.zeros(B, 1, H, W, device=candidates[0].device)

    stacked = torch.stack(candidates, dim=0)  # (N, B, 3, H, W)
    var = stacked.var(dim=0)  # (B, 3, H, W)

    # RGB チャンネルの分散を平均してグレースケールに
    uncertainty = var.mean(dim=1, keepdim=True)  # (B, 1, H, W)

    # [0, 1] に正規化
    max_val = uncertainty.max().clamp(min=1e-8)
    return (uncertainty / max_val).clamp(0.0, 1.0)


def compute_uncertainty_mc_dropout(
    model: nn.Module,
    image: torch.Tensor,
    n_samples: int = 10,
) -> torch.Tensor:
    """Monte Carlo Dropout による不確実性推定。

    学習時に使う Dropout（ランダムにニューロンを無効化する正則化）を
    推論時にも有効にしたまま、同じ入力に対して複数回推論する。
    出力のばらつきがそのまま不確実性の指標になる。

    Dropout が毎回異なるニューロンを無効化するため、
    モデルが「自信のない」領域ほど出力がぶれる。

    Args:
        model: Dropout 層を含むモデル。train() モードで呼ぶこと。
        image: 入力画像。shape=(B, C, H, W)。
        n_samples: サンプリング回数。多いほど安定するが遅くなる。

    Returns:
        不確実性マップ。shape=(B, 1, H, W), range=[0, 1]。
    """
    model.train()  # Dropout を有効化

    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(n_samples):
            out = model(image)
            if isinstance(out, torch.Tensor):
                outputs.append(out)
            else:
                # RestorationResultA/B の場合は restored を使う
                outputs.append(out.restored if hasattr(out, "restored") else out.candidates[0])

    model.eval()
    return compute_uncertainty_from_candidates(outputs)


def visualize_uncertainty(
    uncertainty: torch.Tensor,
    colormap: str = "jet",
) -> torch.Tensor:
    """不確実性マップを RGB カラーマップ画像に変換する。

    不確実性が低い（青）→ 高い（赤）のグラデーション。
    jet カラーマップを近似的に実装する。

    Args:
        uncertainty: 不確実性マップ。shape=(B, 1, H, W), range=[0, 1]。
        colormap: 使用するカラーマップ（"jet" のみサポート）。

    Returns:
        RGB カラーマップ画像。shape=(B, 3, H, W), range=[0, 1]。
    """
    u = uncertainty.squeeze(1)  # (B, H, W)

    # Jet カラーマップの近似（低=青、中=緑、高=赤）
    r = torch.clamp(1.5 - torch.abs(4.0 * u - 3.0), 0.0, 1.0)
    g = torch.clamp(1.5 - torch.abs(4.0 * u - 2.0), 0.0, 1.0)
    b = torch.clamp(1.5 - torch.abs(4.0 * u - 1.0), 0.0, 1.0)

    return torch.stack([r, g, b], dim=1)  # (B, 3, H, W)


def uncertainty_weighted_mean(
    candidates: list[torch.Tensor],
    uncertainty: torch.Tensor,
) -> torch.Tensor:
    """不確実性の逆数で重み付けした候補の加重平均を計算する。

    不確実性が低い候補（確かな予測）を強調した平均値を返す。
    GUI での「最良推定」表示に使用する。

    Args:
        candidates: 復元候補リスト。各 shape=(B, 3, H, W)。
        uncertainty: 不確実性マップ。shape=(B, 1, H, W)。

    Returns:
        加重平均画像。shape=(B, 3, H, W)。
    """
    weights = 1.0 / (uncertainty + 1e-6)  # (B, 1, H, W)
    weighted_sum = sum(c * weights for c in candidates)
    return (weighted_sum / (weights * len(candidates))).clamp(0.0, 1.0)
