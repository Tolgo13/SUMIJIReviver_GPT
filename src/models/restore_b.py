"""復元B パイプライン。

ConditionalDiffusionRestore を包み、コピー制約・不確実性計算を統合する。
GUI（Agent 5）およびパイプライン全体（Agent 0）からの呼び出し口。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.restore_b_diffusion import ConditionalDiffusionRestore
from src.utils.types import RestorationResultB


def apply_copy_constraint(
    generated: torch.Tensor,
    original: torch.Tensor,
    ink_mask: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """コピー制約: 残存墨領域では元画像を強制的に保持する。

    生成モデルが「残っている線を変えてしまう」リスクを物理的に排除する。
    文化財用途では「復元のうまさ」より「改変の制御」が主要要件。

    具体的な処理:
        output[ink_mask > threshold] = original[ink_mask > threshold]
        output[ink_mask <= threshold] = generated[ink_mask <= threshold]

    Args:
        generated: 生成モデルの出力。shape=(B, 3, H, W)。
        original: 元画像。shape=(B, 3, H, W)。
        ink_mask: 残存墨マスク。shape=(B, 1, H, W)。Agent 2 の出力。
        threshold: マスクの閾値。これ以上の確率の領域を「残存墨」とする。

    Returns:
        コピー制約適用後の画像。shape=(B, 3, H, W)。
    """
    mask = (ink_mask > threshold).float()
    return original * mask + generated * (1.0 - mask)


class RestoreBPipeline(nn.Module):
    """復元B の推論パイプライン。

    ConditionalDiffusionRestore をラップし、
    コピー制約を保証した上で RestorationResultB を返す。

    この ラッパーを経由することでコピー制約が必ず適用される
    という設計上の保証を提供する。
    """

    def __init__(
        self,
        model_channels: int = 128,
        num_res_blocks: int = 2,
        diffusion_steps: int = 1000,
        inference_steps: int = 50,
        num_candidates: int = 3,
        damage_threshold: float = 0.5,
        copy_threshold: float = 0.5,
    ) -> None:
        """
        Args:
            model_channels: U-Net の基底チャンネル数。
            num_res_blocks: 各解像度の残差ブロック数。
            diffusion_steps: 学習時の拡散ステップ数。
            inference_steps: 推論時の DDIM ステップ数。
            num_candidates: 生成する候補数。
            damage_threshold: 欠損とみなす閾値。
            copy_threshold: コピー制約を適用する ink_mask の閾値。
        """
        super().__init__()
        self.num_candidates = num_candidates
        self.damage_threshold = damage_threshold
        self.copy_threshold = copy_threshold

        self.diffusion = ConditionalDiffusionRestore(
            model_channels=model_channels,
            num_res_blocks=num_res_blocks,
            diffusion_steps=diffusion_steps,
            inference_steps=inference_steps,
        )

    def forward(
        self,
        image: torch.Tensor,
        ink_mask: torch.Tensor,
        damage_map: torch.Tensor,
    ) -> RestorationResultB:
        """復元B パイプラインを実行する。

        Args:
            image: 元画像パッチ。shape=(B, 3, H, W), range=[0, 1]。
            ink_mask: 残存墨マスク。shape=(B, 1, H, W)。Agent 2 出力。
            damage_map: 欠損度マップ。shape=(B, 1, H, W)。Agent 2 出力。

        Returns:
            RestorationResultB:
                candidates: 候補リスト × num_candidates（コピー制約保証済み）
                uncertainty: 候補間分散から算出した不確実性マップ
                diff_layer: 平均候補と元画像の差分
        """
        result = self.diffusion(
            image=image,
            ink_mask=ink_mask,
            damage_map=damage_map,
            num_candidates=self.num_candidates,
            damage_threshold=self.damage_threshold,
        )

        # 追加コピー制約（diffusion 内でも適用済みだが二重チェック）
        constrained_candidates = [
            apply_copy_constraint(c, image, ink_mask, self.copy_threshold)
            for c in result.candidates
        ]

        # 不確実性の再計算（コピー制約後）
        stacked = torch.stack(constrained_candidates, dim=0)
        mean_cand = stacked.mean(dim=0)
        var_cand = stacked.var(dim=0)
        uncertainty = var_cand.mean(dim=1, keepdim=True).clamp(0.0, 1.0)
        max_var = uncertainty.max().clamp(min=1e-8)
        uncertainty = uncertainty / max_var

        return RestorationResultB(
            candidates=constrained_candidates,
            uncertainty=uncertainty,
            diff_layer=mean_cand - image,
        )

    def load_diffusion_weights(self, path: str, map_location: str = "cpu") -> None:
        """拡散モデルの重みをロードする。

        Args:
            path: 重みファイルのパス（.pth）。
            map_location: ロード先デバイス。
        """
        state = torch.load(path, map_location=map_location)
        if "model" in state:
            state = state["model"]
        self.diffusion.load_state_dict(state)
