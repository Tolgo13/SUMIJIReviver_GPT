"""共通型定義モジュール。

Agent 0 が定義し、全Agentが参照する共通データクラス群。
変更は Agent 0 経由で申請すること。

テンソル規約:
    shape = (B, C, H, W), dtype=float32, range=[0.0, 1.0]
    B=バッチ, C=チャンネル(RGB=3, Gray=1), H=高さ, W=幅
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class SegmentationResult:
    """セグメンテーション結果を格納するデータクラス。

    Agent 2 が生成し、Agent 3・Agent 4 が消費する。
    全テンソルは shape=(B, C, H, W), dtype=float32, range=[0.0, 1.0] を保証すること。

    Attributes:
        ink_mask: 残存墨の確率マップ。1に近いほど墨が残存。shape=(B, 1, H, W)。
        showthrough_mask: 裏写り成分の確率マップ。1に近いほど裏写り。shape=(B, 1, H, W)。
        damage_map: 欠損度マップ。1に近いほど筆画が欠損。shape=(B, 1, H, W)。
        background: 推定された紙地（背景照明・テクスチャ）。shape=(B, 3, H, W)。
    """

    ink_mask: torch.Tensor
    showthrough_mask: torch.Tensor
    damage_map: torch.Tensor
    background: torch.Tensor

    def validate(self) -> None:
        """テンソル形状と値域を検証する。

        Returns:
            なし。不正な場合は ValueError を送出する。
        """
        for name, tensor in [
            ("ink_mask", self.ink_mask),
            ("showthrough_mask", self.showthrough_mask),
            ("damage_map", self.damage_map),
        ]:
            if tensor.ndim != 4:
                raise ValueError(f"{name} は4次元テンソルである必要があります: {tensor.shape}")
            if tensor.shape[1] != 1:
                raise ValueError(f"{name} のチャンネル数は1である必要があります: {tensor.shape}")
            if tensor.min() < -1e-5 or tensor.max() > 1.0 + 1e-5:
                raise ValueError(f"{name} の値域が[0,1]を超えています: [{tensor.min():.4f}, {tensor.max():.4f}]")

        if self.background.ndim != 4 or self.background.shape[1] != 3:
            raise ValueError(f"background は shape=(B, 3, H, W) である必要があります: {self.background.shape}")


@dataclass
class RestorationResultA:
    """復元A（保守的強調）の出力データクラス。

    Agent 3 が生成し、Agent 5（GUI）が消費する。
    筆画を増やさない「閲覧補助画像」としての出力。

    Attributes:
        restored: 復元画像。shape=(B, 3, H, W), range=[0, 1]。
        diff_layer: 差分レイヤ。shape=(B, 3, H, W)。
                    正値=明るくした箇所、負値=暗くした箇所。
    """

    restored: torch.Tensor
    diff_layer: torch.Tensor

    def validate(self) -> None:
        """テンソル形状を検証する。

        Returns:
            なし。不正な場合は ValueError を送出する。
        """
        for name, tensor in [("restored", self.restored), ("diff_layer", self.diff_layer)]:
            if tensor.ndim != 4:
                raise ValueError(f"{name} は4次元テンソルである必要があります: {tensor.shape}")
            if tensor.shape[1] != 3:
                raise ValueError(f"{name} のチャンネル数は3である必要があります: {tensor.shape}")


@dataclass
class RestorationResultB:
    """復元B（推定補完・生成）の出力データクラス。

    Agent 4 が生成し、Agent 5（GUI）が消費する。
    欠損筆画の「推定候補」としての出力。常に不確実性マップを伴う。

    Attributes:
        candidates: 復元候補リスト。各要素は shape=(B, 3, H, W)。
                    複数候補を提示し、「唯一の正解」を主張しない。
        uncertainty: 不確実性マップ。shape=(B, 1, H, W), range=[0, 1]。
                     0=確実（候補が一致）、1=最大不確実（候補がバラバラ）。
        diff_layer: 平均候補と元画像の差分。shape=(B, 3, H, W)。
    """

    candidates: list[torch.Tensor]
    uncertainty: torch.Tensor
    diff_layer: torch.Tensor

    def validate(self) -> None:
        """テンソル形状を検証する。

        Returns:
            なし。不正な場合は ValueError を送出する。
        """
        if not self.candidates:
            raise ValueError("candidates は空にできません")
        for i, cand in enumerate(self.candidates):
            if cand.ndim != 4 or cand.shape[1] != 3:
                raise ValueError(f"candidates[{i}] は shape=(B, 3, H, W) である必要があります: {cand.shape}")
        if self.uncertainty.ndim != 4 or self.uncertainty.shape[1] != 1:
            raise ValueError(f"uncertainty は shape=(B, 1, H, W) である必要があります: {self.uncertainty.shape}")


@dataclass
class ProcessingLog:
    """処理来歴ログデータクラス。

    Agent 7 が管理し、全Agentの処理パラメータを記録する。
    科学的再現性と文化財倫理のための来歴情報。

    Attributes:
        model_id: モデル識別名（例："swinir_restore_a_v1"）。
        weight_hash: 重みファイルのSHA256ハッシュ（64文字16進数）。
        parameters: 使用した全パラメータの辞書。
        timestamp: 処理日時（ISO 8601形式、UTC）。
        input_hash: 入力画像のSHA256ハッシュ。
        pipeline_version: パイプラインのバージョン文字列。
    """

    model_id: str
    weight_hash: str
    parameters: dict
    timestamp: str
    input_hash: str
    pipeline_version: str
