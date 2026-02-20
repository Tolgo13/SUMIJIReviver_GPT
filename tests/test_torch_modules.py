"""torch 依存モジュールのユニットテスト。

patch_manager・io_handler の torch テンソル操作を検証する。

実行要件:
    - CUDA 対応環境（torch が正常にインポートできること）
    - このファイル単体で実行すること:
        py -m pytest tests/test_torch_modules.py -v

通常の pytest セッション（py -m pytest tests/）では
conftest.py の skip ロジックにより自動スキップされる。
"""

from __future__ import annotations

import numpy as np
import pytest


# ---- patch_manager.py のテスト ----

class TestSplitToPatches:
    """split_to_patches 関数のテスト。"""

    def test_returns_tuple_of_lists(self) -> None:
        """戻り値が (list[Tensor], list[tuple]) のタプルであることを確認する。"""
        import torch
        from src.preprocess.patch_manager import split_to_patches

        image = torch.ones(1, 3, 256, 256)
        patches, positions = split_to_patches(image, patch_size=128, overlap=16)

        assert isinstance(patches, list), "patches はリストであること"
        assert isinstance(positions, list), "positions はリストであること"

    def test_patch_shape(self) -> None:
        """各パッチの shape が (1, C, patch_size, patch_size) であることを確認する。"""
        import torch
        from src.preprocess.patch_manager import split_to_patches

        patch_size = 128
        image = torch.ones(1, 3, 300, 400)
        patches, _ = split_to_patches(image, patch_size=patch_size, overlap=16)

        for patch in patches:
            assert patch.shape == (1, 3, patch_size, patch_size), \
                f"パッチ shape は (1, 3, {patch_size}, {patch_size}) であること: got {patch.shape}"

    def test_positions_are_tuples(self) -> None:
        """positions の各要素が (y, x) タプルであることを確認する。"""
        import torch
        from src.preprocess.patch_manager import split_to_patches

        image = torch.ones(1, 3, 256, 256)
        _, positions = split_to_patches(image, patch_size=128, overlap=16)

        for pos in positions:
            assert len(pos) == 2, "position は (y, x) のタプルであること"
            assert pos[0] >= 0 and pos[1] >= 0, "座標は非負であること"

    def test_overlap_too_large_raises(self) -> None:
        """overlap >= patch_size の場合に ValueError が出ることを確認する。"""
        import torch
        from src.preprocess.patch_manager import split_to_patches

        image = torch.ones(1, 3, 256, 256)
        with pytest.raises(ValueError):
            split_to_patches(image, patch_size=64, overlap=64)

    def test_single_patch_small_image(self) -> None:
        """patch_size より小さい画像は 1 パッチになることを確認する。"""
        import torch
        from src.preprocess.patch_manager import split_to_patches

        image = torch.ones(1, 3, 64, 64)
        patches, positions = split_to_patches(image, patch_size=128, overlap=16)

        assert len(patches) == 1, "小さい画像は 1 パッチになること"
        assert len(positions) == 1, "position も 1 要素になること"


class TestMergePatches:
    """merge_patches 関数のテスト。"""

    def test_output_shape_matches_original(self) -> None:
        """出力 shape が original_size と一致することを確認する。"""
        import torch
        from src.preprocess.patch_manager import split_to_patches, merge_patches

        H, W = 256, 300
        image = torch.rand(1, 3, H, W)
        patches, positions = split_to_patches(image, patch_size=128, overlap=16)
        restored = merge_patches(patches, positions, (H, W), overlap=16)

        assert restored.shape == (1, 3, H, W), \
            f"出力 shape が (1, 3, {H}, {W}) であること: got {restored.shape}"

    def test_roundtrip_uniform_image(self) -> None:
        """均一色画像をパッチ分割→統合しても値が保存されることを確認する。"""
        import torch
        from src.preprocess.patch_manager import split_to_patches, merge_patches

        image = torch.ones(1, 3, 128, 128) * 0.5
        patches, positions = split_to_patches(image, patch_size=64, overlap=8)
        restored = merge_patches(patches, positions, (128, 128), overlap=8)

        assert torch.allclose(restored, image, atol=1e-5), \
            "均一色画像はパッチ分割→統合後も同値であること"

    def test_length_mismatch_raises(self) -> None:
        """patches と positions の長さが異なる場合に ValueError が出ることを確認する。"""
        import torch
        from src.preprocess.patch_manager import merge_patches

        patches = [torch.zeros(1, 3, 64, 64)]
        positions = [(0, 0), (0, 64)]  # 長さが合わない
        with pytest.raises(ValueError):
            merge_patches(patches, positions, (128, 128), overlap=8)


# ---- io_handler.py のテスト ----

class TestNumpyToTensor:
    """numpy_to_tensor 関数のテスト。"""

    def test_output_shape(self) -> None:
        """出力 shape が (1, C, H, W) であることを確認する。"""
        from src.preprocess.io_handler import numpy_to_tensor

        image = np.random.randint(0, 255, (256, 300, 3), dtype=np.uint8)
        tensor = numpy_to_tensor(image)

        assert tensor.shape == (1, 3, 256, 300), \
            f"出力 shape が (1, 3, 256, 300) であること: got {tensor.shape}"

    def test_output_dtype_float32(self) -> None:
        """出力 dtype が float32 であることを確認する。"""
        import torch
        from src.preprocess.io_handler import numpy_to_tensor

        image = np.ones((64, 64, 3), dtype=np.uint8) * 128
        tensor = numpy_to_tensor(image)

        assert tensor.dtype == torch.float32, "出力 dtype は float32 であること"

    def test_normalize_range(self) -> None:
        """normalize=True の場合、出力が [0, 1] の範囲内であることを確認する。"""
        from src.preprocess.io_handler import numpy_to_tensor

        image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        tensor = numpy_to_tensor(image, normalize=True)

        assert tensor.min().item() >= 0.0, "最小値は 0.0 以上であること"
        assert tensor.max().item() <= 1.0, "最大値は 1.0 以下であること"

    def test_grayscale_input(self) -> None:
        """グレースケール入力 (H, W) が (1, 1, H, W) に変換されることを確認する。"""
        from src.preprocess.io_handler import numpy_to_tensor

        image = np.ones((64, 64), dtype=np.uint8) * 128
        tensor = numpy_to_tensor(image)

        assert tensor.shape == (1, 1, 64, 64), \
            f"グレースケール入力の出力 shape が (1, 1, 64, 64) であること: got {tensor.shape}"


# ---- src/utils/types.py のテスト ----

class TestTypes:
    """SegmentationResult / RestorationResultA / RestorationResultB のテスト。"""

    def test_segmentation_result_validate(self) -> None:
        """SegmentationResult.validate() が正しい shape で例外を出さないことを確認する。"""
        import torch
        from src.utils.types import SegmentationResult

        result = SegmentationResult(
            ink_mask=torch.zeros(1, 1, 64, 64),
            showthrough_mask=torch.zeros(1, 1, 64, 64),
            damage_map=torch.zeros(1, 1, 64, 64),
            background=torch.zeros(1, 3, 64, 64),
        )
        result.validate()  # 例外が出なければ OK

    def test_restoration_result_a_validate(self) -> None:
        """RestorationResultA.validate() が正しい shape で例外を出さないことを確認する。"""
        import torch
        from src.utils.types import RestorationResultA

        result = RestorationResultA(
            restored=torch.zeros(1, 3, 64, 64),
            diff_map=torch.zeros(1, 1, 64, 64),
            confidence=torch.ones(1, 1, 64, 64),
        )
        result.validate()

    def test_restoration_result_b_validate(self) -> None:
        """RestorationResultB.validate() が正しい shape で例外を出さないことを確認する。"""
        import torch
        from src.utils.types import RestorationResultB

        candidates = [torch.zeros(1, 3, 64, 64) for _ in range(3)]
        result = RestorationResultB(
            candidates=candidates,
            uncertainty_map=torch.zeros(1, 1, 64, 64),
            selected_index=0,
        )
        result.validate()
