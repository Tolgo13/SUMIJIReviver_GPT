"""前処理モジュール（Agent 1）のユニットテスト。

各関数が仕様通りの形状・値域・型を返すことを検証する。

注意: patch_manager（torch依存）のテストは tests/test_torch_modules.py に分離している。
      CUDA対応環境で個別に実行すること: py -m pytest tests/test_torch_modules.py
"""

from __future__ import annotations

import numpy as np
import pytest


# ---- geometric.py のテスト ----

class TestCorrectSkew:
    """correct_skew 関数のテスト。"""

    def test_returns_image_and_angle(self) -> None:
        """戻り値が (np.ndarray, float) のタプルであることを確認する。"""
        from src.preprocess.geometric import correct_skew

        image = np.ones((256, 256, 3), dtype=np.uint8) * 200
        result_img, angle = correct_skew(image)

        assert isinstance(result_img, np.ndarray), "戻り値[0]は np.ndarray であること"
        assert isinstance(angle, float), "戻り値[1]は float であること"

    def test_output_shape_matches_input(self) -> None:
        """出力画像の shape が入力と同じであることを確認する。"""
        from src.preprocess.geometric import correct_skew

        image = np.ones((300, 400, 3), dtype=np.uint8) * 200
        result_img, _ = correct_skew(image)

        assert result_img.shape == image.shape, "出力 shape が入力と一致すること"

    def test_large_angle_skipped(self) -> None:
        """max_angle を超える傾きは補正されず角度が 0.0 になることを確認する。"""
        from src.preprocess.geometric import correct_skew

        image = np.ones((256, 256, 3), dtype=np.uint8) * 200
        _, angle = correct_skew(image, max_angle=0.0)

        assert angle == 0.0, "max_angle=0 なら傾き補正はスキップされる"


# ---- color_norm.py のテスト ----

class TestNormalizeByBackground:
    """normalize_by_background 関数のテスト。"""

    def test_output_dtype_uint8(self) -> None:
        """出力が uint8 であることを確認する。"""
        from src.preprocess.color_norm import normalize_by_background

        image = np.random.randint(100, 200, (256, 256, 3), dtype=np.uint8)
        result = normalize_by_background(image)

        assert result.dtype == np.uint8, "出力 dtype は uint8 であること"

    def test_output_shape_matches_input(self) -> None:
        """出力 shape が入力と同じであることを確認する。"""
        from src.preprocess.color_norm import normalize_by_background

        image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        result = normalize_by_background(image)

        assert result.shape == image.shape, "出力 shape が入力と一致すること"

    def test_output_in_valid_range(self) -> None:
        """出力が [0, 255] の範囲内であることを確認する。"""
        from src.preprocess.color_norm import normalize_by_background

        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = normalize_by_background(image)

        assert result.min() >= 0, "最小値は 0 以上であること"
        assert result.max() <= 255, "最大値は 255 以下であること"


# ---- synthetic.py のテスト ----

class TestSynthetic:
    """合成劣化生成関数のテスト（torch 非依存）。"""

    def test_faded_ink_shape(self) -> None:
        """generate_faded_ink の出力 shape が入力と同じであることを確認する。"""
        from src.data.synthetic import generate_faded_ink

        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = generate_faded_ink(image, fade_ratio=0.5)

        assert result.shape == image.shape, "出力 shape が入力と一致すること"
        assert result.dtype == np.uint8, "出力 dtype は uint8 であること"

    def test_showthrough_shape(self) -> None:
        """generate_showthrough の出力 shape が入力と同じであることを確認する。"""
        from src.data.synthetic import generate_showthrough

        recto = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        verso = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = generate_showthrough(recto, verso, mixing_ratio=0.3)

        assert result.shape == recto.shape, "出力 shape が入力と一致すること"

    def test_invalid_fade_ratio_raises(self) -> None:
        """fade_ratio が [0, 1] の範囲外の場合に ValueError が出ることを確認する。"""
        from src.data.synthetic import generate_faded_ink

        image = np.zeros((64, 64, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            generate_faded_ink(image, fade_ratio=1.5)

    def test_paper_texture_shape(self) -> None:
        """generate_paper_texture の出力 shape が入力と同じであることを確認する。"""
        from src.data.synthetic import generate_paper_texture

        image = np.random.randint(200, 255, (256, 256, 3), dtype=np.uint8)
        for paper_type in ["kozo", "mitsumata", "gampi"]:
            result = generate_paper_texture(image, paper_type=paper_type)
            assert result.shape == image.shape, f"{paper_type}: 出力 shape が入力と一致すること"
