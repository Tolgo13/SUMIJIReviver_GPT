"""前処理パッケージ。

幾何補正・色正規化・パッチ管理・画像I/Oを提供する。
"""

from .geometric import correct_skew, dewarp_document
from .color_norm import normalize_with_chart, normalize_by_background, apply_gamma_correction
from .io_handler import load_image, save_image, numpy_to_tensor, tensor_to_numpy
from .patch_manager import split_to_patches, merge_patches

__all__ = [
    "correct_skew",
    "dewarp_document",
    "normalize_with_chart",
    "normalize_by_background",
    "apply_gamma_correction",
    "load_image",
    "save_image",
    "numpy_to_tensor",
    "tensor_to_numpy",
    "split_to_patches",
    "merge_patches",
]
