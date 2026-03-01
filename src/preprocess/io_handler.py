"""画像読み込み・保存・フォーマット変換モジュール。

TIFF（16bit対応）・PNG・JPEG・BMP 形式を扱う。
文化財画像の標準フォーマットである非圧縮TIFFをサポートする。
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 対応フォーマット
SUPPORTED_FORMATS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def load_image(
    filepath: str | Path,
    color_mode: str = "rgb",
) -> np.ndarray:
    """画像ファイルを読み込む。

    TIFF（非圧縮・16bit）・PNG・JPEG・BMP に対応する。
    文化財画像の標準フォーマットである TIFF 16bit を優先的にサポートする。

    Args:
        filepath: 読み込む画像ファイルのパス。
        color_mode: 読み込みモード。"rgb"（デフォルト）または "gray"。

    Returns:
        読み込んだ画像配列。
        - color_mode="rgb": shape=(H, W, 3), dtype=uint8（または uint16）, RGB形式。
        - color_mode="gray": shape=(H, W), dtype=uint8（または uint16）。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
        ValueError: サポートされていない形式の場合。
        IOError: 読み込みに失敗した場合。
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"画像ファイルが見つかりません: {filepath}")

    suffix = filepath.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"サポートされていないファイル形式です: {suffix}")

    # TIFF 16bit に対応するため IMREAD_UNCHANGED を使用
    img_bgr = cv2.imread(str(filepath), cv2.IMREAD_UNCHANGED)
    if img_bgr is None:
        raise IOError(f"画像の読み込みに失敗しました: {filepath}")

    # グレースケールの場合
    if color_mode == "gray":
        if img_bgr.ndim == 3:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return img_bgr

    # RGB に変換（BGR → RGB）
    if img_bgr.ndim == 2:
        # グレースケール画像を RGB に変換
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    elif img_bgr.shape[2] == 4:
        # RGBA → RGB
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    logger.debug("画像読み込み: %s, shape=%s, dtype=%s", filepath.name, img_rgb.shape, img_rgb.dtype)
    return img_rgb


def save_image(
    image: np.ndarray,
    filepath: str | Path,
    use_tiff_lzw: bool = False,
) -> None:
    """画像をファイルに保存する。

    TIFF・PNG・JPEG・BMP 形式で保存する。
    TIFF はデフォルトで非圧縮保存し、来歴管理用のハッシュ計算に対応する。

    日本語パスに対応するため、cv2.imencode + ファイル書き込み、
    または Pillow を使用する。

    Args:
        image: 保存する画像配列。RGB 形式（OpenCV の BGR ではない）。
               shape=(H, W, 3) または shape=(H, W)。
        filepath: 保存先のファイルパス。拡張子で形式を自動判定する。
        use_tiff_lzw: True の場合 TIFF の LZW 圧縮を使用する。
                      来歴管理では非圧縮（False）を推奨する。

    Raises:
        ValueError: サポートされていない形式の場合。
        IOError: 保存に失敗した場合。
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    suffix = filepath.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"サポートされていないファイル形式です: {suffix}")

    try:
        if suffix in {".tif", ".tiff"}:
            # TIFF は Pillow で保存（日本語パス対応）
            from PIL import Image
            if image.ndim == 3 and image.shape[2] == 3:
                pil_img = Image.fromarray(image)  # RGB のまま
            else:
                pil_img = Image.fromarray(image)
            compression = "tiff_lzw" if use_tiff_lzw else "raw"
            pil_img.save(str(filepath), compression=compression)
        else:
            # PNG/JPEG/BMP は cv2.imencode + バイナリ書き込み（日本語パス対応）
            if image.ndim == 3 and image.shape[2] == 3:
                img_to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                img_to_save = image

            if suffix == ".png":
                params = [cv2.IMWRITE_PNG_COMPRESSION, 0]
            elif suffix in {".jpg", ".jpeg"}:
                params = [cv2.IMWRITE_JPEG_QUALITY, 95]
            else:
                params = []
            success, buf = cv2.imencode(suffix, img_to_save, params)
            if not success:
                raise IOError(f"画像のエンコードに失敗しました: {filepath}")
            with open(filepath, "wb") as f:
                f.write(buf.tobytes())
    except IOError:
        raise
    except Exception as e:
        raise IOError(f"画像の保存に失敗しました: {filepath}") from e

    logger.debug("画像保存: %s, shape=%s", filepath.name, image.shape)


def numpy_to_tensor(
    image: np.ndarray,
    normalize: bool = True,
) -> "torch.Tensor":
    """NumPy 配列をモデル入力テンソルに変換する。

    shape=(H, W, 3) の uint8 配列を shape=(1, 3, H, W) の float32 テンソルに変換する。
    値域は [0, 255] → [0.0, 1.0] に正規化される。

    Args:
        image: 入力画像配列。shape=(H, W, 3) または (H, W)、dtype=uint8。
               16bit 画像（uint16）の場合は 65535 で正規化する。
        normalize: True の場合、値域を [0, 1] に正規化する。

    Returns:
        変換後テンソル。shape=(1, C, H, W), dtype=float32, range=[0, 1]。
    """
    import torch  # 遅延インポート（torch DLL はアプリ起動後に初期化されるため）

    if image.ndim == 2:
        image = image[:, :, np.newaxis]  # (H, W) → (H, W, 1)

    # (H, W, C) → (1, C, H, W)
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).float()

    if normalize:
        max_val = 65535.0 if image.dtype == np.uint16 else 255.0
        tensor = tensor / max_val

    return tensor


def tensor_to_numpy(
    tensor: "torch.Tensor",
    denormalize: bool = True,
) -> np.ndarray:
    """モデル出力テンソルを NumPy 配列に変換する。

    shape=(1, C, H, W) の float32 テンソルを shape=(H, W, C) の uint8 配列に変換する。

    Args:
        tensor: 変換するテンソル。shape=(1, C, H, W), dtype=float32, range=[0, 1]。
        denormalize: True の場合、値域を [0, 1] → [0, 255] に変換する。

    Returns:
        変換後の NumPy 配列。shape=(H, W, C), dtype=uint8。
    """
    img = tensor.squeeze(0).detach().cpu().numpy()  # (C, H, W)
    img = img.transpose(1, 2, 0)  # (H, W, C)

    if denormalize:
        img = (img * 255.0).clip(0, 255).astype(np.uint8)
    else:
        img = img.clip(0.0, 1.0)

    return img
