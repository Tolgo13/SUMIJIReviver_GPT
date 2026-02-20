"""処理ログ記録モジュール。

各処理の来歴（provenance）を JSON 形式で記録する。
文化財倫理と科学的再現性のための基盤モジュール。

使用例:
    log = create_processing_log(
        input_path="image.tif",
        output_paths={"restored_a": "out_a.tif"},
        models_info=[{"name": "swinir", "version": "1.0", "weight_hash": "abc..."}],
        parameters={"patch_size": 512}
    )
    save_processing_log(log, output_dir="output/")
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def compute_file_hash(filepath: str | Path) -> str:
    """ファイルのSHA256ハッシュを計算する。

    同一ファイルは常に同一のハッシュ値を返すため、
    「この入力画像に対してこの出力が生成された」ことを
    暗号学的に証明できる。来歴管理の基盤。

    Args:
        filepath: ハッシュを計算するファイルのパス。

    Returns:
        SHA256ハッシュ値の16進文字列（64文字）。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"ファイルが見つかりません: {filepath}")
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_bytes_hash(data: bytes) -> str:
    """バイト列のSHA256ハッシュを計算する。

    メモリ上のデータ（画像テンソルをバイト変換したものなど）の
    ハッシュを計算する。

    Args:
        data: ハッシュを計算するバイト列。

    Returns:
        SHA256ハッシュ値の16進文字列（64文字）。
    """
    return hashlib.sha256(data).hexdigest()


def create_processing_log(
    input_path: str | Path,
    output_paths: dict[str, str],
    models_info: list[dict[str, Any]],
    parameters: dict[str, Any]
) -> dict[str, Any]:
    """処理ログを生成する。

    以下の情報を不可分の JSON として出力する:
    1. 処理ID（UUID4）
    2. 日時（UTC、ISO 8601）
    3. 入力画像ハッシュ
    4. 各出力ファイルハッシュ
    5. 使用モデル情報（名前・バージョン・重みハッシュ）
    6. 全パラメータ

    Args:
        input_path: 入力画像のファイルパス。
        output_paths: 出力ファイルパスの辞書。
                      {"restored_a": "path/to/out_a.tif", ...} の形式。
        models_info: 使用モデル情報のリスト。
                     各要素は {"name", "version", "weight_hash", ...} を含む辞書。
        parameters: 全処理パラメータの辞書。

    Returns:
        処理ログの辞書。JSON 保存に対応した形式。
    """
    processing_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    input_path = Path(input_path)
    input_hash = compute_file_hash(input_path) if input_path.exists() else ""

    output_hashes: dict[str, str] = {}
    for key, path in output_paths.items():
        out_path = Path(path)
        if out_path.exists():
            output_hashes[key] = compute_file_hash(out_path)
        else:
            output_hashes[key] = ""

    log: dict[str, Any] = {
        "processing_id": processing_id,
        "timestamp": timestamp,
        "input_file": str(input_path),
        "input_hash": input_hash,
        "output_files": {k: str(v) for k, v in output_paths.items()},
        "output_hashes": output_hashes,
        "models_used": models_info,
        "parameters": parameters,
    }

    # ログ自体のハッシュを付与して改ざん検出を可能にする
    log_json = json.dumps(log, ensure_ascii=False, sort_keys=True)
    log["log_hash"] = hashlib.sha256(log_json.encode("utf-8")).hexdigest()

    return log


def save_processing_log(log: dict[str, Any], output_dir: str | Path) -> str:
    """処理ログを JSON ファイルとして保存する。

    ファイル名は「processing_log_{処理ID}_{日時}.json」形式。
    UTF-8エンコーディング、インデント付きで人間にも読みやすい形式で保存する。

    Args:
        log: create_processing_log の戻り値。
        output_dir: 保存先ディレクトリ。存在しない場合は作成する。

    Returns:
        保存されたログファイルのパス文字列。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    processing_id = log.get("processing_id", "unknown")
    timestamp_str = log.get("timestamp", "").replace(":", "-").replace("+", "")[:19]
    filename = f"processing_log_{processing_id[:8]}_{timestamp_str}.json"
    log_path = output_dir / filename

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    return str(log_path)


def setup_app_logger(name: str, level: str = "INFO", log_dir: str | Path | None = None) -> logging.Logger:
    """アプリケーション用ロガーをセットアップする。

    コンソールとファイルの両方にログを出力する設定を行う。

    Args:
        name: ロガー名（通常はモジュール名）。
        level: ログレベル。"DEBUG"/"INFO"/"WARNING"/"ERROR"のいずれか。
        log_dir: ログファイルの保存ディレクトリ。Noneならファイル出力なし。

    Returns:
        設定済みのロガー。
    """
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if log_dir is not None:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(
                log_dir / "sumi_restore.log",
                encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
