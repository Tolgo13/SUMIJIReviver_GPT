"""ユーティリティパッケージ。

共通型定義・設定管理・処理ログ・メタデータスキーマを提供する。

注意: torch に依存する types.py は直接 `from src.utils.types import ...` でインポートすること。
      ここでは config/logger/metadata のみを自動エクスポートする。
"""

from .config import Config, get_default_config
from .logger import compute_file_hash, create_processing_log, save_processing_log, setup_app_logger
from .metadata import InputMetadata, ModelInfo, ProcessingMetadata, load_metadata, save_metadata

__all__ = [
    # 設定管理
    "Config",
    "get_default_config",
    # 処理ログ
    "compute_file_hash",
    "create_processing_log",
    "save_processing_log",
    "setup_app_logger",
    # メタデータ
    "InputMetadata",
    "ModelInfo",
    "ProcessingMetadata",
    "save_metadata",
    "load_metadata",
    # 型定義は src.utils.types から直接インポートすること
    # "SegmentationResult", "RestorationResultA", "RestorationResultB", "ProcessingLog"
]
