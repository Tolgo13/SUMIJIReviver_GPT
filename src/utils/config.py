"""設定管理モジュール。

YAMLファイルからアプリケーション設定を読み込み、
辞書形式またはdotnotationでアクセス可能にする。

使用例:
    cfg = Config.from_yaml("configs/default.yaml")
    patch_size = cfg.input.patch_size  # 512
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class ConfigDict:
    """辞書をドット記法でアクセス可能にするラッパークラス。

    yaml.safe_load で得られたネスト辞書を再帰的に変換し、
    cfg.input.patch_size のようなアクセスを可能にする。

    Args:
        data: 変換対象の辞書。
    """

    def __init__(self, data: dict[str, Any]) -> None:
        """辞書を再帰的にConfigDictへ変換して初期化する。

        Args:
            data: 変換対象の辞書。
        """
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, ConfigDict(value))
            else:
                setattr(self, key, value)

    def to_dict(self) -> dict[str, Any]:
        """ConfigDictを通常の辞書に戻す。

        再帰的に変換するため、ネストした ConfigDict も辞書になる。

        Returns:
            通常のPython辞書。
        """
        result: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if isinstance(value, ConfigDict):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def get(self, key: str, default: Any = None) -> Any:
        """キーを指定して値を取得する。存在しない場合はデフォルト値を返す。

        Args:
            key: 取得するキー。
            default: キーが存在しない場合の戻り値。

        Returns:
            対応する値、またはデフォルト値。
        """
        return getattr(self, key, default)

    def __repr__(self) -> str:
        return f"ConfigDict({self.__dict__!r})"


class Config:
    """アプリケーション設定の管理クラス。

    YAMLファイルからデフォルト設定を読み込み、
    オプションでユーザー設定ファイルで上書きする。

    使用例:
        cfg = Config.from_yaml("configs/default.yaml")
        patch_size = cfg.input.patch_size
    """

    def __init__(self, data: dict[str, Any]) -> None:
        """設定辞書からConfigを初期化する。

        Args:
            data: 設定の辞書。
        """
        self._data = data
        self._root = ConfigDict(data)

    def __getattr__(self, key: str) -> Any:
        """ドット記法でルートレベルの設定にアクセスする。

        Args:
            key: 設定キー。

        Returns:
            対応する設定値。

        Raises:
            AttributeError: キーが存在しない場合。
        """
        try:
            return getattr(self._root, key)
        except AttributeError:
            raise AttributeError(f"設定キー '{key}' が見つかりません")

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "Config":
        """YAMLファイルから設定を読み込む。

        Args:
            yaml_path: YAMLファイルのパス。

        Returns:
            Config インスタンス。

        Raises:
            FileNotFoundError: ファイルが存在しない場合。
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"設定ファイルが見つかりません: {yaml_path}")
        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(data or {})

    @classmethod
    def from_yaml_with_override(
        cls,
        default_path: str | Path,
        override_path: str | Path | None = None
    ) -> "Config":
        """デフォルト設定をユーザー設定で上書きして読み込む。

        Args:
            default_path: デフォルト設定YAMLのパス。
            override_path: ユーザー設定YAMLのパス。Noneならデフォルトのみ使用。

        Returns:
            上書き済みのConfig インスタンス。
        """
        default = cls.from_yaml(default_path)
        if override_path is None or not Path(override_path).exists():
            return default
        override = cls.from_yaml(override_path)
        merged = _deep_merge(default._data, override._data)
        return cls(merged)

    def to_dict(self) -> dict[str, Any]:
        """設定全体を辞書として取得する。

        Returns:
            設定の辞書。
        """
        return self._data.copy()


def _deep_merge(base: dict, override: dict) -> dict:
    """2つの辞書を再帰的にマージする。

    override の値で base を上書きする。
    どちらも辞書であるキーは再帰的にマージされる。

    Args:
        base: ベースとなる辞書（デフォルト設定）。
        override: 上書きする辞書（ユーザー設定）。

    Returns:
        マージされた辞書。
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


# デフォルト設定ファイルの場所を解決するユーティリティ
_PACKAGE_ROOT = Path(__file__).parent.parent.parent  # sumi-restore/


def get_default_config() -> Config:
    """デフォルト設定ファイルを読み込む。

    パッケージルートの configs/default.yaml を使用する。

    Returns:
        デフォルト設定のConfig インスタンス。
    """
    default_yaml = _PACKAGE_ROOT / "configs" / "default.yaml"
    return Config.from_yaml(default_yaml)
