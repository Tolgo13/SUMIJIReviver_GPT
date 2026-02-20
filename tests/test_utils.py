"""ユーティリティモジュール（Agent 0）のユニットテスト。

設定管理・処理ログ・メタデータの基本動作を検証する。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest


class TestConfig:
    """Config クラスのテスト。"""

    def test_from_yaml(self, tmp_path: Path) -> None:
        """YAML ファイルから設定を正常に読み込めることを確認する。"""
        from src.utils.config import Config

        yaml_content = "input:\n  patch_size: 256\n  overlap: 32\n"
        yaml_file = tmp_path / "test_config.yaml"
        yaml_file.write_text(yaml_content, encoding="utf-8")

        cfg = Config.from_yaml(yaml_file)
        assert cfg.input.patch_size == 256
        assert cfg.input.overlap == 32

    def test_file_not_found_raises(self) -> None:
        """存在しないファイルを指定すると FileNotFoundError が出ることを確認する。"""
        from src.utils.config import Config

        with pytest.raises(FileNotFoundError):
            Config.from_yaml("nonexistent_config.yaml")

    def test_dot_notation_access(self, tmp_path: Path) -> None:
        """ネストした設定にドット記法でアクセスできることを確認する。"""
        from src.utils.config import Config

        yaml_content = "a:\n  b:\n    c: 42\n"
        yaml_file = tmp_path / "nested.yaml"
        yaml_file.write_text(yaml_content, encoding="utf-8")

        cfg = Config.from_yaml(yaml_file)
        assert cfg.a.b.c == 42

    def test_deep_merge(self) -> None:
        """_deep_merge がネスト辞書を正しくマージすることを確認する。"""
        from src.utils.config import _deep_merge

        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"x": 10}, "c": 4}
        merged = _deep_merge(base, override)

        assert merged["a"]["x"] == 10, "上書きされること"
        assert merged["a"]["y"] == 2, "上書きされないキーは保持されること"
        assert merged["b"] == 3, "ベースのキーが保持されること"
        assert merged["c"] == 4, "新しいキーが追加されること"


class TestLogger:
    """処理ログ関数のテスト。"""

    def test_compute_file_hash(self, tmp_path: Path) -> None:
        """ファイルのSHA256ハッシュが正しく計算されることを確認する。"""
        from src.utils.logger import compute_file_hash

        test_file = tmp_path / "test.txt"
        test_file.write_bytes(b"hello world")

        hash_val = compute_file_hash(test_file)
        assert len(hash_val) == 64, "SHA256ハッシュは64文字であること"
        assert all(c in "0123456789abcdef" for c in hash_val), "16進数文字列であること"

    def test_compute_file_hash_same_content(self, tmp_path: Path) -> None:
        """同じ内容のファイルは同じハッシュを返すことを確認する。"""
        from src.utils.logger import compute_file_hash

        content = b"same content"
        file_a = tmp_path / "a.txt"
        file_b = tmp_path / "b.txt"
        file_a.write_bytes(content)
        file_b.write_bytes(content)

        assert compute_file_hash(file_a) == compute_file_hash(file_b), "同一内容は同一ハッシュ"

    def test_file_not_found_raises(self) -> None:
        """存在しないファイルを指定すると FileNotFoundError が出ることを確認する。"""
        from src.utils.logger import compute_file_hash

        with pytest.raises(FileNotFoundError):
            compute_file_hash("nonexistent_file.txt")

    def test_save_processing_log(self, tmp_path: Path) -> None:
        """処理ログが JSON ファイルとして保存されることを確認する。"""
        from src.utils.logger import save_processing_log

        log = {
            "processing_id": "test-id-1234",
            "timestamp": "2026-02-20T00:00:00+00:00",
            "input_hash": "abc123",
            "output_hashes": {},
            "models_used": [],
            "parameters": {},
        }
        saved_path = save_processing_log(log, tmp_path)

        assert Path(saved_path).exists(), "ログファイルが作成されること"
        with open(saved_path, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["processing_id"] == "test-id-1234"


class TestMetadata:
    """メタデータ関数のテスト。"""

    def test_input_metadata_to_dict(self) -> None:
        """InputMetadata が辞書に変換できることを確認する。"""
        from src.utils.metadata import InputMetadata

        meta = InputMetadata(filename="test.tif", resolution_dpi=400, paper_type="kozo")
        d = meta.to_dict()

        assert d["filename"] == "test.tif"
        assert d["resolution_dpi"] == 400
        assert d["paper_type"] == "kozo"

    def test_save_and_load_metadata(self, tmp_path: Path) -> None:
        """メタデータを保存・再読み込みできることを確認する。"""
        from src.utils.metadata import InputMetadata, ProcessingMetadata, save_metadata, load_metadata

        input_meta = InputMetadata(filename="sample.tif", resolution_dpi=400)
        proc_meta = ProcessingMetadata(pipeline_version="0.1.0", is_estimation=False)

        saved_path = save_metadata(input_meta, proc_meta, tmp_path)
        assert Path(saved_path).exists(), "メタデータファイルが作成されること"

        loaded = load_metadata(saved_path)
        assert loaded["input"]["filename"] == "sample.tif"
        assert loaded["processing"]["pipeline_version"] == "0.1.0"
        assert loaded["processing"]["is_estimation"] is False
