"""pytest 設定ファイル。

torch 依存テストを通常の pytest セッションから分離する。

PyTorch dev ビルド (CUDA) では DLL のロードが pytest コンテキストで
クラッシュする場合があるため、test_torch_modules.py は
通常セッション（py -m pytest tests/）では常にスキップする。
CUDA 対応環境では個別に実行すること:
    py -m pytest tests/test_torch_modules.py
"""

from __future__ import annotations

import pytest

# test_torch_modules.py は通常セッションでは常にスキップ
# （pytest プロセス内での torch DLL クラッシュを防ぐ）
_SKIP_TORCH_MODULES = True


def pytest_collection_modifyitems(items: list) -> None:
    """テスト収集後に torch 依存テストに skip マーカーを付与する。

    tests/test_torch_modules.py に含まれる全テストを、
    通常の pytest セッションでは常にスキップする。
    CUDA 対応環境での個別実行:
        py -m pytest tests/test_torch_modules.py

    Args:
        items: 収集されたテストアイテムのリスト。
    """
    if not _SKIP_TORCH_MODULES:
        return

    for item in items:
        # test_torch_modules.py のテストをスキップ
        module_name = item.module.__name__ if hasattr(item, "module") else ""
        nodeid = item.nodeid
        if "test_torch_modules" in module_name or "test_torch_modules" in nodeid:
            item.add_marker(
                pytest.mark.skip(
                    reason=(
                        "torch DLL が pytest プロセス内でクラッシュするためスキップ。"
                        "CUDA 対応環境では py -m pytest tests/test_torch_modules.py で個別実行。"
                    )
                )
            )
