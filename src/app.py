"""アプリケーションエントリポイント。

墨字復元アプリ (SumijiReviver) を起動する。
PyQt6 の QApplication を初期化し、メインウィンドウを表示する。

使用方法:
    python src/app.py          （開発時）
    python -m src.app          （モジュール実行）
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# PyQt6 が利用可能か確認
try:
    from PyQt6.QtWidgets import QApplication, QMessageBox
except ImportError as e:
    print(f"PyQt6 が見つかりません: {e}")
    print("pip install PyQt6 でインストールしてください")
    sys.exit(1)

# プロジェクトルートを sys.path に追加（直接実行した場合）
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.gui.main_window import MainWindow
from src.utils.logger import setup_app_logger


def main() -> int:
    """アプリケーションのエントリポイント。

    QApplication を初期化し、メインウィンドウを表示する。
    アプリ終了時のリターンコードを返す。

    Returns:
        終了コード。正常終了時は 0。
    """
    # ロガーのセットアップ
    logger = setup_app_logger(
        "sumi_restore",
        level="INFO",
        log_dir=_PROJECT_ROOT / "logs",
    )
    logger.info("墨字復元アプリ SumijiReviver を起動します")

    app = QApplication(sys.argv)
    app.setApplicationName("SumijiReviver")
    app.setApplicationVersion("0.1.0")
    app.setOrganizationName("SumijiReviver Project")

    try:
        window = MainWindow()
        window.show()
        logger.info("メインウィンドウを表示しました")
        return app.exec()
    except Exception as e:
        logger.exception("アプリケーションの起動に失敗しました")
        QMessageBox.critical(
            None,
            "起動エラー",
            f"アプリケーションの起動に失敗しました:\n{e}",
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
