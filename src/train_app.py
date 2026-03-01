"""学習アプリのエントリーポイント。

使用例:
    python src/train_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# プロジェクトルートを sys.path に追加（scripts/ から import できるように）
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from PyQt6.QtWidgets import QApplication

from src.gui.train_window import TrainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("SumijiReviver-GPT 学習ツール")

    window = TrainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
