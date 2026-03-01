"""共通スタイル定義モジュール。

PyQt6 のスタイルシート（CSS ライク）を集中管理する。
復元B の警告表示（赤・橙系）と復元A の表示（青系）を
色で明確に分離することが重要。
"""

from __future__ import annotations


# アプリケーション全体のスタイルシート
APP_STYLE = """
QMainWindow {
    background-color: #2b2b2b;
    color: #e0e0e0;
}

QMenuBar {
    background-color: #3c3c3c;
    color: #ffffff;
}

QMenuBar::item {
    background-color: transparent;
    color: #ffffff;
}

QMenuBar::item:selected {
    background-color: #5c5c5c;
}

QMenu {
    background-color: #3c3c3c;
    color: #ffffff;
    border: 1px solid #5c5c5c;
}

QMenu::item {
    color: #ffffff;
    padding: 2px 20px 2px 20px;
}

QMenu::item:selected {
    background-color: #5c5c5c;
}

QToolBar {
    background-color: #3c3c3c;
    border: none;
    spacing: 4px;
}

QToolButton {
    color: #ffffff;
    background-color: transparent;
}

QToolButton:hover {
    background-color: #5c5c5c;
}

QStatusBar {
    background-color: #3c3c3c;
    color: #e0e0e0;
}

QDockWidget {
    color: #e0e0e0;
}

QDockWidget::title {
    background-color: #4c4c4c;
    padding: 4px;
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: transparent;
}

QPushButton {
    background-color: #5c5c5c;
    color: #e0e0e0;
    border: 1px solid #7c7c7c;
    border-radius: 4px;
    padding: 4px 8px;
}

QPushButton:hover {
    background-color: #6c6c6c;
}

QPushButton:pressed {
    background-color: #4c4c4c;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #5c5c5c;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #a0a0a0;
    width: 14px;
    height: 14px;
    border-radius: 7px;
    margin: -5px 0;
}

QLabel {
    color: #e0e0e0;
}

QGroupBox {
    color: #e0e0e0;
    border: 1px solid #5c5c5c;
    border-radius: 4px;
    margin-top: 8px;
    padding-top: 8px;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}

QCheckBox {
    color: #e0e0e0;
}

QTextEdit {
    background-color: #1e1e1e;
    color: #d0d0d0;
    border: 1px solid #5c5c5c;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 11px;
}

QComboBox {
    background-color: #5c5c5c;
    color: #e0e0e0;
    border: 1px solid #7c7c7c;
    border-radius: 4px;
    padding: 2px 4px;
}

QProgressBar {
    background-color: #3c3c3c;
    border: 1px solid #5c5c5c;
    border-radius: 4px;
    text-align: center;
    color: #e0e0e0;
}

QProgressBar::chunk {
    background-color: #4a90d9;
    border-radius: 3px;
}

QMessageBox {
    background-color: #f0f0f0;
    color: #000000;
}

QMessageBox QLabel {
    color: #000000;
}

QMessageBox QPushButton {
    background-color: #e0e0e0;
    color: #000000;
    border: 1px solid #aaaaaa;
    padding: 4px 16px;
}
"""

# 復元B 警告バナーのスタイル（常時表示・消去不可）
RESTORATION_B_WARNING_STYLE = """
QFrame#restoration_b_warning {
    background-color: #8B1A1A;
    border: 2px solid #FF4444;
    border-radius: 4px;
    padding: 4px;
}

QLabel#warning_text {
    color: #FFD0D0;
    font-weight: bold;
    font-size: 11px;
}
"""

# 復元A パネルのラベルスタイル
RESTORATION_A_LABEL_STYLE = """
QLabel {
    background-color: #1a3a5c;
    color: #a0d0ff;
    padding: 2px 8px;
    border-radius: 2px;
    font-weight: bold;
}
"""

# 復元B パネルのラベルスタイル
RESTORATION_B_LABEL_STYLE = """
QLabel {
    background-color: #5c1a1a;
    color: #ffb0b0;
    padding: 2px 8px;
    border-radius: 2px;
    font-weight: bold;
}
"""

# 原画像パネルのラベルスタイル
ORIGINAL_LABEL_STYLE = """
QLabel {
    background-color: #2c4a2c;
    color: #90d090;
    padding: 2px 8px;
    border-radius: 2px;
    font-weight: bold;
}
"""

# 処理中ステータスの色
STATUS_PROCESSING_COLOR = "#4a90d9"
STATUS_DONE_COLOR = "#4a904a"
STATUS_ERROR_COLOR = "#000000"
STATUS_IDLE_COLOR = "#909090"

# 不確実性マップの色（jet カラーマップ相当）
UNCERTAINTY_COLORMAP = "jet"  # OpenCV の applyColorMap で使用
