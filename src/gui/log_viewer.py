"""処理ログ表示パネルモジュール。

処理ログをリアルタイムで表示する QTextEdit ベースのパネル。
処理段階・モデル情報・パラメータ・タイムスタンプを表示する。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from PyQt6.QtGui import QColor, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (
    QPushButton,
    QHBoxLayout,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


class LogViewerPanel(QWidget):
    """処理ログをリアルタイム表示するパネル。

    以下の情報をカラーコードで表示する:
    - 処理段階（白）
    - モデル情報（シアン）
    - 警告（橙）
    - エラー（赤）
    - ハッシュ値（グレー）
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """初期化する。

        Args:
            parent: 親ウィジェット。
        """
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        """UIを構築する。"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.document().setMaximumBlockCount(500)  # 古いログは自動削除
        layout.addWidget(self._text)

        # クリアボタン
        btn_row = QHBoxLayout()
        self._btn_clear = QPushButton("ログをクリア")
        self._btn_clear.clicked.connect(self._text.clear)
        btn_row.addStretch()
        btn_row.addWidget(self._btn_clear)
        layout.addLayout(btn_row)

    def _append_colored(self, text: str, color: str) -> None:
        """指定色でテキストを追加する。

        Args:
            text: 追加するテキスト。
            color: 色（CSSカラーコード、例: "#ffffff"）。
        """
        cursor = self._text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)

        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        cursor.setCharFormat(fmt)
        cursor.insertText(text + "\n")

        self._text.setTextCursor(cursor)
        self._text.ensureCursorVisible()

    def _timestamp(self) -> str:
        """現在時刻のタイムスタンプ文字列を返す。

        Returns:
            "HH:MM:SS" 形式のタイムスタンプ。
        """
        return datetime.now().strftime("%H:%M:%S")

    def log_stage(self, message: str) -> None:
        """処理段階のログを追加する（白色）。

        Args:
            message: ログメッセージ。
        """
        self._append_colored(f"[{self._timestamp()}] {message}", "#e0e0e0")

    def log_model(self, model_name: str, weight_hash: str = "") -> None:
        """モデル情報のログを追加する（シアン）。

        Args:
            model_name: モデル名。
            weight_hash: 重みファイルのSHA256ハッシュ（先頭8文字）。
        """
        hash_info = f" (hash: {weight_hash[:8]}...)" if weight_hash else ""
        self._append_colored(
            f"[{self._timestamp()}] model: {model_name}{hash_info}",
            "#7dd3fc",
        )

    def log_warning(self, message: str) -> None:
        """警告のログを追加する（橙色）。

        Args:
            message: 警告メッセージ。
        """
        self._append_colored(f"[{self._timestamp()}] ⚠ {message}", "#fbbf24")

    def log_error(self, message: str) -> None:
        """エラーのログを追加する（赤色）。

        Args:
            message: エラーメッセージ。
        """
        self._append_colored(f"[{self._timestamp()}] ✗ {message}", "#f87171")

    def log_hash(self, label: str, hash_value: str) -> None:
        """ハッシュ値のログを追加する（グレー）。

        Args:
            label: ラベル（例: "input", "restored_a"）。
            hash_value: SHA256ハッシュ値（64文字の16進数）。
        """
        self._append_colored(
            f"[{self._timestamp()}] {label}: {hash_value[:16]}...",
            "#9ca3af",
        )

    def log_processing_log(self, log: dict) -> None:
        """処理ログ辞書の内容をまとめて表示する。

        create_processing_log の戻り値を受け取り、
        重要情報を整形して表示する。

        Args:
            log: create_processing_log の戻り値。
        """
        self.log_stage(f"処理ID: {log.get('processing_id', 'N/A')[:8]}...")
        self.log_stage(f"日時: {log.get('timestamp', 'N/A')}")

        input_hash = log.get("input_hash", "")
        if input_hash:
            self.log_hash("入力画像", input_hash)

        for model_info in log.get("models_used", []):
            self.log_model(
                model_info.get("name", "unknown"),
                model_info.get("weight_hash", ""),
            )

        for key, hash_val in log.get("output_hashes", {}).items():
            if hash_val:
                self.log_hash(f"出力 ({key})", hash_val)
