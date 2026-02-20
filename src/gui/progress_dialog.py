"""推論進捗ダイアログモジュール。

推論パイプラインの進捗を表示するモーダルダイアログ。
QThread による非同期推論の進捗を progress_updated シグナルで受信して更新する。
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


class ProgressDialog(QDialog):
    """推論進捗を表示するモーダルダイアログ。

    処理段階名とプログレスバーを表示する。
    キャンセルボタンで処理を中断できる。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """初期化する。

        Args:
            parent: 親ウィジェット（MainWindow）。
        """
        super().__init__(parent)
        self._cancelled = False
        self._setup_ui()
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint
        )
        self.setWindowTitle("処理中...")
        self.setModal(True)
        self.setFixedWidth(400)

    def _setup_ui(self) -> None:
        """UIを構築する。"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        self._lbl_stage = QLabel("初期化中...")
        self._lbl_stage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._lbl_stage)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        layout.addWidget(self._progress)

        self._lbl_detail = QLabel("")
        self._lbl_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_detail.setStyleSheet("color: #9ca3af; font-size: 11px;")
        layout.addWidget(self._lbl_detail)

        self._btn_cancel = QPushButton("キャンセル")
        self._btn_cancel.clicked.connect(self._on_cancel)
        layout.addWidget(self._btn_cancel)

    def _on_cancel(self) -> None:
        """キャンセルボタンが押されたときのハンドラ。"""
        self._cancelled = True
        self._lbl_stage.setText("キャンセル中...")
        self._btn_cancel.setEnabled(False)
        logger.info("ユーザーが処理をキャンセルしました")

    def update_progress(self, value: int) -> None:
        """進捗バーを更新する。

        Args:
            value: 進捗率（0〜100）。
        """
        self._progress.setValue(value)

    def update_stage(self, stage_name: str) -> None:
        """処理段階名を更新する。

        Args:
            stage_name: 処理段階の名称（例: "セグメンテーション中..."）。
        """
        self._lbl_stage.setText(stage_name)
        logger.debug("処理段階: %s", stage_name)

    def update_detail(self, detail: str) -> None:
        """詳細情報を更新する（モデル名等）。

        Args:
            detail: 詳細情報テキスト。
        """
        self._lbl_detail.setText(detail)

    @property
    def is_cancelled(self) -> bool:
        """キャンセルされたかどうかを返す。

        Returns:
            True ならキャンセル済み。
        """
        return self._cancelled
