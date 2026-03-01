"""メタデータ入力・表示パネルモジュール。

ユーザーが資料情報（紙種・解像度・撮影条件等）を入力するパネル。
入力された情報は処理ログと合わせて保存される。
"""

from __future__ import annotations

import logging

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..utils.metadata import InputMetadata

logger = logging.getLogger(__name__)


class MetadataPanel(QWidget):
    """メタデータ入力・表示パネル。

    ユーザーが資料情報を入力するフォームを提供する。
    入力はオプションであり、未入力でもアプリは動作する。
    ただし入力があれば来歴記録が充実する。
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
        self.setStyleSheet("""
            QLineEdit, QComboBox, QSpinBox {
                min-height: 28px;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        # 資料情報グループ
        info_group = QGroupBox("資料情報")
        form = QFormLayout(info_group)
        form.setVerticalSpacing(16)

        # 所蔵機関
        self._edit_archive = QLineEdit()
        self._edit_archive.setPlaceholderText("例: 国文学研究資料館")
        form.addRow("所蔵機関:", self._edit_archive)

        # 紙種
        self._combo_paper = QComboBox()
        self._combo_paper.addItems(["不明", "楮 (kozo)", "三椏 (mitsumata)", "雁皮 (gampi)"])
        form.addRow("紙種:", self._combo_paper)

        # 解像度
        self._spin_dpi = QSpinBox()
        self._spin_dpi.setRange(72, 1200)
        self._spin_dpi.setValue(300)
        self._spin_dpi.setSuffix(" dpi")
        form.addRow("解像度:", self._spin_dpi)

        # カラーチャートの有無
        self._chk_chart = QCheckBox("カラーチャートあり")
        self._chk_chart.setChecked(False)
        form.addRow("", self._chk_chart)

        # 撮影条件
        self._edit_conditions = QLineEdit()
        self._edit_conditions.setPlaceholderText("例: 落射照明、RAW現像後TIFF")
        form.addRow("撮影条件:", self._edit_conditions)

        # 墨の状態
        self._edit_ink = QLineEdit()
        self._edit_ink.setPlaceholderText("例: かすれが激しい、裏写りあり")
        form.addRow("墨の状態:", self._edit_ink)

        layout.addWidget(info_group)

        # 処理メモグループ
        notes_group = QGroupBox("処理メモ（任意）")
        notes_layout = QVBoxLayout(notes_group)
        self._edit_notes = QTextEdit()
        self._edit_notes.setPlaceholderText("この処理に関するメモを入力してください...")
        self._edit_notes.setMaximumHeight(80)
        notes_layout.addWidget(self._edit_notes)
        layout.addWidget(notes_group)

    def get_input_metadata(self, filename: str = "") -> InputMetadata:
        """入力されたメタデータを InputMetadata として取得する。

        Args:
            filename: 処理対象のファイル名。

        Returns:
            入力されたメタデータの InputMetadata インスタンス。
        """
        paper_map = {
            "不明": "unknown",
            "楮 (kozo)": "kozo",
            "三椏 (mitsumata)": "mitsumata",
            "雁皮 (gampi)": "gampi",
        }
        paper_type = paper_map.get(self._combo_paper.currentText(), "unknown")

        return InputMetadata(
            filename=filename,
            resolution_dpi=self._spin_dpi.value(),
            color_mode="rgb",
            paper_type=paper_type,
            ink_description=self._edit_ink.text().strip(),
            shooting_conditions=self._edit_conditions.text().strip(),
            has_color_chart=self._chk_chart.isChecked(),
            source_archive=self._edit_archive.text().strip(),
        )

    def get_notes(self) -> str:
        """処理メモを取得する。

        Returns:
            処理メモテキスト。
        """
        return self._edit_notes.toPlainText().strip()

    def set_filename_display(self, filename: str) -> None:
        """現在処理中のファイル名を表示する（読み取り専用）。

        Args:
            filename: 表示するファイル名。
        """
        # ウィンドウタイトルや別のラベルで表示することを想定
        logger.debug("処理ファイル: %s", filename)
