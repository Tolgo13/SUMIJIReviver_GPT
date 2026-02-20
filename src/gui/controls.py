"""操作パネルモジュール。

処理パラメータと表示切替の操作パネルを実装する。
復元A/B の実行 ON/OFF、候補切替、差分表示、透過度調整などを提供する。
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt

logger = logging.getLogger(__name__)


class ControlPanel(QWidget):
    """処理パラメータと表示切替の操作パネル。

    ユーザーが調整できる項目:
    - 復元A / 復元B の実行 ON/OFF
    - 復元B 候補の切替（1/N, 2/N, ...）
    - 差分表示の ON/OFF
    - 重ね合わせの透過度（スライダー 0〜100%）
    - 不確実性マップの閾値

    Signals:
        run_requested(): 処理実行ボタンが押された。
        run_a_toggled(bool): 復元A の実行 ON/OFF が変化した。
        run_b_toggled(bool): 復元B の実行 ON/OFF が変化した。
        candidate_changed(int): 表示する復元B 候補のインデックスが変化した（0始まり）。
        diff_toggled(bool): 差分表示の ON/OFF が変化した。
        blend_alpha_changed(float): 透過度が変化した（0.0〜1.0）。
    """

    run_requested = pyqtSignal()
    run_a_toggled = pyqtSignal(bool)
    run_b_toggled = pyqtSignal(bool)
    candidate_changed = pyqtSignal(int)
    diff_toggled = pyqtSignal(bool)
    blend_alpha_changed = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        """初期化する。

        Args:
            parent: 親ウィジェット。
        """
        super().__init__(parent)
        self._num_candidates = 1
        self._current_candidate = 0
        self._setup_ui()

    def _setup_ui(self) -> None:
        """UIを構築する。"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # 処理実行グループ
        exec_group = QGroupBox("処理実行")
        exec_layout = QVBoxLayout(exec_group)

        self._chk_run_a = QCheckBox("復元A を実行（保守的強調）")
        self._chk_run_a.setChecked(True)
        self._chk_run_a.setToolTip("残存墨の可視化・裏写り抑制・コントラスト改善")
        self._chk_run_a.toggled.connect(self.run_a_toggled)
        exec_layout.addWidget(self._chk_run_a)

        self._chk_run_b = QCheckBox("復元B を実行（推定補完）")
        self._chk_run_b.setChecked(False)
        self._chk_run_b.setToolTip("欠損筆画の推定候補を生成（必ず不確実性マップを確認すること）")
        self._chk_run_b.toggled.connect(self.run_b_toggled)
        exec_layout.addWidget(self._chk_run_b)

        self._btn_run = QPushButton("▶ 処理開始")
        self._btn_run.clicked.connect(self.run_requested)
        exec_layout.addWidget(self._btn_run)

        layout.addWidget(exec_group)

        # 復元B 候補切替グループ
        cand_group = QGroupBox("復元B 候補")
        cand_layout = QVBoxLayout(cand_group)

        self._lbl_candidate = QLabel("候補: 1 / 1")
        self._lbl_candidate.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cand_layout.addWidget(self._lbl_candidate)

        btn_row = QHBoxLayout()
        self._btn_prev = QPushButton("◀ 前の候補")
        self._btn_prev.setEnabled(False)
        self._btn_prev.clicked.connect(self._prev_candidate)
        btn_row.addWidget(self._btn_prev)

        self._btn_next = QPushButton("次の候補 ▶")
        self._btn_next.setEnabled(False)
        self._btn_next.clicked.connect(self._next_candidate)
        btn_row.addWidget(self._btn_next)

        cand_layout.addLayout(btn_row)
        layout.addWidget(cand_group)

        # 表示設定グループ
        disp_group = QGroupBox("表示設定")
        disp_layout = QVBoxLayout(disp_group)

        self._chk_diff = QCheckBox("差分レイヤを表示")
        self._chk_diff.setChecked(False)
        self._chk_diff.setToolTip("復元Aの改変箇所を青（明るくした）/ 赤（暗くした）で表示")
        self._chk_diff.toggled.connect(self.diff_toggled)
        disp_layout.addWidget(self._chk_diff)

        # 透過度スライダー
        alpha_label = QLabel("重ね合わせ透過度:")
        disp_layout.addWidget(alpha_label)

        slider_row = QHBoxLayout()
        self._lbl_alpha_val = QLabel("70%")
        self._lbl_alpha_val.setFixedWidth(36)
        self._slider_alpha = QSlider(Qt.Orientation.Horizontal)
        self._slider_alpha.setRange(0, 100)
        self._slider_alpha.setValue(70)
        self._slider_alpha.setTickInterval(10)
        self._slider_alpha.valueChanged.connect(self._on_alpha_changed)
        slider_row.addWidget(self._slider_alpha)
        slider_row.addWidget(self._lbl_alpha_val)
        disp_layout.addLayout(slider_row)

        layout.addWidget(disp_group)

        layout.addStretch()

    def _prev_candidate(self) -> None:
        """前の復元B 候補に切り替える。"""
        if self._current_candidate > 0:
            self._current_candidate -= 1
            self._update_candidate_label()
            self.candidate_changed.emit(self._current_candidate)

    def _next_candidate(self) -> None:
        """次の復元B 候補に切り替える。"""
        if self._current_candidate < self._num_candidates - 1:
            self._current_candidate += 1
            self._update_candidate_label()
            self.candidate_changed.emit(self._current_candidate)

    def _update_candidate_label(self) -> None:
        """候補番号ラベルを更新する。"""
        self._lbl_candidate.setText(
            f"候補: {self._current_candidate + 1} / {self._num_candidates}"
        )
        self._btn_prev.setEnabled(self._current_candidate > 0)
        self._btn_next.setEnabled(self._current_candidate < self._num_candidates - 1)

    def _on_alpha_changed(self, value: int) -> None:
        """透過度スライダーの値が変化したときのハンドラ。

        Args:
            value: スライダーの値（0〜100）。
        """
        self._lbl_alpha_val.setText(f"{value}%")
        self.blend_alpha_changed.emit(value / 100.0)

    def set_num_candidates(self, n: int) -> None:
        """復元B の候補数を設定する。

        Args:
            n: 候補数。
        """
        self._num_candidates = max(1, n)
        self._current_candidate = 0
        self._update_candidate_label()

    def set_running(self, running: bool) -> None:
        """処理中かどうかに応じてUIの有効/無効を切り替える。

        Args:
            running: True なら処理中（ボタンを無効化）。
        """
        self._btn_run.setEnabled(not running)
        self._btn_run.setText("処理中..." if running else "▶ 処理開始")

    @property
    def run_a_enabled(self) -> bool:
        """復元A の実行が有効かどうか。

        Returns:
            True なら復元A を実行する。
        """
        return self._chk_run_a.isChecked()

    @property
    def run_b_enabled(self) -> bool:
        """復元B の実行が有効かどうか。

        Returns:
            True なら復元B を実行する。
        """
        return self._chk_run_b.isChecked()

    @property
    def blend_alpha(self) -> float:
        """現在の透過度を返す。

        Returns:
            透過度（0.0〜1.0）。
        """
        return self._slider_alpha.value() / 100.0
