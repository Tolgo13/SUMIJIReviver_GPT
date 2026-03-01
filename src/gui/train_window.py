"""学習アプリのメインウィンドウモジュール。

タブ切り替えで 3 種類の学習スクリプト（Segmentation / Restore A / Restore B）を
パラメータ設定 → 実行 → ログ確認 → 停止できるGUIウィンドウ。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QFont, QTextCursor
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.gui.utils.process_runner import ScriptRunner
from src.gui.styles import APP_STYLE

# プロジェクトルートは train_app.py から起動することを前提とする
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


# ---------------------------------------------------------------------------
# パラメータパネル基底クラス
# ---------------------------------------------------------------------------

class _BaseParamWidget(QWidget):
    """各タブの共通レイアウト（パラメータフォーム + 共通ボタン）を提供する基底クラス。"""

    # サブクラスが設定するクラス変数
    SCRIPT_NAME: str = ""          # scripts/ 以下のファイル名
    DISPLAY_NAME: str = ""         # タブ表示名

    def __init__(self, runner: ScriptRunner, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._runner = runner
        self._build_ui()

    # ------------------------------------------------------------------
    # UI 構築
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # タブ内はシステムデフォルト背景（明るい色）になるため、
        # ラベル・スピンボックス等の文字色を黒に明示指定する
        self.setStyleSheet("""
            QLabel { color: #1a1a1a; }
            QGroupBox { color: #1a1a1a; border: 1px solid #aaaaaa;
                        border-radius: 4px; margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QSpinBox, QDoubleSpinBox, QLineEdit, QComboBox {
                color: #1a1a1a; background-color: #ffffff;
                border: 1px solid #aaaaaa; border-radius: 3px; padding: 2px 4px;
            }
        """)

        # ── パラメータグループ ──
        param_group = QGroupBox("パラメータ設定")
        form = QFormLayout(param_group)
        form.setSpacing(6)
        self._add_common_params(form)
        self._add_extra_params(form)   # サブクラスが拡張
        root.addWidget(param_group)


        # ── ボタン行 ──
        btn_row = QHBoxLayout()

        self._run_btn = QPushButton("学習開始")
        self._run_btn.setObjectName("run_btn")
        self._run_btn.setStyleSheet("QPushButton { background-color: #2e6da4; color: #ffffff; font-weight: bold; }")
        self._run_btn.clicked.connect(self._on_run)

        self._stop_btn = QPushButton("停止")
        self._stop_btn.setObjectName("stop_btn")
        self._stop_btn.setStyleSheet("QPushButton { background-color: #8B1A1A; color: #ffffff; font-weight: bold; }")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop)

        btn_row.addWidget(self._run_btn)
        btn_row.addWidget(self._stop_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

        root.addStretch()

    def _add_common_params(self, form: QFormLayout) -> None:
        """全スクリプト共通のパラメータを追加する。"""
        # data_dir
        self._data_dir_edit = QLineEdit("data/train")
        self._data_dir_edit.setToolTip(
            "学習データのルートディレクトリ。\n"
            "内部に clean/（参照画像）と verso/（裏面画像）を含むこと。"
        )
        data_dir_row = QHBoxLayout()
        data_dir_row.addWidget(self._data_dir_edit)
        browse_btn = QPushButton("…")
        browse_btn.setFixedWidth(30)
        browse_btn.setToolTip("フォルダ選択ダイアログを開く")
        browse_btn.clicked.connect(self._browse_data_dir)
        data_dir_row.addWidget(browse_btn)
        form.addRow("データディレクトリ:", data_dir_row)

        # output_dir
        self._output_dir_edit = QLineEdit(
            f"weights/{self.SCRIPT_NAME.replace('train_', '').replace('.py', '')}"
        )
        self._output_dir_edit.setToolTip(
            "学習済み重みファイル (.pth) の保存先ディレクトリ。\n"
            "存在しない場合は自動生成される。"
        )
        out_dir_row = QHBoxLayout()
        out_dir_row.addWidget(self._output_dir_edit)
        out_browse_btn = QPushButton("…")
        out_browse_btn.setFixedWidth(30)
        out_browse_btn.setToolTip("フォルダ選択ダイアログを開く")
        out_browse_btn.clicked.connect(self._browse_output_dir)
        out_dir_row.addWidget(out_browse_btn)
        form.addRow("出力ディレクトリ:", out_dir_row)

        # epochs
        self._epochs_spin = QSpinBox()
        self._epochs_spin.setRange(1, 10000)
        self._epochs_spin.setValue(self._default_epochs())
        self._epochs_spin.setToolTip(
            "学習を繰り返す総エポック数。\n"
            "多いほど精度が上がる可能性があるが、過学習に注意。\n"
            "目安: Seg=300 / 復元A=500 / 復元B=300"
        )
        form.addRow("エポック数:", self._epochs_spin)

        # batch_size
        self._batch_spin = QSpinBox()
        self._batch_spin.setRange(1, 256)
        self._batch_spin.setValue(self._default_batch())
        self._batch_spin.setToolTip(
            "1 回の勾配更新に使う画像パッチ数。\n"
            "大きいほど学習が安定するが VRAM 消費が増える。\n"
            "VRAM 8GB 目安: Seg=8、復元A/B=4"
        )
        form.addRow("バッチサイズ:", self._batch_spin)

        # lr
        self._lr_spin = QDoubleSpinBox()
        self._lr_spin.setDecimals(6)
        self._lr_spin.setRange(1e-7, 1.0)
        self._lr_spin.setSingleStep(1e-5)
        self._lr_spin.setValue(self._default_lr())
        self._lr_spin.setToolTip(
            "Adam オプティマイザの初期学習率。\n"
            "大きすぎると発散、小さすぎると収束が遅い。\n"
            "目安: Seg=1e-4 / 復元A=2e-4 / 復元B=1e-4"
        )
        form.addRow("学習率 (lr):", self._lr_spin)

        # patch_size
        self._patch_spin = QSpinBox()
        self._patch_spin.setRange(64, 1024)
        self._patch_spin.setSingleStep(64)
        self._patch_spin.setValue(512)
        self._patch_spin.setToolTip(
            "画像から切り出す正方形パッチのサイズ（ピクセル）。\n"
            "大きいほど文脈情報が豊富になるが VRAM を多く消費する。\n"
            "推奨: 512（400 DPI スキャン標準）"
        )
        form.addRow("パッチサイズ:", self._patch_spin)

        # val_interval
        self._val_interval_spin = QSpinBox()
        self._val_interval_spin.setRange(1, 1000)
        self._val_interval_spin.setValue(10)
        self._val_interval_spin.setToolTip(
            "検証（バリデーション）を実行するエポック間隔。\n"
            "10 なら 10・20・30... エポックごとに検証損失を計算する。"
        )
        form.addRow("検証間隔 (epoch):", self._val_interval_spin)

        # save_interval
        self._save_interval_spin = QSpinBox()
        self._save_interval_spin.setRange(1, 1000)
        self._save_interval_spin.setValue(50)
        self._save_interval_spin.setToolTip(
            "チェックポイント (.pth) を保存するエポック間隔。\n"
            "学習が途中で中断した場合も、ここから再開できる。"
        )
        form.addRow("保存間隔 (epoch):", self._save_interval_spin)

        # resume
        self._resume_edit = QLineEdit()
        self._resume_edit.setPlaceholderText("（省略可）チェックポイント .pth パス")
        self._resume_edit.setToolTip(
            "学習を途中から再開する場合にチェックポイントファイルを指定する。\n"
            "空欄の場合は最初から学習を開始する。"
        )
        resume_row = QHBoxLayout()
        resume_row.addWidget(self._resume_edit)
        resume_browse_btn = QPushButton("…")
        resume_browse_btn.setFixedWidth(30)
        resume_browse_btn.setToolTip("チェックポイントファイルを選択する")
        resume_browse_btn.clicked.connect(self._browse_resume)
        resume_row.addWidget(resume_browse_btn)
        form.addRow("再開 (resume):", resume_row)

    def _add_extra_params(self, form: QFormLayout) -> None:
        """サブクラスで追加パラメータを実装する（デフォルトは何もしない）。"""
        pass

    # ------------------------------------------------------------------
    # デフォルト値 (サブクラスでオーバーライド可能)
    # ------------------------------------------------------------------

    def _default_epochs(self) -> int:
        return 300

    def _default_batch(self) -> int:
        return 8

    def _default_lr(self) -> float:
        return 1e-4

    # ------------------------------------------------------------------
    # ブラウザダイアログ
    # ------------------------------------------------------------------

    def _browse_data_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "データディレクトリを選択", _PROJECT_ROOT)
        if path:
            self._data_dir_edit.setText(os.path.relpath(path, _PROJECT_ROOT))

    def _browse_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "出力ディレクトリを選択", _PROJECT_ROOT)
        if path:
            self._output_dir_edit.setText(os.path.relpath(path, _PROJECT_ROOT))

    def _browse_resume(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "チェックポイントを選択", _PROJECT_ROOT, "PyTorch (*.pth *.pt)")
        if path:
            self._resume_edit.setText(os.path.relpath(path, _PROJECT_ROOT))

    # ------------------------------------------------------------------
    # コマンドライン引数の構築
    # ------------------------------------------------------------------

    def _build_args(self) -> list[str]:
        """共通引数リストを構築する。サブクラスはこれを拡張できる。"""
        args: list[str] = []
        args += ["--data_dir", self._data_dir_edit.text()]
        args += ["--output_dir", self._output_dir_edit.text()]
        args += ["--epochs", str(self._epochs_spin.value())]
        args += ["--batch_size", str(self._batch_spin.value())]
        args += ["--lr", str(self._lr_spin.value())]
        args += ["--patch_size", str(self._patch_spin.value())]
        args += ["--val_interval", str(self._val_interval_spin.value())]
        args += ["--save_interval", str(self._save_interval_spin.value())]
        resume = self._resume_edit.text().strip()
        if resume:
            args += ["--resume", resume]
        return args

    # ------------------------------------------------------------------
    # 実行 / 停止スロット
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _on_run(self) -> None:
        self._run_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        script = os.path.join(_PROJECT_ROOT, "scripts", self.SCRIPT_NAME)
        self._runner.run(script, self._build_args(), cwd=_PROJECT_ROOT)

    @pyqtSlot()
    def _on_stop(self) -> None:
        self._runner.stop()

    def reset_buttons(self) -> None:
        """学習終了後にボタン状態をリセットする。"""
        self._run_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)


# ---------------------------------------------------------------------------
# 各タブ実装
# ---------------------------------------------------------------------------

class SegmentationTab(_BaseParamWidget):
    SCRIPT_NAME = "train_segmentation.py"
    DISPLAY_NAME = "領域抽出 (Seg)"

    def _default_epochs(self) -> int:
        return 300

    def _default_batch(self) -> int:
        return 8

    def _add_extra_params(self, form: QFormLayout) -> None:
        self._base_filters_spin = QSpinBox()
        self._base_filters_spin.setRange(8, 512)
        self._base_filters_spin.setValue(64)
        self._base_filters_spin.setToolTip(
            "U-Net の最浅層のフィルタ（チャンネル）数。\n"
            "大きいほどモデル容量が増えるが VRAM 消費も増加する。\n"
            "推奨: 64（標準）/ 32（軽量）/ 128（高精度）"
        )
        form.addRow("基底フィルタ数:", self._base_filters_spin)

    def _build_args(self) -> list[str]:
        args = super()._build_args()
        args += ["--base_filters", str(self._base_filters_spin.value())]
        return args


class RestoreATab(_BaseParamWidget):
    SCRIPT_NAME = "train_restore_a.py"
    DISPLAY_NAME = "墨字復元 A"

    def _default_epochs(self) -> int:
        return 500

    def _default_batch(self) -> int:
        return 4

    def _default_lr(self) -> float:
        return 2e-4

    def _add_extra_params(self, form: QFormLayout) -> None:
        self._embed_dim_spin = QSpinBox()
        self._embed_dim_spin.setRange(32, 512)
        self._embed_dim_spin.setSingleStep(12)
        self._embed_dim_spin.setValue(180)
        self._embed_dim_spin.setToolTip(
            "SwinIR の埋め込み次元数（特徴ベクトルの幅）。\n"
            "大きいほど表現力が高いが VRAM 消費が増加する。\n"
            "推奨: 180（標準）/ 96（軽量）/ 240（高精度）"
        )
        form.addRow("埋め込み次元 (embed_dim):", self._embed_dim_spin)

        self._seg_weights_edit = QLineEdit()
        self._seg_weights_edit.setPlaceholderText("（省略可）Seg 重みパス")
        self._seg_weights_edit.setToolTip(
            "事前学習済みの Segmentation モデル重みを指定すると、\n"
            "ink_mask / showthrough_mask をより正確に生成して学習に利用する。\n"
            "省略した場合はゼロマスクで代替する。"
        )
        seg_row = QHBoxLayout()
        seg_row.addWidget(self._seg_weights_edit)
        seg_btn = QPushButton("…")
        seg_btn.setFixedWidth(30)
        seg_btn.setToolTip("重みファイルを選択する")
        seg_btn.clicked.connect(self._browse_seg_weights)
        seg_row.addWidget(seg_btn)
        form.addRow("Seg 重み (オプション):", seg_row)

    def _browse_seg_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Seg 重みを選択", _PROJECT_ROOT, "PyTorch (*.pth *.pt)")
        if path:
            self._seg_weights_edit.setText(os.path.relpath(path, _PROJECT_ROOT))

    def _build_args(self) -> list[str]:
        args = super()._build_args()
        args += ["--embed_dim", str(self._embed_dim_spin.value())]
        seg = self._seg_weights_edit.text().strip()
        if seg:
            args += ["--seg_weights", seg]
        return args


class RestoreBTab(_BaseParamWidget):
    SCRIPT_NAME = "train_restore_b.py"
    DISPLAY_NAME = "欠損補完 B"

    def _default_epochs(self) -> int:
        return 300

    def _default_batch(self) -> int:
        return 4

    def _add_extra_params(self, form: QFormLayout) -> None:
        self._model_channels_spin = QSpinBox()
        self._model_channels_spin.setRange(32, 512)
        self._model_channels_spin.setSingleStep(32)
        self._model_channels_spin.setValue(128)
        self._model_channels_spin.setToolTip(
            "Diffusion U-Net の基底チャンネル数。\n"
            "大きいほどモデル容量が増えるが VRAM 消費も増加する。\n"
            "推奨: 128（標準）/ 64（軽量）/ 256（高精度）"
        )
        form.addRow("モデルチャンネル数:", self._model_channels_spin)

        self._diffusion_steps_spin = QSpinBox()
        self._diffusion_steps_spin.setRange(10, 5000)
        self._diffusion_steps_spin.setSingleStep(100)
        self._diffusion_steps_spin.setValue(1000)
        self._diffusion_steps_spin.setToolTip(
            "学習時の拡散ノイズスケジュールのステップ数。\n"
            "多いほど高品質だが学習・推論が遅くなる。\n"
            "推奨: 1000（標準）"
        )
        form.addRow("拡散ステップ数:", self._diffusion_steps_spin)

        self._inference_steps_spin = QSpinBox()
        self._inference_steps_spin.setRange(1, 1000)
        self._inference_steps_spin.setValue(50)
        self._inference_steps_spin.setToolTip(
            "推論（サンプリング）時の DDIM ステップ数。\n"
            "少ないほど高速、多いほど高品質な画像が得られる。\n"
            "推奨: 50（速度・品質バランス）"
        )
        form.addRow("推論ステップ数:", self._inference_steps_spin)

    def _build_args(self) -> list[str]:
        args = super()._build_args()
        args += ["--model_channels", str(self._model_channels_spin.value())]
        args += ["--diffusion_steps", str(self._diffusion_steps_spin.value())]
        args += ["--inference_steps", str(self._inference_steps_spin.value())]
        return args


# ---------------------------------------------------------------------------
# メインウィンドウ
# ---------------------------------------------------------------------------

class TrainWindow(QMainWindow):
    """学習専用アプリのメインウィンドウ。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SumijiReviver-GPT 学習ツール")
        self.resize(800, 700)
        self.setStyleSheet(APP_STYLE)

        # 共通の ScriptRunner
        self._runner = ScriptRunner(self)
        self._runner.log_line.connect(self._append_log)
        self._runner.started.connect(self._on_process_started)
        self._runner.finished.connect(self._on_process_finished)

        self._build_ui()

    # ------------------------------------------------------------------
    # UI 構築
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # タイトル
        title = QLabel("SumijiReviver-GPT 学習ツール")
        title.setFont(QFont("Meiryo", 13, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #a0c8ff; padding: 4px;")
        root.addWidget(title)

        # ── タブウィジェット ──
        self._tabs = QTabWidget()
        self._seg_tab = SegmentationTab(self._runner)
        self._restore_a_tab = RestoreATab(self._runner)
        self._restore_b_tab = RestoreBTab(self._runner)

        self._tabs.addTab(self._seg_tab, self._seg_tab.DISPLAY_NAME)
        self._tabs.addTab(self._restore_a_tab, self._restore_a_tab.DISPLAY_NAME)
        self._tabs.addTab(self._restore_b_tab, self._restore_b_tab.DISPLAY_NAME)

        self._tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self._tabs)

        # ── プログレスバー ──
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)  # インジケーターモード（初期は非表示）
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        # ── ログエリア ──
        log_group = QGroupBox("実行ログ")
        log_layout = QVBoxLayout(log_group)

        self._log_area = QPlainTextEdit()
        self._log_area.setReadOnly(True)
        self._log_area.setMinimumHeight(220)
        self._log_area.setFont(QFont("Consolas", 10))
        log_layout.addWidget(self._log_area)

        log_btn_row = QHBoxLayout()
        clear_btn = QPushButton("ログをクリア")
        clear_btn.clicked.connect(self._log_area.clear)
        log_btn_row.addStretch()
        log_btn_row.addWidget(clear_btn)
        log_layout.addLayout(log_btn_row)

        root.addWidget(log_group)

        # ステータスバー
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("待機中")

    # ------------------------------------------------------------------
    # スロット
    # ------------------------------------------------------------------

    @pyqtSlot(str)
    def _append_log(self, line: str) -> None:
        """ログ行を追記し、エポック進捗を抽出する。"""
        self._log_area.appendPlainText(line)
        # 末尾に自動スクロール
        cursor = self._log_area.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._log_area.setTextCursor(cursor)

        # 正規表現でエポック情報を抽出してステータスバーに表示
        m = re.search(r"Epoch\s+(\d+)/(\d+)", line)
        if m:
            current, total = int(m.group(1)), int(m.group(2))
            self._status_bar.showMessage(f"学習中 — Epoch {current}/{total}")

    @pyqtSlot()
    def _on_process_started(self) -> None:
        self._progress.setVisible(True)
        self._log_area.appendPlainText("=" * 60)
        self._log_area.appendPlainText(f"[INFO] 学習プロセスを開始しました。")
        self._log_area.appendPlainText("=" * 60)
        self._status_bar.showMessage("学習中…")

    @pyqtSlot(int)
    def _on_process_finished(self, exit_code: int) -> None:
        self._progress.setVisible(False)
        msg = "完了" if exit_code == 0 else f"異常終了（コード: {exit_code}）"
        self._log_area.appendPlainText("=" * 60)
        self._log_area.appendPlainText(f"[INFO] プロセス終了: {msg}")
        self._log_area.appendPlainText("=" * 60)
        self._status_bar.showMessage(f"学習終了: {msg}")

        # アクティブタブのボタンをリセット
        current_tab = self._tabs.currentWidget()
        if hasattr(current_tab, "reset_buttons"):
            current_tab.reset_buttons()

    @pyqtSlot(int)
    def _on_tab_changed(self, _index: int) -> None:
        """実行中は他タブへの切り替えを禁止しない（ログは共通）。"""
        pass
