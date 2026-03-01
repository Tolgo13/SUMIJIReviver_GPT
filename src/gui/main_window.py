"""メインウィンドウモジュール。

アプリケーションのメインウィンドウを実装する。
PyQt6 の QMainWindow ベースで、メニュー・ツールバー・ドッキングパネルを構成する。
推論パイプラインを QThread で非同期実行し、GUI のフリーズを防ぐ。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QAction, QIcon
from PyQt6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QStatusBar,
    QToolBar,
    QWidget,
)
from PyQt6.QtCore import Qt

from .controls import ControlPanel
from .log_viewer import LogViewerPanel
from .metadata_panel import MetadataPanel
from .progress_dialog import ProgressDialog
from .styles import APP_STYLE, STATUS_DONE_COLOR, STATUS_ERROR_COLOR, STATUS_IDLE_COLOR, STATUS_PROCESSING_COLOR
from .viewer_panel import ImageViewerPanel
from ..preprocess.io_handler import load_image, save_image, numpy_to_tensor, tensor_to_numpy
from ..utils.config import get_default_config
from ..utils.logger import create_processing_log, save_processing_log
from ..utils.metadata import InputMetadata, ProcessingMetadata, save_metadata

logger = logging.getLogger(__name__)


class DummyInferenceWorker(QThread):
    """ダミーの推論ワーカー（Phase 1 用 / モデルなし）。

    Phase 1 ではモデルが未実装のため、ダミーの処理（元画像に軽微な加工）を
    行うことで GUI のスケルトン動作を確認する。
    Phase 2 以降で実際のモデルに差し替える。

    Signals:
        progress_updated(int): 進捗率 (0〜100) の更新。
        stage_changed(str): 処理段階の変更。
        result_ready(dict): 推論結果の完了通知。
        error_occurred(str): エラー発生通知。
    """

    progress_updated = pyqtSignal(int)
    stage_changed = pyqtSignal(str)
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        image: np.ndarray,
        run_a: bool = True,
        run_b: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        """初期化する。

        Args:
            image: 処理対象の画像。shape=(H, W, 3), dtype=uint8, RGB。
            run_a: 復元A を実行するか。
            run_b: 復元B を実行するか。
            parent: 親ウィジェット。
        """
        super().__init__(parent)
        self._image = image
        self._run_a = run_a
        self._run_b = run_b

    def run(self) -> None:
        """推論を実行する（別スレッド）。

        Phase 1 ではダミー処理としてコントラスト調整を行う。
        """
        try:
            import time
            import cv2

            self.stage_changed.emit("前処理中...")
            self.progress_updated.emit(10)
            time.sleep(0.3)

            self.stage_changed.emit("セグメンテーション中...")
            self.progress_updated.emit(30)
            time.sleep(0.3)

            result: dict[str, Any] = {"original": self._image}

            if self._run_a:
                self.stage_changed.emit("復元A 処理中...")
                self.progress_updated.emit(50)
                time.sleep(0.5)
                # ダミー: コントラスト強調
                restored_a = cv2.convertScaleAbs(self._image, alpha=1.2, beta=10)
                diff = restored_a.astype(np.int16) - self._image.astype(np.int16)
                diff_layer = np.clip(diff, -127, 127).astype(np.int8)
                result["restored_a"] = restored_a
                result["diff_layer_a"] = diff_layer.astype(np.float32)

            if self._run_b:
                self.stage_changed.emit("復元B（候補1/3）生成中...")
                self.progress_updated.emit(70)
                time.sleep(0.5)
                # ダミー: わずかなノイズを加えた候補を3つ生成
                candidates = []
                rng = np.random.default_rng(42)
                for i in range(3):
                    noise = rng.integers(-15, 15, self._image.shape, dtype=np.int16)
                    cand = np.clip(self._image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                    candidates.append(cand)
                uncertainty = rng.random(self._image.shape[:2]).astype(np.float32) * 0.3
                result["candidates_b"] = candidates
                result["uncertainty"] = uncertainty

            self.stage_changed.emit("完了")
            self.progress_updated.emit(100)
            self.result_ready.emit(result)

        except Exception as e:
            logger.exception("推論中にエラーが発生しました")
            self.error_occurred.emit(str(e))


class MainWindow(QMainWindow):
    """アプリケーションのメインウィンドウ。

    QMainWindow は PyQt6 のメインウィンドウクラスで、
    メニューバー・ツールバー・ステータスバー・ドッキングウィジェットを
    標準装備する。

    主な責務:
    - メニューバーの構築（ファイル操作・処理実行・表示切替）
    - 画像表示パネル・操作パネル・メタデータパネルの配置
    - 推論パイプライン（Agent 2→3→4）の非同期実行管理
    - 処理ログの自動記録
    """

    def __init__(self) -> None:
        """ウィンドウの初期化。

        各パネルをドッキングウィジェットとして配置し、
        シグナル・スロット接続（PyQt6 のイベント通信機構）を設定する。
        """
        super().__init__()
        self._current_image: np.ndarray | None = None
        self._current_filepath: Path | None = None
        self._worker: DummyInferenceWorker | None = None
        self._last_result: dict[str, Any] = {}

        # 学習済みモデルのウェイトパス（None = 未ロード）
        _root = Path(__file__).resolve().parents[2]
        self._model_paths: dict[str, Path | None] = {
            "segmentation": self._find_weight(_root / "weights" / "segmentation" / "best_multitask_seg.pth"),
            "restore_a":    self._find_weight(_root / "weights" / "restore_a" / "best_restore_a.pth"),
            "restore_b":    self._find_weight(_root / "weights" / "restore_b" / "best_restore_b.pth"),
        }

        try:
            self._config = get_default_config()
        except FileNotFoundError:
            self._config = None
            logger.warning("設定ファイルが見つかりません。デフォルト値を使用します")

        self._setup_ui()
        self._connect_signals()
        self._update_model_status_bar()

    def _setup_ui(self) -> None:
        """UIを構築する。"""
        self.setWindowTitle("墨字復元アプリ — SumijiReviver v0.1.0")
        self.resize(1300, 950)
        self.setStyleSheet(APP_STYLE)

        # 中央ウィジェット: 画像ビューアー
        self._viewer = ImageViewerPanel()
        self.setCentralWidget(self._viewer)

        # 操作パネル（右ドック）
        self._controls = ControlPanel()
        dock_controls = QDockWidget("操作パネル", self)
        dock_controls.setWidget(self._controls)
        dock_controls.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_controls)

        # メタデータパネル（下ドック）
        self._metadata_panel = MetadataPanel()
        scroll_meta = QScrollArea()
        scroll_meta.setWidgetResizable(True)
        scroll_meta.setWidget(self._metadata_panel)
        dock_meta = QDockWidget("資料情報", self)
        dock_meta.setWidget(scroll_meta)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock_meta)

        # ログビューア（右下ドック）
        self._log_viewer = LogViewerPanel()
        dock_log = QDockWidget("処理ログ", self)
        dock_log.setWidget(self._log_viewer)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_log)

        # メニューバー
        self._build_menu()

        # ツールバー
        self._build_toolbar()

        # ステータスバー
        self._statusbar = QStatusBar()
        self.setStatusBar(self._statusbar)
        self._lbl_status = QLabel("画像を開いてください")
        self._lbl_status.setStyleSheet(f"color: {STATUS_IDLE_COLOR};")
        self._statusbar.addWidget(self._lbl_status)

    def _build_menu(self) -> None:
        """メニューバーを構築する。"""
        menubar = self.menuBar()

        # ファイルメニュー
        file_menu = menubar.addMenu("ファイル(&F)")

        act_open = QAction("開く(&O)...", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self.open_image)
        file_menu.addAction(act_open)

        act_save = QAction("結果を保存(&S)...", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self.save_results)
        file_menu.addAction(act_save)

        file_menu.addSeparator()

        act_quit = QAction("終了(&Q)", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        # 処理メニュー
        proc_menu = menubar.addMenu("処理(&P)")

        act_run = QAction("復元処理を実行(&R)", self)
        act_run.setShortcut("Ctrl+R")
        act_run.triggered.connect(self.run_pipeline)
        proc_menu.addAction(act_run)

        proc_menu.addSeparator()

        act_model = QAction("モデル設定(&M)...", self)
        act_model.setShortcut("Ctrl+M")
        act_model.triggered.connect(self.open_model_settings)
        proc_menu.addAction(act_model)

        # 表示メニュー
        view_menu = menubar.addMenu("表示(&V)")

        act_fit = QAction("画像をウィンドウに合わせる(&F)", self)
        act_fit.setShortcut("Ctrl+F")
        act_fit.triggered.connect(self._viewer.fit_all)
        view_menu.addAction(act_fit)

        # ヘルプメニュー
        help_menu = menubar.addMenu("ヘルプ(&H)")

        act_about = QAction("このアプリについて(&A)", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    def _build_toolbar(self) -> None:
        """ツールバーを構築する。"""
        toolbar = QToolBar("メインツールバー")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        act_open = QAction("開く", self)
        act_open.triggered.connect(self.open_image)
        toolbar.addAction(act_open)

        act_model = QAction("モデル設定", self)
        act_model.triggered.connect(self.open_model_settings)
        toolbar.addAction(act_model)

        act_run = QAction("処理開始", self)
        act_run.triggered.connect(self.run_pipeline)
        toolbar.addAction(act_run)

        act_save = QAction("保存", self)
        act_save.triggered.connect(self.save_results)
        toolbar.addAction(act_save)

        toolbar.addSeparator()

        act_fit = QAction("全体表示", self)
        act_fit.triggered.connect(self._viewer.fit_all)
        toolbar.addAction(act_fit)

    def _connect_signals(self) -> None:
        """シグナル・スロットを接続する。"""
        self._controls.run_requested.connect(self.run_pipeline)
        self._controls.diff_toggled.connect(self._viewer.toggle_diff_overlay)
        self._controls.candidate_changed.connect(self._on_candidate_changed)

    def open_image(self) -> None:
        """画像ファイルを開く。

        QFileDialog でファイル選択ダイアログを表示し、
        選択された画像を読み込んで原画像パネルに表示する。
        対応形式: TIFF, PNG, JPEG, BMP。
        TIFF は非圧縮・16bit 対応（文化財画像の標準）。
        """
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "画像ファイルを開く",
            "",
            "画像ファイル (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;すべてのファイル (*)",
        )
        if not filepath:
            return

        try:
            image = load_image(filepath, color_mode="rgb")
            self._current_image = image
            self._current_filepath = Path(filepath)
            self._last_result = {}

            self._viewer.set_images(original=image)
            self._viewer.fit_all()

            self._metadata_panel.set_filename_display(self._current_filepath.name)
            self._update_status(f"{self._current_filepath.name} を読み込みました", STATUS_DONE_COLOR)
            self.setWindowTitle(
                f"墨字復元アプリ — {self._current_filepath.name}"
            )
            self._log_viewer.log_stage(f"ファイルを開きました: {self._current_filepath.name}")

        except Exception as e:
            logger.exception("画像の読み込みに失敗しました")
            QMessageBox.critical(self, "読み込みエラー", f"画像の読み込みに失敗しました:\n{e}")
            self._update_status("読み込みエラー", STATUS_ERROR_COLOR)

    def run_pipeline(self) -> None:
        """復元パイプラインを非同期で実行する。

        QThread（別スレッド）でモデル推論を実行し、
        メインスレッド（GUI）がフリーズしないようにする。

        実行順序:
        1. 前処理（Agent 1: パッチ分割）
        2. セグメンテーション（Agent 2: ROI 検出・マスク推定）
        3. 復元A（Agent 3: 保守的強調）← チェックボックス ON の場合
        4. 復元B（Agent 4: 推定補完）← チェックボックス ON の場合
        5. 後処理（パッチ統合・差分レイヤ生成）
        6. 結果表示の更新
        7. 処理ログの記録
        """
        if self._current_image is None:
            QMessageBox.warning(self, "警告", "先に画像を開いてください。")
            return

        if self._worker is not None and self._worker.isRunning():
            return

        self._controls.set_running(True)
        self._update_status("処理中...", STATUS_PROCESSING_COLOR)

        progress_dialog = ProgressDialog(self)
        progress_dialog.show()

        self._worker = DummyInferenceWorker(
            image=self._current_image,
            run_a=self._controls.run_a_enabled,
            run_b=self._controls.run_b_enabled,
        )

        self._worker.progress_updated.connect(progress_dialog.update_progress)
        self._worker.stage_changed.connect(progress_dialog.update_stage)
        self._worker.stage_changed.connect(
            lambda s: self._update_status(s, STATUS_PROCESSING_COLOR)
        )
        self._worker.result_ready.connect(
            lambda r: self._on_result_ready(r, progress_dialog)
        )
        self._worker.error_occurred.connect(
            lambda e: self._on_error(e, progress_dialog)
        )

        self._worker.start()

    def _on_result_ready(self, result: dict[str, Any], dialog: ProgressDialog) -> None:
        """推論結果が準備できたときのハンドラ。

        Args:
            result: 推論結果の辞書。
            dialog: 進捗ダイアログ（閉じるため）。
        """
        dialog.close()
        self._last_result = result
        self._controls.set_running(False)

        candidates = result.get("candidates_b", [])
        self._controls.set_num_candidates(len(candidates) if candidates else 1)

        self._viewer.set_images(
            original=result["original"],
            restored_a=result.get("restored_a"),
            restored_b=candidates[0] if candidates else result.get("restored_a"),
            uncertainty=result.get("uncertainty"),
            diff_layer=result.get("diff_layer_a"),
        )

        self._update_status("処理完了", STATUS_DONE_COLOR)
        self._log_viewer.log_stage("復元処理が完了しました")

        if result.get("restored_a") is not None:
            self._log_viewer.log_model("DummyRestoreA（Phase1スタブ）")
        if candidates:
            self._log_viewer.log_warning(
                f"復元B: {len(candidates)}候補を生成しました（推定です）"
            )

    def _on_error(self, error_msg: str, dialog: ProgressDialog) -> None:
        """推論エラーが発生したときのハンドラ。

        Args:
            error_msg: エラーメッセージ。
            dialog: 進捗ダイアログ（閉じるため）。
        """
        dialog.close()
        self._controls.set_running(False)
        self._update_status("エラーが発生しました", STATUS_ERROR_COLOR)
        self._log_viewer.log_error(error_msg)
        QMessageBox.critical(self, "処理エラー", f"処理中にエラーが発生しました:\n{error_msg}")

    def _on_candidate_changed(self, idx: int) -> None:
        """表示する復元B 候補が変化したときのハンドラ。

        Args:
            idx: 表示する候補のインデックス（0始まり）。
        """
        candidates = self._last_result.get("candidates_b", [])
        if 0 <= idx < len(candidates):
            self._viewer.set_images(
                original=self._last_result["original"],
                restored_a=self._last_result.get("restored_a"),
                restored_b=candidates[idx],
                uncertainty=self._last_result.get("uncertainty"),
                diff_layer=self._last_result.get("diff_layer_a"),
            )
            self._log_viewer.log_stage(f"復元B 候補 {idx + 1} を表示中")

    def save_results(self) -> None:
        """結果を保存する。

        保存内容（不可分の成果物として全て保存）:
        1. 原画像（コピー）
        2. 復元A画像
        3. 復元B画像（候補1〜N）
        4. 不確実性マップ
        5. 差分レイヤ
        6. 処理ログ（JSON 形式）
        7. メタデータ（JSON 形式）
        """
        if not self._last_result:
            QMessageBox.warning(self, "警告", "先に処理を実行してください。")
            return

        save_dir = QFileDialog.getExistingDirectory(
            self,
            "保存先ディレクトリを選択",
            "",
        )
        if not save_dir:
            return

        save_path = Path(save_dir)
        stem = (self._current_filepath.stem if self._current_filepath else "output")
        output_paths: dict[str, str] = {}

        try:
            # 1. 原画像
            orig_path = save_path / f"{stem}_original.tif"
            save_image(self._last_result["original"], orig_path)
            output_paths["original"] = str(orig_path)

            # 2. 復元A
            if "restored_a" in self._last_result:
                a_path = save_path / f"{stem}_restored_a.tif"
                save_image(self._last_result["restored_a"], a_path)
                output_paths["restored_a"] = str(a_path)

            # 3. 復元B 候補
            for i, cand in enumerate(self._last_result.get("candidates_b", [])):
                b_path = save_path / f"{stem}_restored_b_{i + 1}.tif"
                save_image(cand, b_path)
                output_paths[f"restored_b_{i + 1}"] = str(b_path)

            # 4. 不確実性マップ
            if "uncertainty" in self._last_result:
                unc_uint8 = (self._last_result["uncertainty"] * 255).clip(0, 255).astype(np.uint8)
                import cv2
                unc_colored = cv2.applyColorMap(unc_uint8, cv2.COLORMAP_JET)
                unc_path = save_path / f"{stem}_uncertainty.png"
                success, buf = cv2.imencode(".png", unc_colored)
                if success:
                    with open(unc_path, "wb") as f:
                        f.write(buf.tobytes())
                output_paths["uncertainty"] = str(unc_path)

            # 6. 処理ログ
            input_path = str(self._current_filepath) if self._current_filepath else ""
            log = create_processing_log(
                input_path=input_path,
                output_paths=output_paths,
                models_info=[{"name": "DummyModel", "version": "0.1.0", "weight_hash": ""}],
                parameters={"run_a": True, "run_b": bool(self._last_result.get("candidates_b"))},
            )
            save_processing_log(log, output_dir=save_path)
            self._log_viewer.log_processing_log(log)

            # 7. メタデータ
            input_meta = self._metadata_panel.get_input_metadata(
                filename=self._current_filepath.name if self._current_filepath else ""
            )
            proc_meta = ProcessingMetadata(
                pipeline_version="0.1.0",
                input_hash=log.get("input_hash", ""),
                output_hashes=log.get("output_hashes", {}),
                is_estimation=bool(self._last_result.get("candidates_b")),
                notes=self._metadata_panel.get_notes(),
            )
            save_metadata(input_meta, proc_meta, output_dir=save_path)

            self._update_status(f"保存完了: {save_path}", STATUS_DONE_COLOR)
            self._log_viewer.log_stage(f"結果を保存しました: {save_path}")
            QMessageBox.information(self, "保存完了", f"結果を保存しました:\n{save_path}")

        except Exception as e:
            logger.exception("保存中にエラーが発生しました")
            QMessageBox.critical(self, "保存エラー", f"保存中にエラーが発生しました:\n{e}")
            self._update_status("保存エラー", STATUS_ERROR_COLOR)

    def _update_status(self, message: str, color: str = STATUS_IDLE_COLOR) -> None:
        """ステータスバーのメッセージを更新する。

        Args:
            message: 表示するメッセージ。
            color: テキストの色（CSS カラーコード）。
        """
        self._lbl_status.setText(message)
        self._lbl_status.setStyleSheet(f"color: {color};")

    def _show_about(self) -> None:
        """「このアプリについて」ダイアログを表示する。"""
        QMessageBox.about(
            self,
            "このアプリについて",
            "墨字復元アプリ — SumijiReviver\n"
            "バージョン: 0.1.0\n\n"
            "和紙に書かれた墨字（古文書・表具資料等）の\n"
            "「かすれ」と「裏写り」を深層学習で復元するアプリです。\n\n"
            "二層出力設計:\n"
            "  復元A: 保守的強調（閲覧補助）\n"
            "  復元B: 推定補完（候補提示）\n\n"
            "⚠ 復元Bの出力は推定であり、学術利用には\n"
            "  復元Aを使用してください。",
        )

    # ------------------------------------------------------------------
    # モデル管理
    # ------------------------------------------------------------------

    @staticmethod
    def _find_weight(path: Path) -> "Path | None":
        """指定パスが存在すれば返し、存在しなければ None を返す。"""
        return path if path.exists() else None

    def open_model_settings(self) -> None:
        """モデル設定ダイアログを開き、ウェイトパスを更新する。"""
        dlg = ModelSettingsDialog(self._model_paths, self)
        if dlg.exec():
            self._model_paths = dlg.get_paths()
            self._update_model_status_bar()
            self._log_viewer.log_stage("モデル設定を更新しました")
            loaded = [k for k, v in self._model_paths.items() if v is not None]
            logger.info("モデル設定を更新: %s", loaded)

    def _update_model_status_bar(self) -> None:
        """ステータスバー右端にモデルのロード状態を表示する。"""
        labels = {
            "segmentation": "Seg",
            "restore_a": "A",
            "restore_b": "B",
        }
        parts = []
        for key, short in labels.items():
            ok = self._model_paths.get(key) is not None
            color = "#4a904a" if ok else "#909090"
            mark = "✔" if ok else "—"
            parts.append(f'<span style="color:{color};">{short}:{mark}</span>')
        html = "  モデル: " + " ".join(parts)

        if not hasattr(self, "_lbl_model_status"):
            from PyQt6.QtWidgets import QLabel
            self._lbl_model_status = QLabel()
            self._statusbar.addPermanentWidget(self._lbl_model_status)
        self._lbl_model_status.setText(html)


# ---------------------------------------------------------------------------
# モデル設定ダイアログ
# ---------------------------------------------------------------------------

from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout as _QHBox,
    QLineEdit, QPushButton, QVBoxLayout, QGroupBox,
)


class ModelSettingsDialog(QDialog):
    """3 種類のモデルウェイトパスを設定するダイアログ。

    各モデルに対して:
    - テキストフィールドで現在のパスを表示
    - 「…」ボタンでファイル選択ダイアログを開く
    - 「クリア」ボタンで未ロード状態に戻す
    """

    _MODEL_LABELS = [
        ("segmentation", "領域抽出 (Segmentation)\nbest_multitask_seg.pth"),
        ("restore_a",    "墨字復元 A (SwinIR)\nbest_restore_a.pth"),
        ("restore_b",    "欠損補完 B (Diffusion)\nbest_restore_b.pth"),
    ]

    def __init__(
        self,
        current_paths: dict[str, "Path | None"],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("モデル設定")
        self.setMinimumWidth(560)
        self._edits: dict[str, QLineEdit] = {}
        # ダイアログはシステム背景（明るい色）のためラベル等を黒に明示指定
        self.setStyleSheet("""
            QLabel      { color: #1a1a1a; }
            QGroupBox   { color: #1a1a1a; border: 1px solid #aaaaaa;
                          border-radius: 4px; margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QLineEdit   { color: #1a1a1a; background-color: #f5f5f5;
                          border: 1px solid #aaaaaa; border-radius: 3px; padding: 2px 4px; }
            QPushButton { color: #1a1a1a; }
        """)
        self._build_ui(current_paths)


    def _build_ui(self, current_paths: dict[str, "Path | None"]) -> None:
        root = QVBoxLayout(self)

        group = QGroupBox("学習済みモデルの重みファイル (.pth)")
        form = QFormLayout(group)
        form.setSpacing(8)

        for key, label in self._MODEL_LABELS:
            edit = QLineEdit()
            edit.setPlaceholderText("（未ロード）")
            edit.setReadOnly(True)
            p = current_paths.get(key)
            if p is not None:
                edit.setText(str(p))

            browse_btn = QPushButton("…")
            browse_btn.setFixedWidth(32)
            browse_btn.clicked.connect(lambda _checked, k=key, e=edit: self._browse(k, e))

            clear_btn = QPushButton("クリア")
            clear_btn.setFixedWidth(52)
            clear_btn.clicked.connect(lambda _checked, e=edit: e.clear())

            row = _QHBox()
            row.addWidget(edit)
            row.addWidget(browse_btn)
            row.addWidget(clear_btn)

            self._edits[key] = edit
            form.addRow(label, row)

        root.addWidget(group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _browse(self, key: str, edit: QLineEdit) -> None:
        """ファイル選択ダイアログを開き、選択パスをテキストフィールドにセットする。"""
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"重みファイルを選択 — {key}",
            "",
            "PyTorch Weights (*.pth *.pt);;すべてのファイル (*)",
        )
        if path:
            edit.setText(path)

    def get_paths(self) -> dict[str, "Path | None"]:
        """ダイアログで設定されたパス辞書を返す。"""
        result: dict[str, Path | None] = {}
        for key, edit in self._edits.items():
            text = edit.text().strip()
            result[key] = Path(text) if text else None
        return result
