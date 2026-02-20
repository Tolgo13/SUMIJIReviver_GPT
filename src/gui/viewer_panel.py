"""画像表示パネルモジュール。

4画面同期表示（原画像・復元A・復元B・不確実性マップ）を実装する。
ズーム・パン操作が全パネルで同期し、文化財の並置比較を実現する。
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QRectF, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .styles import (
    ORIGINAL_LABEL_STYLE,
    RESTORATION_A_LABEL_STYLE,
    RESTORATION_B_LABEL_STYLE,
    RESTORATION_B_WARNING_STYLE,
)

logger = logging.getLogger(__name__)


class SyncedGraphicsView(QGraphicsView):
    """同期可能な QGraphicsView。

    マウスホイールでのズームとドラッグでのパン操作をサポートし、
    シグナルで他のビューと同期できる。

    Signals:
        zoom_changed(float): ズーム倍率が変化したとき。
        scroll_changed(int, int): スクロール位置が変化したとき (x, y)。
    """

    zoom_changed = pyqtSignal(float)
    scroll_changed = pyqtSignal(int, int)

    def __init__(self, scene: "QGraphicsScene", parent: QWidget | None = None) -> None:
        """初期化する。

        Args:
            scene: 表示する QGraphicsScene。
            parent: 親ウィジェット。
        """
        super().__init__(scene, parent)
        self._zoom_factor = 1.0
        self._is_syncing = False

        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(self.renderHints())
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(200, 150)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """マウスホイールでズームする。

        Ctrl キーなしでもズーム可能（文化財比較作業の利便性重視）。

        Args:
            event: ホイールイベント。
        """
        delta = event.angleDelta().y()
        if delta > 0:
            factor = 1.15
        else:
            factor = 1.0 / 1.15

        self._zoom_factor *= factor
        self._zoom_factor = max(0.05, min(50.0, self._zoom_factor))
        self.scale(factor, factor)

        if not self._is_syncing:
            self.zoom_changed.emit(self._zoom_factor)

    def set_zoom(self, zoom_factor: float) -> None:
        """ズーム倍率を設定する（同期用）。

        Args:
            zoom_factor: 目標のズーム倍率。
        """
        if self._is_syncing:
            return
        self._is_syncing = True
        current = self._zoom_factor
        if current > 0:
            self.scale(zoom_factor / current, zoom_factor / current)
        self._zoom_factor = zoom_factor
        self._is_syncing = False

    def fit_in_view(self) -> None:
        """画像をビューに収まるようにフィットさせる。"""
        if self.scene() and self.scene().items():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._zoom_factor = 1.0


class ImageViewerPanel(QWidget):
    """4画面同期表示の画像ビューアー。

    4つの画像（原画像・復元A・復元B・不確実性マップ）を
    同時に表示し、ズーム・パン操作が全パネルで同期する。
    文化財の比較検討に必須の「並置比較」を実現する。

    機能:
    - マウスホイールでの拡大・縮小（全パネル同期）
    - ドラッグでのパン（全パネル同期）
    - 復元B 表示エリアへの警告バナー常時表示
    - 差分オーバーレイ表示の ON/OFF
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """初期化する。

        Args:
            parent: 親ウィジェット。MainWindow から呼ばれる。
        """
        super().__init__(parent)
        self._diff_layer: np.ndarray | None = None
        self._show_diff = False
        self._current_b_idx = 0
        self._images: dict[str, np.ndarray | None] = {
            "original": None,
            "restored_a": None,
            "restored_b": None,
            "uncertainty": None,
        }
        self._setup_ui()

    def _setup_ui(self) -> None:
        """UIを構築する。2×2 グリッドレイアウトに4パネルを配置する。"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        grid = QGridLayout()
        grid.setSpacing(4)

        # 原画像パネル
        self._scene_orig = QGraphicsScene()
        self._view_orig = SyncedGraphicsView(self._scene_orig)
        self._item_orig = QGraphicsPixmapItem()
        self._scene_orig.addItem(self._item_orig)
        orig_frame = self._make_panel(self._view_orig, "原画像", ORIGINAL_LABEL_STYLE)
        grid.addWidget(orig_frame, 0, 0)

        # 復元A パネル
        self._scene_a = QGraphicsScene()
        self._view_a = SyncedGraphicsView(self._scene_a)
        self._item_a = QGraphicsPixmapItem()
        self._scene_a.addItem(self._item_a)
        a_frame = self._make_panel(self._view_a, "復元A（保守的強調）", RESTORATION_A_LABEL_STYLE)
        grid.addWidget(a_frame, 0, 1)

        # 復元B パネル（警告バナー付き）
        self._scene_b = QGraphicsScene()
        self._view_b = SyncedGraphicsView(self._scene_b)
        self._item_b = QGraphicsPixmapItem()
        self._scene_b.addItem(self._item_b)
        b_frame = self._make_panel(
            self._view_b,
            "復元B（推定候補）",
            RESTORATION_B_LABEL_STYLE,
            warning=True,
        )
        grid.addWidget(b_frame, 1, 0)

        # 不確実性マップパネル
        self._scene_unc = QGraphicsScene()
        self._view_unc = SyncedGraphicsView(self._scene_unc)
        self._item_unc = QGraphicsPixmapItem()
        self._scene_unc.addItem(self._item_unc)
        unc_frame = self._make_panel(self._view_unc, "不確実性マップ", RESTORATION_B_LABEL_STYLE)
        grid.addWidget(unc_frame, 1, 1)

        main_layout.addLayout(grid)

        # 全ビュー間のズーム同期
        self._views = [self._view_orig, self._view_a, self._view_b, self._view_unc]
        for view in self._views:
            view.zoom_changed.connect(self._sync_zoom)

    def _make_panel(
        self,
        view: SyncedGraphicsView,
        label_text: str,
        label_style: str,
        warning: bool = False,
    ) -> QFrame:
        """パネルフレームを作成する。

        Args:
            view: 画像表示ビュー。
            label_text: パネルのラベルテキスト。
            label_style: ラベルの QSS スタイル。
            warning: True なら復元B 用の警告バナーを追加する。

        Returns:
            ラベルとビューを含む QFrame。
        """
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        label = QLabel(label_text)
        label.setStyleSheet(label_style)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)

        if warning:
            warn_label = QLabel(
                "⚠ この画像は深層学習による推定候補です。"
                "実際の文字と異なる可能性があります。"
                "学術利用には復元A画像を使用してください。"
            )
            warn_label.setObjectName("warning_text")
            warn_label.setWordWrap(True)
            warn_label.setStyleSheet(
                "color: #FFD0D0; font-weight: bold; font-size: 10px;"
                "background-color: #8B1A1A; border: 1px solid #FF4444;"
                "padding: 3px; border-radius: 2px;"
            )
            layout.addWidget(warn_label)

        layout.addWidget(view)
        return frame

    def _sync_zoom(self, zoom_factor: float) -> None:
        """全ビューのズームを同期する。

        Args:
            zoom_factor: 目標のズーム倍率。
        """
        for view in self._views:
            view.set_zoom(zoom_factor)

    def set_images(
        self,
        original: np.ndarray,
        restored_a: np.ndarray | None = None,
        restored_b: np.ndarray | None = None,
        uncertainty: np.ndarray | None = None,
        diff_layer: np.ndarray | None = None,
    ) -> None:
        """表示画像を設定する。

        Args:
            original: 原画像。shape=(H, W, 3), dtype=uint8, RGB。
            restored_a: 復元A画像。None なら空白表示。
            restored_b: 復元B画像（現在選択中の候補）。None なら空白表示。
            uncertainty: 不確実性マップ。shape=(H, W), range=[0,1]。
                         カラーマップ（赤＝高不確実性）で表示する。
            diff_layer: 差分レイヤ。shape=(H, W, 3)。
                        差分表示 ON 時のオーバーレイに使用する。
        """
        self._images["original"] = original
        self._images["restored_a"] = restored_a
        self._images["restored_b"] = restored_b
        self._diff_layer = diff_layer

        self._update_item(self._item_orig, self._scene_orig, original)

        if restored_a is not None:
            display_a = self._apply_diff_overlay(restored_a, diff_layer) if self._show_diff else restored_a
            self._update_item(self._item_a, self._scene_a, display_a)

        if restored_b is not None:
            self._update_item(self._item_b, self._scene_b, restored_b)

        if uncertainty is not None:
            unc_colored = self._colorize_uncertainty(uncertainty)
            self._update_item(self._item_unc, self._scene_unc, unc_colored)

    def _update_item(
        self,
        item: QGraphicsPixmapItem,
        scene: QGraphicsScene,
        image: np.ndarray,
    ) -> None:
        """QGraphicsPixmapItem に numpy 画像を設定する。

        Args:
            item: 更新対象の QGraphicsPixmapItem。
            scene: item が属する QGraphicsScene。
            image: 表示する画像。shape=(H, W, 3), dtype=uint8, RGB。
        """
        h, w = image.shape[:2]
        bytes_per_line = 3 * w
        qimage = QImage(
            image.tobytes(),
            w, h,
            bytes_per_line,
            QImage.Format.Format_RGB888,
        )
        pixmap = QPixmap.fromImage(qimage)
        item.setPixmap(pixmap)
        scene.setSceneRect(QRectF(0, 0, w, h))

    def _colorize_uncertainty(self, uncertainty: np.ndarray) -> np.ndarray:
        """不確実性マップをカラーマップで可視化する。

        Args:
            uncertainty: 不確実性マップ。shape=(H, W), range=[0, 1]。

        Returns:
            カラーマップを適用した RGB 画像。shape=(H, W, 3), dtype=uint8。
        """
        unc_uint8 = (uncertainty * 255).clip(0, 255).astype(np.uint8)
        colored_bgr = cv2.applyColorMap(unc_uint8, cv2.COLORMAP_JET)
        return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    def _apply_diff_overlay(
        self,
        image: np.ndarray,
        diff_layer: np.ndarray | None,
    ) -> np.ndarray:
        """差分レイヤをオーバーレイする。

        差分が正（明るくした箇所）は青、負（暗くした箇所）は赤で
        半透明オーバーレイする。

        Args:
            image: ベース画像。shape=(H, W, 3), dtype=uint8, RGB。
            diff_layer: 差分レイヤ。shape=(H, W, 3)。None なら元画像を返す。

        Returns:
            差分オーバーレイ済みの画像。shape=(H, W, 3), dtype=uint8。
        """
        if diff_layer is None:
            return image

        result = image.astype(np.float32)
        positive = np.maximum(diff_layer, 0)  # 明るくした箇所
        negative = np.maximum(-diff_layer, 0)  # 暗くした箇所

        # 正の差分（青）
        result[:, :, 2] = np.clip(result[:, :, 2] + positive.mean(axis=2) * 0.6, 0, 255)
        # 負の差分（赤）
        result[:, :, 0] = np.clip(result[:, :, 0] + negative.mean(axis=2) * 0.6, 0, 255)

        return result.clip(0, 255).astype(np.uint8)

    def toggle_diff_overlay(self, show: bool) -> None:
        """差分レイヤのオーバーレイ表示を切り替える。

        Args:
            show: True=差分表示ON、False=OFF。
        """
        self._show_diff = show
        # 復元A の表示を更新
        if self._images["restored_a"] is not None:
            display_a = (
                self._apply_diff_overlay(self._images["restored_a"], self._diff_layer)
                if show
                else self._images["restored_a"]
            )
            self._update_item(self._item_a, self._scene_a, display_a)

    def fit_all(self) -> None:
        """全ビューの画像をウィンドウに収める。"""
        for view in self._views:
            view.fit_in_view()
