#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Training overlay scatter dialog and result-data container."""

from dataclasses import dataclass, field
import sys
from typing import Any

import numpy as np
from PySide6.QtCore import QEasingCurve, QEvent, QPropertyAnimation, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, FluentTitleBar, PrimaryPushButton

from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.io.base import NepPlotData
from NepTrainKit.core.types import CanvasMode
from NepTrainKit.ui.canvas.canvas_factory import (
    create_result_canvas as _default_create_result_canvas,
    resolve_canvas_host_widget as _default_resolve_canvas_host_widget,
)
from NepTrainKit.ui.dialogs import call_path_dialog
from NepTrainKit.ui.plot_style import Brushes, Pens
from .common import FramelessDialog

create_result_canvas = _default_create_result_canvas
resolve_canvas_host_widget = _default_resolve_canvas_host_widget


def _resolve_factory_callable(name: str, local_fn: Any, default_fn: Any) -> Any:
    """Honor monkeypatches on either this module or the legacy dialog facade."""
    if local_fn is not default_fn:
        return local_fn
    legacy_dialog = sys.modules.get("NepTrainKit.ui.widgets.dialog")
    if legacy_dialog is not None:
        legacy_fn = getattr(legacy_dialog, name, None)
        if legacy_fn is not None and legacy_fn is not default_fn:
            return legacy_fn
    return local_fn


@dataclass
class _TrainingOverlayResultData:
    """Minimal result-data container used to reuse the existing result canvas."""

    datasets: list[Any]
    select_index: set[int] = field(default_factory=set)
    reject_index: set[int] = field(default_factory=set)


class TrainingOverlayDialog(FramelessDialog):
    """Non-modal dialog showing PCA scatter plot with training/loaded/selected structures."""

    def __init__(self, parent=None, pca_data=None, canvas_type: str | None = None):
        super().__init__(parent)
        self.setTitleBar(FluentTitleBar(self))
        self.setWindowTitle(self.tr("Training overlay"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, False)
        max_btn = getattr(self.titleBar, "maxBtn", None)
        if max_btn is not None:
            max_btn.hide()
            max_btn.setEnabled(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self._fade_in_started = False
        self._fade_in_anim: QPropertyAnimation | None = None
        self._pca_data = pca_data or {}
        self._canvas_type = str(canvas_type or Config.get("widget", "canvas_type", CanvasMode.PYQTGRAPH.value)).strip()
        self._canvas_fallback_warned = False
        self._legend_labels: list = []
        self._overlay_result_data: _TrainingOverlayResultData | None = None
        self._canvas = None
        self._RawAxis = None
        self._setup_ui()
        if pca_data:
            self._render_from_pca_data()

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_interaction_later()
        if self._fade_in_started:
            return
        self._fade_in_started = True
        try:
            if self.isMaximized():
                self.setWindowOpacity(1.0)
                return
            self.setWindowOpacity(0.0)
            anim = QPropertyAnimation(self, b"windowOpacity")
            anim.setDuration(180)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.start()
            self._fade_in_anim = anim
        except Exception:
            self.setWindowOpacity(1.0)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            if self._fade_in_anim is not None and self._fade_in_anim.state() == QPropertyAnimation.State.Running:
                self._fade_in_anim.stop()
                self.setWindowOpacity(1.0)
            if self.isMaximized():
                self.showNormal()
            self._refresh_interaction_later()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_interaction_later()

    def _refresh_interaction_later(self):
        """Re-enable interactive handlers after geometry/state changes."""
        QTimer.singleShot(0, self._ensure_viewbox_interaction)

    @staticmethod
    def compute_pca_data(training_path, result_data, selected_indices):
        """Pre-compute PCA data before showing dialog. Returns dict with pca results."""
        import numpy as np
        from NepTrainKit.core.io.sampler import pca

        if result_data is None:
            return None

        try:
            dataset = getattr(result_data, "descriptor", None)
            if dataset is None:
                return None

            desc_now_reduced = np.asarray(dataset.now_data, dtype=np.float32)
            n_current = desc_now_reduced.shape[0]

            current_coords = desc_now_reduced
            raw_all = getattr(result_data, "_descriptor_raw_all", None)
            if raw_all is not None and raw_all.size > 0:
                try:
                    data_obj = getattr(dataset, "data", None)
                    if data_obj is not None:
                        now_indices = getattr(data_obj, "now_indices", None)
                        if now_indices is not None:
                            raw_now = np.asarray(raw_all[now_indices], dtype=np.float32)
                            if raw_now.ndim == 2 and raw_now.shape[1] > 2:
                                current_coords = raw_now
                except Exception:
                    pass

            training_coords = None
            n_training = 0
            if training_path:
                try:
                    from NepTrainKit.core.io.importers import import_structures
                    from NepTrainKit.core.io.base import aggregate_per_atom_to_structure
                    from NepTrainKit.paths import as_path
                    from NepTrainKit.core.utils import read_nep_out_file

                    t_path = as_path(training_path)
                    t_structs = import_structures(t_path)
                    if t_structs:
                        t_counts = np.array([len(s) for s in t_structs], dtype=int)
                        stem = t_path.stem
                        if stem == "train":
                            t_desc_path = t_path.with_name("descriptor.out")
                        else:
                            t_desc_path = t_path.with_name(f"descriptor_{stem}.out")
                        t_desc = read_nep_out_file(t_desc_path, dtype=np.float32, ndmin=2)
                        if t_desc.size == 0:
                            nep_calc = getattr(result_data, "nep_calc", None)
                            if nep_calc:
                                t_desc = nep_calc.descriptors(t_structs, mean=True)
                        if t_desc.size != 0:
                            if t_desc.shape[0] == int(np.sum(t_counts)):
                                t_desc = aggregate_per_atom_to_structure(t_desc, t_counts, map_func=np.mean, axis=0)
                            training_coords = np.asarray(t_desc, dtype=np.float32)
                            n_training = training_coords.shape[0]
                except Exception:
                    pass

            coords_list = []
            if training_coords is not None and training_coords.size > 0:
                coords_list.append(training_coords)
            if current_coords.size > 0:
                coords_list.append(current_coords)

            if len(coords_list) == 0:
                return None

            combined = np.vstack(coords_list)
            reduced = pca(combined.astype(np.float32), n_components=2)

            offset = 0
            training_pca = np.array([])
            if n_training > 0:
                training_pca = reduced[offset : offset + n_training]
                offset += n_training
            current_pca = reduced[offset : offset + current_coords.shape[0]]

            selected_pca = np.array([])
            selected_current_indices = np.array([], dtype=np.int32)
            if len(selected_indices) > 0 and current_pca.size > 0:
                valid_mask = np.array([0 <= i < len(current_pca) for i in selected_indices], dtype=bool)
                if valid_mask.any():
                    selected_current_indices = np.asarray(selected_indices, dtype=np.int32)[valid_mask]
                    selected_pca = current_pca[selected_current_indices]

            return {
                "training_pca": training_pca,
                "current_pca": current_pca,
                "selected_pca": selected_pca,
                "selected_current_indices": selected_current_indices,
                "n_training": n_training,
                "n_current": n_current,
            }
        except Exception:
            return None

    def _setup_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.setMenuBar(self.titleBar)

        self._plot_hint_label = CaptionLabel("", self)
        self._plot_hint_label.setWordWrap(True)
        self._plot_hint_label.setStyleSheet("padding: 2px 8px;")
        root_layout.addWidget(self._plot_hint_label)

        create_canvas = _resolve_factory_callable(
            "create_result_canvas",
            create_result_canvas,
            _default_create_result_canvas,
        )
        resolve_host = _resolve_factory_callable(
            "resolve_canvas_host_widget",
            resolve_canvas_host_widget,
            _default_resolve_canvas_host_widget,
        )
        self._canvas, fallback = create_canvas(self._canvas_type, self)
        self._canvas.tool_bar = None
        canvas_host = resolve_host(self._canvas)
        canvas_host.setMinimumSize(560, 430)
        root_layout.addWidget(canvas_host, 1)
        if fallback:
            self._plot_hint_label.setText(
                self.tr("Current canvas backend is vispy, but vispy canvas failed to initialize; fallback to pyqtgraph.")
            )
            self._canvas_fallback_warned = True

        # Bottom control bar: legend + export buttons
        bottom_layout = QHBoxLayout()
        bottom_layout.setContentsMargins(10, 4, 10, 6)
        bottom_layout.setSpacing(8)

        # Legend
        for label, color_rgb in [
            (self.tr("Training"), (160, 160, 160)),
            (self.tr("Loaded"), (30, 120, 215)),
            (self.tr("Selected"), (220, 30, 30)),
        ]:
            pixmap = QPixmap(14, 14)
            pixmap.fill(QColor(255, 255, 255, 0))
            painter = QPainter(pixmap)
            painter.setBrush(QColor(*color_rgb))
            painter.setPen(QColor(*color_rgb).darker(120))
            painter.drawEllipse(1, 1, 12, 12)
            painter.end()

            icon_lbl = QLabel()
            icon_lbl.setPixmap(pixmap)

            text_lbl = QLabel(f"{label}: -")
            text_lbl.setStyleSheet("color:#444;font-size:12px;")

            item_widget = QWidget()
            item_layout = QHBoxLayout(item_widget)
            item_layout.setContentsMargins(0, 0, 0, 0)
            item_layout.setSpacing(4)
            item_layout.addWidget(icon_lbl)
            item_layout.addWidget(text_lbl)

            bottom_layout.addWidget(item_widget)
            self._legend_labels.append(text_lbl)

        bottom_layout.addStretch()

        # Export buttons
        self._reset_view_btn = PrimaryPushButton(self.tr("Reset view"), self)
        self._reset_view_btn.clicked.connect(self._on_reset_view)
        bottom_layout.addWidget(self._reset_view_btn)

        self._export_image_btn = PrimaryPushButton(self.tr("Export image"), self)
        self._export_image_btn.clicked.connect(self._on_export_image)
        bottom_layout.addWidget(self._export_image_btn)

        self._export_data_btn = PrimaryPushButton(self.tr("Export data"), self)
        self._export_data_btn.clicked.connect(self._on_export_data)
        bottom_layout.addWidget(self._export_data_btn)

        root_layout.addLayout(bottom_layout)
        self.resize(760, 620)

    def _is_pyqtgraph_canvas(self) -> bool:
        """Return True only when the active canvas is an actual PyqtgraphCanvas instance."""
        canvas = self._canvas
        if canvas is None:
            return False
        pg_canvas_mod = sys.modules.get("NepTrainKit.ui.canvas.pyqtgraph.canvas")
        pg_canvas_cls = getattr(pg_canvas_mod, "PyqtgraphCanvas", None) if pg_canvas_mod is not None else None
        return pg_canvas_cls is not None and isinstance(canvas, pg_canvas_cls)

    def _get_raw_axis_class(self):
        """Lazily build the pyqtgraph AxisItem subclass only when pyqtgraph is active."""
        if self._RawAxis is not None:
            return self._RawAxis
        import pyqtgraph as pg

        class _RawAxis(pg.AxisItem):
            def __init__(self, orientation, parent=None, font_size=11):
                super().__init__(orientation, parent)
                font = self.label.font()
                font.setPointSize(font_size)
                self.label.setFont(font)
                self.enableAutoSIPrefix(False)

            def tickStrings(self, values, scale, spacing):
                return [f"{v:.6g}" for v in values]

        self._RawAxis = _RawAxis
        return self._RawAxis

    def _render_from_pca_data(self):
        """Render scatter plot from pre-computed PCA data."""
        import numpy as np

        training_pca = self._reshape_points(self._pca_data.get("training_pca", np.array([])))
        current_pca = self._reshape_points(self._pca_data.get("current_pca", np.array([])))
        selected_current_indices = np.asarray(
            self._pca_data.get("selected_current_indices", np.array([], dtype=np.int32)),
            dtype=np.int32,
        ).reshape(-1)

        if len(self._legend_labels) >= 3:
            self._legend_labels[0].setText(self.tr("Training: {count}").format(count=training_pca.shape[0]))
            self._legend_labels[1].setText(self.tr("Loaded: {count}").format(count=current_pca.shape[0]))
            self._legend_labels[2].setText(self.tr("Selected: {count}").format(count=selected_current_indices.size))

        result_data, loaded_ids, selected_ids = self._build_overlay_result_data(
            training_pca,
            current_pca,
            selected_current_indices,
        )
        self._overlay_result_data = result_data
        self._canvas.set_nep_result_data(result_data)
        self._canvas.init_axes(1)
        self._canvas.plot_nep_result()
        apply_groups = getattr(self._canvas, "apply_overlay_groups", None)
        if apply_groups is not None:
            apply_groups(loaded_ids, selected_ids)

        # Apply custom axis font and ensure mouse interaction (pyqtgraph only)
        self._apply_custom_axes()
        self._ensure_viewbox_interaction()

    def _apply_custom_axes(self):
        """Apply custom axis font (smaller, no SI scaling) to all plot axes.
        Only affects pyqtgraph backend; vispy backend ignores this.
        """
        if not self._is_pyqtgraph_canvas():
            return
        axes_list = getattr(self._canvas, "axes_list", None)
        if not axes_list:
            return
        pg_plots = [
            plot
            for plot in axes_list
            if callable(getattr(plot, "getAxis", None)) and callable(getattr(plot, "setAxisItems", None))
        ]
        if not pg_plots:
            return
        RawAxis = self._get_raw_axis_class()
        for plot in pg_plots:
            old_bottom = plot.getAxis("bottom")
            old_left = plot.getAxis("left")
            bottom_label = str(getattr(old_bottom, "labelText", "") or "").strip()
            left_label = str(getattr(old_left, "labelText", "") or "").strip()
            bottom_axis = RawAxis("bottom")
            left_axis = RawAxis("left")
            plot.setAxisItems({"bottom": bottom_axis, "left": left_axis})
            plot.setLabel("bottom", bottom_label)
            plot.setLabel("left", left_label)
            plot.getAxis("left").setWidth(70)
            plot.getAxis("bottom").setHeight(50)

    def _ensure_viewbox_interaction(self):
        """Confirm ViewBox allows drag and wheel zoom."""
        axes_list = getattr(self._canvas, "axes_list", None)
        if axes_list:
            for axes in axes_list:
                set_mouse_enabled = getattr(axes, "setMouseEnabled", None)
                if callable(set_mouse_enabled):
                    set_mouse_enabled(True, True)

                get_view_box = getattr(axes, "getViewBox", None)
                if callable(get_view_box):
                    view_box = get_view_box()
                    if view_box is not None:
                        view_box.setMouseEnabled(True, True)
                        view_box.setMenuEnabled(False)

                view = getattr(axes, "view", None)
                camera = getattr(view, "camera", None)
                if camera is not None and hasattr(camera, "interactive"):
                    camera.interactive = True

        view_box = getattr(self._canvas, "viewBox", None)
        if view_box is not None:
            view_box.setMouseEnabled(True, True)
            view_box.setMenuEnabled(False)

    def _on_export_image(self):
        """Export canvas as image (unified pyqtgraph / vispy)."""
        path = call_path_dialog(
            self,
            "Export Image",
            "file",
            default_filename="pca_scatter.png",
            file_filter="PNG files (*.png);;All files (*.*)",
        )
        if not path:
            return
        try:
            if self._canvas_fallback_warned:
                # vispy backend: use built-in save()
                self._canvas.save(path)
            else:
                # pyqtgraph backend: use QWidget.grab()
                resolve_host = _resolve_factory_callable(
                    "resolve_canvas_host_widget",
                    resolve_canvas_host_widget,
                    _default_resolve_canvas_host_widget,
                )
                host = resolve_host(self._canvas)
                host.grab().save(path)
            MessageManager.send_info_message(f"Image exported to: {path}")
        except Exception:
            MessageManager.send_warning_message("Failed to export image.")

    def _on_reset_view(self):
        """Reset scatter viewport to fit current data."""
        if self._canvas is None:
            return
        try:
            auto_range = getattr(self._canvas, "auto_range", None)
            if callable(auto_range):
                auto_range()
                return

            axes_list = getattr(self._canvas, "axes_list", None)
            if axes_list:
                for axes in axes_list:
                    get_view_box = getattr(axes, "getViewBox", None)
                    if callable(get_view_box):
                        view_box = get_view_box()
                        if view_box is not None:
                            view_box.autoRange()
        except Exception:
            MessageManager.send_warning_message("Failed to reset view.")

    def _on_export_data(self):
        """Export PCA data as CSV (PC1, PC2, Type)."""
        path = call_path_dialog(
            self,
            "Export PCA Data",
            "file",
            default_filename="pca_data.csv",
            file_filter="CSV files (*.csv);;All files (*.*)",
        )
        if not path:
            return
        try:
            rows = []
            training_pca = self._pca_data.get("training_pca")
            if training_pca is not None and training_pca.size > 0:
                for row in training_pca:
                    rows.append((float(row[0]), float(row[1]), "Training"))
            current_pca = self._pca_data.get("current_pca")
            if current_pca is not None and current_pca.size > 0:
                for row in current_pca:
                    rows.append((float(row[0]), float(row[1]), "Loaded"))
            selected_pca = self._pca_data.get("selected_pca")
            if selected_pca is not None and selected_pca.size > 0:
                for row in selected_pca:
                    rows.append((float(row[0]), float(row[1]), "Selected"))
            with open(path, "w", encoding="utf-8") as f:
                f.write("PC1,PC2,Type\n")
                for pc1, pc2, t in rows:
                    f.write(f"{pc1:.8g},{pc2:.8g},{t}\n")
            MessageManager.send_info_message(f"Data exported to: {path}")
        except Exception:
            MessageManager.send_warning_message("Failed to export data.")

    @staticmethod
    def _reshape_points(values):
        arr = np.asarray(values, dtype=np.float32)
        if arr.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        return arr.reshape(-1, 2)

    def _build_overlay_result_data(self, training_pca, current_pca, selected_current_indices):
        import numpy as np

        point_blocks = [block for block in (training_pca, current_pca) if block.size > 0]
        if point_blocks:
            points = np.vstack(point_blocks).astype(np.float32, copy=False)
        else:
            points = np.empty((0, 2), dtype=np.float32)

        synthetic_ids = np.arange(points.shape[0], dtype=np.int32)
        if points.size == 0:
            plot_data = np.empty((0, 2), dtype=np.float32)
        else:
            plot_data = np.column_stack([points[:, 1], points[:, 0]]).astype(np.float32, copy=False)

        dataset = NepPlotData(
            plot_data,
            index_list=synthetic_ids,
            title="training_overlay",
        )
        dataset.display_title = "Training Overlay"
        dataset.x_label = "PC1"
        dataset.y_label = "PC2"
        dataset.parity_mode = False
        dataset.show_rmse = False
        dataset.base_brush = Brushes.TrainingOverlay
        dataset.base_pen = Pens.TrainingOverlay

        loaded_offset = int(training_pca.shape[0])
        loaded_ids = synthetic_ids[loaded_offset:].astype(np.int32)
        selected_current_indices = selected_current_indices[
            (selected_current_indices >= 0) & (selected_current_indices < int(current_pca.shape[0]))
        ]
        selected_ids = (loaded_offset + selected_current_indices).astype(np.int32)
        return _TrainingOverlayResultData(datasets=[dataset]), loaded_ids, selected_ids


__all__ = [
    "TrainingOverlayDialog",
    "_TrainingOverlayResultData",
]
