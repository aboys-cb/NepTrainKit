"""Visualization widgets and analysis helpers for NEP evaluation results."""

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QProgressDialog,
    QVBoxLayout,
    QWidget,
)
from loguru import logger
from qfluentwidgets import MessageBox

from NepTrainKit import palette
from NepTrainKit.ui.threads import BackgroundTask, run_in_thread
from NepTrainKit.ui.messages import format_sampling_coverage
from NepTrainKit.ui.dialogs import call_path_dialog
from NepTrainKit.core import MessageManager
from NepTrainKit.config import Config
from NepTrainKit.ui.canvas.canvas_factory import (
    create_result_canvas,
    normalize_canvas_type,
    resolve_canvas_host_widget,
)

from NepTrainKit.ui.widgets import (
    GetIntMessageBox,
    GetFloatMessageBox,
    SparseMessageBox,
    IndexSelectMessageBox,
    RangeSelectMessageBox,
    LatticeRangeSelectMessageBox,
    EditInfoMessageBox,
    ShiftEnergyMessageBox,
    DFTD3MessageBox,
    TrainingOverlayDialog,
)
from NepTrainKit.ui.widgets.plot_stage_chrome import (
    OutlierCalloutPill,
    PlotStageHeaderBar,
    PropertySparkCardStrip,
    _build_fallback_spark_payloads,
    _extract_xy_arrays,
    compute_fallback_dataset_metrics,
    normalize_range_mode,
    normalize_thumbnail_dock,
)
from NepTrainKit.core.types import SearchType, CanvasMode
from NepTrainKit.core.ward import select_ward_residuals
from NepTrainKit.ui.views import NepDisplayGraphicsToolBar
from NepTrainKit.core.energy_shift import (
    EnergyBaselinePreset,
    delete_energy_baseline_preset,
    list_energy_baseline_preset_names,
    load_energy_baseline_preset,
    save_energy_baseline_preset,
    suggest_group_patterns,
)

SPARSE_BACKGROUND_THRESHOLD = 2000


class _CanvasStageContainer(QWidget):
    """Canvas stage host that notifies floating overlays when resized."""

    resized = Signal()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self.resized.emit()


class NepResultPlotWidget(QWidget):
    """Plot widget that visualizes NEP evaluation results and provides analysis helpers.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget used to manage modality for dialogs and progress windows.

    Attributes
    ----------
    canvas : object
        Active plotting canvas for the NEP results (VispyCanvas or placeholder).
    tool_bar : NepDisplayGraphicsToolBar
        Toolbar whose actions manipulate the canvas and underlying dataset.
    """

    structureIndexChanged = Signal(int)
    activePlotChanged = Signal()

    def __init__(self, parent=None):
        """Create the widget layout and load the canvas defined in user preferences.

        Parameters
        ----------
        parent : QWidget, optional
            Parent widget used for signal propagation and dialog ownership.
        """
        super().__init__(parent)
        self._parent = parent
        self.tool_bar: NepDisplayGraphicsToolBar
        self.draw_mode = False
        # self.setRenderHint(QPainter.Antialiasing, False)
        self._outer_layout = QVBoxLayout(self)
        self._outer_layout.setContentsMargins(0, 0, 0, 0)
        self._outer_layout.setSpacing(0)

        self.stage_frame = QFrame(self)
        self.stage_frame.setObjectName("plotStageFrame")
        self.stage_frame.setStyleSheet(
            f"QFrame#plotStageFrame {{"
            f" background-color: {palette.SURFACE};"
            f" border: 1px solid {palette.BORDER};"
            f" border-radius: 8px;"
            f"}}"
        )
        self._stage_layout = QVBoxLayout(self.stage_frame)
        self._stage_layout.setContentsMargins(1, 1, 1, 1)
        self._stage_layout.setSpacing(0)

        self.stage_header = PlotStageHeaderBar(self.stage_frame)
        self.stage_header.hide()
        self.stage_header.rangeModeRequested.connect(self._on_range_mode_requested)
        self.stage_header.thumbnailDockRequested.connect(self._on_thumbnail_dock_requested)
        self._stage_layout.addWidget(self.stage_header, 0)

        self.stage_body = QWidget(self.stage_frame)
        self.stage_body.setObjectName("plotStageBody")
        self._body_grid = QGridLayout(self.stage_body)
        self._body_grid.setContentsMargins(0, 0, 0, 0)
        self._body_grid.setSpacing(0)

        self.canvas_stage = _CanvasStageContainer(self.stage_body)
        self.canvas_stage.setObjectName("plotCanvasStage")
        self.canvas_stage.resized.connect(self._reposition_outlier_pill)
        self._layout = QHBoxLayout(self.canvas_stage)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self.canvas_stage.setLayout(self._layout)

        self.spark_strip = PropertySparkCardStrip(self.stage_body, dock="bottom")
        self.spark_strip.hide()
        self.spark_strip.datasetActivated.connect(self._on_spark_card_activated)
        self.spark_strip.pointPickRequested.connect(self._on_spark_point_pick_requested)

        self._spark_dock = ""
        self._apply_spark_strip_dock("bottom")
        self._stage_layout.addWidget(self.stage_body, 1)

        self.outlier_pill = OutlierCalloutPill(self.canvas_stage)
        self.outlier_pill.hide()
        self.outlier_pill.rangeModeToggleRequested.connect(self._on_range_mode_requested)

        self._spark_refresh_timer = QTimer(self)
        self._spark_refresh_timer.setSingleShot(True)
        self._spark_refresh_timer.setInterval(16)
        self._spark_refresh_timer.timeout.connect(self._refresh_spark_strip)

        self._outer_layout.addWidget(self.stage_frame, 1)

        self.last_figure_num = None
        self._canvas_fallback_warned = False
        self._vispy_unavailable = False
        self._overlay_dialog_refs: list[TrainingOverlayDialog] = []
        self._dft_d3_task: BackgroundTask | None = None
        self._dft_d3_job: tuple[int, Any, Any, int] | None = None
        self._dft_d3_token = 0
        self.swith_canvas(CanvasMode.VISPY)

    @staticmethod
    def _canvas_mode_value(canvas_type: object) -> str:
        """Return a supported canvas mode string from config-like values."""
        return normalize_canvas_type(canvas_type)

    @staticmethod
    def _canvas_dataset_index(canvas, axes, dataset) -> int | None:
        """Return the result-dataset index displayed by one backend axes."""
        try:
            axes_dataset = canvas.get_axes_dataset(axes)
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        for index, item in enumerate(getattr(dataset, "datasets", []) or []):
            if item is axes_dataset:
                return index
        return None

    @classmethod
    def _capture_canvas_state(cls, canvas, dataset) -> dict:
        """Capture backend-neutral interaction state before replacing a canvas."""
        state = {
            "current_dataset_index": None,
            "ranges": {},
            "search_indices": set(getattr(canvas, "_search_highlight_indices", set()) or set()),
            "structure_index": int(getattr(canvas, "structure_index", 0) or 0),
            "draw_mode": bool(getattr(canvas, "draw_mode", False)),
        }
        range_mode = getattr(canvas, "range_mode", None)
        if range_mode is not None:
            state["range_mode"] = str(range_mode)
        thumbnail_dock = getattr(canvas, "thumbnail_dock", None)
        if thumbnail_dock is not None:
            state["thumbnail_dock"] = str(thumbnail_dock)
        current_axes = getattr(canvas, "current_axes", None)
        state["current_dataset_index"] = cls._canvas_dataset_index(canvas, current_axes, dataset)
        for axes in getattr(canvas, "axes_list", []) or []:
            dataset_index = cls._canvas_dataset_index(canvas, axes, dataset)
            if dataset_index is None:
                continue
            try:
                if hasattr(axes, "viewRange"):
                    x_range, y_range = axes.viewRange()
                    state["ranges"][dataset_index] = (
                        (float(x_range[0]), float(x_range[1])),
                        (float(y_range[0]), float(y_range[1])),
                    )
                    continue
                rect = axes.view.camera.rect
                state["ranges"][dataset_index] = (
                    (float(rect.left), float(rect.right)),
                    (float(rect.bottom), float(rect.top)),
                )
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue
        return state

    @classmethod
    def _restore_canvas_state(cls, canvas, dataset, state: dict) -> None:
        """Restore focus, ranges, current point and overlays on a new backend."""
        canvas.structure_index = int(state.get("structure_index", 0))
        canvas.draw_mode = bool(state.get("draw_mode", False))
        range_mode = state.get("range_mode")
        if range_mode is not None:
            set_range_mode = getattr(canvas, "set_range_mode", None)
            if callable(set_range_mode):
                try:
                    set_range_mode(range_mode, persist=False)
                except TypeError:
                    set_range_mode(range_mode)
            elif hasattr(canvas, "range_mode"):
                try:
                    canvas.range_mode = range_mode
                except Exception:
                    pass
        thumbnail_dock = state.get("thumbnail_dock")
        if thumbnail_dock is not None:
            set_thumbnail_dock = getattr(canvas, "set_thumbnail_dock", None)
            if callable(set_thumbnail_dock):
                try:
                    set_thumbnail_dock(thumbnail_dock, persist=False)
                except TypeError:
                    set_thumbnail_dock(thumbnail_dock)
            elif hasattr(canvas, "thumbnail_dock"):
                try:
                    canvas.thumbnail_dock = thumbnail_dock
                except Exception:
                    pass
        current_dataset_index = state.get("current_dataset_index")
        axes_by_dataset = {}
        for axes in getattr(canvas, "axes_list", []) or []:
            dataset_index = cls._canvas_dataset_index(canvas, axes, dataset)
            if dataset_index is not None:
                axes_by_dataset[dataset_index] = axes

        current_axes = axes_by_dataset.get(current_dataset_index)
        if current_axes is not None:
            canvas.set_current_axes(current_axes)

        for dataset_index, ranges in state.get("ranges", {}).items():
            axes = axes_by_dataset.get(dataset_index)
            if axes is None:
                continue
            x_range, y_range = ranges
            try:
                if hasattr(axes, "setRange"):
                    axes.setRange(xRange=x_range, yRange=y_range, padding=0)
                else:
                    axes.view.camera.rect = (
                        x_range[0],
                        y_range[0],
                        x_range[1] - x_range[0],
                        y_range[1] - y_range[0],
                    )
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue

        plot_current_point = getattr(canvas, "plot_current_point", None)
        if callable(plot_current_point):
            plot_current_point(state.get("structure_index", 0))
        search_indices = state.get("search_indices") or set()
        if search_indices:
            canvas.set_search_highlight(search_indices)

    @staticmethod
    def _dispose_canvas(canvas, host_widget) -> None:
        """Release Qt and OpenGL resources owned by a replaced canvas."""
        if canvas is not None:
            try:
                canvas.close()
            except (AttributeError, RuntimeError):
                pass
        if host_widget is not None:
            try:
                host_widget.setParent(None)
            except (AttributeError, RuntimeError):
                pass
            try:
                host_widget.deleteLater()
            except (AttributeError, RuntimeError):
                pass

    def _connect_canvas_signals(self, canvas) -> None:
        if hasattr(canvas, "CurrentAxesChanged"):
            canvas.CurrentAxesChanged.connect(self.activePlotChanged.emit)
        try:
            canvas.structureIndexChanged.connect(self.structureIndexChanged.emit)
        except (AttributeError, RuntimeError, TypeError):
            pass
        try:
            canvas.structureIndexChanged.connect(self._schedule_spark_strip_refresh)
        except (AttributeError, RuntimeError, TypeError):
            pass
        for signal_name in ("CurrentAxesChanged", "viewMetaChanged"):
            signal = getattr(canvas, signal_name, None)
            if signal is not None:
                try:
                    signal.connect(self.refresh_stage_chrome)
                except (AttributeError, RuntimeError, TypeError):
                    pass
        overlays_signal = getattr(canvas, "overlaysChanged", None)
        if overlays_signal is not None:
            try:
                overlays_signal.connect(self._schedule_spark_strip_refresh)
            except (AttributeError, RuntimeError, TypeError):
                pass

    def _disconnect_canvas_signals(self, canvas) -> None:
        if hasattr(canvas, "CurrentAxesChanged"):
            canvas.CurrentAxesChanged.disconnect(self.activePlotChanged.emit)
        try:
            canvas.structureIndexChanged.disconnect(self.structureIndexChanged.emit)
        except (AttributeError, RuntimeError, TypeError):
            pass
        try:
            canvas.structureIndexChanged.disconnect(self._schedule_spark_strip_refresh)
        except (AttributeError, RuntimeError, TypeError):
            pass
        for signal_name in ("CurrentAxesChanged", "viewMetaChanged"):
            signal = getattr(canvas, signal_name, None)
            if signal is not None:
                try:
                    signal.disconnect(self.refresh_stage_chrome)
                except (AttributeError, RuntimeError, TypeError):
                    pass
        overlays_signal = getattr(canvas, "overlaysChanged", None)
        if overlays_signal is not None:
            try:
                overlays_signal.disconnect(self._schedule_spark_strip_refresh)
            except (AttributeError, RuntimeError, TypeError):
                pass

    @staticmethod
    def _enable_external_chrome(canvas) -> None:
        """Ask the canvas to suppress its internal OpenGL chrome and subplot thumbnails."""
        setter = getattr(canvas, "set_external_chrome_enabled", None)
        if callable(setter):
            try:
                setter(True)
            except Exception:
                pass
        main_only_setter = getattr(canvas, "set_main_only_mode", None)
        if callable(main_only_setter):
            try:
                main_only_setter(True)
            except Exception:
                pass

    def _apply_spark_strip_dock(self, dock: str) -> None:
        """Arrange ``canvas_stage`` and ``spark_strip`` in bottom or side dock positions."""
        normalized = normalize_thumbnail_dock(dock)
        grid = getattr(self, "_body_grid", None)
        canvas_stage = getattr(self, "canvas_stage", None)
        strip = getattr(self, "spark_strip", None)
        if grid is None or canvas_stage is None or strip is None:
            self._spark_dock = normalized
            return
        if normalized == getattr(self, "_spark_dock", "") and grid.indexOf(strip) >= 0:
            strip.set_dock(normalized)
            return

        grid.removeWidget(canvas_stage)
        grid.removeWidget(strip)
        grid.setRowStretch(0, 0)
        grid.setRowStretch(1, 0)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 0)

        if normalized == "side":
            grid.addWidget(canvas_stage, 0, 0)
            grid.addWidget(strip, 0, 1)
            grid.setRowStretch(0, 1)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 0)
        else:
            grid.addWidget(canvas_stage, 0, 0)
            grid.addWidget(strip, 1, 0)
            grid.setRowStretch(0, 1)
            grid.setRowStretch(1, 0)
            grid.setColumnStretch(0, 1)

        self._spark_dock = normalized
        strip.set_dock(normalized)

    def _schedule_spark_strip_refresh(self, *_args) -> None:
        """Coalesce rapid overlay/current-frame updates into a 16ms spark-card repaint."""
        timer = getattr(self, "_spark_refresh_timer", None)
        if timer is not None:
            try:
                timer.start()
                return
            except RuntimeError:
                return
        self._refresh_spark_strip()

    def _refresh_spark_strip(self) -> None:
        """Refresh the native Qt KPI spark-card strip from the active canvas."""
        strip = getattr(self, "spark_strip", None)
        if strip is None:
            return
        timer = getattr(self, "_spark_refresh_timer", None)
        if timer is not None:
            try:
                if timer.isActive():
                    timer.stop()
            except RuntimeError:
                pass

        canvas = getattr(self, "canvas", None)
        result_data = getattr(canvas, "nep_result_data", None) if canvas is not None else None
        datasets = list(getattr(result_data, "datasets", None) or [])
        if len(datasets) <= 1:
            strip.clear()
            strip.hide()
            return

        dock = normalize_thumbnail_dock(
            getattr(canvas, "thumbnail_dock", getattr(self, "_spark_dock", "bottom"))
        )
        self._apply_spark_strip_dock(dock)

        payloads = None
        get_payloads = getattr(canvas, "get_spark_card_payloads", None)
        if callable(get_payloads):
            try:
                payloads = get_payloads()
            except Exception:
                logger.debug(traceback.format_exc())
                payloads = None
        if not payloads:
            payloads = _build_fallback_spark_payloads(canvas)

        if payloads:
            payloads = list(payloads)
            if len(payloads) > 1 and any(bool(item.get("active", False)) for item in payloads):
                active_indices = {
                    int(item.get("dataset_index", -1))
                    for item in payloads
                    if bool(item.get("active", False))
                }
                payloads = [item for item in payloads if not bool(item.get("active", False))]
                raw_slots = getattr(canvas, "_plot_dataset_indices", None)
                if (
                    isinstance(raw_slots, (list, tuple))
                    and len(raw_slots) > 1
                    and int(raw_slots[0]) in active_indices
                ):
                    by_idx = {int(item.get("dataset_index", -1)): item for item in payloads}
                    reordered = []
                    used: set[int] = set()
                    for slot_idx in raw_slots[1:]:
                        s_idx = int(slot_idx)
                        if s_idx in by_idx and s_idx not in used:
                            reordered.append(by_idx[s_idx])
                            used.add(s_idx)
                    for item in payloads:
                        s_idx = int(item.get("dataset_index", -1))
                        if s_idx not in used:
                            reordered.append(item)
                            used.add(s_idx)
                    payloads = reordered

        if not payloads:
            strip.clear()
            strip.hide()
            return

        strip.update_payloads(payloads)
        strip.show()

    def _on_spark_card_activated(self, dataset_index: int) -> None:
        """Promote a double-clicked spark card's dataset into the main plot."""
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return
        idx = int(dataset_index)
        activate = getattr(canvas, "activate_dataset_by_index", None)
        if callable(activate):
            try:
                activate(idx)
            except Exception:
                logger.debug(traceback.format_exc())
        else:
            axes_list = getattr(canvas, "axes_list", None) or []
            set_axes = getattr(canvas, "set_current_axes", None)
            if 0 <= idx < len(axes_list) and callable(set_axes):
                try:
                    set_axes(axes_list[idx])
                except Exception:
                    pass
        self.refresh_stage_chrome()

    def _fallback_pick_structure_in_dataset(
        self,
        canvas: Any,
        dataset_index: int,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
    ) -> int | None:
        """Pure-Python nearest-point fallback when ``canvas.pick_structure_in_dataset`` is absent."""
        result_data = getattr(canvas, "nep_result_data", None)
        datasets = list(getattr(result_data, "datasets", None) or [])
        if not (0 <= dataset_index < len(datasets)):
            return None
        ds = datasets[dataset_index]

        x_arr = None
        y_arr = None
        row_sidx = None
        scale = 1

        lookup_fn = getattr(canvas, "_overlay_position_lookup", None)
        if callable(lookup_fn):
            try:
                lookup = lookup_fn(ds)
                x_arr = lookup.get("x")
                y_arr = lookup.get("y")
                row_sidx = lookup.get("row_sidx")
                scale = max(1, int(lookup.get("scale", 1) or 1))
            except Exception:
                x_arr = None

        if x_arr is None or y_arr is None or row_sidx is None:
            x_arr, y_arr = _extract_xy_arrays(ds)
            if x_arr is None or y_arr is None or x_arr.size == 0:
                return None
            group_arr = getattr(ds, "group_array", None)
            if group_arr is not None and getattr(group_arr, "now_data", None) is not None:
                row_sidx = np.asarray(group_arr.now_data, dtype=np.int64).ravel()
                cols = int(getattr(ds, "cols", 0) or 0)
                scale = cols if (cols > 0 and row_sidx.size * cols == x_arr.size) else 1
            elif getattr(ds, "structure_index", None) is not None:
                row_sidx = np.asarray(ds.structure_index, dtype=np.int64).ravel()
                scale = 1
            else:
                row_sidx = np.arange(min(x_arr.size, y_arr.size), dtype=np.int64)
                scale = 1

        n = min(int(x_arr.size), int(y_arr.size))
        if n == 0 or row_sidx.size == 0:
            return None
        xv = np.asarray(x_arr[:n], dtype=np.float64)
        yv = np.asarray(y_arr[:n], dtype=np.float64)
        safe_dx = max(abs(float(dx)), 1e-12)
        safe_dy = max(abs(float(dy)), 1e-12)
        mask = (
            (xv > -10000)
            & np.isfinite(xv)
            & np.isfinite(yv)
            & (np.abs(xv - x0) <= safe_dx)
            & (np.abs(yv - y0) <= safe_dy)
        )
        if not np.any(mask):
            return None
        cand_idx = np.flatnonzero(mask)
        dist2 = ((xv[cand_idx] - x0) / safe_dx) ** 2 + ((yv[cand_idx] - y0) / safe_dy) ** 2
        nearest = int(np.argmin(dist2))
        if float(dist2[nearest]) > 1.0:
            return None
        point_index = int(cand_idx[nearest])
        row_index = point_index // scale if scale > 1 else point_index
        if row_index >= row_sidx.size:
            return None
        struct_index = int(row_sidx[row_index])
        canvas_sig = getattr(canvas, "structureIndexChanged", None)
        if canvas_sig is not None and callable(getattr(canvas_sig, "emit", None)):
            canvas_sig.emit(struct_index)
        else:
            self.structureIndexChanged.emit(struct_index)
        return struct_index

    def _on_spark_point_pick_requested(
        self,
        dataset_index: int,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
    ) -> None:
        """Pick the nearest structure in a spark card without switching the main plot."""
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return
        idx = int(dataset_index)
        picker = getattr(canvas, "pick_structure_in_dataset", None)
        if callable(picker):
            try:
                picker(idx, float(x0), float(y0), float(dx), float(dy))
            except Exception:
                logger.debug(traceback.format_exc())
            return
        self._fallback_pick_structure_in_dataset(
            canvas, idx, float(x0), float(y0), float(dx), float(dy)
        )

    def _reposition_outlier_pill(self) -> None:
        """Keep the floating outlier callout anchored cleanly inside the stage."""
        pill = getattr(self, "outlier_pill", None)
        if pill is None:
            return
        try:
            if not pill.isHidden():
                pill.position_in_parent()
        except RuntimeError:
            pass

    def _active_canvas_dataset(self, canvas):
        """Return the dataset currently displayed in the canvas's main plot."""
        if canvas is None:
            return None
        current_axes = getattr(canvas, "current_axes", None)
        get_axes_dataset = getattr(canvas, "get_axes_dataset", None)
        if current_axes is not None and callable(get_axes_dataset):
            try:
                dataset = get_axes_dataset(current_axes)
                if dataset is not None:
                    return dataset
            except Exception:
                pass
        result_data = getattr(canvas, "nep_result_data", None)
        datasets = getattr(result_data, "datasets", None) or []
        if not datasets:
            return None
        get_active_idx = getattr(canvas, "get_active_dataset_index", None)
        if callable(get_active_idx):
            try:
                idx = get_active_idx()
                if idx is not None and 0 <= int(idx) < len(datasets):
                    return datasets[int(idx)]
            except Exception:
                pass
        return datasets[0]

    def refresh_stage_chrome(self) -> None:
        """Synchronize the Qt plot stage header, floating outlier pill, and spark-card strip."""
        header = getattr(self, "stage_header", None)
        pill = getattr(self, "outlier_pill", None)
        strip = getattr(self, "spark_strip", None)
        if header is None and pill is None and strip is None:
            return

        canvas = getattr(self, "canvas", None)
        result_data = getattr(canvas, "nep_result_data", None) if canvas is not None else None
        datasets = list(getattr(result_data, "datasets", None) or [])
        if not datasets:
            if header is not None:
                header.clear()
                header.hide()
            if pill is not None:
                pill.update_summary(None, has_dataset=False)
            if strip is not None:
                strip.clear()
                strip.hide()
            return

        active_dataset = self._active_canvas_dataset(canvas)

        metrics = None
        get_metrics = getattr(canvas, "get_dataset_metrics", None)
        if callable(get_metrics):
            try:
                metrics = get_metrics(active_dataset)
            except TypeError:
                try:
                    metrics = get_metrics()
                except Exception:
                    metrics = None
            except Exception:
                metrics = None

        if not isinstance(metrics, dict) or (
            not getattr(canvas, "is_placeholder", False)
            and not metrics.get("title")
            and not metrics.get("display_title")
            and active_dataset is not None
        ):
            metrics = compute_fallback_dataset_metrics(active_dataset)

        range_mode = getattr(canvas, "range_mode", None)
        thumbnail_dock = getattr(canvas, "thumbnail_dock", None)

        if header is not None:
            header.update_metrics(
                metrics,
                range_mode=str(range_mode) if range_mode is not None else None,
                thumbnail_dock=str(thumbnail_dock) if thumbnail_dock is not None else None,
            )
            header.show()

        if pill is not None:
            summary = None
            get_outliers = getattr(canvas, "get_active_outlier_summary", None)
            if callable(get_outliers):
                try:
                    summary = get_outliers()
                except Exception:
                    summary = None
            pill.update_summary(summary, has_dataset=True)
            if not pill.isHidden():
                pill.position_in_parent()

        if strip is not None:
            self._refresh_spark_strip()

    def _on_range_mode_requested(self, mode: str) -> None:
        """Apply a Smart Focus / Full Range request from the header or outlier pill."""
        normalized = normalize_range_mode(mode)
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            setter = getattr(canvas, "set_range_mode", None)
            if callable(setter):
                try:
                    setter(normalized, persist=True)
                except TypeError:
                    setter(normalized)
            elif hasattr(canvas, "range_mode"):
                try:
                    canvas.range_mode = normalized
                except Exception:
                    pass
        header = getattr(self, "stage_header", None)
        if header is not None:
            header.set_range_mode(normalized)
        self.refresh_stage_chrome()

    def _on_thumbnail_dock_requested(self, dock: str) -> None:
        """Apply a Bottom / Right thumbnail dock request from the header."""
        normalized = normalize_thumbnail_dock(dock)
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            setter = getattr(canvas, "set_thumbnail_dock", None)
            if callable(setter):
                try:
                    setter(normalized, persist=True)
                except TypeError:
                    setter(normalized)
            elif hasattr(canvas, "thumbnail_dock"):
                try:
                    canvas.thumbnail_dock = normalized
                except Exception:
                    pass
        header = getattr(self, "stage_header", None)
        if header is not None:
            header.set_thumbnail_dock(normalized)
        self._apply_spark_strip_dock(normalized)
        self.refresh_stage_chrome()

    def swith_canvas(self, canvas_type: CanvasMode = CanvasMode.VISPY, dataset=None, preserve_state=False) -> bool:
        """Instantiate the unified VisPy plotting canvas and attach it to the layout.

        Parameters
        ----------
        canvas_type : CanvasMode, default=CanvasMode.VISPY
            Retained for call-site compatibility; normalized to VisPy.
        """
        old_canvas = getattr(self, "canvas", None)
        old_host = getattr(self, "_canvas_host_widget", None)
        state = self._capture_canvas_state(old_canvas, dataset) if preserve_state and old_canvas is not None else None
        requested_mode = self._canvas_mode_value(canvas_type)
        candidate = None
        candidate_host = None
        try:
            candidate, fallback = create_result_canvas(requested_mode, self)
            candidate_host = resolve_canvas_host_widget(candidate)
            self._enable_external_chrome(candidate)
            if dataset is not None:
                candidate.init_axes(len(dataset.datasets))
                candidate.set_nep_result_data(dataset)
                if state is not None:
                    candidate.structure_index = state["structure_index"]
                    candidate.draw_mode = state["draw_mode"]
                candidate.plot_nep_result(preserve_selection=bool(preserve_state))
                if state is not None:
                    self._restore_canvas_state(candidate, dataset, state)
        except Exception:
            logger.exception("Failed to prepare replacement result canvas")
            self._dispose_canvas(candidate, candidate_host)
            MessageManager.send_warning_message(
                self.tr("Failed to initialize result canvas; the current canvas was kept.")
            )
            return False

        if old_canvas is not None:
            self._disconnect_canvas_toolbar(old_canvas)
            self._disconnect_canvas_signals(old_canvas)
        if old_host is not None:
            try:
                self._layout.removeWidget(old_host)
            except (AttributeError, RuntimeError):
                pass

        self.canvas = candidate
        self._canvas_host_widget = candidate_host
        self._layout.addWidget(candidate_host)
        self._canvas_type = CanvasMode.VISPY.value
        if fallback:
            self._vispy_unavailable = True
        if fallback and not self._canvas_fallback_warned:
            MessageManager.send_warning_message(
                self.tr(
                    "VisPy 2D scatter canvas failed to initialize; switched to read-only placeholder. Try enabling Software OpenGL rendering in Settings."
                )
            )
            self._canvas_fallback_warned = True
        self._connect_canvas_toolbar(self.canvas)
        self._connect_canvas_signals(self.canvas)
        if old_canvas is not None:
            self._dispose_canvas(old_canvas, old_host)
        if dataset is not None:
            self.last_figure_num = len(dataset.datasets)
        self.refresh_stage_chrome()
        self._reposition_outlier_pill()
        return True

    def _connect_canvas_toolbar(self, canvas):
        """Connect canvas-specific toolbar actions to the active canvas."""
        tool_bar = getattr(self, "tool_bar", None)
        if tool_bar is None:
            return
        tool_bar.panSignal.connect(canvas.pan)
        tool_bar.resetSignal.connect(canvas.auto_range)
        tool_bar.resetSignal.connect(self.refresh_stage_chrome)
        tool_bar.deleteSignal.connect(canvas.delete)
        tool_bar.deleteSignal.connect(self.refresh_stage_chrome)
        tool_bar.revokeSignal.connect(canvas.revoke)
        tool_bar.revokeSignal.connect(self.refresh_stage_chrome)
        tool_bar.undoSelectionSignal.connect(canvas.undo_selection)
        tool_bar.penSignal.connect(canvas.pen)
        canvas.tool_bar = tool_bar

    def _disconnect_canvas_toolbar(self, canvas):
        """Disconnect toolbar actions from a canvas that is being replaced."""
        tool_bar = getattr(self, "tool_bar", None)
        if tool_bar is None:
            return
        for signal, slot in (
            (tool_bar.panSignal, canvas.pan),
            (tool_bar.resetSignal, canvas.auto_range),
            (tool_bar.resetSignal, self.refresh_stage_chrome),
            (tool_bar.deleteSignal, canvas.delete),
            (tool_bar.deleteSignal, self.refresh_stage_chrome),
            (tool_bar.revokeSignal, canvas.revoke),
            (tool_bar.revokeSignal, self.refresh_stage_chrome),
            (tool_bar.undoSelectionSignal, canvas.undo_selection),
            (tool_bar.penSignal, canvas.pen),
        ):
            try:
                signal.disconnect(slot)
            except Exception:
                pass
        try:
            canvas.tool_bar = None
        except Exception:
            pass

    # def clear(self):
    #     self.canvas.clear_axes()
    # self.last_figure_num=None

    def set_tool_bar(self, tool):
        """Connect toolbar signals to canvas slots and store the toolbar reference.

        Parameters
        ----------
        tool : NepDisplayGraphicsToolBar
            Toolbar instance whose actions manipulate the canvas.
        """
        self.tool_bar: NepDisplayGraphicsToolBar = tool
        self._connect_canvas_toolbar(self.canvas)
        self.tool_bar.exportSignal.connect(self.export_descriptor_data)
        self.tool_bar.findMaxSignal.connect(self.find_max_error_point)
        self.tool_bar.discoverySignal.connect(self.find_non_physical_structures)
        self.tool_bar.sparseSignal.connect(self.sparse_point)
        self.tool_bar.shiftEnergySignal.connect(self.shift_energy_baseline)
        self.tool_bar.inverseSignal.connect(self.inverse_select)
        self.tool_bar.selectIndexSignal.connect(self.select_by_index)
        self.tool_bar.rangeSignal.connect(self.select_by_range)
        self.tool_bar.latticeRangeSignal.connect(self.select_by_lattice_range)
        self.tool_bar.dftd3Signal.connect(self.calc_dft_d3)
        self.tool_bar.editInfoSignal.connect(self.edit_structure_info)
        self.tool_bar.forceBalanceSignal.connect(self.check_force_balance)
        self.tool_bar.wardSelectionSignal.connect(self.select_by_ward_residual)

    def find_non_physical_structures(self):
        """Launch a background scan for structures that violate distance constraints."""
        data = self.canvas.nep_result_data
        if data is None:
            return
        radius = Config.getfloat("widget", "radius_coefficient", 0.7)
        progress_diag = QProgressDialog("", "Cancel", 0, data.structure.num, self._parent)
        thread = BackgroundTask(self._parent, show_tip=False)
        progress_diag.setFixedSize(300, 100)
        progress_diag.setWindowTitle(self.tr("Finding non-physical structures"))
        thread.progressSignal.connect(progress_diag.setValue)
        thread.finished.connect(progress_diag.accept)
        thread.succeeded.connect(lambda _result: self._apply_non_physical_selection(data))
        progress_diag.canceled.connect(thread.stop_work)
        thread.start_work(
            data.iter_non_physical_structure_indices,
            radius_coefficient=radius,
        )
        progress_diag.exec()

    def _apply_non_physical_selection(self, data):
        """Select any structures flagged by the background non-physical scan."""
        indices = data.consume_non_physical_structure_indices()
        if indices:
            self.canvas.select_index(indices, False)

    def find_max_error_point(self):
        """Select the highest-error structures on the active axes based on user input."""
        dataset = self.canvas.get_axes_dataset(self.canvas.current_axes)

        if dataset is None:
            return

        box = GetIntMessageBox(
            self._parent,
            self.tr("Enter an integer N to find the top N structures with the largest errors."),
        )
        n = Config.getint("widget", "max_error_value", 10)
        box.intSpinBox.setValue(n)

        if not box.exec():
            return
        nmax = box.intSpinBox.value()
        Config.set("widget", "max_error_value", nmax)
        index = dataset.get_max_error_index(nmax)

        self.canvas.select_index(index, False)

    def sparse_point(self):
        """Run farthest point sampling with simple and advanced strategies."""
        data = self.canvas.nep_result_data
        if data is None:
            return

        box = SparseMessageBox(self._parent, self.tr("Configure farthest point sampling"))
        n_samples_default = Config.getint("widget", "sparse_num_value", 10)
        distance_default = Config.getfloat("widget", "sparse_distance_value", 0.01)
        coverage_radius_default = Config.getfloat("widget", "sparse_coverage_radius", 0.25)

        descriptor_source_default = Config.get("widget", "sparse_descriptor_source", "reduced").lower()
        sampling_mode_default = Config.get("widget", "sparse_sampling_mode", "count").lower()
        selection_strategy_default = Config.get(
            "widget",
            "sparse_selection_strategy",
            "global",
        ).lower()
        r2_threshold_default = Config.getfloat("widget", "sparse_r2_threshold", 0.9)
        physics_count_mode_default = Config.get(
            "widget",
            "sparse_physics_count_mode",
            "limit",
        ).lower()

        training_path_default = Config.get("widget", "sparse_training_path", "")

        box.intSpinBox.setValue(n_samples_default)
        box.doubleSpinBox.setValue(distance_default)
        box.coverageRadiusSpinBox.setValue(coverage_radius_default)

        box.descriptorCombo.setCurrentIndex(1 if descriptor_source_default == "raw" else 0)
        box.modeCombo.setCurrentIndex(1 if sampling_mode_default == "r2" else 0)
        box.r2SpinBox.setValue(r2_threshold_default if r2_threshold_default is not None else 0.9)
        strategy_index = box.strategyCombo.findData(selection_strategy_default)
        box.strategyCombo.setCurrentIndex(strategy_index if strategy_index >= 0 else 0)
        physics_count_mode_index = box.physicsCountModeCombo.findData(
            physics_count_mode_default
        )
        box.physicsCountModeCombo.setCurrentIndex(
            physics_count_mode_index if physics_count_mode_index >= 0 else 0
        )

        box.trainingPathEdit.setText(training_path_default)

        if not box.exec():
            return

        n_samples = box.intSpinBox.value()
        distance = box.doubleSpinBox.value()
        coverage_radius = box.coverageRadiusSpinBox.value()
        use_selection_region = bool(getattr(box, "regionCheck", None) and box.regionCheck.isChecked())

        selection_strategy = str(box.strategyCombo.currentData() or "global")
        descriptor_source = str(box.descriptorCombo.currentData() or "reduced")
        sampling_mode = str(box.modeCombo.currentData() or "count")
        physics_count_mode = str(
            box.physicsCountModeCombo.currentData() or "limit"
        )
        if selection_strategy in {"element_set", "physics"}:
            descriptor_source = "raw"
            sampling_mode = "count"
        r2_threshold = box.r2SpinBox.value()

        training_path = box.trainingPathEdit.text().strip()

        Config.set("widget", "sparse_num_value", n_samples)
        Config.set("widget", "sparse_distance_value", distance)
        Config.set("widget", "sparse_coverage_radius", coverage_radius)

        Config.set("widget", "sparse_selection_strategy", selection_strategy)
        Config.set("widget", "sparse_physics_count_mode", physics_count_mode)
        if selection_strategy == "global":
            Config.set("widget", "sparse_descriptor_source", descriptor_source)
            Config.set("widget", "sparse_sampling_mode", sampling_mode)
        Config.set("widget", "sparse_r2_threshold", r2_threshold)

        Config.set("widget", "sparse_training_path", training_path)

        sampling_kwargs = dict(
            n_samples=n_samples,
            distance=distance,
            descriptor_source=descriptor_source,
            restrict_to_selection=use_selection_region,
            training_path=training_path or None,
            sampling_mode=sampling_mode,
            r2_threshold=r2_threshold,
            selection_strategy=selection_strategy,
            physics_count_mode=physics_count_mode,
            coverage_radius=coverage_radius,
        )
        candidate_count = int(
            getattr(getattr(data, "structure", None), "num", 0) or 0
        )
        if candidate_count >= SPARSE_BACKGROUND_THRESHOLD:
            progress_dialog = QProgressDialog(
                self.tr("Analyzing descriptor and physical coverage..."),
                self.tr("Cancel"),
                0,
                0,
                self._parent,
            )
            progress_dialog.setMinimumDuration(0)
            progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
            progress_dialog.setWindowTitle(
                self.tr("Sampling representative structures")
            )
            task = BackgroundTask(self._parent, show_tip=False)
            canceled = False

            def _cancel_sparse_task() -> None:
                nonlocal canceled
                canceled = True
                task.stop_work()

            progress_dialog.canceled.connect(_cancel_sparse_task)
            task.finished.connect(
                progress_dialog.accept,
                Qt.ConnectionType.QueuedConnection,
            )
            task.start_work(data.sparse_point_selection, **sampling_kwargs)
            try:
                progress_dialog.exec()
            finally:
                try:
                    task.finished.disconnect(progress_dialog.accept)
                except Exception:
                    pass
            if canceled or progress_dialog.wasCanceled() or task.outcome == "canceled":
                task.stop_work()
                MessageManager.send_info_message(
                    self.tr("Farthest point sampling was canceled.")
                )
                return
            if task.outcome == "failed":
                MessageManager.send_warning_message(
                    self.tr("FPS sampling failed: {message}").format(
                        message=task.error_message
                    )
                )
                return
            if task.outcome != "succeeded" or task.result is None:
                task.stop_work()
                return
            structures, reverse = task.result
        else:
            structures, reverse = data.sparse_point_selection(**sampling_kwargs)
        if not structures and selection_strategy == "physics":
            evidence = getattr(data, "_last_sparse_coverage_evidence", None)
            if evidence is not None:
                MessageManager.send_info_message(format_sampling_coverage(evidence))
        if structures:
            self.canvas.select_index(structures, reverse)
            if selection_strategy == "element_set":
                report = getattr(data, "_last_sparse_group_report", {}) or {}
                MessageManager.send_info_message(
                    self.tr(
                        "Balanced FPS selected {selected} structures across {groups} element sets."
                    ).format(selected=len(structures), groups=len(report))
                )
            elif selection_strategy == "physics":
                report = getattr(data, "_last_sparse_group_report", {}) or {}
                plan = getattr(data, "_last_sparse_physics_plan", None)
                covered = sum(
                    (int(group.get("selected_count", 0)) > 0 or
                     int(group.get("existing_count", 0)) > 0)
                    for group in report.values()
                )
                MessageManager.send_info_message(
                    self.tr(
                        "Physics-aware FPS selected {selected} structures; covered "
                        "{covered}/{strata} element-set/phase/spin strata across "
                        "{element_sets} element sets."
                    ).format(
                        selected=len(structures),
                        covered=covered,
                        strata=getattr(plan, "group_count", len(report)),
                        element_sets=getattr(plan, "element_set_count", 0),
                    )
                )
            elif sampling_mode == "r2":
                coverage_r2 = getattr(data, "_last_sparse_coverage_r2", None)
                if coverage_r2 is not None:
                    MessageManager.send_info_message(
                        self.tr(
                            "Coverage-R^2 FPS selected {selected} structures; final coverage R^2: {score:.4f}."
                        ).format(
                            selected=len(structures),
                            score=float(coverage_r2),
                        )
                    )

            if selection_strategy == "physics":
                evidence = getattr(data, "_last_sparse_coverage_evidence", None)
                if evidence is not None:
                    MessageManager.send_info_message(format_sampling_coverage(evidence))

            # Show training overlay if requested - compute PCA off the GUI thread
            show_overlay = bool(getattr(box, "trainingOverlayCheck", None) and box.trainingOverlayCheck.isChecked())
            if show_overlay and training_path:
                self._launch_training_overlay(training_path, data, structures)

    def _launch_training_overlay(self, training_path: str, data: Any, structures: list[int]) -> None:
        """Compute training-overlay PCA in a cancelable background task and open the dialog."""
        progress_dialog = QProgressDialog(
            self.tr("Computing training overlay PCA..."),
            self.tr("Cancel"),
            0,
            0,
            self._parent,
        )
        progress_dialog.setMinimumDuration(0)
        progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        progress_dialog.setWindowTitle(self.tr("Training overlay"))

        task = BackgroundTask(self._parent, show_tip=False)
        canceled = False

        def _cancel_overlay() -> None:
            nonlocal canceled
            canceled = True
            task.stop_work()

        progress_dialog.canceled.connect(_cancel_overlay)
        task.finished.connect(
            progress_dialog.accept,
            Qt.ConnectionType.QueuedConnection,
        )
        task.start_work(
            TrainingOverlayDialog.compute_pca_data,
            training_path=training_path,
            result_data=data,
            selected_indices=structures,
        )
        try:
            progress_dialog.exec()
        finally:
            try:
                task.finished.disconnect(progress_dialog.accept)
            except Exception:
                pass
            progress_dialog.close()
            progress_dialog.deleteLater()

        if canceled or progress_dialog.wasCanceled() or task.outcome == "canceled":
            task.stop_work()
            MessageManager.send_info_message(
                self.tr("Training overlay calculation was canceled.")
            )
            return
        if task.outcome == "failed":
            MessageManager.send_warning_message(
                self.tr("Failed to compute training overlay PCA: {message}").format(
                    message=task.error_message
                )
            )
            return
        pca_data = task.result
        if pca_data is None:
            MessageManager.send_warning_message(
                self.tr("No descriptor data available for training overlay.")
            )
            return

        overlay_dialog = TrainingOverlayDialog(
            parent=None,
            pca_data=pca_data,
            canvas_type=CanvasMode.VISPY.value,
        )
        overlay_refs = getattr(self, "_overlay_dialog_refs", None)
        if overlay_refs is None:
            overlay_refs = []
            self._overlay_dialog_refs = overlay_refs
        overlay_refs.append(overlay_dialog)
        destroyed_signal = getattr(overlay_dialog, "destroyed", None)
        if destroyed_signal is not None:
            destroyed_signal.connect(
                lambda *_args, dlg=overlay_dialog, refs=overlay_refs: (
                    refs.remove(dlg) if dlg in refs else None
                )
            )
        overlay_dialog.show()

    def edit_structure_info(self):
        """Open the metadata editor for the current selection and apply the changes."""
        data = self.canvas.nep_result_data
        if data is None or len(data.select_index) == 0:
            MessageManager.send_info_message("No data selected!")
            return
        editable_tags = data.get_editable_structure_tags()
        box = EditInfoMessageBox(self._parent)

        box.init_tags(sorted(editable_tags))
        if not box.exec():
            return

        data.update_structure_metadata(box.remove_tag, box.new_tag_info, box.rename_tag_map)

    def export_descriptor_data(self):
        """Prompt for a destination file and export the selected descriptor rows."""
        data = self.canvas.nep_result_data
        if data is None:
            MessageManager.send_info_message("NEP data has not been loaded yet!")
            return
        path = call_path_dialog(self, "Choose a file save ", "file", default_filename="export_descriptor_data.out")
        if path:
            thread = BackgroundTask(self, show_tip=True, title="Exporting descriptor data")
            thread.start_work(data.export_descriptor_data, path)

    def _build_shift_energy_dialog(
        self,
        suggested_patterns: list[str],
        max_generations: int,
        population_size: int,
        convergence_tol: float,
    ) -> ShiftEnergyMessageBox:
        """Create and wire the shift-energy dialog."""
        box = ShiftEnergyMessageBox(
            self._parent,
            self.tr(
                "Use .* for one shared baseline; separate different Config_type baseline groups with semicolons."
            ),
        )
        preset_placeholder = "None"
        box.set_defaults(suggested_patterns, max_generations, population_size, convergence_tol)
        self._refresh_shift_preset_combo(box, preset_placeholder)
        box.importButton.clicked.connect(lambda: self._on_shift_preset_import(box, preset_placeholder))
        box.exportButton.clicked.connect(lambda: self._on_shift_preset_export(box, preset_placeholder))
        if hasattr(box, "deleteButton"):
            box.deleteButton.clicked.connect(lambda: self._on_shift_preset_delete(box, preset_placeholder))
        box.presetNameEdit.setText("")
        box.savePresetCheck.setChecked(False)
        box.presetCombo.currentTextChanged.connect(
            lambda selected_name: self._apply_selected_preset_to_dialog(
                box,
                selected_name,
                suggested_patterns,
                preset_placeholder,
            )
        )
        return box

    def _refresh_shift_preset_combo(self, box: ShiftEnergyMessageBox, preset_placeholder: str) -> None:
        """Refresh preset names in the shift-energy dialog."""
        box.set_preset_names(list_energy_baseline_preset_names(), preset_placeholder)

    def _on_shift_preset_import(self, box: ShiftEnergyMessageBox, preset_placeholder: str) -> None:
        """Import baseline preset from a JSON file."""
        path = call_path_dialog(
            self,
            "Import baseline preset",
            "file",
            file_filter="JSON files (*.json);;All files (*.*)",
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as handle:
                preset_data = json.load(handle)
            preset = EnergyBaselinePreset.from_dict(preset_data)
            preset_name = preset.metadata.get("name") or Path(path).stem
            save_energy_baseline_preset(preset_name, preset)
            self._refresh_shift_preset_combo(box, preset_placeholder)
            box.presetCombo.setCurrentText(preset_name)
            MessageManager.send_info_message(f"Imported preset: {preset_name}")
        except Exception:  # noqa: BLE001
            MessageManager.send_warning_message("Failed to import baseline preset.")

    def _on_shift_preset_export(self, box: ShiftEnergyMessageBox, preset_placeholder: str) -> None:
        """Export selected baseline preset to a JSON file."""
        selected = box.presetCombo.currentText().strip()
        if selected in {"", preset_placeholder}:
            MessageManager.send_info_message("Please select a preset to export.")
            return
        preset = load_energy_baseline_preset(selected)
        if preset is None:
            MessageManager.send_warning_message("Preset not found.")
            return
        default_name = f"{selected}.json"
        path = call_path_dialog(
            self,
            "Export baseline preset",
            "file",
            default_filename=default_name,
            file_filter="JSON files (*.json);;All files (*.*)",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(preset.to_dict(), handle, indent=2)
            MessageManager.send_info_message(f"Preset exported to {path}")
        except Exception:  # noqa: BLE001
            MessageManager.send_warning_message("Failed to export preset.")

    def _on_shift_preset_delete(self, box: ShiftEnergyMessageBox, preset_placeholder: str) -> None:
        """Delete selected baseline preset after user confirmation."""
        selected = box.presetCombo.currentText().strip()
        if selected in {"", preset_placeholder}:
            MessageManager.send_info_message("Please select a preset to delete.")
            return
        w = MessageBox("Delete baseline preset", f"Delete preset '{selected}'?", box)
        w.setClosableOnMaskClicked(True)
        if not w.exec():
            return
        if delete_energy_baseline_preset(selected):
            self._refresh_shift_preset_combo(box, preset_placeholder)
            box.presetCombo.setCurrentText(preset_placeholder)
            MessageManager.send_info_message(f"Deleted preset: {selected}")
        else:
            MessageManager.send_warning_message("Failed to delete preset.")

    def _apply_selected_preset_to_dialog(
        self,
        box: ShiftEnergyMessageBox,
        selected_name: str,
        suggested_patterns: list[str],
        preset_placeholder: str,
    ) -> None:
        """Load preset values into dialog inputs when selection changes."""
        selected_name = (selected_name or "").strip()
        if not selected_name or selected_name == preset_placeholder:
            box.apply_preset_to_inputs(None, suggested_patterns)
            return
        preset = load_energy_baseline_preset(selected_name)
        if preset is None:
            return
        box.apply_preset_to_inputs(preset, suggested_patterns)

    def _run_shift_energy_task(self, data, ref_index: list[int], values, selected_preset):
        """Run baseline shifting asynchronously and return captured baseline outputs."""
        Config.set("widget", "max_generation_value", values.max_generations)
        Config.set("widget", "population_size", values.population_size)
        Config.set("widget", "convergence_tol", values.convergence_tol)

        config_set = set(data.structure.get_all_config(SearchType.TAG))
        progress_diag = QProgressDialog("", self.tr("Cancel"), 0, len(config_set), self._parent)
        thread = BackgroundTask(self._parent, show_tip=False)
        progress_diag.setFixedSize(300, 100)
        progress_diag.setWindowTitle(self.tr("Shift energies"))
        thread.progressSignal.connect(progress_diag.setValue)
        thread.finished.connect(progress_diag.accept)
        progress_diag.canceled.connect(thread.stop_work)
        baseline_store: dict[str, object] = {}
        source_summary = {
            "config_types": list(config_set),
            "selected_refs": len(ref_index),
            "total_structures": len(data.structure.now_data),
        }
        thread.start_work(
            data.iter_shift_energy_baseline,
            values.group_patterns,
            values.alignment_mode,
            values.max_generations,
            values.population_size,
            values.convergence_tol,
            reference_indices=ref_index,
            precomputed_baseline=selected_preset,
            baseline_store=baseline_store,
            source_summary=source_summary,
        )
        progress_diag.exec()
        if thread.outcome == "canceled":
            return None
        if thread.outcome == "failed":
            MessageManager.send_warning_message(
                self.tr("Energy shift failed: {message}").format(message=thread.error_message)
            )
            return None
        return baseline_store

    def _post_shift_energy_messages(self, data, selected_preset, baseline_store, values) -> None:
        """Show user-facing messages after baseline shifting."""
        apply_stats = baseline_store.get("apply_stats")
        if selected_preset is not None and isinstance(apply_stats, dict):
            shifted = int(apply_stats.get("shifted_structures", 0) or 0)
            total = int(apply_stats.get("total_structures", len(data.structure.now_data)) or 0)
            unmatched = apply_stats.get("unmatched_config_types") or []
            if not isinstance(unmatched, list):
                unmatched = []
            if shifted == 0 and total > 0:
                examples = ", ".join(map(str, unmatched[:5]))
                suffix = f" Unmatched examples: {examples}" if examples else ""
                MessageManager.send_warning_message(
                    f"Preset did not match current dataset (0/{total} structures shifted).{suffix}"
                )
            elif unmatched:
                examples = ", ".join(map(str, unmatched[:5]))
                MessageManager.send_info_message(
                    f"Preset shifted {shifted}/{total} structures; unmatched examples: {examples}"
                )
        if selected_preset is None and values.save_preset:
            baseline = baseline_store.get("baseline")
            if baseline is not None:
                preset_name = values.preset_name or f"baseline_{len(list_energy_baseline_preset_names()) + 1}"
                baseline.metadata.setdefault("name", preset_name)
                save_energy_baseline_preset(preset_name, baseline)
                MessageManager.send_info_message(f"Baseline preset saved: {preset_name}")

    def shift_energy_baseline(self):
        """Fit and apply an energy baseline shift using the configured search strategy."""
        data = self.canvas.nep_result_data
        if data is None:
            return
        ref_index = list(data.select_index)
        max_generations = Config.getint("widget", "max_generation_value", 100000)
        population_size = Config.getint("widget", "population_size", 40)
        convergence_tol = Config.getfloat("widget", "convergence_tol", 1e-8)
        config_set = set(data.structure.get_all_config(SearchType.TAG))
        suggested = suggest_group_patterns(list(config_set))
        box = self._build_shift_energy_dialog(
            suggested,
            max_generations,
            population_size,
            convergence_tol,
        )
        if not box.exec():
            return
        values = box.collect_values()
        selected_preset = None
        if values.selected_preset_name:
            selected_preset = load_energy_baseline_preset(values.selected_preset_name)
            if selected_preset is None:
                MessageManager.send_warning_message("Selected preset unavailable.")
                return

        baseline_store = self._run_shift_energy_task(data, ref_index, values, selected_preset)
        if baseline_store is None:
            return
        self._post_shift_energy_messages(data, selected_preset, baseline_store, values)
        # Energies change, the structure set does not: keep the selection.
        self.canvas.plot_nep_result(preserve_selection=True)
        self.refresh_stage_chrome()

    def _is_dft_d3_running(self) -> bool:
        """Return whether a DFT-D3 background calculation is currently running."""
        task = getattr(self, "_dft_d3_task", None)
        if task is None:
            return False
        try:
            return bool(task.isRunning())
        except RuntimeError:
            self._dft_d3_task = None
            return False

    def _on_dft_d3_succeeded(self, result) -> None:
        """Apply pure numeric DFT-D3 results on the GUI thread if still current."""
        job = getattr(self, "_dft_d3_job", None)
        if job is None:
            return
        token, _task, data, mode = job
        if token != getattr(self, "_dft_d3_token", None):
            return
        self._dft_d3_job = None
        if getattr(self.canvas, "nep_result_data", None) is not data:
            return
        if result is None:
            return
        source_indices, potentials, forces, virials = result
        data.apply_dft_d3_results(mode, source_indices, potentials, forces, virials)
        self.canvas.plot_nep_result(preserve_selection=True)
        self.refresh_stage_chrome()

    def _on_dft_d3_failed(self, message: str) -> None:
        """Surface DFT-D3 worker failures cleanly on the GUI thread."""
        MessageManager.send_warning_message(
            self.tr("DFT-D3 calculation failed: {message}").format(message=message)
        )

    def _on_dft_d3_finished(self) -> None:
        """Release active DFT-D3 worker tracking once the thread finishes."""
        task = getattr(self, "_dft_d3_task", None)
        try:
            sender = self.sender()
        except RuntimeError:
            sender = None
        if sender is not None and sender is not task:
            return
        if task is not None and getattr(task, "outcome", None) != "succeeded":
            job = getattr(self, "_dft_d3_job", None)
            if job is not None and job[1] is task:
                self._dft_d3_job = None
        self._dft_d3_task = None

    def calc_dft_d3(self):
        """Collect DFT-D3 parameters from the user and start the calculation asynchronously."""
        data = self.canvas.nep_result_data
        if data is None:
            return
        if self._is_dft_d3_running():
            MessageManager.send_info_message(
                self.tr("A DFT-D3 calculation is already running.")
            )
            return
        owner = self._parent.parentWidget() if isinstance(self._parent, QWidget) else None
        if owner is not None and callable(getattr(owner, "_is_busy", None)) and owner._is_busy():
            MessageManager.send_info_message(self.tr("Dataset is currently loading."))
            return
        if getattr(getattr(data, "structure", None), "num", 0) == 0:
            MessageManager.send_info_message(self.tr("No active structures to calculate."))
            return
        function = Config.get("widget", "functional", "scan")
        cutoff = Config.getfloat("widget", "cutoff", 12)
        cutoff_cn = Config.getfloat("widget", "cutoff_cn", 6)
        mode = Config.getint("widget", "d3_mode", 0)

        box = DFTD3MessageBox(self._parent, "DFT D3")
        box.functionEdit.setText(function)
        box.d1SpinBox.setValue(cutoff)
        box.d1cnSpinBox.setValue(cutoff_cn)
        box.modeCombo.setCurrentIndex(mode)
        if not box.exec():
            return

        if self.canvas.nep_result_data is not data:
            return
        if self._is_dft_d3_running():
            MessageManager.send_info_message(
                self.tr("A DFT-D3 calculation is already running.")
            )
            return

        mode = box.modeCombo.currentIndex()
        d3_cutoff = box.d1SpinBox.value()
        d3_cutoff_cn = box.d1cnSpinBox.value()
        functional = box.functionEdit.text().strip()
        Config.set("widget", "cutoff", d3_cutoff)
        Config.set("widget", "cutoff_cn", d3_cutoff_cn)
        Config.set("widget", "functional", functional)
        Config.set("widget", "d3_mode", mode)

        source_indices, structures = data.snapshot_dft_d3_targets()
        if source_indices.size == 0:
            return

        MessageManager.send_info_message(
            "DFT-D3 calculations are CPU-only; NepTrainKit will use CPU "
            "regardless of the selected NEP backend."
        )

        thread = BackgroundTask(self._parent, show_tip=True, title=self.tr("Calculating DFT-D3"))
        token = int(getattr(self, "_dft_d3_token", 0) or 0) + 1
        self._dft_d3_token = token
        self._dft_d3_task = thread
        self._dft_d3_job = (token, thread, data, mode)
        thread.succeeded.connect(self._on_dft_d3_succeeded)
        thread.failed.connect(self._on_dft_d3_failed)
        thread.finished.connect(self._on_dft_d3_finished)
        thread.start_work(
            data.compute_dft_d3_correction,
            functional,
            d3_cutoff,
            d3_cutoff_cn,
            source_indices=source_indices,
            structures=structures,
        )

    def _run_distribution_analysis_task(self, data, request) -> dict:
        """Run distribution analysis in a worker thread and return the payload."""
        structures = getattr(data, "structure", None)
        total_structures = int(getattr(structures, "now_data", np.array([])).shape[0]) if structures is not None else 0
        progress_diag = QProgressDialog("", self.tr("Cancel"), 0, max(total_structures, 1), self._parent)
        progress_diag.setFixedSize(300, 100)
        progress_diag.setWindowTitle(self.tr("Building distributions"))
        thread = BackgroundTask(self._parent, show_tip=False)
        thread.progressSignal.connect(progress_diag.setValue)
        thread.finished.connect(progress_diag.accept)
        progress_diag.canceled.connect(thread.stop_work)
        thread.start_work(data.iter_distribution_analysis, request=request)
        progress_diag.exec()
        if thread.outcome == "canceled":
            return {}
        if thread.outcome == "failed":
            MessageManager.send_warning_message(
                self.tr("Distribution analysis failed: {message}").format(
                    message=thread.error_message
                )
            )
            return {}
        return data.get_distribution_analysis()

    def _apply_distribution_selection(self, data, indices: list[int], select_mode: str) -> None:
        """Apply selected structure indices from distribution bins to the canvas."""
        if not indices:
            MessageManager.send_info_message("No structures found in this bin.")
            return
        clean = sorted({int(i) for i in indices if int(i) >= 0})
        mode = str(select_mode or "replace").strip().lower()
        apply_result = getattr(self.canvas, "apply_selection_result", None)
        if mode == "add":
            if callable(apply_result):
                apply_result(clean, "add")
            else:
                self.canvas.select_index(clean, False)
            target = clean
        elif mode == "intersect":
            current = set(getattr(data, "select_index", set()))
            target = sorted(current.intersection(clean))
            if callable(apply_result):
                apply_result(target, "replace")
            else:
                if current:
                    self.canvas.select_index(list(current), True)
                if target:
                    self.canvas.select_index(target, False)
        else:
            target = clean
            if callable(apply_result):
                apply_result(target, "replace")
            else:
                current = list(getattr(data, "select_index", set()))
                if current:
                    self.canvas.select_index(current, True)
                if target:
                    self.canvas.select_index(target, False)
        if target:
            self.structureIndexChanged.emit(target[0])

    def inverse_select(self):
        """Invert the current structure selection on the canvas."""
        self.canvas.inverse_select()

    def select_by_index(self):
        """Select structures by index, optionally mapping plot rows back to source indices."""
        data = self.canvas.nep_result_data
        if data is None:
            return
        box = IndexSelectMessageBox(self._parent, "Select structures by index")
        if not box.exec():
            return
        text_value = box.indexEdit.text().strip()
        use_origin = box.checkBox.isChecked()
        indices = data.select_structures_by_index(text_value, use_origin)
        if indices:
            self.canvas.select_index(indices, False)

    def select_by_range(self):
        """Select structures whose projected coordinates fall within a user-defined range."""
        data = self.canvas.nep_result_data
        if data is None:
            return
        dataset = self.canvas.get_axes_dataset(self.canvas.current_axes)
        if dataset is None or dataset.now_data.size == 0:
            return
        x, y = dataset.x, dataset.y
        visible = np.isfinite(x) & np.isfinite(y)
        if not visible.any():
            return
        x, y = x[visible], y[visible]
        box = RangeSelectMessageBox(self._parent, "Select structures by range")
        box.xMinSpin.setValue(float(np.min(x)))
        box.xMaxSpin.setValue(float(np.max(x)))
        box.yMinSpin.setValue(float(np.min(y)))
        box.yMaxSpin.setValue(float(np.max(y)))
        if not box.exec():
            return
        x_min, x_max = box.xMinSpin.value(), box.xMaxSpin.value()
        y_min, y_max = box.yMinSpin.value(), box.yMaxSpin.value()
        logic_and = box.logicCombo.currentText() == "AND"
        indices = data.select_structures_by_range(dataset, x_min, x_max, y_min, y_max, logic_and)
        if indices:
            self.canvas.select_index(indices, False)

    def select_by_lattice_range(self):
        """Select structures by lattice parameters range."""
        data = self.canvas.nep_result_data
        if data is None:
            return
        structures = data.structure.now_data
        if structures.size == 0:
            return

        # Use cached lattice parameters from the dataset
        now_indices = data.structure.now_indices
        abcs = data.abcs[now_indices]
        angles = data.angles[now_indices]

        box = LatticeRangeSelectMessageBox(self._parent, "Select structures by lattice range")
        box.aMinSpin.setValue(float(np.min(abcs[:, 0])))
        box.aMaxSpin.setValue(float(np.max(abcs[:, 0])))
        box.bMinSpin.setValue(float(np.min(abcs[:, 1])))
        box.bMaxSpin.setValue(float(np.max(abcs[:, 1])))
        box.cMinSpin.setValue(float(np.min(abcs[:, 2])))
        box.cMaxSpin.setValue(float(np.max(abcs[:, 2])))

        box.alphaMinSpin.setValue(float(np.min(angles[:, 0])))
        box.alphaMaxSpin.setValue(float(np.max(angles[:, 0])))
        box.betaMinSpin.setValue(float(np.min(angles[:, 1])))
        box.betaMaxSpin.setValue(float(np.max(angles[:, 1])))
        box.gammaMinSpin.setValue(float(np.min(angles[:, 2])))
        box.gammaMaxSpin.setValue(float(np.max(angles[:, 2])))

        if not box.exec():
            return

        a_range = (box.aMinSpin.value(), box.aMaxSpin.value())
        b_range = (box.bMinSpin.value(), box.bMaxSpin.value())
        c_range = (box.cMinSpin.value(), box.cMaxSpin.value())
        alpha_range = (box.alphaMinSpin.value(), box.alphaMaxSpin.value())
        beta_range = (box.betaMinSpin.value(), box.betaMaxSpin.value())
        gamma_range = (box.gammaMinSpin.value(), box.gammaMaxSpin.value())

        indices = data.select_structures_by_lattice_range(
            a_range, b_range, c_range, alpha_range, beta_range, gamma_range
        )
        if indices:
            self.canvas.select_index(indices, False)

    def select_by_ward_residual(self):
        canvas = self.canvas
        data = canvas.nep_result_data
        if data is None or not data.structure.num:
            MessageManager.send_info_message(self.tr("No active structures to scan."))
            return
        box = GetFloatMessageBox(self._parent or self, self.tr("Ward residual threshold (μeV/atom)"))
        box.doubleSpinBox.setValue(getattr(self, "_ward_threshold", 0.25))
        box.yesButton.setText(self.tr("Select"))
        if not box.exec():
            return
        threshold = self._ward_threshold = box.doubleSpinBox.value()
        indices = data.structure.now_indices.copy()
        structures = data.structure.all_data[indices]
        revision = data._content_revision
        mask_version = data.structure.data.version

        def apply_result(result):
            if (self.canvas is not canvas or canvas.nep_result_data is not data
                    or self._ward_threshold != threshold
                    or data._content_revision != revision or data.structure.data.version != mask_version):
                return
            matches, evaluable = result
            if evaluable:
                canvas.apply_selection_result(matches, "replace")
            else:
                MessageManager.send_warning_message(self.tr(
                    "Ward needs full virial labels with a declared order, Cartesian spins, and magnetic forces."
                ))
            MessageManager.send_info_message(self.tr(
                "Ward residual: {matched} matched, {valid} calculable, {skipped} skipped."
            ).format(matched=len(matches), valid=evaluable, skipped=len(indices) - evaluable))

        run_in_thread(
            self, select_ward_residuals, zip(indices, structures), threshold,
            on_finished=apply_result, on_error=MessageManager.send_error_message,
        )

    def check_force_balance(self):
        """Scan for structures whose net force exceeds a configurable threshold.

        The user is prompted for the |ΣF| threshold; the value is persisted
        under the ``widget.force_balance_threshold`` config key. Structures
        with net force above this threshold are selected on the scatter plot.
        """
        data = self.canvas.nep_result_data
        if data is None:
            MessageManager.send_info_message("NEP data has not been loaded yet!")
            return
        default_threshold = Config.getfloat("widget", "force_balance_threshold", 1e-3)
        box = GetFloatMessageBox(self._parent, "Threshold for |ΣF| (eV/Å):")
        box.doubleSpinBox.setValue(default_threshold)
        if not box.exec():
            return
        threshold = float(box.doubleSpinBox.value())
        if threshold <= 0.0:
            MessageManager.send_warning_message("Threshold must be positive.")
            return
        Config.set("widget", "force_balance_threshold", threshold)

        total_structures = int(getattr(data.structure, "num", 0) or data.structure.now_data.shape[0])
        if total_structures == 0:
            MessageManager.send_info_message(self.tr("No active structures to scan."))
            return

        progress_diag = QProgressDialog("", self.tr("Cancel"), 0, total_structures, self._parent)
        progress_diag.setFixedSize(300, 100)
        progress_diag.setWindowTitle(self.tr("Checking net forces"))
        thread = BackgroundTask(self._parent, show_tip=False)
        thread.progressSignal.connect(progress_diag.setValue)
        thread.finished.connect(progress_diag.accept)
        thread.succeeded.connect(
            lambda _result: self._apply_force_balance_selection(data, threshold)
        )
        progress_diag.canceled.connect(thread.stop_work)
        thread.start_work(data.iter_unbalanced_force_indices, threshold=threshold)
        progress_diag.exec()

    def _apply_force_balance_selection(self, data, threshold: float):
        """Select structures flagged by the net-force scan and report counts."""
        try:
            indices = data.consume_unbalanced_force_indices()
        except Exception:  # noqa: BLE001
            logger.debug(traceback.format_exc())
            MessageManager.send_warning_message("Failed to consume force-balance results.")
            return
        if indices:
            self.canvas.select_index(indices, False)
            MessageManager.send_info_message(f"{len(indices)} structures with |ΣF| > {threshold:g}")
        else:
            MessageManager.send_info_message("All scanned structures satisfy the net-force threshold.")

    @staticmethod
    def _plot_point_count(plot_data) -> int:
        """Return the number of scatter points a dataset will draw."""
        try:
            return int(np.asarray(plot_data.x).size)
        except Exception:
            pass
        rows = getattr(plot_data, "now_data", None)
        if rows is None:
            return int(getattr(plot_data, "num", 0) or 0)
        try:
            cols = int(getattr(plot_data, "cols", 0) or 0)
            row_count = int(np.asarray(rows).shape[0])
            return row_count * cols if cols > 0 else row_count
        except Exception:
            return int(getattr(plot_data, "num", 0) or 0)

    @classmethod
    def _total_plot_point_count(cls, dataset) -> int:
        """Return the total number of points rendered across all result plots."""
        return sum(cls._plot_point_count(item) for item in getattr(dataset, "datasets", []) or [])

    def apply_canvas_mode(self, canvas_type: object) -> bool:
        """No-op retained for compatibility; result plots are unified on VisPy."""
        del canvas_type
        return False

    def set_dataset(self, dataset):
        """Attach a NEP result dataset to the canvas and refresh the plots.

        Parameters
        ----------
        dataset : Any
            Loaded NEP result container exposing descriptors and structures.
        """
        self._enable_external_chrome(self.canvas)
        if self.last_figure_num != len(dataset.datasets):
            self.canvas.init_axes(len(dataset.datasets))
            self.last_figure_num = len(dataset.datasets)

        self.canvas.set_nep_result_data(dataset)
        self.canvas.plot_nep_result()
        self.refresh_stage_chrome()
