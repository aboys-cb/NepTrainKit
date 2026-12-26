#!/usr/bin/env python
"""Factory helpers for canvas and structure plotting backends."""

from __future__ import annotations

from loguru import logger
from PySide6.QtCore import QCoreApplication, Qt, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from NepTrainKit.core.types import CanvasMode
from NepTrainKit.ui.canvas import gl_probe


class ResultCanvasPlaceholder(QWidget):
    """Lightweight read-only Qt fallback when the VisPy 2D scatter canvas cannot initialize."""

    structureIndexChanged = Signal(int)
    CurrentAxesChanged = Signal()
    viewMetaChanged = Signal()
    overlaysChanged = Signal()
    is_placeholder = True

    def __init__(self, parent: QWidget | None = None, reason: str = "") -> None:
        super().__init__(parent)
        self.setObjectName("resultCanvasPlaceholder")
        self.axes_list: list = []
        self.current_axes = None
        self.nep_result_data = None
        self.structure_index = 0
        self.draw_mode = False
        self.tool_bar = None
        self._search_highlight_indices: set[int] = set()
        self.range_mode = "smart"
        self.thumbnail_dock = "bottom"
        self.external_chrome_enabled = False
        self.main_only_mode = False
        self.reason = str(reason or "").strip()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(6)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.message_label = QLabel(
            self.tr(
                "2D scatter canvas is unavailable because OpenGL could not be initialized. "
                "Enable 'Software OpenGL rendering' in Settings and restart."
            ),
            self,
        )
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message_label.setWordWrap(True)
        self.message_label.setStyleSheet("border: none; background: transparent;")
        layout.addWidget(self.message_label)

        self.detail_label = QLabel(self)
        self.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet(
            "border: none; background: transparent; color: #64748b;"
        )
        if self.reason:
            self.detail_label.setText(self.reason)
        else:
            self.detail_label.hide()
        layout.addWidget(self.detail_label)

    def init_axes(self, axes_num: int = 1, **_kwargs) -> None:
        return None

    def clear_axes(self) -> None:
        return None

    def set_nep_result_data(self, dataset) -> None:
        if self.nep_result_data is not dataset:
            self._search_highlight_indices.clear()
        self.nep_result_data = dataset

    def plot_nep_result(self, **_kwargs) -> None:
        self.viewMetaChanged.emit()
        self.overlaysChanged.emit()
        return None

    def plot_current_point(self, structure_index: int = 0) -> None:
        self.structure_index = int(structure_index)
        self.overlaysChanged.emit()

    def set_search_highlight(self, indices) -> None:
        self._search_highlight_indices = set(indices) if indices is not None else set()
        self.overlaysChanged.emit()

    def clear_search_highlight(self) -> None:
        self.set_search_highlight(())

    def set_reject_highlight(self, structure_indices, enabled: bool) -> None:
        self.overlaysChanged.emit()

    def apply_selection_result(self, indices, mode: str) -> bool:
        if self.nep_result_data is None:
            return False
        changed = self.nep_result_data.apply_selection(indices, mode)
        if changed:
            self.rebuild_selection_display()
        return changed

    def rebuild_selection_display(self) -> None:
        self.overlaysChanged.emit()

    def apply_overlay_groups(self, *_args, **_kwargs) -> None:
        self.overlaysChanged.emit()
        return None

    def set_view_layout(self, *_args, **_kwargs) -> None:
        return None

    def get_axes_dataset(self, _axes):
        return None

    def set_current_axes(self, axes) -> None:
        self.current_axes = axes

    def pan(self, *_args, **_kwargs) -> None:
        return None

    def auto_range(self, *_args, **_kwargs) -> None:
        return None

    def delete(self, *_args, **_kwargs) -> None:
        return None

    def revoke(self, *_args, **_kwargs) -> None:
        return None

    def undo_selection(self, *_args, **_kwargs) -> None:
        if self.nep_result_data is not None and self.nep_result_data.undo_selection():
            self.rebuild_selection_display()

    def pen(self, *_args, **_kwargs) -> None:
        return None

    def select_index(self, structure_index, reverse) -> None:
        if self.nep_result_data is not None:
            update = self.nep_result_data.uncheck if reverse else self.nep_result_data.select
            update(structure_index)
            self.rebuild_selection_display()

    def inverse_select(self, *_args, **_kwargs) -> None:
        if self.nep_result_data is not None:
            self.nep_result_data.inverse_select()
            self.rebuild_selection_display()

    def update_scatter_color(self, *_args, **_kwargs) -> None:
        return None

    def set_external_chrome_enabled(self, enabled: bool) -> None:
        self.external_chrome_enabled = bool(enabled)

    def set_main_only_mode(self, enabled: bool) -> None:
        self.main_only_mode = bool(enabled)

    def get_spark_card_payloads(self) -> list[dict]:
        return []

    def pick_structure_in_dataset(
        self,
        dataset_index: int,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
    ) -> int | None:
        del dataset_index, x0, y0, dx, dy
        return None

    def set_range_mode(self, mode: str, persist: bool = True) -> None:
        del persist
        normalized = "full" if str(mode or "").strip().lower() == "full" else "smart"
        if normalized != self.range_mode:
            self.range_mode = normalized
            self.viewMetaChanged.emit()
            self.overlaysChanged.emit()

    def set_thumbnail_dock(self, dock: str, persist: bool = True) -> None:
        del persist
        normalized = "side" if str(dock or "").strip().lower() in {"side", "right"} else "bottom"
        if normalized != self.thumbnail_dock:
            self.thumbnail_dock = normalized
            self.viewMetaChanged.emit()

    def get_active_dataset_index(self) -> int | None:
        return None

    def activate_dataset_by_index(self, dataset_index: int) -> bool:
        del dataset_index
        return False

    def get_dataset_metrics(self, dataset=None) -> dict:
        title = str(getattr(dataset, "title", "") or "") if dataset is not None else ""
        display_title = (
            str(getattr(dataset, "display_title", title) or title)
            if dataset is not None
            else ""
        )
        return {
            "title": title,
            "display_title": display_title,
            "unit": "",
            "parity": False,
            "has_metrics": False,
            "rmse": float("nan"),
            "rmse_text": "",
            "mae": float("nan"),
            "mae_text": "",
            "r2": float("nan"),
            "r2_text": "",
        }

    def get_active_outlier_summary(self) -> dict:
        return {
            "mode": self.range_mode,
            "smart_active": False,
            "outside_points": 0,
            "smart_outside_points": 0,
            "outside_structures": 0,
            "direction": "",
        }


class StructurePlotPlaceholder(QWidget):
    """Lightweight read-only Qt fallback when the VisPy 3D structure view cannot initialize."""

    supports_arrows = False
    is_placeholder = True

    def __init__(self, parent: QWidget | None = None, reason: str = "") -> None:
        """Initialize the read-only placeholder message and no-op viewer state."""
        super().__init__(parent)
        self.setObjectName("structurePlotPlaceholder")
        self.structure = None
        self.arrow_config = None
        self.show_bond_flag = False
        self.ortho = False
        self.auto_view = False
        self.reason = str(reason or "").strip()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(6)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.message_label = QLabel(
            self.tr(
                "3D structure view is unavailable because OpenGL could not be initialized."
            ),
            self,
        )
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message_label.setWordWrap(True)
        self.message_label.setStyleSheet("border: none; background: transparent;")
        layout.addWidget(self.message_label)

        self.detail_label = QLabel(self)
        self.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet(
            "border: none; background: transparent; color: #64748b;"
        )
        if self.reason:
            self.detail_label.setText(self.reason)
        else:
            self.detail_label.hide()
        layout.addWidget(self.detail_label)

        self.apply_style_from_config()

    def show_structure(self, structure) -> None:
        """Record the active structure without performing OpenGL rendering."""
        self.structure = structure

    def set_show_bonds(self, show_bonds: bool = True) -> None:
        """Accept bond-display toggles safely as a no-op."""
        self.show_bond_flag = bool(show_bonds)

    def set_projection(self, ortho: bool = True) -> None:
        """Accept projection toggles safely as a no-op."""
        self.ortho = bool(ortho)

    def set_auto_view(self, auto_view: bool = False) -> None:
        """Accept auto-view toggles safely as a no-op."""
        self.auto_view = bool(auto_view)

    def reset_camera_fit(self) -> None:
        """Accept camera reset calls safely as a no-op."""
        return None

    def apply_style_from_config(self, redraw_lattice: bool = True) -> None:
        """Accept style refresh notifications safely as a no-op."""
        return None

    def show_arrow(
        self,
        prop_name: str = "spin",
        scale: float = 1.0,
        cmap: str = "viridis",
        label: str | None = None,
    ) -> None:
        """Accept arrow overlay calls safely as a no-op."""
        return None

    def clear_arrow(self) -> None:
        """Clear arrow overlay state safely as a no-op."""
        self.arrow_config = None

    def atom_index_at(self, _pos):
        """Return ``None`` because 3D atom picking is unavailable."""
        return None

    def set_hover_atom(self, _atom_index) -> None:
        """Accept atom hover updates safely as a no-op."""
        return None


def normalize_canvas_type(canvas_type: object) -> str:
    """Normalize legacy or current canvas config values into the unified backend.

    All 2D scatter and 3D structure canvases are unified on VisPy, so legacy
    values such as ``"pyqtgraph"``, ``"auto"``, ``"CanvasMode.PYQTGRAPH"``,
    ``None``, or unknown strings safely normalize to :data:`CanvasMode.VISPY`.
    """
    del canvas_type
    return CanvasMode.VISPY.value


_normalize_canvas_type = normalize_canvas_type


def _create_vispy_result_canvas(parent: QWidget | None):
    from NepTrainKit import palette
    from NepTrainKit.ui.canvas.vispy import VispyCanvas

    return VispyCanvas(parent=parent, bgcolor=palette.SURFACE)


def _create_result_canvas_placeholder(
    parent: QWidget | None,
    *,
    reason: str = "",
) -> ResultCanvasPlaceholder:
    return ResultCanvasPlaceholder(parent=parent, reason=reason)


def _create_vispy_structure_plot(parent: QWidget | None):
    from NepTrainKit.ui.canvas.vispy import StructurePlotWidget

    return StructurePlotWidget(parent=parent)


def _create_structure_plot_placeholder(
    parent: QWidget | None,
    *,
    reason: str = "",
) -> StructurePlotPlaceholder:
    return StructurePlotPlaceholder(parent=parent, reason=reason)


def _opengl_probe_failure_reason() -> str | None:
    """Return a failure reason when the cached OpenGL probe rejects the driver.

    Headless Qt platforms (``offscreen`` / ``minimal``) are treated as
    non-blocking so offscreen widget tests can construct VisPy canvases or
    exercise factory mocks normally.
    """
    probe = gl_probe.get_cached_opengl_probe()
    if probe.available or getattr(probe, "is_headless", False):
        return None
    return str(probe.reason or "").strip() or QCoreApplication.translate(
        "CanvasFactory",
        "OpenGL >= 2.1 with framebuffer support is unavailable.",
    )


def create_result_canvas(
    canvas_type: object = CanvasMode.VISPY,
    parent: QWidget | None = None,
) -> tuple[object, bool]:
    """Create the unified VisPy 2D scatter canvas.

    If OpenGL probing reports an unusable driver or VisPy cannot initialize,
    returns a lightweight read-only Qt placeholder widget and ``fallback=True``.

    Returns
    -------
    tuple[object, bool]
        Canvas object and fallback flag (``True`` if VisPy failed and the
        read-only Qt placeholder was used instead).
    """
    normalize_canvas_type(canvas_type)
    probe_reason = _opengl_probe_failure_reason()
    if probe_reason is not None:
        logger.warning(
            "OpenGL probe failed before VisPy result canvas creation; using read-only placeholder: {}",
            probe_reason,
        )
        return _create_result_canvas_placeholder(parent, reason=probe_reason), True
    try:
        return _create_vispy_result_canvas(parent), False
    except Exception as exc:
        logger.warning(
            "VisPy result canvas failed to initialize; using read-only placeholder: {}",
            exc,
        )
        return _create_result_canvas_placeholder(parent, reason=str(exc)), True


def create_structure_plot(canvas_type: object, parent: QWidget | None = None) -> tuple[object, bool]:
    """Create 3D structure viewer widget (unified on VisPy).

    All canvas modes construct the VisPy :class:`StructurePlotWidget`. If
    OpenGL probing reports an unusable driver or VisPy cannot initialize,
    returns a lightweight read-only Qt placeholder widget and ``fallback=True``.

    Returns
    -------
    tuple[object, bool]
        Structure plot object and fallback flag (``True`` if VisPy failed and
        the read-only Qt placeholder was used instead).

    """
    normalize_canvas_type(canvas_type)
    probe_reason = _opengl_probe_failure_reason()
    if probe_reason is not None:
        logger.warning(
            "OpenGL probe failed before VisPy 3D structure viewer creation; using read-only placeholder: {}",
            probe_reason,
        )
        return _create_structure_plot_placeholder(parent, reason=probe_reason), True
    try:
        return _create_vispy_structure_plot(parent), False
    except Exception as exc:
        logger.warning(
            "VisPy 3D structure viewer failed to initialize; using read-only placeholder: {}",
            exc,
        )
        return _create_structure_plot_placeholder(parent, reason=str(exc)), True


def resolve_canvas_host_widget(canvas_obj: object) -> QWidget:
    """Return the QWidget added to layouts for a backend canvas object."""
    native = getattr(canvas_obj, "native", None)
    if isinstance(native, QWidget):
        return native
    if isinstance(canvas_obj, QWidget):
        return canvas_obj
    if native is not None:
        return native
    return canvas_obj


def supports_structure_arrows(canvas_obj: object) -> bool:
    """Return True if a structure canvas supports arrow overlay APIs."""
    if getattr(canvas_obj, "supports_arrows", True) is False:
        return False
    show_arrow = getattr(canvas_obj, "show_arrow", None)
    clear_arrow = getattr(canvas_obj, "clear_arrow", None)
    return callable(show_arrow) and callable(clear_arrow)
