#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dataset interactions, exports, arrows, filtering, and audit actions for ShowNepWidget."""
from __future__ import annotations

from copy import copy
from pathlib import Path
import traceback
from typing import Any

from loguru import logger
import numpy as np
from PySide6.QtCore import QCoreApplication, QTimer, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget
from qfluentwidgets import FluentIcon, MessageBox

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.audit import analyze_structure_phase
from NepTrainKit.core.precision import get_export_significant_digits
from NepTrainKit.core.query_expr import PlotQueryContext
from NepTrainKit.core.structure import write_structures_extxyz_atomic
from NepTrainKit.core.structure_inspection import inspect_structure
from NepTrainKit.core.types import SearchType
from NepTrainKit.ui.canvas.canvas_factory import supports_structure_arrows
from NepTrainKit.ui.dialogs import call_path_dialog
from NepTrainKit.ui.messages import translate_runtime_error
from NepTrainKit.ui.threads import BackgroundTask, run_in_thread
from NepTrainKit.ui.views.show_nep.validation_bridge import (
    _provenance_tooltip_lines,
    resolve_show_nep_symbol,
    resolve_tr,
)
from NepTrainKit.ui.widgets import ArrowMessageBox, ExportFormatMessageBox


_ARROW_DFT_FORCE = "__ntk_dft_force"
_ARROW_ML_FORCE = "__ntk_ml_force"
_ARROW_FORCE_ERROR = "__ntk_force_error"
_ARROW_DFT_MFORCE = "__ntk_dft_mforce"
_ARROW_ML_MFORCE = "__ntk_ml_mforce"
_ARROW_MFORCE_ERROR = "__ntk_mforce_error"

_ARROW_VECTOR_LABELS = {
    _ARROW_DFT_FORCE: "DFT force",
    _ARROW_ML_FORCE: "ML force",
    _ARROW_FORCE_ERROR: "Force error (ML - DFT)",
    _ARROW_DFT_MFORCE: "DFT mforce",
    _ARROW_ML_MFORCE: "ML mforce",
    _ARROW_MFORCE_ERROR: "MForce error (ML - DFT)",
}

_ARROW_VECTOR_SOURCES = (
    (("_force_vector_dataset", "force"), (_ARROW_DFT_FORCE, _ARROW_ML_FORCE, _ARROW_FORCE_ERROR)),
    (
        ("_spin_force_vector_dataset", "_mforce_vector_dataset", "spin_force", "mforce"),
        (_ARROW_DFT_MFORCE, _ARROW_ML_MFORCE, _ARROW_MFORCE_ERROR),
    ),
)

_ORIG_CONFIG = Config
_ORIG_MESSAGE_MANAGER = MessageManager
_ORIG_MESSAGE_BOX = MessageBox
_ORIG_BACKGROUND_TASK = BackgroundTask
_ORIG_RUN_IN_THREAD = run_in_thread
_ORIG_CALL_PATH_DIALOG = call_path_dialog
_ORIG_EXPORT_FORMAT_BOX = ExportFormatMessageBox
_ORIG_ARROW_BOX = ArrowMessageBox
_ORIG_SUPPORTS_ARROWS = supports_structure_arrows
_ORIG_EXPORT_DIGITS = get_export_significant_digits
_ORIG_WRITE_EXTXYZ = write_structures_extxyz_atomic
_ORIG_INSPECT_STRUCTURE = inspect_structure
_ORIG_ANALYZE_PHASE = analyze_structure_phase
_ORIG_TRANSLATE_RUNTIME_ERROR = translate_runtime_error
_ORIG_QTIMER = QTimer


def _tr(text: str) -> str:
    return QCoreApplication.translate("ShowNepWidget", text)


class StatusPillStrip(QWidget):
    """Horizontal strip of real QSS-styled ``QLabel`` counter pills."""

    def __init__(self, parent: QWidget | None = None, *, spacing: int = 6) -> None:
        super().__init__(parent)
        self.setObjectName("statusPillStrip")
        self.setStyleSheet("QWidget#statusPillStrip { background: transparent; border: none; }")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(spacing)
        self._labels: list[QLabel] = []
        self._styles: list[tuple[str, str, str] | None] = []
        self._active_count = 0

    def _ensure_label(self, index: int) -> QLabel:
        while len(self._labels) <= index:
            label = QLabel(self)
            label.setObjectName("statusPillBadge")
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            label.hide()
            self._layout.addWidget(label, 0, Qt.AlignmentFlag.AlignVCenter)
            self._labels.append(label)
            self._styles.append(None)
        return self._labels[index]

    def set_pills(
        self,
        items: list[tuple[str, str, str, str]] | tuple[tuple[str, str, str, str], ...],
    ) -> None:
        """Render ``(text, fg, bg, border)`` entries as rounded ``QLabel`` pills."""
        tooltip = self.toolTip()
        self._active_count = len(items)
        for index, (text, fg, bg, border) in enumerate(items):
            label = self._ensure_label(index)
            if label.text() != text:
                label.setText(text)
            style_key = (fg, bg, border)
            if self._styles[index] != style_key:
                self._styles[index] = style_key
                label.setStyleSheet(
                    "QLabel#statusPillBadge {"
                    f"background-color: {bg};"
                    f"color: {fg};"
                    f"border: 1px solid {border};"
                    "border-radius: 5px;"
                    "padding: 2px 8px;"
                    "font-size: 11.5px;"
                    "font-weight: 600;"
                    "}"
                )
            if label.toolTip() != tooltip:
                label.setToolTip(tooltip)
            if label.isHidden():
                label.show()
        for index in range(len(items), len(self._labels)):
            label = self._labels[index]
            if not label.isHidden():
                label.hide()
            if label.text():
                label.clear()
        self._layout.invalidate()
        self.updateGeometry()

    def clear(self) -> None:
        """Hide all active pills."""
        self.set_pills(())

    def setToolTip(self, tooltip: str) -> None:
        super().setToolTip(tooltip)
        for label in self._labels:
            label.setToolTip(tooltip)

    def pill_labels(self) -> list[QLabel]:
        """Return currently active pill ``QLabel`` widgets."""
        return list(self._labels[:self._active_count])

    def has_pills(self) -> bool:
        """Return True when at least one pill is populated."""
        return self._active_count > 0


# ---------------------------------------------------------------------------
# Export actions & format picker
# ---------------------------------------------------------------------------

def default_export_format(viewer: Any) -> str:
    """Infer a sensible default export format from the current dataset path."""
    data_path = getattr(getattr(viewer, "nep_result_data", None), "data_xyz_path", None)
    try:
        candidate = data_path if isinstance(data_path, Path) else Path(str(data_path))
        if candidate.exists() and candidate.is_dir():
            return "deepmd/npy"
    except Exception:
        pass
    return "xyz"


def choose_export_format(viewer: Any) -> tuple[str, bool, int | None] | None:
    """Return the chosen format and its DeepMD-specific options."""
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
    box_cls = resolve_show_nep_symbol(
        "ExportFormatMessageBox",
        ExportFormatMessageBox,
        original=_ORIG_EXPORT_FORMAT_BOX,
    )
    remembered = config_cls.get("widget", "export_format", None)
    default_format = remembered or viewer._default_export_format()
    group_by_config_type = config_cls.getboolean(
        "widget", "deepmd_preserve_subfolders", True
    )
    mixed_atom_numb_pad = config_cls.getint(
        "widget", "deepmd_mixed_atom_numb_pad", 0
    )
    box = box_cls(
        viewer,
        default_format=str(default_format),
        group_by_config_type=group_by_config_type,
        mixed_atom_numb_pad=int(mixed_atom_numb_pad or 0),
    )
    if not box.exec():
        return None
    fmt = box.selected_format()
    group_by_config_type = box.group_by_config_type()
    mixed_atom_numb_pad = box.mixed_atom_numb_pad()
    try:
        config_cls.set("widget", "export_format", fmt)
        if fmt == "deepmd/npy":
            config_cls.set(
                "widget",
                "deepmd_preserve_subfolders",
                group_by_config_type,
            )
        elif fmt == "deepmd/npy/mixed":
            config_cls.set(
                "widget",
                "deepmd_mixed_atom_numb_pad",
                mixed_atom_numb_pad or 0,
            )
    except Exception:
        pass
    return fmt, group_by_config_type, mixed_atom_numb_pad


def _selection_visibility_counts(viewer: Any) -> tuple[int, int, int]:
    """Return ``(total_selected, visible_in_active_plot, off_plot_selected)``."""
    data = getattr(viewer, "nep_result_data", None)
    if data is None:
        return 0, 0, 0
    selected = {int(i) for i in getattr(data, "select_index", ()) or ()}
    total = len(selected)
    if total == 0:
        return 0, 0, 0
    canvas = getattr(getattr(viewer, "graph_widget", None), "canvas", None)
    if canvas is None:
        return total, total, 0
    current_axes = getattr(canvas, "current_axes", None)
    get_axes_dataset = getattr(canvas, "get_axes_dataset", None)
    if current_axes is None or not callable(get_axes_dataset):
        return total, total, 0
    try:
        plot_ds = get_axes_dataset(current_axes)
    except Exception:
        return total, total, 0
    if plot_ds is None:
        return total, total, 0
    if getattr(plot_ds, "is_group_isolated", False):
        op_mask = getattr(plot_ds, "operational_mask", None)
        if op_mask is not None:
            op_arr = np.asarray(op_mask, dtype=bool)
            visible_ids = set(np.flatnonzero(op_arr).tolist())
            visible = len(selected & visible_ids)
            return total, visible, total - visible
    try:
        sids = np.asarray(plot_ds.structure_index, dtype=np.int64).reshape(-1)
        x_arr = np.asarray(plot_ds.x, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(plot_ds.y, dtype=np.float64).reshape(-1)
        n = min(sids.size, x_arr.size, y_arr.size)
        if n == 0:
            return total, 0, total
        finite = np.isfinite(x_arr[:n]) & np.isfinite(y_arr[:n])
        if not getattr(plot_ds, "disable_negative_sentinel", False):
            finite &= x_arr[:n] > -10000
        visible_ids = set(np.unique(sids[:n][finite]).tolist())
        visible = len(selected & visible_ids)
        return total, visible, total - visible
    except Exception:
        return total, total, 0


def refresh_export_actions(viewer: Any) -> None:
    """Refresh export action labels and enable states."""
    _tr = resolve_tr(viewer)
    busy = viewer._is_busy()
    ready = viewer._dataset_ready()

    selected = 0
    removed = 0
    active = 0

    if ready:
        try:
            selected = len(viewer.nep_result_data.select_index)
        except Exception:
            selected = 0
        try:
            removed = int(viewer.nep_result_data.structure.remove_data.shape[0])
        except Exception:
            removed = 0
        try:
            active = int(viewer.nep_result_data.structure.now_data.shape[0])
        except Exception:
            active = 0

    viewer.export_selected_action.setText(
        _tr("Export Selected ({selected})…").format(selected=selected)
    )
    if ready and selected > 0:
        _tot_sel, vis_sel, hidden_sel = _selection_visibility_counts(viewer)
        if hidden_sel > 0:
            viewer.export_selected_action.setToolTip(
                _tr(
                    "Selected {total:,} structures ({visible:,} visible on active plot, {hidden:,} off-plot)."
                ).format(total=_tot_sel, visible=vis_sel, hidden=hidden_sel)
            )
        else:
            viewer.export_selected_action.setToolTip("")
    else:
        viewer.export_selected_action.setToolTip("")
    viewer.export_removed_action.setText(
        _tr("Export Removed ({removed})…").format(removed=removed)
    )
    viewer.export_current_action.setText(
        _tr("Export Active ({active})…").format(active=active)
    )
    viewer.export_descriptor_action.setText(
        _tr("Export Selected Descriptors ({selected})…").format(selected=selected)
    )

    viewer.export_all_action.setEnabled(ready and not busy)
    viewer.export_selected_action.setEnabled(ready and (selected > 0) and not busy)
    viewer.export_removed_action.setEnabled(ready and (removed > 0) and not busy)
    viewer.export_current_action.setEnabled(ready and (active > 0) and not busy)
    descriptor = getattr(viewer.nep_result_data, "descriptor", None) if ready and not busy else None
    viewer.export_descriptor_action.setEnabled(
        selected > 0 and descriptor is not None and descriptor.all_data.size > 0
    )
    toolbar = getattr(viewer, "graph_toolbar", None)
    if toolbar is not None:
        toolbar.set_training_set_check_enabled(ready and not busy)
        if hasattr(toolbar, "set_frame_scope"):
            toolbar.set_frame_scope(ready and not busy, selected)
        if hasattr(toolbar, "set_send_to_make_dataset_enabled"):
            toolbar.set_send_to_make_dataset_enabled(ready and (selected > 0) and not busy)

    # Keep open actions usable but avoid re-entrant loads while busy.
    viewer.open_file_action.setEnabled(not busy)
    viewer.open_ward_labels_action.setEnabled(not busy)
    viewer.open_folder_action.setEnabled(not busy)
    if hasattr(viewer, "default_model_button") and getattr(viewer, "_available_nep_files", None):
        viewer.nep_model_combo.setEnabled(not busy)
        viewer._update_default_model_button()

    for name in (
        "previous_structure_button",
        "next_structure_button",
        "auto_switch_button",
        "struct_index_spinbox",
    ):
        widget = getattr(viewer, name, None)
        if widget is not None:
            widget.setEnabled(ready and active > 0 and not busy)
    if not ready or active == 0 or busy:
        viewer._stop_playback()


def _is_interactive_viewer(viewer: Any) -> bool:
    """Return True when ``viewer`` is a currently visible Qt widget."""
    is_visible = getattr(viewer, "isVisible", None)
    if callable(is_visible):
        try:
            return bool(is_visible())
        except RuntimeError:
            return False
    return False


def export_structures(viewer: Any, scope: str) -> None:
    """Export structures for ``scope`` ('all', 'active', 'selected', or 'removed')."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    dialog_fn = resolve_show_nep_symbol(
        "call_path_dialog",
        call_path_dialog,
        original=_ORIG_CALL_PATH_DIALOG,
    )
    task_cls = resolve_show_nep_symbol(
        "BackgroundTask",
        BackgroundTask,
        original=_ORIG_BACKGROUND_TASK,
    )

    validate = getattr(viewer, "_validate_export_scope", None)
    if callable(validate):
        if not validate(scope):
            return
    else:
        if not viewer._dataset_ready():
            msg_mgr.send_info_message(_tr("NEP data has not been loaded yet!"))
            return
        data_check = viewer.nep_result_data
        if scope == "active" and len(data_check.structure.now_data) == 0:
            msg_mgr.send_info_message(_tr("No active structures to export."))
            return
        if scope == "selected" and not len(data_check.select_index):
            msg_mgr.send_info_message(_tr("Please select some structures first!"))
            return
        if scope == "removed" and len(data_check.structure.remove_data) == 0:
            msg_mgr.send_info_message(_tr("No removed structures to export."))
            return

    data = viewer.nep_result_data
    choice = viewer._choose_export_format()
    if choice is None:
        return
    fmt, group_by_config_type, mixed_atom_numb_pad = choice
    npy = fmt in {"deepmd/npy", "deepmd/npy/mixed"}
    if npy or scope == "all":
        path = dialog_fn(viewer, "Choose a folder save location", "directory")
    else:
        path = dialog_fn(
            viewer,
            "Choose a file save location" if scope == "active" else "Please choose the XYZ file",
            "file",
            file_filter="XYZ files (*.xyz)",
            default_filename=f"{scope}_structures.xyz",
        )
    if not path:
        return
    if scope == "all" and not npy:
        target_dir = Path(path)
        existing_files = [
            name
            for name in ("export_good_model.xyz", "export_remove_model.xyz")
            if (target_dir / name).exists()
        ]
        if existing_files:
            message_box_cls = resolve_show_nep_symbol(
                "MessageBox",
                MessageBox,
                original=_ORIG_MESSAGE_BOX,
            )
            confirm = getattr(viewer, "_confirm_overwrite_export_files", None)
            interactive = _is_interactive_viewer(viewer)
            patched_box = message_box_cls is not _ORIG_MESSAGE_BOX
            if callable(confirm):
                if not confirm(existing_files):
                    return
            elif interactive or patched_box:
                tr = resolve_tr(viewer)
                file_list = ", ".join(existing_files)
                box = message_box_cls(
                    _tr("Confirm"),
                    tr(
                        "The selected folder already contains existing export files ({files}).\n"
                        "Do you want to overwrite them?"
                    ).format(files=file_list),
                    viewer,
                )
                box.exec_()
                if box.result() == 0:
                    return
    exported_revision = (
        getattr(data, "_dirty_revision", None)
        if scope in ("all", "active")
        else None
    )
    thread = task_cls(viewer, show_tip=True, title="Exporting data")
    if exported_revision is not None and callable(getattr(data, "mark_clean", None)):
        succeeded_sig = getattr(thread, "succeeded", None)
        connect_fn = getattr(succeeded_sig, "connect", None)
        if callable(connect_fn):
            connect_fn(
                lambda _res, _data=data, _rev=exported_revision: _data.mark_clean(
                    revision=_rev
                )
            )
    if npy:
        thread.start_work(
            data.prepare_export(scope, npy=True),
            path,
            npy_format="mixed" if fmt.endswith("/mixed") else "standard",
            group_by_config_type=group_by_config_type,
            mixed_atom_numb_pad=mixed_atom_numb_pad,
        )
    else:
        thread.start_work(data.prepare_export(scope), path)


def write_current_structure_xyz(save_file_path: str, atoms) -> None:
    """Write a single structure atomistically to an XYZ file."""
    digits_fn = resolve_show_nep_symbol(
        "get_export_significant_digits",
        get_export_significant_digits,
        original=_ORIG_EXPORT_DIGITS,
    )
    write_fn = resolve_show_nep_symbol(
        "write_structures_extxyz_atomic",
        write_structures_extxyz_atomic,
        original=_ORIG_WRITE_EXTXYZ,
    )
    atomic_float_digits = digits_fn()
    write_fn(
        save_file_path,
        [atoms],
        atomic_float_digits=atomic_float_digits,
    )


def export_current_xyz(viewer: Any, save_file_path: str, atoms) -> None:
    """Write a single structure to an XYZ file and emit completion notice."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    write_current_structure_xyz(save_file_path, atoms)
    msg_mgr.send_info_message(
        _tr("File exported to: {save_file_path}").format(save_file_path=save_file_path)
    )


def export_current_structure(viewer: Any) -> None:
    """Export the currently displayed structure in either XYZ or deepmd/npy."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    dialog_fn = resolve_show_nep_symbol(
        "call_path_dialog",
        call_path_dialog,
        original=_ORIG_CALL_PATH_DIALOG,
    )
    task_cls = resolve_show_nep_symbol(
        "BackgroundTask",
        BackgroundTask,
        original=_ORIG_BACKGROUND_TASK,
    )
    if not viewer._dataset_ready():
        msg_mgr.send_info_message(_tr("NEP data has not been loaded yet!"))
        return
    data = viewer.nep_result_data
    index = int(viewer.struct_index_spinbox.value())
    choice = viewer._choose_export_format()
    if choice is None:
        return
    fmt, group_by_config_type, mixed_atom_numb_pad = choice
    if fmt in {"deepmd/npy", "deepmd/npy/mixed"}:
        path = dialog_fn(viewer, "Choose a folder save location", "directory")
        if not path:
            return
        thread = task_cls(viewer, show_tip=True, title="Exporting data")
        thread.start_work(
            data.prepare_export("current", npy=True, index=index),
            path,
            npy_format="mixed" if fmt.endswith("/mixed") else "standard",
            group_by_config_type=group_by_config_type,
            mixed_atom_numb_pad=mixed_atom_numb_pad,
        )
        return

    path = dialog_fn(
        viewer,
        "Choose a file save location",
        "file",
        file_filter="XYZ files (*.xyz)",
        default_filename=f"structure_{index}.xyz",
    )
    if not path:
        return
    thread = task_cls(viewer, show_tip=True, title="Exporting data")
    thread.start_work(viewer._export_current_xyz, path, data.get_atoms(index).copy())


# ---------------------------------------------------------------------------
# Structure playback & navigation
# ---------------------------------------------------------------------------

def navigation_indices(viewer: Any):
    """Return sorted active (or active-selected) structure indices for navigation."""
    if not viewer._dataset_ready() or viewer._is_busy():
        return np.empty(0, dtype=np.int64)
    data = viewer.nep_result_data
    active = np.asarray(data.structure.group_array.now_data, dtype=np.int64)
    selected = np.intersect1d(list(data.select_index), active)
    return np.sort(selected if selected.size else active)


def to_last_structure(viewer: Any) -> None:
    """Step to the previous navigable structure."""
    indices = viewer._navigation_indices()
    if not indices.size:
        return
    position = np.searchsorted(indices, viewer.struct_index_spinbox.value(), side="left")
    viewer.struct_index_spinbox.setValue(int(indices[max(0, position - 1)]))


def to_next_structure(viewer: Any) -> bool:
    """Advance once and report whether playback has reached its end."""
    indices = viewer._navigation_indices()
    position = np.searchsorted(indices, viewer.struct_index_spinbox.value(), side="right")
    if position >= indices.size:
        return True
    viewer.struct_index_spinbox.setValue(int(indices[position]))
    return position == indices.size - 1


def stop_playback(viewer: Any) -> None:
    """Stop structure playback and reset the toggle button."""
    button = getattr(viewer, "auto_switch_button", None)
    if button is not None:
        button.setChecked(False)
        viewer.start_play()


def start_play(viewer: Any) -> None:
    """Toggle automatic iteration of structures in the viewer."""
    _tr = resolve_tr(viewer)
    if viewer.auto_switch_button.isChecked() and viewer._navigation_indices().size:
        viewer.auto_switch_button.setIcon(FluentIcon.PAUSE)
        viewer.auto_switch_button.setToolTip(_tr("Pause structures"))
        viewer.auto_switch_button.setAccessibleName(_tr("Pause structures"))
        viewer.play_timer.start(50)
    else:
        viewer.auto_switch_button.setChecked(False)
        viewer.auto_switch_button.setIcon(FluentIcon.PLAY)
        viewer.auto_switch_button.setToolTip(_tr("Play structures"))
        viewer.auto_switch_button.setAccessibleName(_tr("Play structures"))
        viewer.play_timer.stop()


def play_show_structures(viewer: Any) -> None:
    """Advance playback and stop when the end of the dataset is reached."""
    if viewer.to_next_structure():
        viewer._stop_playback()


# ---------------------------------------------------------------------------
# Structure arrow overlays, rendering, phase evidence, and inspection
# ---------------------------------------------------------------------------

def update_structure_arrow_availability(viewer: Any) -> None:
    """Enable or disable arrow controls based on canvas capabilities."""
    _tr = resolve_tr(viewer)
    supports_fn = resolve_show_nep_symbol(
        "supports_structure_arrows",
        supports_structure_arrows,
        original=_ORIG_SUPPORTS_ARROWS,
    )
    toolbar = getattr(viewer, "structure_toolbar", None)
    if toolbar is None or not hasattr(toolbar, "set_arrow_enabled"):
        return
    if supports_fn(getattr(viewer, "show_struct_widget", None)):
        toolbar.set_arrow_enabled(True)
        return
    toolbar.set_arrow_enabled(
        False,
        _tr("Arrow overlay is available only for vispy structure canvas."),
    )


def get_arrow_source_dataset(viewer: Any, candidate_names: tuple[str, ...]):
    """Locate the first 3-component vector dataset matching ``candidate_names``."""
    data = getattr(viewer, "nep_result_data", None)
    if data is None:
        return None
    for name in candidate_names:
        try:
            dataset = getattr(data, name, None)
        except Exception:
            dataset = None
        if dataset is None:
            continue
        try:
            rows = np.asarray(dataset.all_data)
            if rows.ndim == 2 and int(getattr(dataset, "cols", 0) or 0) == 3 and rows.shape[1] >= 6:
                return dataset
        except Exception:
            continue
    return None


def arrow_vector_lookup(viewer: Any, dataset):
    """Build or reuse a cached group lookup table for atomic arrow vectors."""
    cache = getattr(viewer, "_arrow_vector_lookup_cache", None)
    if cache is None:
        cache = {}
        viewer._arrow_vector_lookup_cache = cache
    rows = np.asarray(dataset.all_data)
    groups = np.asarray(dataset.group_array.all_data, dtype=np.int64).reshape(-1)
    key = (
        id(dataset),
        id(getattr(dataset.data, "all_data", None)),
        id(getattr(dataset.group_array, "all_data", None)),
        getattr(dataset.data, "version", 0),
        getattr(dataset.group_array, "version", 0),
        rows.shape,
        groups.shape,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached
    lookup = {
        "rows": rows,
        "groups": groups,
        "sorted": bool(np.all(groups[:-1] <= groups[1:])) if groups.size > 1 else True,
    }
    dataset_id = id(dataset)
    for old_key in list(cache):
        if old_key[0] == dataset_id and old_key != key:
            cache.pop(old_key, None)
    cache[key] = lookup
    return lookup


def extract_arrow_vector_pair(viewer: Any, dataset, structure_index: int, atom_count: int):
    """Extract ``(dft, ml)`` vector arrays for one structure."""
    del atom_count
    try:
        lookup = viewer._arrow_vector_lookup(dataset)
        rows = lookup["rows"]
        groups = lookup["groups"]
    except Exception:
        return None
    if rows.ndim != 2 or rows.shape[0] != groups.size or rows.shape[1] < 6:
        return None
    if lookup.get("sorted", False):
        target = int(structure_index)
        left = int(np.searchsorted(groups, target, side="left"))
        right = int(np.searchsorted(groups, target, side="right"))
        selected = rows[left:right]
    else:
        selected = rows[groups == int(structure_index)]
    try:
        dft = np.asarray(selected[:, dataset.x_cols], dtype=np.float32).reshape(-1, 3)
        ml = np.asarray(selected[:, dataset.y_cols], dtype=np.float32).reshape(-1, 3)
    except Exception:
        return None
    if dft.shape != ml.shape or dft.ndim != 2 or dft.shape[1] != 3:
        return None
    return dft, ml


def expand_arrow_vector_pair(structure, dft: np.ndarray, ml: np.ndarray):
    """Expand sparse magnetic-force vectors onto the full atom list."""
    atom_count = len(structure)
    if dft.shape == ml.shape == (atom_count, 3):
        return dft, ml
    props = getattr(structure, "atomic_properties", {}) or {}
    force_mag = props.get("force_mag")
    if force_mag is None:
        force_mag = props.get("mforce")
    if force_mag is None:
        return None
    try:
        mag = np.asarray(force_mag, dtype=np.float32).reshape(atom_count, 3)
    except Exception:
        return None
    mask = ~np.all(mag == 0, axis=1)
    if int(np.sum(mask)) != int(dft.shape[0]):
        return None
    expanded_dft = np.zeros((atom_count, 3), dtype=np.float32)
    expanded_ml = np.zeros((atom_count, 3), dtype=np.float32)
    expanded_dft[mask] = dft
    expanded_ml[mask] = ml
    return expanded_dft, expanded_ml


def inject_ml_arrow_vectors(viewer: Any, structure, structure_index: int) -> None:
    """Attach transient DFT/ML/error force vectors onto a display structure copy."""
    atom_count = len(structure)
    for candidate_names, prop_names in _ARROW_VECTOR_SOURCES:
        dataset = viewer._get_arrow_source_dataset(candidate_names)
        if dataset is None:
            continue
        pair = viewer._extract_arrow_vector_pair(dataset, int(structure_index), atom_count)
        if pair is None:
            continue
        dft, ml = pair
        expanded_pair = viewer._expand_arrow_vector_pair(structure, dft, ml)
        if expanded_pair is None:
            continue
        dft, ml = expanded_pair
        dft_prop, ml_prop, err_prop = prop_names
        structure.atomic_properties[dft_prop] = dft
        structure.atomic_properties[ml_prop] = ml
        structure.atomic_properties[err_prop] = ml - dft


def copy_structure_for_display(structure):
    """Shallow-copy structure metadata containers so display injections do not mutate source data."""
    display_structure = copy(structure)
    display_structure.atomic_properties = dict(getattr(structure, "atomic_properties", {}) or {})
    display_structure.properties = list(getattr(structure, "properties", []) or [])
    display_structure.additional_fields = dict(getattr(structure, "additional_fields", {}) or {})
    return display_structure


def arrow_display_names(props: list[str]) -> tuple[list[str], dict[str, str]]:
    """Map internal arrow property keys to user-facing labels."""
    labels: list[str] = []
    label_to_prop: dict[str, str] = {}
    for prop in props:
        label = _ARROW_VECTOR_LABELS.get(prop, prop)
        if label in label_to_prop:
            label = prop
        labels.append(label)
        label_to_prop[label] = prop
    return labels, label_to_prop


def available_arrow_vector_properties(viewer: Any) -> list[str] | None:
    """Return 3D vector property names on the currently displayed structure, or None if no structure."""
    structure = getattr(viewer.show_struct_widget, "structure", None)
    if structure is None:
        return None
    return [
        name
        for name, arr in structure.atomic_properties.items()
        if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 3
    ]


def open_arrow_dialog(viewer: Any, props: list[str]) -> None:
    """Open the vector arrow dialog and apply the chosen overlay to the structure view."""
    box_cls = resolve_show_nep_symbol(
        "ArrowMessageBox",
        ArrowMessageBox,
        original=_ORIG_ARROW_BOX,
    )
    labels, label_to_prop = viewer._arrow_display_names(props)
    box = box_cls(viewer, labels)
    cfg = getattr(viewer.show_struct_widget, "arrow_config", None)
    if cfg and cfg.get("prop_name") in props:
        box.propCombo.setCurrentText(_ARROW_VECTOR_LABELS.get(cfg["prop_name"], cfg["prop_name"]))
        box.scaleSpin.setValue(cfg["scale"])
        box.colorCombo.setCurrentText(cfg["cmap"])
        box.showCheck.setChecked(True)
    if not box.exec():
        return
    if box.showCheck.isChecked():
        label = box.propCombo.currentText()
        prop = label_to_prop.get(label, label)
        scale = box.scaleSpin.value()
        cmap = box.colorCombo.currentText()
        viewer.show_struct_widget.show_arrow(prop, scale, cmap, label)
    else:
        viewer.show_struct_widget.clear_arrow()


def show_arrow_dialog(viewer: Any) -> None:
    """Configure vector arrow overlays for the current structure."""
    _tr = resolve_tr(viewer)
    supports_fn = resolve_show_nep_symbol(
        "supports_structure_arrows",
        supports_structure_arrows,
        original=_ORIG_SUPPORTS_ARROWS,
    )
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    if not supports_fn(getattr(viewer, "show_struct_widget", None)):
        msg_mgr.send_info_message(
            _tr("Arrow overlay is unavailable for current structure canvas backend.")
        )
        return
    props = available_arrow_vector_properties(viewer)
    if props is None:
        return
    if not props:
        msg_mgr.send_info_message(_tr("No vector data available"))
        return
    open_arrow_dialog(viewer, props)


def show_current_structure(viewer: Any, current_index) -> None:
    """Render the requested structure index and refresh auxiliary views."""
    qtimer_cls = resolve_show_nep_symbol("QTimer", QTimer, original=_ORIG_QTIMER)
    # Sync reject toggle early so it updates even if rendering hits an exception.
    try:
        viewer._sync_reject_toolbar_state(int(current_index))
    except Exception:
        pass

    viewer.graph_widget.canvas.plot_current_point(current_index)
    summary_signal = getattr(viewer, "statusSummaryChanged", None)
    if summary_signal is not None:
        try:
            summary_signal.emit()
        except RuntimeError:
            pass
    viewer._pending_structure_index = int(current_index)
    if not viewer._structure_update_scheduled:
        viewer._structure_update_scheduled = True
        qtimer_cls.singleShot(0, viewer._flush_current_structure_update)


def flush_current_structure_update(viewer: Any) -> None:
    """Render the pending structure after the plot highlight has had a UI tick."""
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    viewer._structure_update_scheduled = False
    current_index = viewer._pending_structure_index
    viewer._pending_structure_index = None
    if current_index is None:
        return
    try:
        atoms = viewer.nep_result_data.get_atoms(current_index)
    except Exception:
        logger.debug(traceback.format_exc())
        msg_mgr.send_message_box("The index is invalid, perhaps the structure has been deleted")
        return

    display_atoms = viewer._copy_structure_for_display(atoms)
    viewer._inject_ml_arrow_vectors(display_atoms, int(current_index))
    viewer.show_struct_widget.show_structure(display_atoms)
    viewer.struct_info_widget.show_structure_info(atoms)
    if hasattr(viewer, "_structure_analysis_cache"):
        viewer._schedule_structure_analysis(atoms, int(current_index))
    viewer._refresh_export_actions()


def set_phase_inventory(viewer: Any, inventory, result_data=None) -> None:
    """Reuse completed Audit phase evidence in the per-frame inspector."""
    data = getattr(viewer, "nep_result_data", None)
    if data is None or (result_data is not None and result_data is not data):
        return
    lookup = {
        int(structure.source_index): structure
        for point in getattr(inventory, "composition_points", ())
        for structure in getattr(point, "structures", ())
    }
    viewer._phase_evidence_dataset_id = id(data)
    viewer._phase_evidence_lookup = lookup
    for key, (inspection, _phase) in list(viewer._structure_analysis_cache.items()):
        if key[0] != id(data) or key[1] not in lookup:
            continue
        viewer._structure_analysis_cache[key] = (inspection, lookup[key[1]])
    try:
        current_index = int(viewer.struct_index_spinbox.value())
    except Exception:
        return
    phase = lookup.get(current_index)
    if phase is not None:
        viewer.struct_info_widget.show_phase_evidence(phase)


def phase_evidence_for_index(viewer: Any, structure_index: int):
    """Return cached phase evidence for ``structure_index`` if bound to current dataset."""
    data = getattr(viewer, "nep_result_data", None)
    if data is None or viewer._phase_evidence_dataset_id != id(data):
        return None
    return viewer._phase_evidence_lookup.get(int(structure_index))


def schedule_structure_analysis(viewer: Any, atoms, structure_index: int) -> None:
    """Debounce expensive frame analysis and reject stale worker results."""
    qtimer_cls = resolve_show_nep_symbol("QTimer", QTimer, original=_ORIG_QTIMER)
    data = getattr(viewer, "nep_result_data", None)
    if data is None:
        return
    dataset_id = id(data)
    cache_key = (dataset_id, int(structure_index))
    cached = viewer._structure_analysis_cache.get(cache_key)
    if cached is not None:
        viewer.struct_info_widget.show_analysis(*cached)
        return

    viewer._structure_analysis_job_id += 1
    job_id = viewer._structure_analysis_job_id
    qtimer_cls.singleShot(
        100,
        lambda: viewer._start_structure_analysis(
            atoms,
            int(structure_index),
            dataset_id,
            job_id,
        ),
    )


def start_structure_analysis(
    viewer: Any,
    atoms,
    structure_index: int,
    dataset_id: int,
    job_id: int,
) -> None:
    """Run per-frame structure inspection and phase analysis off the GUI thread."""
    if job_id != viewer._structure_analysis_job_id:
        return
    data = getattr(viewer, "nep_result_data", None)
    if data is None or id(data) != dataset_id:
        return
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
    inspect_fn = resolve_show_nep_symbol(
        "inspect_structure",
        inspect_structure,
        original=_ORIG_INSPECT_STRUCTURE,
    )
    phase_fn = resolve_show_nep_symbol(
        "analyze_structure_phase",
        analyze_structure_phase,
        original=_ORIG_ANALYZE_PHASE,
    )
    run_thread_fn = resolve_show_nep_symbol(
        "run_in_thread",
        run_in_thread,
        original=_ORIG_RUN_IN_THREAD,
    )

    cached_phase = viewer._phase_evidence_for_index(structure_index)
    radius_coefficient = config_cls.getfloat("widget", "radius_coefficient", 0.7)

    def compute():
        inspection = inspect_fn(
            atoms,
            radius_coefficient=radius_coefficient,
        )
        phase = cached_phase
        if phase is None:
            try:
                phase = phase_fn(
                    atoms,
                    source_index=structure_index,
                )
            except Exception:
                logger.debug(traceback.format_exc())
                phase = None
        return inspection, phase

    def apply_result(payload) -> None:
        viewer._structure_analysis_cache[(dataset_id, structure_index)] = payload
        if job_id != viewer._structure_analysis_job_id:
            return
        current = getattr(viewer, "nep_result_data", None)
        if current is None or id(current) != dataset_id:
            return
        if int(viewer.struct_index_spinbox.value()) != structure_index:
            return
        viewer.struct_info_widget.show_analysis(*payload)

    def report_error(_message: str) -> None:
        if job_id != viewer._structure_analysis_job_id:
            return
        current = getattr(viewer, "nep_result_data", None)
        if current is None or id(current) != dataset_id:
            return
        if int(viewer.struct_index_spinbox.value()) == structure_index:
            viewer.struct_info_widget.show_analysis_unavailable()

    thread = run_thread_fn(
        viewer,
        compute,
        on_finished=apply_result,
        on_error=report_error,
    )
    viewer._track_worker_thread(thread)


# ---------------------------------------------------------------------------
# Reject tagging & deletion
# ---------------------------------------------------------------------------

def active_reject_indices(viewer: Any) -> set[int]:
    """Return rejected indices that are still active in the dataset."""
    if not viewer._dataset_ready():
        return set()
    reject = set(getattr(viewer.nep_result_data, "reject_index", set()))
    try:
        active = set(int(i) for i in viewer.nep_result_data.structure.group_array.now_data.tolist())
    except Exception:
        active = set()
    return reject & active


def sync_reject_toolbar_state(viewer: Any, structure_index: int) -> None:
    """Update the structure toolbar reject toggle to match the current index."""
    if not viewer._dataset_ready():
        return
    reject = set(getattr(viewer.nep_result_data, "reject_index", set()))
    checked = int(structure_index) in reject
    try:
        if hasattr(viewer.structure_toolbar, "set_reject_checked"):
            viewer.structure_toolbar.set_reject_checked(checked)
    except Exception:
        pass


def toggle_reject_current(viewer: Any, checked: bool) -> None:
    """Mark/unmark the current structure as rejected without changing navigation."""
    if not viewer._dataset_ready():
        return
    idx = int(viewer.struct_index_spinbox.value())
    if not hasattr(viewer.nep_result_data, "reject_index") or viewer.nep_result_data.reject_index is None:
        viewer.nep_result_data.reject_index = set()

    if checked:
        viewer.nep_result_data.reject_index.add(idx)
    else:
        try:
            viewer.nep_result_data.reject_index.discard(idx)
        except Exception:
            pass

    try:
        setter = getattr(viewer.graph_widget.canvas, "set_reject_highlight", None)
        if setter is not None:
            setter([idx], bool(checked))
    except Exception:
        pass
    viewer.update_dataset_info()


def drop_all_reject(
    viewer: Any,
    *,
    confirm_callback=None,
    notify: bool = True,
) -> str:
    """Delete all currently rejected active structures and return an outcome status."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    message_box_cls = resolve_show_nep_symbol(
        "MessageBox",
        MessageBox,
        original=_ORIG_MESSAGE_BOX,
    )
    if not viewer._dataset_ready():
        if notify:
            msg_mgr.send_info_message(_tr("NEP data has not been loaded yet!"))
        return "not_loaded"

    reject_active = viewer._active_reject_indices()
    if not reject_active:
        if notify:
            msg_mgr.send_info_message(_tr("No bad structures tagged."))
        return "empty"

    count = len(reject_active)
    if callable(confirm_callback):
        if not confirm_callback(count):
            return "cancelled"
    else:
        box = message_box_cls(
            _tr("Confirm"),
            _tr("This will delete {count} structures marked as bad.\nDo you want to continue?").format(
                count=count
            ),
            viewer,
        )
        box.exec_()
        if box.result() == 0:
            return "cancelled"

    try:
        viewer.nep_result_data.remove(list(reject_active))
    except Exception:
        logger.debug(traceback.format_exc())
        if notify:
            msg_mgr.send_error_message(_tr("Failed to delete rejected structures."))
        return "failed"

    # Clear tags after delete (chosen default).
    try:
        viewer.nep_result_data.reject_index.clear()
    except Exception:
        viewer.nep_result_data.reject_index = set()

    # Full refresh (keeps UI/spinbox in sync).
    try:
        viewer.graph_widget.canvas.plot_nep_result()
    except Exception:
        pass
    viewer.update_dataset_info()
    return "deleted"


# ---------------------------------------------------------------------------
# Structure filter coordination
# ---------------------------------------------------------------------------

def get_completer_max_items(viewer: Any) -> int:
    """Return configured maximum suggestion count for filter completers."""
    del viewer
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
    try:
        return int(config_cls.getint("widget", "completer_max_items", 50000))
    except Exception:
        return 50000


def update_structure_filter_suggestions(viewer: Any) -> None:
    """Reuse the loaded search caches in the composite filter editor."""
    data = getattr(viewer, "nep_result_data", None)
    if data is None:
        viewer.structure_filter_bar.set_suggestions({})
        return
    max_items = viewer._get_completer_max_items()
    suggestions = {}
    for search_type in (
        SearchType.TAG,
        SearchType.FORMULA,
        SearchType.ELEMENTS,
        SearchType.EXPRESSION,
    ):
        try:
            if data.has_completer_cache(search_type, max_items=max_items):
                suggestions[search_type] = data.get_completer_cache(search_type, max_items=max_items)
        except Exception:
            logger.debug(traceback.format_exc())
    expr_suggestions = suggestions.get(SearchType.EXPRESSION)
    if isinstance(expr_suggestions, dict):
        active_count = int(getattr(getattr(data, "structure", None), "num", 0) or 0)
        enriched = dict(expr_suggestions)
        enriched.setdefault("index", active_count)
        canvas = getattr(getattr(viewer, "graph_widget", None), "canvas", None)
        if getattr(canvas, "current_axes", None) is not None:
            enriched.setdefault("x", active_count)
            enriched.setdefault("y", active_count)
        suggestions[SearchType.EXPRESSION] = enriched
    viewer.structure_filter_bar.set_suggestions(suggestions)


def active_plot_query_context(viewer: Any) -> PlotQueryContext | None:
    """Snapshot the currently active plot's ``(x, y, structure_index)`` coordinates."""
    canvas = getattr(getattr(viewer, "graph_widget", None), "canvas", None)
    if canvas is None:
        return None
    current_axes = getattr(canvas, "current_axes", None)
    get_axes_dataset = getattr(canvas, "get_axes_dataset", None)
    if current_axes is None or not callable(get_axes_dataset):
        return None
    try:
        plot_ds = get_axes_dataset(current_axes)
    except Exception:
        return None
    if plot_ds is None:
        return None
    try:
        x_arr = np.asarray(plot_ds.x, dtype=np.float64).reshape(-1).copy()
        y_arr = np.asarray(plot_ds.y, dtype=np.float64).reshape(-1).copy()
        sids = np.asarray(plot_ds.structure_index, dtype=np.int64).reshape(-1).copy()
    except Exception:
        return None
    n = min(x_arr.size, y_arr.size, sids.size)
    x_arr, y_arr, sids = x_arr[:n], y_arr[:n], sids[:n]
    if getattr(plot_ds, "is_group_isolated", False):
        op_mask = getattr(plot_ds, "operational_mask", None)
        if op_mask is not None:
            op_arr = np.asarray(op_mask, dtype=bool)
            if op_arr.size > 0 and n > 0:
                valid_sid = (sids >= 0) & (sids < op_arr.size)
                keep = np.zeros(n, dtype=bool)
                keep[valid_sid] = op_arr[sids[valid_sid]]
                x_arr = x_arr[keep]
                y_arr = y_arr[keep]
                sids = sids[keep]
    plot_key = (
        id(plot_ds),
        getattr(plot_ds, "title", None),
        getattr(getattr(plot_ds, "data", None), "version", None),
        int(getattr(plot_ds, "_plot_coord_version", 0) or 0),
        str(getattr(plot_ds, "highlight_group_id", "") or ""),
        str(getattr(plot_ds, "active_x_key", "") or ""),
        str(getattr(plot_ds, "active_y_key", "") or ""),
        bool(getattr(plot_ds, "active_y_log", False)),
    )
    return PlotQueryContext(x=x_arr, y=y_arr, structure_index=sids, plot_key=plot_key)


def on_structure_filter_spec_changed(viewer: Any, spec) -> None:
    """Invalidate the old preview whenever the typed query changes."""
    viewer._pending_structure_filter_apply = None
    canvas = getattr(getattr(viewer, "graph_widget", None), "canvas", None)
    if canvas is not None:
        canvas.clear_search_highlight()
    if spec.is_empty():
        viewer.structure_filter_controller.clear()
        # A blank row is an editor draft, not a request to delete the
        # filter UI.  Only an actually empty condition list clears it.
        if not spec.conditions:
            viewer.structure_filter_bar.clear_state()
        else:
            viewer.structure_filter_bar.set_stale()
        return
    viewer.structure_filter_controller.set_spec(spec)
    viewer.structure_filter_bar.set_stale()


def preview_structure_filter(viewer: Any) -> None:
    """Evaluate the current query asynchronously without changing selection."""
    if viewer.structure_filter_bar.spec.is_empty():
        return
    viewer.structure_filter_controller.preview()


def on_structure_filter_state_changed(viewer: Any, state) -> None:
    """Sync filter bar running/stale indicators with controller state."""
    viewer.structure_filter_bar.set_running(bool(state.running))
    if state.stale and not state.running and state.error is None:
        viewer.structure_filter_bar.set_stale()


def on_structure_filter_preview_ready(viewer: Any, result) -> None:
    """Highlight filter preview hits and complete any pending apply action."""
    canvas = getattr(getattr(viewer, "graph_widget", None), "canvas", None)
    if canvas is not None:
        canvas.set_search_highlight(result.indices)
    viewer.structure_filter_bar.set_result(
        len(result.indices),
        result.active_count,
        result.elapsed_ms,
    )
    mode = getattr(viewer, "_pending_structure_filter_apply", None)
    if mode is not None:
        viewer._pending_structure_filter_apply = None
        viewer._apply_structure_filter_result(mode)


def on_structure_filter_preview_failed(viewer: Any, error) -> None:
    """Display filter evaluation error on the bar and toast if editor is closed."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    translate_err = resolve_show_nep_symbol(
        "translate_runtime_error",
        translate_runtime_error,
        original=_ORIG_TRANSLATE_RUNTIME_ERROR,
    )
    viewer._pending_structure_filter_apply = None
    viewer.structure_filter_bar.set_error(error)
    if not viewer.structure_filter_bar.editor_is_open:
        msg_mgr.send_warning_message(
            _tr("Filter failed: {message}").format(message=translate_err(error.message))
        )


def apply_structure_filter_result(viewer: Any, mode: str) -> None:
    """Apply cached matches as one undoable selection operation."""
    data = getattr(viewer, "nep_result_data", None)
    canvas = getattr(getattr(viewer, "graph_widget", None), "canvas", None)
    if data is None or canvas is None:
        return
    if mode == "clear":
        viewer._pending_structure_filter_apply = None
        canvas.apply_selection_result((), "clear")
        viewer.structure_filter_bar.set_selection_count(len(data.select_index))
        return
    if not viewer.structure_filter_controller.result_is_current():
        if viewer.structure_filter_bar.spec.is_empty():
            return
        # Recompute the stale preview once, then apply it from previewReady.
        viewer._pending_structure_filter_apply = mode
        viewer.structure_filter_bar.set_stale()
        viewer.structure_filter_controller.preview()
        return
    result = viewer.structure_filter_controller.state.result
    if result is None:
        return
    canvas.apply_selection_result(result.indices, mode)
    viewer.structure_filter_bar.set_selection_count(len(data.select_index))
    if mode in ("replace", "add") and result.indices:
        spinbox = getattr(viewer, "struct_index_spinbox", None)
        if spinbox is not None and callable(getattr(spinbox, "setValue", None)):
            target = int(result.indices[0])
            current_value = spinbox.value() if callable(getattr(spinbox, "value", None)) else None
            if current_value != target:
                spinbox.setValue(target)


def on_filter_edit_clicked(viewer: Any) -> None:
    """Focus the inline quick filter on Ctrl+F, or open the composite editor if already focused."""
    bar = viewer.structure_filter_bar
    quick_edit = getattr(bar, "quick_filter_edit", None)
    if (
        quick_edit is not None
        and callable(getattr(bar, "focus_quick_filter", None))
        and not quick_edit.hasFocus()
    ):
        bar.focus_quick_filter()
        return
    bar.open_editor(None, add_if_empty=True)


# ---------------------------------------------------------------------------
# Training Set Audit, distribution explorer, selection & dataset info footer
# ---------------------------------------------------------------------------

def open_training_set_audit(viewer: Any) -> None:
    """Open Training Set Audit for the currently loaded dataset."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    if viewer.nep_result_data is None or not getattr(viewer.nep_result_data, "load_flag", False):
        msg_mgr.send_info_message(
            _tr("Please load a dataset before running Training Set Audit.")
        )
        return
    if hasattr(viewer._parent, "open_training_set_audit"):
        viewer._parent.open_training_set_audit(viewer.nep_result_data)
        return
    msg_mgr.send_warning_message(
        _tr("Training Set Audit page is not available.")
    )


def open_training_set_distribution(viewer: Any) -> None:
    """Open the unified audit page directly on numeric distributions."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    if viewer.nep_result_data is None or not getattr(viewer.nep_result_data, "load_flag", False):
        msg_mgr.send_info_message(
            _tr("Please load a dataset before running Training Set Audit.")
        )
        return
    if hasattr(viewer._parent, "open_training_set_audit"):
        viewer._parent.open_training_set_audit(
            viewer.nep_result_data,
            initial_section="distribution",
        )
        return
    msg_mgr.send_warning_message(
        _tr("Training Set Audit page is not available.")
    )


def send_selected_structures_to_make_dataset(viewer: Any) -> None:
    """Send currently selected active structures to Make Dataset as seed structures."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    if not viewer._dataset_ready():
        msg_mgr.send_info_message(_tr("NEP data has not been loaded yet!"))
        return
    data = viewer.nep_result_data
    selected_raw = {int(i) for i in getattr(data, "select_index", ())}
    try:
        active = {int(i) for i in data.structure.now_indices.tolist()}
        selected = sorted(selected_raw.intersection(active))
    except Exception:
        selected = sorted(selected_raw)
    if not selected:
        msg_mgr.send_info_message(_tr("Please select some structures first!"))
        return
    all_structures = getattr(getattr(data, "structure", None), "all_data", ())
    structures = [
        all_structures[i] for i in selected if 0 <= i < len(all_structures)
    ]
    if not structures:
        msg_mgr.send_info_message(_tr("Please select some structures first!"))
        return
    parent = getattr(viewer, "_parent", None)
    translate = resolve_tr(viewer)
    if hasattr(parent, "open_seed_structures_in_make_dataset"):
        data_path = getattr(data, "data_xyz_path", None)
        stem = Path(data_path).stem if data_path else translate("Show NEP selection")
        parent.open_seed_structures_in_make_dataset(
            structures,
            title=translate("{name} ({count} selected)").format(
                name=stem,
                count=len(structures),
            ),
        )
        return
    msg_mgr.send_warning_message(translate("Make Dataset page is not available."))


def run_distribution_analysis(viewer: Any, request):
    """Run the existing distribution engine for the unified audit explorer."""
    if viewer.nep_result_data is None:
        return {}
    return viewer.graph_widget._run_distribution_analysis_task(  # noqa: SLF001
        viewer.nep_result_data,
        request,
    )


def apply_distribution_selection(viewer: Any, indices, mode) -> None:
    """Apply a distribution-bin selection through the Dataset Display canvas."""
    if viewer.nep_result_data is None:
        return
    viewer.graph_widget._apply_distribution_selection(  # noqa: SLF001
        viewer.nep_result_data,
        list(indices),
        str(mode),
    )


def select_structure_indices(viewer: Any, indices) -> None:
    """Replace the current selection with structure indices from Training Set Audit."""
    if viewer.nep_result_data is None:
        return
    clean = sorted({int(index) for index in indices if int(index) >= 0})
    canvas = viewer.graph_widget.canvas
    apply_result = getattr(canvas, "apply_selection_result", None)
    if callable(apply_result):
        apply_result(clean, "replace")
    else:
        current = list(getattr(viewer.nep_result_data, "select_index", set()))
        if current:
            canvas.select_index(current, True)
        if clean:
            canvas.select_index(clean, False)
    filter_bar = getattr(viewer, "structure_filter_bar", None)
    if filter_bar is not None and callable(getattr(filter_bar, "set_selection_count", None)):
        filter_bar.set_selection_count(len(getattr(viewer.nep_result_data, "select_index", ())))
    if clean:
        target = clean[0]
        spinbox = getattr(viewer, "struct_index_spinbox", None)
        can_show = (
            "show_current_structure" in getattr(viewer, "__dict__", {})
            or callable(getattr(canvas, "plot_current_point", None))
        )
        if spinbox is not None and callable(getattr(spinbox, "setValue", None)):
            current_value = spinbox.value() if callable(getattr(spinbox, "value", None)) else None
            if current_value == target:
                if can_show:
                    viewer.show_current_structure(target)
            else:
                spinbox.setValue(target)
        elif can_show:
            viewer.show_current_structure(target)
    viewer._refresh_export_actions()


def update_dataset_info(viewer: Any) -> None:
    """Update the dataset status label with current selection metrics."""
    _tr = resolve_tr(viewer)
    if not viewer._dataset_ready():
        return
    revision = getattr(viewer.nep_result_data, "_content_revision", 0)
    if revision != getattr(viewer, "_structure_content_version_seen", 0):
        viewer._structure_content_version_seen = revision
        viewer._nep_result_cache.clear()
        viewer._structure_analysis_job_id += 1
        viewer._structure_analysis_cache.clear()
        viewer._arrow_vector_lookup_cache.clear()
        viewer._phase_evidence_dataset_id = None
        viewer._phase_evidence_lookup.clear()
        viewer.graph_widget.canvas.plot_nep_result(preserve_selection=True)
        viewer._update_structure_filter_suggestions()
    rej = 0
    try:
        rej = len(viewer._active_reject_indices())
    except Exception:
        rej = 0
    toolbar = getattr(viewer, "structure_toolbar", None)
    if hasattr(toolbar, "set_reject_count"):
        toolbar.set_reject_count(rej)
    now = int(viewer.nep_result_data.structure.now_data.shape[0])
    selected = int(len(viewer.nep_result_data.select_index))
    counts = dict(
        orig=int(viewer.nep_result_data.atoms_num_list.shape[0]),
        now=now,
        removed=int(viewer.nep_result_data.structure.remove_data.shape[0]),
        selected=selected,
        unselected=now - selected,
        rejected=int(rej),
    )
    formatted_counts = {key: f"{value:,}" for key, value in counts.items()}
    # Short labels keep large counts on one line; the tooltip spells
    # everything out, including the derived unselected count.
    info = _tr(
        "Total {orig} | Active {now} | Sel {selected} | Rm {removed} | Bad {rejected}"
    ).format(**formatted_counts)
    parts = [part.strip() for part in info.split("|")]
    if len(parts) == 5:
        pill_styles = (
            (palette.TEXT_PRIMARY, palette.SURFACE_SUBTLE, palette.BORDER_SUBTLE),
            (palette.ACCENT_PRESSED, palette.ACCENT_SOFT, palette.ACCENT_BORDER),
            (
                ("#C2410C", "#FFF4E6", "#FED7AA")
                if counts["selected"] > 0
                else (palette.TEXT_SECONDARY, palette.SURFACE_SUBTLE, palette.BORDER_SUBTLE)
            ),
            (
                (palette.WARNING, palette.WARNING_SOFT, palette.WARNING_BORDER)
                if counts["removed"] > 0
                else (palette.TEXT_SECONDARY, palette.SURFACE_SUBTLE, palette.BORDER_SUBTLE)
            ),
            (
                (palette.DANGER, palette.DANGER_SOFT, palette.DANGER_BORDER)
                if counts["rejected"] > 0
                else (palette.TEXT_SECONDARY, palette.SURFACE_SUBTLE, palette.BORDER_SUBTLE)
            ),
        )
        pill_items = [
            (part, fg, bg, border)
            for part, (fg, bg, border) in zip(parts, pill_styles)
        ]
        styled_parts = [
            f"<span style='background-color:{bg}; color:{fg}; "
            f"font-weight:600; padding:2px 8px; border-radius:5px;'>{part}</span>"
            for part, fg, bg, _border in pill_items
        ]
        viewer.dataset_info_label.setText(" &nbsp;".join(styled_parts))
    else:
        pill_items = [
            (info, palette.TEXT_PRIMARY, palette.SURFACE_SUBTLE, palette.BORDER_SUBTLE)
        ]
        viewer.dataset_info_label.setText(info)
    info_tooltip = _tr(
        "Original structures: {orig}\nCurrently shown: {now}\n"
        "Removed: {removed}\nSelected: {selected}\n"
        "Unselected: {unselected}\nMarked bad: {rejected}"
    ).format(**formatted_counts)
    _tot_sel, vis_sel, hidden_sel = _selection_visibility_counts(viewer)
    if hidden_sel > 0:
        info_tooltip = (
            f"{info_tooltip}\n"
            + _tr(
                "Selection scope: {visible:,} visible on active plot, {hidden:,} off-plot"
            ).format(visible=vis_sel, hidden=hidden_sel)
        )
    provenance_lines = _provenance_tooltip_lines(viewer.nep_result_data)
    if provenance_lines:
        info_tooltip = f"{info_tooltip}\n{provenance_lines}"
    viewer.dataset_info_label.setToolTip(info_tooltip)
    gw = getattr(viewer, "graph_widget", None)
    refresh_ps_status = getattr(gw, "_refresh_phase_space_status", None)
    if callable(refresh_ps_status):
        refresh_ps_status()
    pills_strip = getattr(viewer, "dataset_pills_strip", None)
    if pills_strip is not None:
        pills_strip.set_pills(pill_items)
        pills_strip.setToolTip(info_tooltip)
        sync_seps = getattr(viewer, "_sync_status_counter_separators", None)
        if callable(sync_seps):
            sync_seps()
    viewer.empty_hint.hide()
    if hasattr(viewer, "structure_filter_bar"):
        viewer.structure_filter_bar.set_selection_count(len(viewer.nep_result_data.select_index))
    viewer._refresh_export_actions()
    # Active-mask changes invalidate cached filter indices.
    try:
        current_ver = int(viewer.nep_result_data.structure.data.version)
    except Exception:
        current_ver = None
    if current_ver is not None and current_ver != viewer._structure_mask_version_seen:
        viewer._structure_mask_version_seen = current_ver
        if hasattr(viewer, "structure_filter_controller"):
            viewer.structure_filter_controller.invalidate_result()
        if hasattr(viewer, "structure_filter_bar"):
            viewer.structure_filter_bar.set_stale()
        canvas = getattr(getattr(viewer, "graph_widget", None), "canvas", None)
        if canvas is not None:
            canvas.clear_search_highlight()
    summary_signal = getattr(viewer, "statusSummaryChanged", None)
    if summary_signal is not None:
        try:
            summary_signal.emit()
        except RuntimeError:
            pass
