#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Background dataset loading, thread handoff, and cancellation for ShowNepWidget."""
from __future__ import annotations

import os.path
from pathlib import Path
import sys
import traceback
from typing import Any

from loguru import logger
from PySide6.QtCore import QCoreApplication, QObject, QThread, Qt, QUrl, Signal, Slot
from PySide6.QtWidgets import QInputDialog
from qfluentwidgets import MessageBox, StateToolTip

from NepTrainKit.core import MessageManager
from NepTrainKit.core.io import (
    DeepmdResultData,
    NepTrainResultData,
    load_result_data,
    matches_result_loader,
)
from NepTrainKit.core.io.lammps_dump import DumpImportCancelled
from NepTrainKit.core.io.nep import WardReferenceResultData
from NepTrainKit.ui.dialogs import call_path_dialog
from NepTrainKit.ui.messages import translate_runtime_message
from NepTrainKit.ui.views.show_nep.validation_bridge import (
    _OUTPUTS_ONLY,
    _can_store_result_in_cache,
    _display_model_name,
    _model_file_digest,
    _result_cache_key,
    resolve_show_nep_symbol,
    resolve_tr,
)


RESULT_DATA_FILE_FILTER = (
    "Supported data files (*.xyz *.extxyz *.traj *.dump *.lammpstrj *.lammpstraj "
    "OUTCAR OUTCAR* XDATCAR XDATCAR*);;"
    "Advanced / experimental structure files (*.out *.log *.data *.cfg input.data);;"
    "All files (*)"
)

_ORIG_MESSAGE_MANAGER = MessageManager
_ORIG_MESSAGE_BOX = MessageBox
_ORIG_STATE_TOOL_TIP = StateToolTip
_ORIG_CALL_PATH_DIALOG = call_path_dialog
_ORIG_LOAD_RESULT_DATA = load_result_data
_ORIG_MATCHES_RESULT_LOADER = matches_result_loader
_ORIG_QINPUT_DIALOG = QInputDialog
_ORIG_QTHREAD = QThread
_ORIG_TRANSLATE_RUNTIME_MESSAGE = translate_runtime_message


def _tr(text: str) -> str:
    return QCoreApplication.translate("ShowNepWidget", text)


def _set_loading_tip_content(tip, message: str) -> None:
    """Update a state tooltip and resize it for long runtime status text."""
    tip.setContent(message)
    content_label = getattr(tip, "contentLabel", None)
    title_label = getattr(tip, "titleLabel", None)
    close_button = getattr(tip, "closeButton", None)
    if content_label is None or title_label is None or close_button is None:
        return

    old_right = tip.x() + tip.width()
    parent = tip.parentWidget()
    parent_width = parent.width() if parent is not None else 0
    max_width = min(680, parent_width - 48) if parent_width > 328 else 680
    max_width = max(280, max_width)
    content_metrics = content_label.fontMetrics()
    title_width = title_label.fontMetrics().horizontalAdvance(title_label.text())
    text_width = content_metrics.horizontalAdvance(message)
    target_width = min(max_width, max(280, title_width + 56, text_width + 56))
    content_width = max(200, target_width - 56)
    should_wrap = text_width > content_width

    content_label.setWordWrap(should_wrap)
    content_label.setFixedWidth(content_width)
    content_height = (
        content_label.heightForWidth(content_width)
        if should_wrap
        else content_label.sizeHint().height()
    )
    content_height = max(content_metrics.height(), content_height)
    content_label.setFixedHeight(content_height)
    content_label.move(12, 27)

    target_height = max(51, 27 + content_height + 10)
    tip.setFixedSize(target_width, target_height)
    close_button.move(target_width - 24, 19)
    if tip.x() > 0:
        tip.move(max(0, old_right - target_width), tip.y())


class _ResultLoadWorker(QObject):
    """Execute pure-Python ``ResultData.load()`` on the dedicated loader QThread."""

    def __init__(self, result_data: Any) -> None:
        super().__init__()
        self._result_data = result_data

    @Slot()
    def run(self) -> None:
        data = self._result_data
        self._result_data = None
        if data is None:
            return
        try:
            data.load()
        finally:
            current = QThread.currentThread()
            if current is not None:
                current.quit()


class _UpdateInfoRelay(QObject):
    """Marshal pure-Python ``ResultData.updateInfoSignal`` onto the GUI thread."""

    updateRequested = Signal()

    def __init__(self, callback, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._callback = callback
        self.updateRequested.connect(self._dispatch, Qt.ConnectionType.AutoConnection)

    def notify(self) -> None:
        try:
            self.updateRequested.emit()
        except RuntimeError:
            pass

    @Slot()
    def _dispatch(self) -> None:
        self._callback()


class _LoadCompletionRelay(QObject):
    """Run result-load status updates and completion callbacks safely on the GUI thread."""

    statusRequested = Signal(str)
    loadFinishedRequested = Signal()

    def __init__(self, tip, result_data, callbacks, parent=None, *, is_current=None, on_finished=None):
        super().__init__(parent)
        self._tip = tip
        self._result_data = result_data
        self._callbacks = tuple(callbacks)
        self._is_current = is_current or (lambda: True)
        self._on_finished = on_finished
        self._detach_hooks: list[Any] = []
        self._load_worker: QObject | None = None
        self.statusRequested.connect(self.update_content, Qt.ConnectionType.QueuedConnection)

    def attach_result_signals(self, result_data, thread: QThread) -> None:
        """Bridge pure-Python ``ResultData`` hooks through queued Qt signals."""
        self.loadFinishedRequested.connect(thread.quit, Qt.ConnectionType.QueuedConnection)

        def _forward_status(message: str) -> None:
            try:
                self.statusRequested.emit(str(message))
            except RuntimeError:
                pass

        def _forward_finished() -> None:
            try:
                self.loadFinishedRequested.emit()
            except RuntimeError:
                pass

        result_data.predictionStatusSignal.connect(_forward_status)
        result_data.loadFinishedSignal.connect(_forward_finished)
        self._detach_hooks.extend(
            (
                lambda: result_data.predictionStatusSignal.disconnect(_forward_status),
                lambda: result_data.loadFinishedSignal.disconnect(_forward_finished),
                lambda: self.loadFinishedRequested.disconnect(thread.quit),
            )
        )

    def _detach_result_signals(self) -> None:
        hooks, self._detach_hooks = self._detach_hooks, []
        for detach in hooks:
            try:
                detach()
            except Exception:
                pass

    @Slot()
    def handle_finished(self) -> None:
        try:
            self._detach_result_signals()
            current = self._is_current()
            if current and bool(self._result_data.load_flag):
                self._tip.setState(True)
            else:
                # ``StateToolTip.setState(False)`` means "still running", not
                # "failed".  Close the spinner on failed/cancelled loads; the
                # loader has already published the actionable error message.
                self._tip.close()
            if current:
                for callback in self._callbacks:
                    callback()
        finally:
            try:
                if self._on_finished is not None:
                    self._on_finished()
            finally:
                self._detach_result_signals()
                self._load_worker = None
                self._on_finished = None
                self._is_current = lambda: False
                self._callbacks = ()
                self._result_data = None
                self._tip = None
                self.deleteLater()

    @Slot(str)
    def update_content(self, message: str) -> None:
        """Translate late-bound worker status before showing it in the tooltip."""
        if self._tip is not None and self._is_current():
            translate_msg = resolve_show_nep_symbol(
                "translate_runtime_message",
                translate_runtime_message,
                original=_ORIG_TRANSLATE_RUNTIME_MESSAGE,
            )
            _set_loading_tip_content(self._tip, translate_msg(message))


def is_busy(viewer: Any) -> bool:
    """Return True when loading threads are running and exports should be disabled."""
    if getattr(viewer, "_load_relay", None) is not None or getattr(viewer, "_initial_loading", False):
        return True
    try:
        if getattr(viewer, "load_thread", None) is not None and viewer.load_thread.isRunning():
            return True
    except Exception:
        pass
    return False


def dataset_ready(viewer: Any) -> bool:
    """Return True when a dataset is loaded and usable for export."""
    data = getattr(viewer, "nep_result_data", None)
    return bool(data is not None and getattr(data, "load_flag", False))


def track_worker_thread(viewer: Any, thread: QThread) -> None:
    """Keep background threads alive until they finish."""
    viewer._worker_threads.append(thread)
    thread.finished.connect(viewer._on_worker_thread_finished)


def on_worker_thread_finished(viewer: Any) -> None:
    """Drop a completed worker reference from the GUI thread."""
    thread = viewer.sender()
    try:
        viewer._worker_threads.remove(thread)
    except ValueError:
        pass


def invalidate_background_jobs(viewer: Any) -> None:
    """Invalidate in-flight background jobs and clear lightweight UI state."""
    viewer._pending_structure_filter_apply = None
    controller = getattr(viewer, "structure_filter_controller", None)
    if controller is not None:
        controller.invalidate_result()


def restore_selection(viewer: Any, indices) -> None:
    """Restore previously selected structure indices after reload."""
    if viewer.nep_result_data is not None:
        try:
            viewer.graph_widget.canvas.apply_selection_result(indices, "replace")
        except Exception:
            logger.debug(traceback.format_exc())


def restore_reject(viewer: Any, indices) -> None:
    """Restore previously rejected structure indices after reload."""
    if not indices or not viewer.nep_result_data:
        return
    try:
        if not hasattr(viewer.nep_result_data, "reject_index") or viewer.nep_result_data.reject_index is None:
            viewer.nep_result_data.reject_index = set()
        viewer.nep_result_data.reject_index.update(int(i) for i in indices)
    except Exception:
        return
    try:
        setter = getattr(viewer.graph_widget.canvas, "set_reject_highlight", None)
        if setter is not None:
            setter(list(indices), True)
    except Exception:
        pass


def open_file(
    viewer: Any,
    *,
    title: str | None = None,
    file_filter: str | None = None,
) -> None:
    """Prompt the user to select an XYZ/result file to display."""
    _tr = resolve_tr(viewer)
    dialog_fn = resolve_show_nep_symbol(
        "call_path_dialog",
        call_path_dialog,
        original=_ORIG_CALL_PATH_DIALOG,
    )
    chosen_title = title if title is not None else _tr("Please choose the data file")
    chosen_filter = (
        file_filter
        if file_filter is not None
        else _tr(
            "Supported data files (*.xyz *.extxyz *.traj *.dump *.lammpstrj *.lammpstraj "
            "OUTCAR OUTCAR* XDATCAR XDATCAR*);;"
            "Advanced / experimental structure files (*.out *.log *.data *.cfg input.data);;"
            "All files (*)"
        )
    )
    path = dialog_fn(viewer, chosen_title, "select", file_filter=chosen_filter)
    if path:
        viewer.set_work_path(path)


def open_ward_labels(viewer: Any) -> None:
    """Prompt the user for an XYZ label file and virial ordering for Ward inspection."""
    _tr = resolve_tr(viewer)
    dialog_fn = resolve_show_nep_symbol(
        "call_path_dialog",
        call_path_dialog,
        original=_ORIG_CALL_PATH_DIALOG,
    )
    input_dialog_cls = resolve_show_nep_symbol(
        "QInputDialog",
        QInputDialog,
        original=_ORIG_QINPUT_DIALOG,
    )
    path = dialog_fn(
        viewer,
        _tr("Open XYZ labels for Ward…"),
        "select",
        file_filter="XYZ (*.xyz *.extxyz)",
    )
    if not path:
        return
    orders = {
        _tr("GPUMD row-major"): "row_major",
        _tr("ASE column-major"): "column_major",
        _tr("Use only file declarations"): "",
    }
    order, accepted = input_dialog_cls.getItem(
        viewer,
        _tr("Ward residual"),
        _tr("Virial order for frames without an order declaration"),
        list(orders),
        0,
        False,
    )
    if accepted:
        viewer.set_work_path(path, ward_virial_order=orders[order])


def open_folder(viewer: Any) -> None:
    """Prompt the user to select a dataset folder (e.g., DeepMD/NPY directory)."""
    dialog_fn = resolve_show_nep_symbol(
        "call_path_dialog",
        call_path_dialog,
        original=_ORIG_CALL_PATH_DIALOG,
    )
    path = dialog_fn(viewer, "Please choose the dataset folder", "directory")
    if path:
        viewer.set_work_path(path)


def _is_interactive_viewer(viewer: Any) -> bool:
    """Return True when ``viewer`` is a currently visible Qt widget."""
    is_visible = getattr(viewer, "isVisible", None)
    if callable(is_visible):
        try:
            return bool(is_visible())
        except RuntimeError:
            return False
    return False


def set_work_path(viewer: Any, path: str, *, ward_virial_order: str | None = None) -> None:
    """Validate and load a NEP dataset from the specified path."""
    _tr = resolve_tr(viewer)
    matches_fn = resolve_show_nep_symbol(
        "matches_result_loader",
        matches_result_loader,
        original=_ORIG_MATCHES_RESULT_LOADER,
    )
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

    supported = (
        matches_fn(path)
        if ward_virial_order is None
        else Path(path).suffix.lower() in {".xyz", ".extxyz"}
    )
    if not supported:
        msg_mgr.send_info_message(_tr("unsupported file format"))
        return

    url = viewer.path_label.getUrl().toString()
    old_path = url.replace("file://", "")
    if sys.platform == "win32":
        old_path = old_path[1:]
    data = getattr(viewer, "nep_result_data", None)
    has_loaded_data = bool(data is not None and getattr(data, "load_flag", True))
    has_unsaved_in_memory = bool(
        has_loaded_data and getattr(data, "_is_unsaved_in_memory", False)
    )
    has_dirty_dataset = bool(has_loaded_data and getattr(data, "is_dirty", False))
    has_existing_path = bool(old_path and os.path.exists(old_path))

    if has_existing_path or has_unsaved_in_memory or has_dirty_dataset:
        viewer_dict = getattr(viewer, "__dict__", {})
        has_custom_confirm = callable(viewer_dict.get("_confirm_replace_work_path"))
        interactive = _is_interactive_viewer(viewer)
        patched_box = message_box_cls is not _ORIG_MESSAGE_BOX
        if interactive or has_custom_confirm or patched_box:
            confirm = getattr(viewer, "_confirm_replace_work_path", None)
            if has_custom_confirm:
                if not confirm():
                    return
            elif has_unsaved_in_memory or has_dirty_dataset:
                tr = resolve_tr(viewer)
                if has_unsaved_in_memory:
                    prompt = tr(
                        "The current dataset is an unsaved in-memory dataset. "
                        "Loading a new dataset will discard it.\n"
                        "Do you want to load the new working path?"
                    )
                else:
                    prompt = tr(
                        "The current dataset has unexported changes. "
                        "Loading a new dataset will discard them.\n"
                        "Do you want to load the new working path?"
                    )
                box = message_box_cls(
                    _tr("Confirm"),
                    prompt,
                    viewer,
                )
                box.exec_()
                if box.result() == 0:
                    return
            elif callable(confirm):
                if not confirm():
                    return
            else:
                box = message_box_cls(
                    _tr("Confirm"),
                    _tr(
                        "A working directory already exists. Loading a new directory will erase the previous results.\n"
                        "Do you want to load the new working path?"
                    ),
                    viewer,
                )
                box.exec_()
                if box.result() == 0:
                    return

    if ward_virial_order is None:
        viewer.check_nep_result(path)
    else:
        viewer.check_nep_result(path, ward_virial_order=ward_virial_order)


def set_dataset(viewer: Any, *args, frame_index: int = 0) -> None:
    """Bind the loaded NEP dataset to visual components."""
    del args
    _tr = resolve_tr(viewer)
    viewer._invalidate_background_jobs()
    if viewer.nep_result_data is None:
        return
    if not viewer.nep_result_data.load_flag:
        viewer.nep_result_data = None  # pyright:ignore
        return
    viewer._structure_content_version_seen = getattr(viewer.nep_result_data, "_content_revision", 0)
    if not hasattr(viewer.nep_result_data, "reject_index") or viewer.nep_result_data.reject_index is None:
        viewer.nep_result_data.reject_index = set()
    structure_count = int(viewer.nep_result_data.structure.all_data.shape[0])
    blocked = viewer.struct_index_spinbox.blockSignals(True)
    try:
        viewer.struct_index_spinbox.setMaximum(max(0, structure_count - 1))
        viewer.struct_index_spinbox.setValue(frame_index)
        viewer.struct_index_spinbox.lineEdit().setText(str(viewer.struct_index_spinbox.value()))
    finally:
        viewer.struct_index_spinbox.blockSignals(blocked)
    set_frame_count = getattr(viewer, "_set_frame_count_label", None)
    if callable(set_frame_count):
        set_frame_count(structure_count)
    else:
        viewer.struct_count_label.setText(
            _tr("/ {count:,} frames").format(count=structure_count)
        )
    viewer._structure_analysis_job_id += 1
    viewer._structure_analysis_cache.clear()
    viewer._arrow_vector_lookup_cache.clear()
    viewer._phase_evidence_dataset_id = None
    viewer._phase_evidence_lookup.clear()
    viewer.graph_toolbar.set_reference_only(isinstance(viewer.nep_result_data, WardReferenceResultData))
    viewer.graph_widget.set_dataset(viewer.nep_result_data)
    viewer.structure_filter_controller.set_dataset(viewer.nep_result_data)
    viewer._update_structure_filter_suggestions()
    viewer.structure_filter_bar.set_selection_count(len(viewer.nep_result_data.select_index))
    viewer.structure_filter_bar.set_stale()
    viewer.graph_widget.canvas.clear_search_highlight()
    # Avoid duplicate signal connections for cached datasets
    if not getattr(viewer.nep_result_data, "_info_connected", False):
        if QCoreApplication.instance() is not None:
            relay_parent = viewer if isinstance(viewer, QObject) else None
            info_relay = _UpdateInfoRelay(viewer.update_dataset_info, relay_parent)
            viewer.nep_result_data._info_relay = info_relay
            viewer.nep_result_data.updateInfoSignal.connect(info_relay.notify)
        else:
            viewer.nep_result_data.updateInfoSignal.connect(viewer.update_dataset_info)
        viewer.nep_result_data._info_connected = True
    viewer.nep_result_data.updateInfoSignal.emit()
    # Keep the identity of the weights actually opened by the calculator.
    info = getattr(getattr(viewer.nep_result_data, "nep_calc", None), "model_info", None)
    digest = getattr(info, "sha256", None) or getattr(viewer.nep_result_data, "_loaded_model_hash", None)
    viewer.nep_result_data._loaded_model_hash = digest
    nep_path = getattr(viewer.nep_result_data, "nep_txt_path", None)
    if (
        _can_store_result_in_cache(viewer.nep_result_data)
        and isinstance(nep_path, Path)
        and digest
        and digest == _model_file_digest(nep_path)
    ):
        try:
            cache_key = _result_cache_key(viewer.nep_result_data, nep_path)
            viewer._nep_result_cache[cache_key] = viewer.nep_result_data
        except Exception:
            pass
    try:
        viewer._structure_mask_version_seen = int(viewer.nep_result_data.structure.data.version)
    except Exception:
        viewer._structure_mask_version_seen = None
    reset_camera_fit = getattr(viewer.show_struct_widget, "reset_camera_fit", None)
    if callable(reset_camera_fit):
        reset_camera_fit()
    if viewer.nep_result_data.structure.num:
        viewer.show_current_structure(viewer.struct_index_spinbox.value())
    viewer._associate_model_version()


def reload_with_nep_file(viewer: Any, xyz_path, nep_file, *, recalculate: bool = False) -> None:
    """Reload the dataset using a specific NEP model file."""
    _tr = resolve_tr(viewer)
    state_tip_cls = resolve_show_nep_symbol(
        "StateToolTip",
        StateToolTip,
        original=_ORIG_STATE_TOOL_TIP,
    )
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )

    if getattr(viewer, "_load_relay", None) is not None:
        viewer._queue_after_load(lambda: viewer._reload_with_nep_file(xyz_path, nep_file, recalculate=recalculate))
        return
    if viewer.nep_result_data is None:
        return
    cache_outputs_override = False if recalculate else getattr(
        viewer.nep_result_data,
        "_cache_outputs_override",
        None,
    )

    # Reuse loaded structures without re-reading the dataset.
    prefetched_structures = None
    try:
        if getattr(viewer.nep_result_data, "load_flag", False) and hasattr(viewer.nep_result_data, "structure"):
            prefetched_structures = list(viewer.nep_result_data.structure.all_data)
    except Exception:
        prefetched_structures = None

    # Store current selection state
    selected_indices = (
        list(viewer.nep_result_data.select_index)
        if hasattr(viewer.nep_result_data, "select_index")
        else []
    )
    selection_history = list(getattr(viewer.nep_result_data, "_selection_history", ()))
    reject_indices = list(getattr(viewer.nep_result_data, "reject_index", set()))
    modified_fields = tuple(getattr(viewer.nep_result_data, "_modified_reference_fields", ()))
    raw_history = getattr(viewer.nep_result_data.structure.data, "_history", None) or ()
    removed_batches = [
        [int(idx) for idx in batch]
        for batch in raw_history
        if len(batch) > 0
    ]
    if not removed_batches:
        removed = viewer.nep_result_data.structure.data.remove_indices.tolist()
        if removed:
            removed_batches = [removed]
    previous_dirty = bool(getattr(viewer.nep_result_data, "is_dirty", False))
    previous_in_memory = bool(getattr(viewer.nep_result_data, "_is_unsaved_in_memory", False))
    frame_index = viewer.struct_index_spinbox.value()

    descriptor_only = bool(getattr(viewer.nep_result_data, "nep_switch_updates_descriptors_only", False))
    tip_title = (
        _tr("Updating NEP descriptors")
        if descriptor_only
        else _tr("Switching NEP model")
    )
    tip = state_tip_cls(tip_title, _tr("Please wait..."), viewer)
    tip.show()

    try:
        # Use the existing dataset class so the same loader type is preserved (NEP/DeepMD/etc).
        dataset_cls = type(viewer.nep_result_data)

        # Prefer the actual data path over UI labels.
        data_path = getattr(viewer.nep_result_data, "data_xyz_path", None)
        if isinstance(data_path, Path):
            data_path = str(data_path)
        if not data_path:
            data_path = xyz_path

        # Rebuild result data with the selected model but reuse structures to avoid re-reading.
        model_type = getattr(viewer.nep_result_data, "model_type", 0)
        reload_kwargs = {"structures": prefetched_structures}
        if nep_file is _OUTPUTS_ONLY:
            if not issubclass(dataset_cls, DeepmdResultData):
                reload_kwargs["outputs_only"] = True
        else:
            reload_kwargs["nep_txt_path"] = nep_file
        if (
            cache_outputs_override is not None
            and issubclass(dataset_cls, NepTrainResultData)
        ):
            reload_kwargs["cache_outputs"] = cache_outputs_override
        try:
            result_data = dataset_cls.from_path(
                data_path,
                model_type=model_type,
                **reload_kwargs,
            )
        except TypeError:
            # Fallback for loaders that don't accept model_type.
            result_data = dataset_cls.from_path(
                data_path,
                **reload_kwargs,
            )
        if modified_fields and prefetched_structures is not None and isinstance(result_data, NepTrainResultData):
            result_data._aligned_output_digests = viewer.nep_result_data._aligned_output_digests.copy()
        result_data.set_cache_outputs_override(cache_outputs_override)
        result_data._loaded_model_hash = _model_file_digest(result_data.nep_txt_path)

        def announce_reload():
            if recalculate:
                viewer._update_nep_model_combo()
            active_msg_mgr = resolve_show_nep_symbol(
                "MessageManager",
                MessageManager,
                original=_ORIG_MESSAGE_MANAGER,
            )
            if getattr(result_data, "nep_switch_updates_descriptors_only", False):
                pred_name = getattr(result_data, "prediction_model_name", None) or "imported"
                desc_name = getattr(result_data, "descriptor_model_name", None) or _display_model_name(
                    getattr(result_data, "nep_txt_path", None)
                )
                note = (
                    f"Kept imported {pred_name} predictions; "
                    f"updated descriptor space using {desc_name}."
                )
                logger.info(note)
                active_msg_mgr.send_info_message(note)
            elif issubclass(dataset_cls, DeepmdResultData):
                if nep_file is _OUTPUTS_ONLY and getattr(result_data, "uses_imported_predictions", False):
                    note = "Restored imported DeepMD prediction outputs."
                    logger.info(note)
                    active_msg_mgr.send_info_message(note)
                elif nep_file is not _OUTPUTS_ONLY and getattr(result_data, "has_imported_outputs", False):
                    model_name = _display_model_name(getattr(result_data, "nep_txt_path", None))
                    note = (
                        f"Switched DeepMD view to in-memory NEP predictions ({model_name}); "
                        "imported DeepMD files on disk are preserved."
                    )
                    logger.info(note)
                    active_msg_mgr.send_info_message(note)

        def restore_dirty_state():
            if previous_dirty or previous_in_memory:
                result_data._is_unsaved_in_memory = previous_in_memory
                if previous_dirty and not result_data.is_dirty:
                    result_data.mark_dirty()
            else:
                result_data.mark_clean()

        def restore_selection_state():
            viewer._restore_selection(selected_indices)
            result_data._selection_history = selection_history

        def restore_removals():
            for batch in removed_batches:
                result_data.remove(batch)

        viewer._start_result_load(
            result_data,
            tip,
            (
                lambda: result_data.sync_structures(modified_fields),
                restore_removals,
                restore_dirty_state,
                lambda: viewer.set_dataset(frame_index=frame_index),
                lambda: viewer._restore_reject(reject_indices),
                restore_selection_state,
                announce_reload,
            ),
        )

    except Exception as error:
        logger.debug(traceback.format_exc())
        tip.close()
        viewer._select_loaded_model()
        report_err = getattr(viewer, "_report_model_switch_error", None)
        if callable(report_err):
            report_err(error)
        else:
            msg_mgr.send_error_message(
                _tr("Failed to switch NEP model") + f": {error}"
            )


def check_nep_result(
    viewer: Any,
    path=None,
    *,
    structures=None,
    cache_outputs: bool | None = None,
    source_name: str | None = None,
    ward_virial_order: str | None = None,
) -> None:
    """Load NEP metadata and start the background loading thread."""
    _tr = resolve_tr(viewer)
    load_fn = resolve_show_nep_symbol(
        "load_result_data",
        load_result_data,
        original=_ORIG_LOAD_RESULT_DATA,
    )
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    state_tip_cls = resolve_show_nep_symbol(
        "StateToolTip",
        StateToolTip,
        original=_ORIG_STATE_TOOL_TIP,
    )
    dump_cancelled_cls = resolve_show_nep_symbol(
        "DumpImportCancelled",
        DumpImportCancelled,
        original=DumpImportCancelled,
    )

    if getattr(viewer, "_load_relay", None) is not None:
        viewer._queue_after_load(
            lambda: viewer.check_nep_result(
                path,
                structures=structures,
                cache_outputs=cache_outputs,
                source_name=source_name,
                ward_virial_order=ward_virial_order,
            )
        )
        return
    viewer._stop_playback()
    viewer._invalidate_background_jobs()
    # Set flag to prevent model change during initial load
    viewer._initial_loading = True
    viewer._refresh_export_actions()

    in_memory = structures is not None and path is None
    if path is None and structures is None:
        raise ValueError("path is required when structures are not provided")
    logical_path = "make_dataset.xyz" if path is None else os.fspath(path)
    file_name = source_name or os.path.basename(logical_path)
    show_path = (
        ""
        if in_memory
        else logical_path
        if os.path.isdir(logical_path)
        else os.path.dirname(logical_path)
    )

    # Each explicit load starts a new dataset, even in the same directory.
    viewer._nep_result_cache.clear()

    load_error = None
    result_data = None
    try:
        if ward_virial_order is not None:
            result_data = WardReferenceResultData(Path(logical_path), ward_virial_order)
        elif structures is None:
            result_data = load_fn(logical_path, nep_model_options=viewer._nep_options_for_open)
        else:
            result_data = NepTrainResultData.from_path(
                logical_path,
                structures=list(structures),
                cache_outputs=cache_outputs,
                **viewer._nep_options_for_open(None),
            )
    except dump_cancelled_cls:
        viewer._initial_loading = False
        viewer._refresh_export_actions()
        msg_mgr.send_info_message(_tr("LAMMPS dump import cancelled."))
        return
    except Exception as error:
        load_error = error
        logger.debug(traceback.format_exc())
        report_load_error = resolve_show_nep_symbol("_report_dataset_load_error", None)
        if callable(report_load_error):
            report_load_error(error)
        else:
            msg_mgr.send_error_message(str(error))

    if result_data is None:
        viewer._initial_loading = False
        viewer._refresh_export_actions()
        if load_error is None:
            msg_mgr.send_warning_message(_tr("unsupported file format"))
        return
    result_data.set_cache_outputs_override(cache_outputs)
    if in_memory:
        result_data._is_unsaved_in_memory = True
    result_data._loaded_model_hash = _model_file_digest(
        getattr(result_data, "nep_txt_path", None)
    )

    def publish_context():
        publish_label = getattr(viewer, "_publish_loaded_path_label", None)
        if callable(publish_label):
            publish_label(in_memory=in_memory, file_name=file_name, show_path=show_path)
        elif in_memory:
            viewer._set_path_label_text(_tr("Current dataset: {name}"), name=file_name)
            viewer.path_label.setUrl(QUrl())
        else:
            viewer._set_path_label_text(_tr("Current file: {file_name}"), file_name=file_name)
            viewer.path_label.setUrl(QUrl.fromLocalFile(show_path))

        viewer._next_nep_file = None
        viewer._update_nep_model_combo()

    tip = state_tip_cls(_tr("Loading"), _tr("Please wait patiently..."), viewer)
    tip.show()
    viewer._start_result_load(result_data, tip, (publish_context, viewer.set_dataset))


def queue_after_load(viewer: Any, callback) -> None:
    """Cancel any active load and run ``callback`` once the worker terminates."""
    viewer.stop_loading()
    viewer._pending_load = callback


def start_result_load(viewer: Any, result_data, tip, callbacks) -> None:
    """Move ``result_data`` onto a dedicated QThread and wire GUI-thread completion."""
    qthread_cls = resolve_show_nep_symbol("QThread", QThread, original=_ORIG_QTHREAD)
    relay_cls = resolve_show_nep_symbol(
        "_LoadCompletionRelay",
        _LoadCompletionRelay,
        original=_LoadCompletionRelay,
    )

    viewer._stop_playback()
    viewer._invalidate_background_jobs()
    thread = qthread_cls(viewer)
    viewer.load_thread = thread
    viewer._loading_data = result_data
    viewer._load_cancel_requested = False

    def is_current():
        closing = getattr(getattr(viewer.window(), "_thread_shutdown", None), "closing", False)
        return viewer._load_relay is relay and not viewer._load_cancel_requested and not closing

    def publish():
        if result_data.load_flag:
            viewer.nep_result_data = result_data
            for callback in callbacks:
                callback()

    relay = relay_cls(
        tip,
        result_data,
        (publish,),
        viewer,
        is_current=is_current,
        on_finished=lambda: viewer._finish_result_load(thread, relay),
    )
    viewer._load_relay = relay

    def cancel_current():
        if viewer._load_relay is relay and thread.isRunning():
            viewer.stop_loading()

    tip.closedSignal.connect(cancel_current)
    worker = _ResultLoadWorker(result_data)
    worker.moveToThread(thread)
    relay._load_worker = worker
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(relay.handle_finished)
    if hasattr(relay, "attach_result_signals"):
        relay.attach_result_signals(result_data, thread)
    else:
        result_data.loadFinishedSignal.connect(thread.quit)
        result_data.predictionStatusSignal.connect(relay.update_content)
    thread.started.connect(worker.run)
    thread.start()
    viewer._refresh_export_actions()


def finish_result_load(viewer: Any, thread, relay) -> None:
    """Clean up worker state and launch any queued follow-up load."""
    if viewer._load_relay is not relay:
        thread.deleteLater()
        return
    viewer._load_relay = None
    viewer._loading_data = None
    viewer.load_thread = None
    viewer._initial_loading = False
    thread.deleteLater()
    pending, viewer._pending_load = viewer._pending_load, None
    if pending is None:
        viewer._select_loaded_model()
    viewer._refresh_export_actions()
    closing = getattr(getattr(viewer.window(), "_thread_shutdown", None), "closing", False)
    if pending is not None and not closing:
        pending()


def stop_loading(viewer: Any) -> None:
    """Request cancellation; the finished signal safely releases worker state."""
    viewer._invalidate_background_jobs()
    viewer._stop_playback()
    viewer._pending_load = None
    viewer._load_cancel_requested = True
    data = getattr(viewer, "_loading_data", None)
    if data is not None:
        data.request_cancel()
    thread = getattr(viewer, "load_thread", None)
    if thread is not None and thread.isRunning():
        thread.requestInterruption()
        thread.quit()
    viewer._refresh_export_actions()
