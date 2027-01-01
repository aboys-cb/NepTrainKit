#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model selector, provenance formatting, and validation bridge for ShowNepWidget."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sys
import traceback
from types import BuiltinMethodType
from typing import Any

from loguru import logger
import numpy as np
from PySide6.QtCore import QCoreApplication, Qt
from qfluentwidgets import FluentIcon

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.io import DeepmdResultData, NepTrainResultData, TaceResultData
from NepTrainKit.core.io.nep import associated_nep_model, compatible_default_nep_model
from NepTrainKit.core.validation.library import (
    VIEWER_DEFAULT_MODEL_OPTION as _DEFAULT_NEP_MODEL,
    VIEWER_MODEL_SECTION,
    sha256_file,
)
from NepTrainKit.paths import get_bundled_nep89_path
from NepTrainKit.ui.messages import translate_runtime_error


_MISSING = object()
_OUTPUTS_ONLY = object()

_ORIG_CONFIG = Config
_ORIG_MESSAGE_MANAGER = MessageManager
_ORIG_SHA256_FILE = sha256_file
_ORIG_GET_BUNDLED_NEP89_PATH = get_bundled_nep89_path
_ORIG_ASSOCIATED_NEP_MODEL = associated_nep_model
_ORIG_COMPATIBLE_DEFAULT_NEP_MODEL = compatible_default_nep_model
_ORIG_TRANSLATE_RUNTIME_ERROR = translate_runtime_error


def _tr(text: str) -> str:
    return QCoreApplication.translate("ShowNepWidget", text)


def resolve_tr(owner: Any) -> Callable[[str], str]:
    """Return a translator pinned to ``ShowNepWidget`` while honoring test overrides."""
    if owner is not None:
        if "tr" in getattr(owner, "__dict__", {}):
            return owner.tr
        cls_tr = getattr(type(owner), "tr", None)
        if cls_tr is not None and not isinstance(cls_tr, BuiltinMethodType):
            return owner.tr
    return _tr


def resolve_show_nep_symbol(
    name: str,
    local_value: Any,
    *,
    original: Any = _MISSING,
) -> Any:
    """Resolve a module symbol honoring patches on ``show_nep`` and the local module."""
    if original is not _MISSING and local_value is not original:
        return local_value
    module = sys.modules.get("NepTrainKit.ui.pages.show_nep")
    if module is not None:
        candidate = getattr(module, name, _MISSING)
        if candidate is not _MISSING:
            return candidate
    return local_value


def _model_file_digest(path):
    hash_fn = resolve_show_nep_symbol("sha256_file", sha256_file, original=_ORIG_SHA256_FILE)
    try:
        return hash_fn(path) if path is not None else None
    except OSError:
        return None


def _display_model_name(path: Path | None) -> str:
    if path is None:
        return "NEP"
    bundled_fn = resolve_show_nep_symbol(
        "get_bundled_nep89_path",
        get_bundled_nep89_path,
        original=_ORIG_GET_BUNDLED_NEP89_PATH,
    )
    try:
        if Path(path).resolve() == bundled_fn().resolve():
            return "NEP89"
    except OSError:
        pass
    return Path(path).name


def _result_cache_key(data, nep_path: Path):
    """Build a cache key that separates descriptor-only imported datasets from live NEP."""
    resolved = nep_path.resolve()
    if getattr(data, "nep_switch_updates_descriptors_only", False):
        return (
            "descriptor_only",
            getattr(data, "prediction_source", type(data).__name__),
            resolved,
        )
    return resolved


def _can_store_result_in_cache(data) -> bool:
    """Return whether ``data`` may be cached under its model cache key."""
    if getattr(data, "nep_switch_updates_descriptors_only", False):
        return True
    if getattr(data, "uses_imported_predictions", False):
        return False
    if getattr(data, "prediction_fallback_to_nep", False):
        return False
    return True


def _format_provenance_status(data) -> tuple[str | None, str | None]:
    """Return ``(combo_label, tooltip)`` describing prediction vs descriptor provenance."""
    if data is None:
        return None, None
    desc_path = getattr(data, "descriptor_model_path", getattr(data, "nep_txt_path", None))
    desc_name = getattr(data, "descriptor_model_name", None) or (
        _display_model_name(desc_path) if desc_path is not None else None
    )
    desc_source = getattr(data, "descriptor_source", None)
    desc_detail = desc_name or "none"
    if desc_source == "disk" and desc_name:
        desc_detail = f"{desc_name} (cached)"
    elif desc_source == "none":
        desc_detail = "unavailable"

    if getattr(data, "uses_imported_predictions", False):
        pred_source = getattr(data, "prediction_source", "")
        if pred_source == "nep_external":
            return _tr("Unverified .out"), _tr(
                "External NEP outputs. The generating model is unverified. "
                "Choose a potential to recalculate in memory without overwriting the files."
            )
        if getattr(data, "nep_switch_updates_descriptors_only", False) or pred_source == "tace_imported":
            label = f"TACE · desc: {desc_name}" if desc_name else "TACE (imported)"
            tooltip = (
                "Predictions: imported TACE outputs (preserved)\n"
                f"Descriptors: {desc_detail}\n"
                "Switching NEP models updates only the descriptor space."
            )
            return label, tooltip
        pred_name = getattr(data, "prediction_model_name", None) or "DeepMD"
        label = f"{pred_name} · desc: {desc_name}" if desc_name else f"{pred_name} (imported)"
        tooltip = (
            f"Predictions: imported {pred_name} outputs (read-only)\n"
            f"Descriptors: {desc_detail}\n"
            "Imported files on disk are preserved; selecting a NEP model calculates in memory."
        )
        return label, tooltip

    if getattr(data, "prediction_fallback_to_nep", False):
        pred_path = getattr(data, "prediction_model_path", getattr(data, "nep_txt_path", None))
        pred_name = getattr(data, "prediction_model_name", None) or _display_model_name(pred_path)
        reason = getattr(data, "prediction_fallback_reason", None)
        label = f"NEP fallback · {pred_name}"
        lines = [f"Predictions: NEP fallback ({pred_name}) — not DeepMD outputs"]
        if reason:
            lines.append(f"Reason: {reason}")
        lines.append(f"Descriptors: {desc_detail}")
        return label, "\n".join(lines)

    if isinstance(data, DeepmdResultData) and getattr(data, "has_imported_outputs", False):
        pred_path = getattr(data, "prediction_model_path", getattr(data, "nep_txt_path", None))
        pred_name = getattr(data, "prediction_model_name", None) or _display_model_name(pred_path)
        tooltip = (
            f"Predictions: in-memory NEP ({pred_name}); imported DeepMD files on disk are preserved\n"
            f"Descriptors: {desc_detail}"
        )
        return None, tooltip

    return None, None


def _provenance_tooltip_lines(data) -> str | None:
    """Return concise provenance lines to append to the dataset info tooltip."""
    if data is None:
        return None
    if not (
        getattr(data, "uses_imported_predictions", False)
        or getattr(data, "prediction_fallback_to_nep", False)
        or isinstance(data, (DeepmdResultData, TaceResultData))
    ):
        return None
    _, tooltip = _format_provenance_status(data)
    return tooltip


def _same_removals(left, right) -> bool:
    """Equal visible rows can have different undo boundaries."""
    if not np.array_equal(left.now_indices, right.now_indices):
        return False
    a = getattr(getattr(left, "data", None), "_history", ())
    b = getattr(getattr(right, "data", None), "_history", ())
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def on_nep_model_changed(viewer: Any, index: int) -> None:
    """Apply an explicit model to the open dataset, or save it for the next open."""
    if viewer._updating_nep_combo or not 0 <= index < len(viewer._available_nep_files):
        return
    nep_file = viewer._available_nep_files[index]
    viewer._update_default_model_button()
    data = viewer.nep_result_data
    if data is None:
        viewer._next_nep_file = nep_file
        return
    if viewer._load_relay is not None:
        viewer._select_loaded_model()
        return

    if nep_file is _OUTPUTS_ONLY:
        if getattr(data, "outputs_only", False) or getattr(data, "uses_imported_predictions", False):
            viewer._select_loaded_model()
            return
        viewer._reload_with_nep_file(str(data.data_xyz_path), nep_file)
        return

    associated_fn = resolve_show_nep_symbol(
        "associated_nep_model",
        associated_nep_model,
        original=_ORIG_ASSOCIATED_NEP_MODEL,
    )
    compatible_fn = resolve_show_nep_symbol(
        "compatible_default_nep_model",
        compatible_default_nep_model,
        original=_ORIG_COMPATIBLE_DEFAULT_NEP_MODEL,
    )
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

    try:
        if nep_file is None:
            path = data.data_xyz_path
            associated = associated_fn(path) if path.is_file() else None
            nep_file = associated if associated and associated.is_file() else compatible_fn(
                viewer._preferred_potential(), data.structure.all_data
            )
        else:
            nep_file = viewer._checked_potential(nep_file)
    except (OSError, ValueError) as error:
        msg_mgr.send_warning_message(translate_err(error))
        viewer._select_loaded_model()
        return

    if getattr(data, "prediction_source", "") in ("nep_external", "nep_outputs_only"):
        viewer._reload_with_nep_file(str(data.data_xyz_path), nep_file, recalculate=True)
        return
    key = nep_file.resolve()
    descriptor_only = bool(getattr(data, "nep_switch_updates_descriptors_only", False))
    cache_key = _result_cache_key(data, nep_file)
    digest = _model_file_digest(nep_file)
    same_loaded_model = (
        data.nep_txt_path is not None
        and Path(data.nep_txt_path).resolve() == key
        and digest
        and getattr(data, "_loaded_model_hash", None) == digest
    )
    if same_loaded_model and (
        descriptor_only
        or (
            not getattr(data, "uses_imported_predictions", False)
            and not getattr(data, "prediction_fallback_to_nep", False)
        )
    ):
        viewer._select_loaded_model()
        return
    cached = viewer._nep_result_cache.get(cache_key)
    cache_matches = (
        cached is not None
        and bool(getattr(cached, "nep_switch_updates_descriptors_only", False)) == descriptor_only
        and (descriptor_only or not getattr(cached, "uses_imported_predictions", False))
        and not getattr(cached, "prediction_fallback_to_nep", False)
        and digest
        and getattr(cached, "_loaded_model_hash", None) == digest
        and cached.data_xyz_path == data.data_xyz_path
        and _same_removals(cached.structure, data.structure)
    )
    if cache_matches:
        frame = viewer.struct_index_spinbox.value()
        cached.reject_index = set(data.reject_index)
        cached._is_unsaved_in_memory = getattr(data, "_is_unsaved_in_memory", False)
        if getattr(data, "is_dirty", False) != getattr(cached, "is_dirty", False):
            if data.is_dirty:
                cached.mark_dirty()
            else:
                cached.mark_clean()
        viewer.nep_result_data = cached
        viewer.set_dataset(frame_index=frame)
        viewer._restore_selection(data.select_index)
        cached._selection_history = list(getattr(data, "_selection_history", ()))
        viewer._select_loaded_model()
        return
    viewer._nep_result_cache.pop(cache_key, None)
    if cache_key != key:
        stale = viewer._nep_result_cache.get(key)
        if stale is not None and getattr(stale, "uses_imported_predictions", False):
            viewer._nep_result_cache.pop(key, None)
    viewer._reload_with_nep_file(str(data.data_xyz_path), nep_file)


def checked_potential(viewer: Any, path: Path) -> Path:
    """Resolve and verify a library potential object before opening."""
    if path in viewer._library_nep_models:
        return viewer._potential_library.open_object(path.name)
    return path


def preferred_potential(viewer: Any) -> Path:
    """Return the configured default potential or fall back to bundled nep89."""
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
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
    bundled_fn = resolve_show_nep_symbol(
        "get_bundled_nep89_path",
        get_bundled_nep89_path,
        original=_ORIG_GET_BUNDLED_NEP89_PATH,
    )

    preferred = config_cls.get("nep", _DEFAULT_NEP_MODEL)
    if preferred and not any(path.name == preferred for path in viewer._library_nep_models):
        viewer._update_nep_model_combo()
    default = next((file for file in viewer._library_nep_models if file.name == preferred), None)
    if default is not None:
        try:
            return viewer._checked_potential(default)
        except (OSError, ValueError) as error:
            msg_mgr.send_warning_message(translate_err(error))
    return bundled_fn()


def nep_options_for_open(viewer: Any, path: Path | None) -> dict[str, Path | bool]:
    """Build loader keyword options reflecting the active model selector state."""
    associated_fn = resolve_show_nep_symbol(
        "associated_nep_model",
        associated_nep_model,
        original=_ORIG_ASSOCIATED_NEP_MODEL,
    )
    data = viewer.nep_result_data
    if viewer._next_nep_file is _OUTPUTS_ONLY or (
        getattr(data, "outputs_only", False) and not getattr(data, "automatic_outputs_only", False)
    ):
        return {"outputs_only": True}
    if viewer._next_nep_file is not None:
        return {"nep_txt_path": viewer._checked_potential(viewer._next_nep_file)}
    if path is not None and (associated := associated_fn(path)) is not None:
        return {"nep_txt_path": associated}
    return {"default_nep_path": viewer._preferred_potential()}


def update_nep_model_combo(viewer: Any, *, include_library: bool = True) -> None:
    """Refresh registered versions and potential files next to the current data."""
    from NepTrainKit.core.validation import ValidationService

    _tr = resolve_tr(viewer)
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
    bundled_fn = resolve_show_nep_symbol(
        "get_bundled_nep89_path",
        get_bundled_nep89_path,
        original=_ORIG_GET_BUNDLED_NEP89_PATH,
    )

    preferred = config_cls.get("nep", _DEFAULT_NEP_MODEL)
    data = viewer.nep_result_data
    model_path = getattr(data, "nep_txt_path", None)
    next_nep_file = getattr(viewer, "_next_nep_file", None)
    next_nep_path = next_nep_file if isinstance(next_nep_file, Path) else None
    models = {}
    shortlist = config_cls.get_section(VIEWER_MODEL_SECTION)
    library_objects_dir = None
    if include_library:
        try:
            service = ValidationService()
            viewer._potential_library = service.library
            library_objects_dir = (service.library.root / "objects").resolve()
            projects = {project["id"]: project["name"] for project in service.projects()}
            baseline_ids = {
                suite["baseline_model_id"]
                for suite in service.suites()
                if suite.get("baseline_model_id") is not None
            }
            records = sorted(
                service.models(),
                key=lambda model: (
                    model["content_hash"] != preferred,
                    model["id"] not in baseline_ids,
                    not model["starred"],
                ),
            )
            for record in records:
                project = projects.get(record["project_id"])
                if project is None or any(
                    kind in (record["model_kind"] or "") for kind in ("dipole", "polarizability")
                ):
                    continue
                digest = record["content_hash"]
                raw_pref = shortlist.get(digest)
                explicitly_shown = (
                    raw_pref is not None
                    and str(raw_pref).strip().lower() not in {"0", "false", "no", "off", ""}
                )
                explicitly_hidden = (
                    raw_pref is not None
                    and str(raw_pref).strip().lower() in {"0", "false", "no", "off"}
                )
                is_starred = bool(record.get("starred"))
                is_baseline = record["id"] in baseline_ids
                is_active = digest in (
                    preferred,
                    getattr(model_path, "name", None),
                    getattr(next_nep_path, "name", None),
                )
                if not (
                    is_active
                    or explicitly_shown
                    or (not explicitly_hidden and (is_starred or is_baseline))
                ):
                    continue
                path = service.library.object_path(digest).resolve()
                if path.is_file():
                    name = f'{project} / {record["name"]}'
                    if is_starred:
                        name = f"★ {name}"
                    if is_baseline:
                        name = QCoreApplication.translate(
                            "ScorecardTableModel", "{name} (baseline model)"
                        ).format(name=name)
                    if name in models.values():
                        name = f"{name} · {path.name[:8]}"
                    models.setdefault(path, name)
        except Exception:
            logger.debug(traceback.format_exc())
    models = dict(sorted(models.items(), key=lambda item: item[0].name != preferred))
    viewer._library_nep_models = models

    data_path = getattr(data, "data_xyz_path", None)
    uses_default = data is None or isinstance(data, NepTrainResultData)
    choices = models.copy() if uses_default else {}
    model_dirs: list[Path] = []
    if data_path is not None:
        if data_path.is_file():
            model_dirs.append(data_path.parent)
        elif isinstance(data, DeepmdResultData):
            model_dirs.extend([data_path, data_path.parent])
    if isinstance(data, DeepmdResultData) and model_path is not None:
        model_dirs.append(model_path.parent)
    seen_dirs: set[Path] = set()
    for model_dir in model_dirs:
        try:
            resolved_dir = model_dir.resolve()
        except OSError:
            continue
        if resolved_dir in seen_dirs or not resolved_dir.is_dir():
            continue
        seen_dirs.add(resolved_dir)
        local = sorted(
            (
                file.resolve()
                for file in resolved_dir.glob("*.txt")
                if "nep" in file.stem.lower() and file.is_file()
            ),
            key=lambda file: (file.name != "nep.txt", file.name.lower()),
        )
        for file in local:
            choices.setdefault(file, file.name)
    if model_path is not None and model_path.is_file():
        choices.setdefault(model_path.resolve(), model_path.name)
    if next_nep_path is not None and next_nep_path.is_file():
        resolved_next = next_nep_path.resolve()
        in_library_objects = False
        if library_objects_dir is not None:
            try:
                resolved_next.relative_to(library_objects_dir)
                in_library_objects = True
            except ValueError:
                in_library_objects = False
        if not in_library_objects:
            choices.setdefault(resolved_next, resolved_next.name)
    choices[bundled_fn().resolve()] = _tr("Built-in nep89")

    if viewer._next_nep_file is not _OUTPUTS_ONLY and viewer._next_nep_file not in choices:
        viewer._next_nep_file = None
    combo = viewer.nep_model_combo
    viewer._updating_nep_combo = True
    blocked = combo.blockSignals(True)
    try:
        combo.clear()
        viewer._available_nep_files = []
        if uses_default:
            default_name = next((name for path, name in models.items() if path.name == preferred), None)
            automatic = _tr("Automatic potential")
            if data is None and default_name is not None:
                automatic = _tr("Automatic · {name}").format(name=default_name)
            combo.addItem(automatic, FluentIcon.SYNC)
            viewer._available_nep_files.append(None)
            combo.addItem(_tr("View data only"), FluentIcon.DOCUMENT)
            viewer._available_nep_files.append(_OUTPUTS_ONLY)
        elif (
            isinstance(data, DeepmdResultData)
            and getattr(data, "has_imported_outputs", False)
            and not getattr(data, "prediction_fallback_to_nep", False)
        ):
            combo.addItem(_tr("Imported DeepMD outputs"), FluentIcon.DOCUMENT)
            viewer._available_nep_files.append(_OUTPUTS_ONLY)
        for path, name in choices.items():
            viewer._available_nep_files.append(path)
            if uses_default and path in models and path.name == preferred:
                name = _tr("Default · {name}").format(name=name)
            if getattr(data, "prediction_source", "") in ("nep_external", "nep_outputs_only"):
                name = _tr("Recalculate in memory · {name}").format(name=name)
            combo.addItem(name)
    finally:
        combo.blockSignals(blocked)
        viewer._updating_nep_combo = False
    combo.setVisible(uses_default or isinstance(data, (DeepmdResultData, TaceResultData)))
    viewer.default_model_button.setVisible(uses_default)
    viewer._select_loaded_model()


def select_loaded_model(viewer: Any) -> None:
    """Sync the model combo selection to match the currently loaded dataset."""
    combo = getattr(viewer, "nep_model_combo", None)
    if combo is None or not getattr(viewer, "_available_nep_files", None):
        return
    data = viewer.nep_result_data
    path = getattr(data, "nep_txt_path", None) if data is not None else viewer._next_nep_file
    if getattr(data, "outputs_only", False):
        path = _OUTPUTS_ONLY
    if isinstance(path, Path):
        path = path.resolve()
    index = -1 if getattr(data, "uses_imported_predictions", False) else next(
        (i for i, file in enumerate(viewer._available_nep_files) if file == path), 0
    )
    blocked = combo.blockSignals(True)
    try:
        combo.setCurrentIndex(index)
    finally:
        combo.blockSignals(blocked)
    viewer._update_default_model_button()


def update_default_model_button(viewer: Any) -> None:
    """Update the combo elided text, provenance tooltip, and pin-default button."""
    _tr = resolve_tr(viewer)
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
    combo = viewer.nep_model_combo
    index = combo.currentIndex()
    path = viewer._available_nep_files[index] if index >= 0 else None
    label = combo.currentText()
    provenance_label, provenance_hint = _format_provenance_status(viewer.nep_result_data)
    if provenance_label is not None:
        label = provenance_label
    if provenance_hint is not None:
        label_hint = provenance_hint
    elif path is None:
        label_hint = _tr(
            "Uses the dataset model or existing results first, then a compatible default potential or built-in nep89."
        )
        if not viewer._library_nep_models:
            label_hint += "\n" + _tr("Use the comparison menu on a saved model in Potential Library to add it to this list.")
    elif path is _OUTPUTS_ONLY:
        label_hint = _tr("Reads existing NEP outputs and leaves missing plots empty.")
    else:
        label_hint = label
    combo.setToolTip(label_hint)
    combo.setText(combo.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, combo.width() - 42))
    preferred = config_cls.get("nep", _DEFAULT_NEP_MODEL)
    is_default = index >= 0 and bool(preferred) and (path is None or path in viewer._library_nep_models and path.name == preferred)
    title = _tr("Clear default potential") if is_default else _tr("Set as default potential")
    viewer.default_model_button.setToolTip(title)
    viewer.default_model_button.setAccessibleName(title)
    viewer.default_model_button.setEnabled((is_default or path in viewer._library_nep_models) and not viewer._is_busy())


def toggle_default_potential(viewer: Any) -> None:
    """Pin or unpin the selected library model as the default viewer potential."""
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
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
    index = viewer.nep_model_combo.currentIndex()
    path = viewer._available_nep_files[index] if index >= 0 else None
    preferred = config_cls.get("nep", _DEFAULT_NEP_MODEL)
    if preferred and (path is None or path in viewer._library_nep_models and path.name == preferred):
        config_cls.delete("nep", _DEFAULT_NEP_MODEL)
        viewer._update_nep_model_combo()
        return
    if path not in viewer._library_nep_models:
        return
    try:
        viewer._checked_potential(path)
    except (OSError, ValueError) as error:
        msg_mgr.send_warning_message(translate_err(error))
        return
    config_cls.set("nep", _DEFAULT_NEP_MODEL, path.name)
    viewer._update_nep_model_combo()


def associate_model_version(viewer: Any) -> None:
    """Associate opened bytes with an existing version without saving anything."""
    viewer._validation_model_id = None
    viewer._validation_draft = None
    viewer._validation_hash = None
    viewer._validation_library_root = None
    viewer._validation_library_changed = False
    data = viewer.nep_result_data
    model_path = getattr(data, "nep_txt_path", None)
    if (
        data is None
        or model_path is None
        or getattr(data, "uses_imported_predictions", False)
    ):
        viewer.refresh_validation_chip()
        return
    try:
        from NepTrainKit.core.validation import ValidationService
        from NepTrainKit.core.validation.service import ModelDraft

        digest = getattr(data, "_loaded_model_hash", None)
        if Path(model_path).is_file():
            draft = ModelDraft.from_file(model_path)
            if digest is None or draft.content_hash == digest:
                viewer._validation_draft = draft
                digest = draft.content_hash
        viewer._validation_hash = digest
        service = ValidationService()
        record = service.find_model_by_hash(digest) if digest else None
        viewer._validation_model_id = record["id"] if record else None
        viewer._validation_library_root = service.library.root
    except Exception:
        # Validation bookkeeping must never interrupt viewing a dataset.
        logger.debug(traceback.format_exc())
    viewer.refresh_validation_chip()


def validation_service(viewer: Any):
    """Resolve the library without carrying database-local IDs across libraries."""
    from NepTrainKit.core.validation import ValidationService

    service = ValidationService()
    if viewer._validation_library_root is not None and viewer._validation_library_root != service.library.root:
        viewer._validation_model_id = None
        viewer._validation_draft = None
        viewer._validation_hash = None
        viewer._validation_status = None
        viewer._validation_starred = False
        viewer._validation_library_changed = True
    elif viewer._validation_hash:
        # SQLite can reuse a deleted version's ID in the same library.
        record = service.find_model_by_hash(viewer._validation_hash, preferred_id=viewer._validation_model_id)
        viewer._validation_model_id = record["id"] if record else None
        viewer._validation_library_root = service.library.root
    return service


def refresh_validation_chip(viewer: Any) -> None:
    """Update the validation badge, tooltip and the menu's status line."""
    _tr = resolve_tr(viewer)
    config_cls = resolve_show_nep_symbol("Config", Config, original=_ORIG_CONFIG)
    status, has_sets, starred, saved = None, False, False, False
    if viewer._validation_model_id is not None or viewer._validation_hash:
        try:
            from NepTrainKit.ui.views.model_library import CONFIG_SUITE, summarize_model_status

            service = viewer._validation_service()
            preferred = config_cls.getint("validation", CONFIG_SUITE, 0) or None
            if viewer._validation_model_id is not None:
                status = summarize_model_status(service, viewer._validation_model_id, preferred)
                has_sets = status is not None or bool(service.sets())
                record = service.get_model(viewer._validation_model_id)
                starred = bool(record["starred"])
                saved = record["project_id"] is not None
        except Exception:
            viewer._validation_model_id = None
            logger.debug(traceback.format_exc())
    viewer._validation_status = status
    viewer._validation_starred = starred
    hint = ""
    badge: int | str | None = None
    if getattr(getattr(viewer, "nep_result_data", None), "prediction_source", "") == "nep_external":
        text, hint = _format_provenance_status(viewer.nep_result_data)
        badge = "dot"
    elif viewer._validation_library_changed:
        text = _tr("Validation: library changed")
        hint = _tr("Reopen the NEP model to associate it with the current library")
        badge = "dot"
    elif viewer._validation_model_id is None and viewer._validation_draft is not None:
        text = _tr("Validation: unsaved model")
        hint = _tr("Save to a project, or open the scorecard for temporary validation")
        badge = "dot"
    elif viewer._validation_model_id is None:
        text = _tr("Validation: no NEP model open")
        hint = _tr("Open a NEP model to validate it, or browse the validation scorecard")
    elif status is None:
        text = _tr("Validation: no matching set") if has_sets else _tr("Validation: not set up")
        hint = _tr("Open the scorecard to import a reference dataset and choose a validation type")
        badge = "dot"
    else:
        if not status["evaluated"] and not status["failed_sets"]:
            text, badge = _tr("Validation: {suite} · not run"), "dot"
        elif not status["complete"]:
            text = _tr("Validation: {suite} · {done}/{total} sets complete · {failed} failed")
            badge = status["regressions"] or "dot"
        elif not status["has_ranked_metrics"]:
            text = _tr("Validation: {suite} · diagnostics complete (unranked)")
        elif status["is_baseline"]:
            text = _tr("Validation: {suite} · baseline model")
        elif not status["has_baseline"]:
            text, badge = _tr("Validation: {suite} · no baseline model"), "dot"
        elif not status["comparison_complete"]:
            text, badge = (
                _tr("Validation: {suite} · baseline model comparison incomplete"),
                status["regressions"] or "dot",
            )
        else:
            text = _tr("Validation: {suite} · {count} regressions")
            badge = status["regressions"] or None
        text = text.format(
            suite=status["suite_name"],
            count=status["regressions"],
            done=status["completed_sets"],
            total=status["total_sets"],
            failed=status["failed_sets"],
        )
    if viewer._validation_model_id is not None and not saved:
        text = _tr("Temporary · {status}").format(status=text)
    viewer.validation_status_action.setText(text)
    viewer.validation_button.setToolTip(f"{text}\n{hint}" if hint else text)
    viewer._show_validation_badge(badge)
    viewer.validation_save_action.setEnabled(viewer._validation_draft is not None)
    viewer.validation_star_action.setEnabled(saved)
    viewer.validation_star_action.setText(
        _tr("Unstar this version") if starred else _tr("Star this version")
    )
    # A starred version is a state the user chose to keep, so show it as a
    # filled red heart instead of relying on the label alone.
    viewer.validation_star_action.setIcon(
        FluentIcon.HEART.icon(color=palette.FAVOURITE) if starred else FluentIcon.HEART.icon()
    )
    # With nothing open the scorecard would land on whichever plan was used
    # last, which has no relation to what the viewer is showing.
    viewer.validation_scorecard_action.setEnabled(
        viewer._validation_model_id is not None or viewer._validation_draft is not None
    )


def show_validation_badge(viewer: Any, badge: int | str | None) -> None:
    """Show the regression count badge, attention dot, or neither."""
    count = isinstance(badge, int)
    if count:
        viewer.validation_count_badge.setText(str(badge))
        viewer.validation_count_badge.adjustSize()
    viewer.validation_count_badge.setVisible(count)
    viewer.validation_dot_badge.setVisible(badge == "dot")


def open_validation_scorecard(viewer: Any) -> None:
    """Open the scorecard for the model currently shown in the viewer."""
    viewer.refresh_validation_chip()
    status = viewer._validation_status
    if hasattr(viewer._parent, "open_model_scorecard"):
        suite_id = status["suite_id"] if status is not None else None
        if viewer._validation_model_id is None and viewer._validation_draft is not None:
            viewer._parent.open_model_scorecard(suite_id, draft=viewer._validation_draft)
        elif viewer._validation_hash:
            viewer._parent.open_model_scorecard(
                suite_id,
                viewer._validation_model_id,
                draft=viewer._validation_draft,
                expected_hash=viewer._validation_hash,
            )
        else:
            viewer._parent.open_model_scorecard(suite_id, viewer._validation_model_id)


def save_validation_model(viewer: Any) -> None:
    """Save the opened unsaved model draft into a validation project."""
    from NepTrainKit.ui.widgets.validation_dialogs import save_model_to_project

    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    try:
        service = viewer._validation_service()
        if viewer._validation_draft is None:
            viewer.refresh_validation_chip()
            return
        record = save_model_to_project(viewer.window(), service, viewer._validation_draft)
        if record is None:
            return
        viewer._validation_library_root = Path(record["library_root"])
        viewer._validation_model_id = record["id"]
        viewer.refresh_validation_chip()
        viewer.modelRegistryChanged.emit(record["id"])
        msg_mgr.send_success_message(_tr("Saved to project"))
    except Exception as error:
        msg_mgr.send_error_message(str(error))


def toggle_validation_star(viewer: Any) -> None:
    """Star or unstar the opened version; starred versions survive library clean-up."""
    _tr = resolve_tr(viewer)
    msg_mgr = resolve_show_nep_symbol(
        "MessageManager",
        MessageManager,
        original=_ORIG_MESSAGE_MANAGER,
    )
    try:
        service = viewer._validation_service()
        if viewer._validation_model_id is None:
            viewer.refresh_validation_chip()
            return
        service.star_model(
            viewer._validation_model_id,
            not viewer._validation_starred,
            expected_hash=viewer._validation_hash,
        )
        viewer.modelRegistryChanged.emit(viewer._validation_model_id)
    except Exception as error:
        msg_mgr.send_error_message(str(error))
        return
    if viewer._validation_starred:
        msg_mgr.send_info_message(_tr("Removed the star from this version"))
    else:
        msg_mgr.send_success_message(
            _tr("Starred this version; library clean-up will keep it")
        )
    viewer.refresh_validation_chip()
