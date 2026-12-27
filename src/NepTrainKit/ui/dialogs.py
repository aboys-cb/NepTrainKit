#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import sys
from typing import Any

from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

from NepTrainKit.config import Config
from NepTrainKit.paths import check_path_type

_ACTIVE_NATIVE_DIALOG_DEPTH = 0
_FILTER_GLOB_GROUP_RE = re.compile(r"\(([^()]*)\)")


def is_native_file_dialog_active() -> bool:
    """Return ``True`` while a native OS file dialog is currently executing."""
    return _ACTIVE_NATIVE_DIALOG_DEPTH > 0


def has_active_popup_widget() -> bool:
    """Return ``True`` when any ``Qt.Popup`` widget is currently active or visible."""
    app = QApplication.instance()
    if app is None:
        return False
    if QApplication.activePopupWidget() is not None:
        return True
    for widget in QApplication.topLevelWidgets():
        try:
            if (
                widget.isVisible()
                and (widget.windowFlags() & Qt.WindowType.WindowType_Mask)
                == Qt.WindowType.Popup
            ):
                return True
        except RuntimeError:
            continue
    return False


def close_active_popups() -> None:
    """Close active and visible ``Qt.Popup`` widgets and flush non-input events."""
    app = QApplication.instance()
    if app is None:
        return
    for _ in range(8):
        popups: list[QWidget] = []
        active = QApplication.activePopupWidget()
        if active is not None:
            popups.append(active)
        for widget in QApplication.topLevelWidgets():
            try:
                if (
                    widget not in popups
                    and widget.isVisible()
                    and (widget.windowFlags() & Qt.WindowType.WindowType_Mask)
                    == Qt.WindowType.Popup
                ):
                    popups.append(widget)
            except RuntimeError:
                continue
        if not popups:
            break
        for popup in popups:
            try:
                popup.close()
                if popup.isVisible():
                    popup.hide()
            except RuntimeError:
                continue
        app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
    app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)


def defer_if_popup_active(callback: Callable[[], Any]) -> None:
    """Close active popups and defer ``callback`` when a popup is open; else run now."""
    if has_active_popup_widget():
        close_active_popups()
        QTimer.singleShot(0, callback)
        return
    callback()


def normalize_macos_file_filter(file_filter: str) -> str:
    """Append ``POSCAR*`` / ``CONTCAR*`` prefix globs inside parenthesized filter lists."""
    if not file_filter:
        return file_filter

    def _expand_group(match: re.Match[str]) -> str:
        inner = match.group(1)
        tokens = inner.split()
        additions: list[str] = []
        if "POSCAR" in tokens and "POSCAR*" not in tokens:
            additions.append("POSCAR*")
        if "CONTCAR" in tokens and "CONTCAR*" not in tokens:
            additions.append("CONTCAR*")
        if not additions:
            return match.group(0)
        return f"({inner.rstrip()} {' '.join(additions)})"

    return _FILTER_GLOB_GROUP_RE.sub(_expand_group, file_filter)


def run_native_file_dialog(
    dialog_fn: Callable[..., Any],
    parent: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute a Qt static file dialog safely across platforms.

    On macOS, passes ``parent=None`` so Qt opens an ``ApplicationModal`` standalone
    ``NSOpenPanel``/``NSSavePanel`` rather than attaching a ``WindowModal`` sheet onto
    frameless windows or ``MaskDialogBase`` overlays, and normalizes VASP prefix globs.
    """
    global _ACTIVE_NATIVE_DIALOG_DEPTH
    close_active_popups()

    call_args = list(args)
    call_kwargs = dict(kwargs)
    if sys.platform == "darwin":
        dialog_parent = None
        if len(call_args) >= 3 and isinstance(call_args[2], str):
            call_args[2] = normalize_macos_file_filter(call_args[2])
        if len(call_args) >= 4 and isinstance(call_args[3], str):
            call_args[3] = normalize_macos_file_filter(call_args[3])
        if isinstance(call_kwargs.get("filter"), str):
            call_kwargs["filter"] = normalize_macos_file_filter(call_kwargs["filter"])
        if isinstance(call_kwargs.get("selectedFilter"), str):
            call_kwargs["selectedFilter"] = normalize_macos_file_filter(
                call_kwargs["selectedFilter"]
            )
    else:
        dialog_parent = parent.window() if isinstance(parent, QWidget) else parent

    _ACTIVE_NATIVE_DIALOG_DEPTH += 1
    try:
        return dialog_fn(dialog_parent, *call_args, **call_kwargs)
    finally:
        _ACTIVE_NATIVE_DIALOG_DEPTH = max(0, _ACTIVE_NATIVE_DIALOG_DEPTH - 1)


def call_path_dialog(
    self,
    title: str,
    dialog_type: str = "file",
    default_filename: str = "",
    file_filter: str = "",
    selected_filter: str = "",
) -> Any:
    """Invoke a Qt file dialog and persist the chosen directory in config.

    Returns the selected path string, list of paths (for ``selects``), or ``None``.
    """
    base_path = Config.get_path()
    dialog_map = {
        "file": lambda: run_native_file_dialog(
            QFileDialog.getSaveFileName,
            self,
            title,
            str(base_path / default_filename) if default_filename else str(base_path),
            file_filter,
            selected_filter,
        ),
        "select": lambda: run_native_file_dialog(
            QFileDialog.getOpenFileName,
            self,
            title,
            str(base_path),
            file_filter,
        ),
        "selects": lambda: run_native_file_dialog(
            QFileDialog.getOpenFileNames,
            self,
            title,
            str(base_path),
            file_filter,
        ),
        "directory": lambda: run_native_file_dialog(
            QFileDialog.getExistingDirectory,
            self,
            title,
            str(base_path),
        ),
    }

    dialog_func = dialog_map.get(dialog_type)
    if not dialog_func:
        return None

    select_path = dialog_func()

    # Qt returns:
    # - getSaveFileName/getOpenFileName: (str, filter)
    # - getOpenFileNames: (list[str], filter)
    if isinstance(select_path, tuple):
        select_path = select_path[0]

    if isinstance(select_path, list):
        if not select_path:
            return None
        selected = Path(select_path[0])
        last_dir = selected.parent
        Config.set("setting", "last_path", str(last_dir))
        return select_path

    if not select_path:
        return None

    selected = Path(select_path) if isinstance(select_path, str) else  Path(select_path[0])
    last_dir = selected.parent if check_path_type(selected) == "file" else selected
    Config.set("setting", "last_path", str(last_dir))
    return select_path


__all__ = [
    "call_path_dialog",
    "close_active_popups",
    "defer_if_popup_active",
    "has_active_popup_widget",
    "is_native_file_dialog_active",
    "normalize_macos_file_filter",
    "run_native_file_dialog",
]

