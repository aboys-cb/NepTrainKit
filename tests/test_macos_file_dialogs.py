from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QPaintEvent, QResizeEvent, QShowEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget
from qfluentwidgets import Action, RoundMenu

from NepTrainKit.config import Config
from NepTrainKit.ui.dialogs import (
    call_path_dialog,
    close_active_popups,
    defer_if_popup_active,
    has_active_popup_widget,
    is_native_file_dialog_active,
    normalize_macos_file_filter,
    run_native_file_dialog,
)
from NepTrainKit.ui.pages.makedata import (
    MAKE_DATA_STRUCTURE_FILE_FILTER,
    MakeDataWidget,
    is_make_data_structure_path,
)


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_normalize_macos_file_filter_expands_poscar_and_contcar_globs():
    expanded = normalize_macos_file_filter(MAKE_DATA_STRUCTURE_FILE_FILTER)
    assert (
        expanded
        == "Structure files (*.xyz *.extxyz *.vasp *.cif POSCAR CONTCAR POSCAR* CONTCAR*);;All files (*)"
    )
    # Idempotent when prefix globs already exist.
    assert normalize_macos_file_filter(expanded) == expanded

    # Preserves non-parenthesized text and unrelated globs untouched.
    non_paren = "VASP POSCAR and CONTCAR files (*.vasp);;CSV (*.csv);;All files (*)"
    assert normalize_macos_file_filter(non_paren) == non_paren
    assert normalize_macos_file_filter("") == ""

    # Handles sections containing only one of POSCAR / CONTCAR.
    single = "Initial (POSCAR);;Final (CONTCAR);;Other (MYPOSCAR)"
    assert (
        normalize_macos_file_filter(single)
        == "Initial (POSCAR POSCAR*);;Final (CONTCAR CONTCAR*);;Other (MYPOSCAR)"
    )


def test_run_native_file_dialog_on_darwin_uses_none_parent_tracks_depth_closes_popups_and_normalizes(
    monkeypatch,
):
    app = _ensure_app()
    monkeypatch.setattr(sys, "platform", "darwin")

    host = QWidget()
    child = QWidget(host)
    popup = QWidget(None, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
    popup.resize(80, 60)
    popup.show()
    app.processEvents()

    assert has_active_popup_widget() is True
    assert is_native_file_dialog_active() is False

    observed: dict[str, object] = {}

    def fake_dialog(parent, caption, directory, file_filter):
        observed["parent"] = parent
        observed["caption"] = caption
        observed["directory"] = directory
        observed["file_filter"] = file_filter
        observed["active_during"] = is_native_file_dialog_active()
        observed["popup_visible_during"] = popup.isVisible()
        observed["has_popup_during"] = has_active_popup_widget()
        return ("/tmp/POSCAR_1", file_filter)

    try:
        result = run_native_file_dialog(
            fake_dialog,
            child,
            "Choose structure",
            "/tmp",
            MAKE_DATA_STRUCTURE_FILE_FILTER,
        )
        assert result[0] == "/tmp/POSCAR_1"
        assert observed["parent"] is None
        assert observed["active_during"] is True
        assert observed["popup_visible_during"] is False
        assert observed["has_popup_during"] is False
        assert "POSCAR*" in str(observed["file_filter"])
        assert "CONTCAR*" in str(observed["file_filter"])
        assert is_native_file_dialog_active() is False

        # Exception safety: depth resets to 0 even if dialog_fn raises.
        def failing_dialog(_parent, *_args):
            assert is_native_file_dialog_active() is True
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            run_native_file_dialog(failing_dialog, child, "Title", "/tmp")
        assert is_native_file_dialog_active() is False
    finally:
        popup.close()
        popup.deleteLater()
        host.close()
        host.deleteLater()
        app.processEvents()


def test_call_path_dialog_on_darwin_delegates_through_run_native_file_dialog(
    tmp_path, monkeypatch
):
    app = _ensure_app()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(Config, "get_path", classmethod(lambda cls: tmp_path))
    saved_last_path: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        Config,
        "set",
        classmethod(lambda cls, section, option, value: saved_last_path.append((section, option, value))),
    )

    host = QWidget()
    child = QWidget(host)
    chosen = tmp_path / "POSCAR_relax"
    chosen.write_text("dummy", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_open_names(parent, title, directory, file_filter):
        captured["parent"] = parent
        captured["title"] = title
        captured["directory"] = directory
        captured["file_filter"] = file_filter
        captured["active"] = is_native_file_dialog_active()
        return ([str(chosen)], file_filter)

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", fake_open_names)
    try:
        paths = call_path_dialog(
            child,
            "Choose structures",
            "selects",
            file_filter=MAKE_DATA_STRUCTURE_FILE_FILTER,
        )
        assert paths == [str(chosen)]
        assert captured["parent"] is None
        assert captured["active"] is True
        assert "POSCAR*" in str(captured["file_filter"])
        assert "CONTCAR*" in str(captured["file_filter"])
        assert is_native_file_dialog_active() is False
        assert saved_last_path == [("setting", "last_path", str(tmp_path))]
    finally:
        host.close()
        host.deleteLater()
        app.processEvents()


def test_run_native_file_dialog_on_non_darwin_passes_window_parent_without_filter_mutation(
    monkeypatch,
):
    app = _ensure_app()
    monkeypatch.setattr(sys, "platform", "linux")

    top_window = QWidget()
    child = QWidget(top_window)
    captured: dict[str, object] = {}

    def fake_dialog(parent, caption, directory, file_filter):
        captured["parent"] = parent
        captured["file_filter"] = file_filter
        return ("/tmp/train.xyz", file_filter)

    try:
        result = run_native_file_dialog(
            fake_dialog,
            child,
            "Open",
            "/tmp",
            MAKE_DATA_STRUCTURE_FILE_FILTER,
        )
        assert result[0] == "/tmp/train.xyz"
        assert captured["parent"] is top_window
        assert captured["file_filter"] == MAKE_DATA_STRUCTURE_FILE_FILTER

        sentinel = object()
        run_native_file_dialog(fake_dialog, sentinel, "Open", "/tmp", "All (*)")
        assert captured["parent"] is sentinel
    finally:
        top_window.close()
        top_window.deleteLater()
        app.processEvents()


def test_defer_if_popup_active_runs_sync_without_popup_and_defers_with_popup():
    app = _ensure_app()
    close_active_popups()
    assert has_active_popup_widget() is False

    # 1. No active popup -> synchronous execution.
    calls: list[str] = []
    defer_if_popup_active(lambda: calls.append("sync"))
    assert calls == ["sync"]

    # 2. Visible Qt.Popup (e.g. RoundMenu) -> closed immediately and deferred to next event-loop tick.
    owner = QWidget()
    menu = RoundMenu(parent=owner)
    menu.addAction(Action("Dummy", menu))
    menu.exec(QPoint(10, 10), ani=False)
    app.processEvents()

    assert menu.isVisible() is True
    assert has_active_popup_widget() is True

    deferred_calls: list[bool] = []
    try:
        defer_if_popup_active(lambda: deferred_calls.append(has_active_popup_widget()))
        assert menu.isVisible() is False
        assert has_active_popup_widget() is False
        assert deferred_calls == []

        app.processEvents()
        assert deferred_calls == [False]
    finally:
        menu.close()
        menu.deleteLater()
        owner.close()
        owner.deleteLater()
        app.processEvents()


def test_make_data_structure_path_accepts_poscar_contcar_prefixes_and_rejects_outcar():
    accepted = (
        "seed.xyz",
        "seed.extxyz",
        "seed.vasp",
        "seed.cif",
        "POSCAR",
        "CONTCAR",
        "POSCAR_1",
        "POSCAR-relax",
        "CONTCAR_01",
        "poscar_fe",
        "contcar-relaxed",
        Path("/tmp/dir/POSCAR_2"),
    )
    assert all(is_make_data_structure_path(p) for p in accepted)
    assert not is_make_data_structure_path("OUTCAR")
    assert not is_make_data_structure_path("OUTCAR_1")
    assert not is_make_data_structure_path("README.md")
    assert (
        MAKE_DATA_STRUCTURE_FILE_FILTER
        == "Structure files (*.xyz *.extxyz *.vasp *.cif POSCAR CONTCAR);;All files (*)"
    )


def test_main_window_paint_event_guards_macos_titlebar_updates(monkeypatch):
    import NepTrainKit.main as main_module
    from NepTrainKit.core.message import MessageManager as CoreMessageManager

    app = _ensure_app()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        main_module.NepTrainKitMainWindow,
        "updateFrameless",
        lambda self: self.winId(),
        raising=False,
    )
    monkeypatch.setattr(
        main_module.NepTrainKitMainWindow,
        "setSystemTitleBarButtonVisible",
        lambda self, visible: None,
        raising=False,
    )

    class _FakeNSWindow:
        def __init__(self, mask: int) -> None:
            self._mask = mask

        def styleMask(self) -> int:
            return self._mask

    prev_msg_instance = main_module.MessageManager._instance
    window = main_module.NepTrainKitMainWindow()
    titlebar_calls: list[int] = []
    fake_ns = _FakeNSWindow(main_module._NS_FULL_SIZE_CONTENT_VIEW_MASK)
    setattr(window, "_MacFramelessWindowBase__nsWindow", fake_ns)
    monkeypatch.setattr(
        window,
        "_updateSystemTitleBar",
        lambda: titlebar_calls.append(1),
        raising=False,
    )

    def _paint() -> None:
        window.paintEvent(QPaintEvent(QRect(0, 0, 100, 100)))

    try:
        # 1. While native file dialog is active -> skip _updateSystemTitleBar() and preserve dirty flag.
        def _paint_inside_dialog(_parent, *_args):
            assert is_native_file_dialog_active() is True
            _paint()
            return ("", "")

        run_native_file_dialog(_paint_inside_dialog, window, "Open", "")
        assert len(titlebar_calls) == 0

        # 2. While a Qt.Popup widget is visible -> skip _updateSystemTitleBar().
        popup = QWidget(None, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        popup.resize(40, 40)
        popup.show()
        app.processEvents()
        try:
            _paint()
            assert len(titlebar_calls) == 0
        finally:
            popup.close()
            popup.deleteLater()
            app.processEvents()

        # 3. While an active modal widget exists -> skip _updateSystemTitleBar().
        modal_sentinel = QWidget()
        try:
            with monkeypatch.context() as m:
                m.setattr(
                    QApplication,
                    "activeModalWidget",
                    staticmethod(lambda: modal_sentinel),
                )
                _paint()
                assert len(titlebar_calls) == 0
        finally:
            modal_sentinel.close()
            modal_sentinel.deleteLater()

        # 4. Normal paint after dirty state runs _updateSystemTitleBar() once, not on every paint.
        _paint()
        _paint()
        _paint()
        assert len(titlebar_calls) == 1

        # 5. Invalidation via showEvent, resizeEvent, changeEvent triggers at most one update each.
        window.showEvent(QShowEvent())
        _paint()
        _paint()
        assert len(titlebar_calls) == 2

        window.resizeEvent(QResizeEvent(QSize(900, 600), QSize(800, 600)))
        _paint()
        _paint()
        assert len(titlebar_calls) == 3

        window.changeEvent(QEvent(QEvent.Type.ActivationChange))
        _paint()
        _paint()
        assert len(titlebar_calls) == 4

        # 6. If NSFullSizeContentViewWindowMask was cleared externally, next paint restores it once.
        fake_ns._mask = 0
        _paint()
        assert len(titlebar_calls) == 5
        fake_ns._mask = main_module._NS_FULL_SIZE_CONTENT_VIEW_MASK
        _paint()
        assert len(titlebar_calls) == 5

        # 7. On non-darwin platforms, paintEvent delegates to super().paintEvent unchanged.
        super_calls: list[int] = []
        with monkeypatch.context() as m:
            m.setattr(sys, "platform", "linux")
            m.setattr(
                main_module.FluentWindow,
                "paintEvent",
                lambda self, ev: super_calls.append(1),
            )
            _paint()
            assert super_calls == [1]
    finally:
        window.close()
        app.processEvents()
        window.deleteLater()
        app.processEvents()
        main_module.MessageManager._instance = prev_msg_instance
        if prev_msg_instance is None:
            CoreMessageManager.reset_sink()


def test_diagnostic_editor_and_makedata_library_use_run_native_file_dialog_and_honor_patches(
    tmp_path, monkeypatch
):
    from NepTrainKit.core.workflow_library import WorkflowLibrary
    from NepTrainKit.ui.widgets import diagnostic_editor as diag_module

    app = _ensure_app()
    monkeypatch.setattr(sys, "platform", "darwin")

    # DiagnosticEditor.load_file normalizes POSCAR/CONTCAR and passes parent=None on darwin
    # while still respecting monkeypatching diagnostic_editor.QFileDialog.getOpenFileName.
    diag_seen: dict[str, object] = {}

    def fake_diag_open(parent, caption, directory, file_filter):
        diag_seen["parent"] = parent
        diag_seen["file_filter"] = file_filter
        diag_seen["active"] = is_native_file_dialog_active()
        return ("", "")

    monkeypatch.setattr(diag_module.QFileDialog, "getOpenFileName", fake_diag_open)
    editor = diag_module.DiagnosticEditor()
    try:
        editor.load_file()
        assert diag_seen["parent"] is None
        assert diag_seen["active"] is True
        assert "POSCAR*" in str(diag_seen["file_filter"])
        assert "CONTCAR*" in str(diag_seen["file_filter"])
        assert is_native_file_dialog_active() is False
    finally:
        editor.close()
        editor.deleteLater()

    # MakeDataWidget.import_library_workflow routes through run_native_file_dialog.
    wf_seen: dict[str, object] = {}

    def fake_wf_open(parent, caption, directory, file_filter):
        wf_seen["parent"] = parent
        wf_seen["active"] = is_native_file_dialog_active()
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getOpenFileName", fake_wf_open)
    page = MakeDataWidget(workflow_library=WorkflowLibrary(tmp_path))
    try:
        page.import_library_workflow("workflow")
        assert wf_seen["parent"] is None
        assert wf_seen["active"] is True
        assert is_native_file_dialog_active() is False
    finally:
        page.close()
        page.deleteLater()
        app.processEvents()
