#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Regression tests for Wave 6 Track 5 page-switch smoothness optimizations."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import RoundMenu, fontFamilies, setFontFamilies

import NepTrainKit.main as main_module
import NepTrainKit.core.validation.library as library_module
import NepTrainKit.ui.pages.data_manager as data_manager_module
import NepTrainKit.ui.pages.settings as settings_module
import NepTrainKit.ui.pages.show_nep as show_nep_module
from NepTrainKit.config import Config
from NepTrainKit.core.validation import Library, ValidationService
from NepTrainKit.ui.pages.settings import SettingsWidget
from NepTrainKit.ui.pages.show_nep import ShowNepWidget


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    app = QApplication.instance()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    if app is not None:
        app.processEvents()
    return bool(predicate())


def test_main_window_disables_stacked_widget_animation(monkeypatch):
    app = QApplication.instance() or QApplication([])
    # Under macOS offscreen QPA, AppKit NSWindow is unavailable for frameless setup.
    monkeypatch.setattr(main_module.NepTrainKitMainWindow, "updateFrameless", lambda self: self.winId(), raising=False)
    monkeypatch.setattr(
        main_module.NepTrainKitMainWindow,
        "setSystemTitleBarButtonVisible",
        lambda self, visible: None,
        raising=False,
    )
    window = main_module.NepTrainKitMainWindow()
    try:
        assert window.stackedWidget.isAnimationEnabled() is False
    finally:
        window.close()
        app.processEvents()
        window.deleteLater()
        app.processEvents()


def test_settings_show_event_scans_library_usage_off_main_thread(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    lib_root = tmp_path / "lib"
    library = Library(lib_root)
    library.put_bytes(b"nep-smooth-usage-sample" * 64)
    monkeypatch.setenv(library_module.ENV_VAR, str(library.root))

    main_thread_id = threading.get_ident()
    scan_threads: list[int] = []
    scan_started = threading.Event()
    allow_finish = threading.Event()
    original_usage = library.usage

    def slow_usage():
        scan_threads.append(threading.get_ident())
        scan_started.set()
        allow_finish.wait(timeout=5.0)
        return original_usage()

    monkeypatch.setattr(library_module, "get_library", lambda: library)
    monkeypatch.setattr(library, "usage", slow_usage)

    widget = SettingsWidget(None)
    try:
        widget.show()
        # showEvent must return without waiting for library.usage() to complete.
        assert _wait_until(scan_started.is_set, timeout=3.0)
        assert scan_threads and scan_threads[0] != main_thread_id
        assert str(library.root) in widget.library_location_card.contentLabel.text()

        allow_finish.set()
        assert _wait_until(
            lambda: "used" in widget.library_location_card.contentLabel.text(),
            timeout=5.0,
        )
        assert str(library.root) in widget.library_location_card.contentLabel.text()
        assert widget._cached_library_usage is not None
        assert widget._cached_library_usage[0] == library.root

        # Synchronous explicit call remains supported for callers and existing tests.
        scan_threads.clear()
        widget.refresh_library_usage()
        assert scan_threads == [main_thread_id]
        assert "used" in widget.library_location_card.contentLabel.text()
    finally:
        allow_finish.set()
        widget.close()
        app.processEvents()
        widget.deleteLater()
        app.processEvents()


def test_data_manager_skips_redundant_refresh_until_registry_changed(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    service = ValidationService(Library(tmp_path / "dm-lib"))
    monkeypatch.setenv(library_module.ENV_VAR, str(service.library.root))

    page = data_manager_module.DataManagerWidget()
    try:
        with patch.object(page, "_refresh_projects", wraps=page._refresh_projects) as refresh_spy:
            # First show loads projects once.
            page.show()
            app.processEvents()
            assert refresh_spy.call_count == 1
            assert page._projects_dirty is False

            # Switching away and back with no changes skips full DB/tree rebuild.
            page.hide()
            app.processEvents()
            page.show()
            app.processEvents()
            assert refresh_spy.call_count == 1

            # Hidden mutation via registry_changed marks dirty and refreshes on next show.
            page.hide()
            app.processEvents()
            page.registry_changed()
            assert page._projects_dirty is True
            assert refresh_spy.call_count == 1

            page.show()
            app.processEvents()
            assert refresh_spy.call_count == 2
            assert page._projects_dirty is False

            # Visible mutation via registry_changed refreshes immediately.
            page.registry_changed()
            assert refresh_spy.call_count == 3
            assert page._projects_dirty is False
    finally:
        page.close()
        app.processEvents()
        page.deleteLater()
        app.processEvents()


def test_show_nep_skips_redundant_style_and_db_refreshes_on_reentry(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    lib = Library(tmp_path / "show-nep-lib")
    monkeypatch.setenv(library_module.ENV_VAR, str(lib.root))

    had_bg = Config.has_option("widget", "structure_bg_color")
    old_bg = Config.get("widget", "structure_bg_color") if had_bg else None
    had_lat = Config.has_option("widget", "structure_lattice_color")
    old_lat = Config.get("widget", "structure_lattice_color") if had_lat else None

    host = QWidget()
    host.save_menu = RoundMenu(parent=host)
    host.load_menu = RoundMenu(parent=host)
    viewer = ShowNepWidget(host)
    viewer.hide()
    host.show()
    app.processEvents()
    try:
        Config.set("widget", "structure_bg_color", "#FFFFFF")
        Config.set("widget", "structure_lattice_color", "#000000")

        with (
            patch.object(viewer.show_struct_widget, "apply_style_from_config") as apply_style,
            patch.object(viewer, "refresh_validation_chip", wraps=viewer.refresh_validation_chip) as refresh_chip,
            patch.object(viewer, "_update_nep_model_combo", wraps=viewer._update_nep_model_combo) as update_combo,
        ):
            viewer._validation_hash = "0" * 64
            viewer._library_nep_models = {tmp_path / "dummy.txt": "dummy"}

            # First show applies style, validation chip, and combo once.
            viewer.show()
            app.processEvents()
            assert apply_style.call_count == 1
            assert refresh_chip.call_count == 1
            assert update_combo.call_count == 1

            # Second show with unchanged config and DB does not re-trigger GL style or DB refreshes.
            viewer.hide()
            app.processEvents()
            viewer.show()
            app.processEvents()
            assert apply_style.call_count == 1
            assert refresh_chip.call_count == 1
            assert update_combo.call_count == 1

            # Changing structure background color invalidates the style signature cache.
            Config.set("widget", "structure_bg_color", "#102030")
            viewer.hide()
            app.processEvents()
            viewer.show()
            app.processEvents()
            assert apply_style.call_count == 2
            assert refresh_chip.call_count == 1
            assert update_combo.call_count == 1
    finally:
        viewer.close()
        host.close()
        app.processEvents()
        viewer.deleteLater()
        host.deleteLater()
        app.processEvents()
        if had_bg:
            Config.set("widget", "structure_bg_color", old_bg)
        else:
            Config.delete("widget", "structure_bg_color")
        if had_lat:
            Config.set("widget", "structure_lattice_color", old_lat)
        else:
            Config.delete("widget", "structure_lattice_color")


def test_validation_page_reentry_avoids_redundant_refresh_and_double_render(tmp_path):
    app = QApplication.instance() or QApplication([])
    service = ValidationService(Library(tmp_path / "val-lib"))
    host = QWidget()
    host.load_menu = RoundMenu(parent=host)
    host.save_menu = RoundMenu(parent=host)
    page = data_manager_module.ValidationPage(host, service=service)
    page.hide()
    host.show()
    app.processEvents()
    workspace = page.library_widget
    try:
        with (
            patch.object(workspace, "refresh", wraps=workspace.refresh) as refresh_spy,
            patch.object(workspace, "_render_workspace", wraps=workspace._render_workspace) as render_spy,
        ):
            page.show()
            app.processEvents()
            assert refresh_spy.call_count == 1
            # _load_scorecard should render the workspace once, not twice.
            assert render_spy.call_count == 1

            # Second entry without library change does not re-refresh or re-render.
            page.hide()
            app.processEvents()
            page.show()
            app.processEvents()
            assert refresh_spy.call_count == 1
            assert render_spy.call_count == 1

            # Calling _sync_toolbar_actions again while visible does not remove/re-add actions.
            with (
                patch.object(host.load_menu, "addAction", wraps=host.load_menu.addAction) as add_load,
                patch.object(host.save_menu, "addAction", wraps=host.save_menu.addAction) as add_save,
            ):
                page._sync_toolbar_actions()
                add_load.assert_not_called()
                add_save.assert_not_called()
    finally:
        page.close()
        host.close()
        app.processEvents()
        page.deleteLater()
        host.deleteLater()
        app.processEvents()


def test_platform_font_families_prefer_native_macos_fonts(monkeypatch):
    darwin_fonts = main_module._platform_fallback_fonts("darwin")
    assert darwin_fonts[0] == "PingFang SC"
    assert darwin_fonts[1] == "Helvetica Neue"
    assert "Segoe UI" not in darwin_fonts

    windows_fonts = main_module._platform_fallback_fonts("win32")
    assert windows_fonts[0] == "Segoe UI"
    assert windows_fonts[1] == "Microsoft YaHei UI"

    app = QApplication.instance() or QApplication([])
    old_font, old_families = app.font(), fontFamilies()
    monkeypatch.setattr(main_module.sys, "platform", "darwin")
    monkeypatch.setattr(main_module, "setThemeColor", lambda color, save: None)
    monkeypatch.setattr(main_module, "set_light_theme", lambda _app: None)
    monkeypatch.setattr(main_module, "install_translator", lambda _app: None)
    monkeypatch.setattr(main_module, "_set_macos_dock_icon", lambda *_args: None)
    monkeypatch.setattr(app, "setStyleSheet", lambda *_args: None)
    fake_available = ["Arial", "Microsoft YaHei UI", "Helvetica Neue", "PingFang SC"]
    monkeypatch.setattr(main_module.QFontDatabase, "families", staticmethod(lambda: fake_available))
    try:
        main_module.configure_app(app)
        families = app.font().families()
        assert families[0] != "Segoe UI"
        assert "Segoe UI" not in families
        assert families.index("PingFang SC") < families.index("Helvetica Neue")
        assert families.index("Helvetica Neue") < families.index("Arial")
        assert fontFamilies() == families
    finally:
        app.setFont(old_font)
        setFontFamilies(old_families, save=False)
