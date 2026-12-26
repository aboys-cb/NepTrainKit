#!/usr/bin/env python 
# -*- coding: utf-8 -*-
"""Application entry point for the NepTrainKit desktop client."""

import os
import sys
import tempfile

if sys.platform == "darwin":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

from NepTrainKit.runtime_package import (
    run_native_health_command,
    run_runtime_health_command,
)

_runtime_health_exit = run_runtime_health_command()
if _runtime_health_exit is not None:
    raise SystemExit(_runtime_health_exit)
_native_health_exit = run_native_health_command()
if _native_health_exit is not None:
    raise SystemExit(_native_health_exit)

from NepTrainKit.startup import load_config_class

Config = load_config_class()

import traceback
from collections.abc import Mapping
from copy import copy
from pathlib import Path
import warnings

from PySide6.QtCore import QEvent, Qt, QFile, QTimer
from PySide6.QtGui import QIcon, QFontDatabase, QPainter, QPalette, QColor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    setTheme,
    setThemeColor,
    setFontFamilies,
    Theme,
    FluentWindow,
    NavigationItemPosition,
    SplitToolButton,
    RoundMenu,
    FluentIcon,
    InfoBadge,
    InfoBadgePosition,
    MessageBox,
)
from loguru import logger

from NepTrainKit import _try_import_src_rc

_try_import_src_rc()

from NepTrainKit.core.audit import build_training_set_audit
from NepTrainKit.core.audit.engine import complete_structure_evidence
from NepTrainKit.core.io.importers import ase_atoms_to_structure
from NepTrainKit.core.magnetism import structure_to_ase
from NepTrainKit.core.structure import Structure
from NepTrainKit.ui.canvas.gl_probe import apply_startup_opengl_preference
from NepTrainKit.ui.dialogs import has_active_popup_widget, is_native_file_dialog_active
from NepTrainKit.ui.pages import *
from NepTrainKit.ui.pages.show_nep import StatusPillStrip
from NepTrainKit.ui.messages import MessageManager
from NepTrainKit.ui.threads import ThreadShutdownGuard, run_in_thread
from NepTrainKit.ui.widgets.fluent_overlays import ensure_fluent_tooltips
from NepTrainKit.ui.widgets.style_lifetime import keep_created_styles_alive
from NepTrainKit.ui.widgets.training_set_audit_window import (
    TrainingSetAuditHost,
    TrainingSetAuditWindow,
)
from NepTrainKit.ui.update import AutoUpdateNotifier, get_pending_update_version
from NepTrainKit.utils import timeit
from NepTrainKit.ui.updater import unzip
from NepTrainKit.paths import as_path
from NepTrainKit.i18n import install_translator
from NepTrainKit import palette as colors

warnings.filterwarnings("ignore")

APP_ICON_RESOURCE = ':/images/src/images/logo.png'


def _application_icon() -> QIcon:
    """Return the shared application icon."""
    return QIcon(APP_ICON_RESOURCE)


def _set_macos_dock_icon(app: QApplication, icon: QIcon) -> None:
    """Set the macOS Dock icon when running from Python instead of an app bundle."""
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSImage  # type: ignore

        icon_path = Path(tempfile.gettempdir()) / "NepTrainKit-dock-icon.png"
        pixmap = icon.pixmap(512, 512)
        if pixmap.isNull() or not pixmap.save(str(icon_path), "PNG"):
            return
        image = NSImage.alloc().initWithContentsOfFile_(str(icon_path))
        if image is not None:
            NSApplication.sharedApplication().setApplicationIconImage_(image)
    except Exception:
        logger.debug("Failed to set macOS Dock icon:\n{}", traceback.format_exc())




def _register_gui_integrations() -> None:
    """Register Qt-backed callbacks with the headless core package."""
    from NepTrainKit.core.io.registry import set_dump_import_prompt_handler
    from NepTrainKit.ui.widgets.dump_import_dialog import DumpImportDialog

    set_dump_import_prompt_handler(DumpImportDialog.ask_on_gui_thread)


_NS_FULL_SIZE_CONTENT_VIEW_MASK = 1 << 15


class NepTrainKitMainWindow(FluentWindow):
    """Main application window providing navigation between NepTrainKit pages."""

    def __init__(self) -> None:
        self._macos_titlebar_dirty = True
        super().__init__()
        self._macos_titlebar_dirty = True
        self._thread_shutdown = ThreadShutdownGuard(self)
        self.setMicaEffectEnabled(False)
        self._update_badge = None
        self.init_ui()

    @staticmethod
    def _should_skip_macos_titlebar_update() -> bool:
        """Return True when mutating NSWindow styleMask could disrupt active dialogs/popups."""
        if is_native_file_dialog_active() or has_active_popup_widget():
            return True
        app = QApplication.instance()
        return app is not None and QApplication.activeModalWidget() is not None

    def _macos_titlebar_style_applied(self) -> bool:
        """Return True when the native NSWindow already has full-size content view applied."""
        ns_window = getattr(self, "_MacFramelessWindowBase__nsWindow", None)
        if ns_window is None:
            return True
        try:
            mask_flag = _NS_FULL_SIZE_CONTENT_VIEW_MASK
            try:
                import Cocoa  # type: ignore

                mask_flag = int(Cocoa.NSFullSizeContentViewWindowMask)
            except Exception:
                pass
            return bool(int(ns_window.styleMask()) & mask_flag)
        except Exception:
            return True

    def showEvent(self, event) -> None:
        if sys.platform == "darwin":
            self._macos_titlebar_dirty = True
        super().showEvent(event)

    def changeEvent(self, event) -> None:
        if sys.platform == "darwin":
            self._macos_titlebar_dirty = True
            if (
                event.type() in (QEvent.Type.WindowStateChange, QEvent.Type.Resize)
                and self._should_skip_macos_titlebar_update()
            ):
                QWidget.changeEvent(self, event)
                return
        super().changeEvent(event)

    def resizeEvent(self, event) -> None:
        if sys.platform == "darwin":
            self._macos_titlebar_dirty = True
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:
        if sys.platform != "darwin":
            super().paintEvent(event)
            return
        QWidget.paintEvent(self, event)
        bg = getattr(self, "backgroundColor", None)
        if bg is not None and isinstance(self, QWidget):
            painter = QPainter(self)
            if painter.isActive():
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(bg)
                painter.drawRect(self.rect())
                painter.end()
        if self._should_skip_macos_titlebar_update():
            return
        needs_update = (
            getattr(self, "_macos_titlebar_dirty", True)
            or not self._macos_titlebar_style_applied()
        )
        if needs_update:
            update_titlebar = getattr(self, "_updateSystemTitleBar", None)
            if callable(update_titlebar):
                update_titlebar()
            self._macos_titlebar_dirty = False

    @timeit
    def init_ui(self) -> None:
        """Initialise interface elements and navigation."""
        _try_import_src_rc()
        _register_gui_integrations()
        MessageManager._createInstance(self)
        self.stackedWidget.setAnimationEnabled(False)
        self.init_menu()
        self.init_widget()
        self.init_navigation()
        self.init_status_bar()
        self.initWindow()
        self.stackedWidget.currentChanged.connect(self._refresh_page_actions)
        self.stackedWidget.currentChanged.connect(self._audit_on_page_entry)
        self.stackedWidget.currentChanged.connect(self._refresh_app_status_bar)
        for page in (self.show_nep_interface, self.data_manager_interface, self.validation_page.library_widget):
            page.statusSummaryChanged.connect(self._refresh_app_status_bar)
        self._refresh_page_actions()
        self._refresh_app_status_bar()

    def init_menu(self) -> None:
        """Create the toolbar housing common open/save actions."""
        self.menu_widget = QWidget(self)
        self.menu_widget.setObjectName("titleBarActionCapsule")
        self.menu_gridLayout = QGridLayout(self.menu_widget)
        self.menu_gridLayout.setContentsMargins(4, 2, 4, 2)
        self.menu_gridLayout.setHorizontalSpacing(4)
        self.menu_gridLayout.setVerticalSpacing(0)

        self.open_dir_button = SplitToolButton(QIcon(':/images/src/images/open.svg'), self.menu_widget)
        self.open_dir_button.setAccessibleName(self.tr("Open"))
        self.open_dir_button.clicked.connect(self.open_file_dialog)
        self.load_menu = RoundMenu(parent=self)
        self.open_dir_button.setFlyout(self.load_menu)

        self.save_dir_button = SplitToolButton(QIcon(':/images/src/images/save.svg'), self.menu_widget)
        self.save_dir_button.setAccessibleName(self.tr("Save"))
        self.save_dir_button.clicked.connect(self.export_file_dialog)

        self.save_menu = RoundMenu(parent=self)
        self.save_dir_button.setFlyout(self.save_menu)

        self.menu_gridLayout.addWidget(self.open_dir_button, 0, 0)
        self.menu_gridLayout.addWidget(self.save_dir_button, 0, 1)
        self.titleBar.hBoxLayout.insertWidget(
            2,
            self.menu_widget,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )

    def init_navigation(self) -> None:
        """Register the navigation items and default pages."""
        self.navigationInterface.setReturnButtonVisible(False)
        self.navigationInterface.setExpandWidth(210)
        self.navigationInterface.addSeparator()

        show_nep_title = self.tr('NEP Dataset Display')
        audit_title = self.tr('Training Set Audit')
        make_data_title = self.tr('Make Dataset')
        validation_title = self.tr('Model validation')
        projects_title = self.tr('Potential Library')
        settings_title = self.tr('Settings')

        self._page_titles = {
            self.show_nep_interface: show_nep_title,
            self.training_set_audit_host: audit_title,
            self.make_data_workspace: make_data_title,
            self.validation_page: validation_title,
            self.data_manager_interface: projects_title,
            self.setting_interface: settings_title,
        }

        self.addSubInterface(
            self.show_nep_interface,
            QIcon(':/images/src/images/show_nep.svg'),
            show_nep_title,
        )
        self.addSubInterface(
            self.training_set_audit_host,
            QIcon(':/images/src/images/summary.svg'),
            audit_title,
        )
        self.addSubInterface(
            self.make_data_workspace,
            QIcon(':/images/src/images/make.svg'),
            make_data_title,
        )
        self.addSubInterface(
            self.validation_page,
            QIcon(":/images/src/images/validation.svg"),
            validation_title,
        )
        self.addSubInterface(
            self.data_manager_interface,
            QIcon(':/images/src/images/dataset.svg'),
            projects_title,
        )
        self.addSubInterface(
            self.setting_interface,
            FluentIcon.SETTING,
            settings_title,
            NavigationItemPosition.BOTTOM,
        )
        self.navigationInterface.activateWindow()

    def init_status_bar(self) -> None:
        """Mount a unified application-wide bottom status bar below ``stackedWidget``."""
        self.app_status_bar = QFrame(self)
        self.app_status_bar.setObjectName("nepMainWindowStatusBar")
        self.app_status_bar.setFixedHeight(40)
        self.app_status_bar.setStyleSheet(
            f"QFrame#nepMainWindowStatusBar {{"
            f"background-color: {colors.SURFACE};"
            f"border-top: 1px solid {colors.BORDER};"
            f"}}"
        )
        status_outer_layout = QHBoxLayout(self.app_status_bar)
        status_outer_layout.setContentsMargins(0, 0, 0, 0)
        status_outer_layout.setSpacing(0)

        self.app_status_stack = QStackedWidget(self.app_status_bar)
        self.app_status_stack.setObjectName("nepMainWindowStatusStack")
        self.app_status_stack.setStyleSheet(
            "QStackedWidget#nepMainWindowStatusStack { background-color: transparent; border: none; }"
        )
        status_outer_layout.addWidget(self.app_status_stack, 1)

        docked_show_nep_bar = self.show_nep_interface.detach_status_bar()
        self.app_status_stack.addWidget(docked_show_nep_bar)

        self._app_summary_bar = QWidget(self.app_status_bar)
        self._app_summary_bar.setObjectName("nepMainWindowSummaryBar")
        summary_layout = QHBoxLayout(self._app_summary_bar)
        summary_layout.setContentsMargins(16, 4, 16, 4)
        summary_layout.setSpacing(10)

        self.app_status_context_label = CaptionLabel(self._app_summary_bar)
        self.app_status_context_label.setStyleSheet(
            f"color: {colors.TEXT_PRIMARY}; font-weight: 600;"
        )
        self.app_status_context_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

        self._app_status_sep = QFrame(self._app_summary_bar)
        self._app_status_sep.setFrameShape(QFrame.Shape.NoFrame)
        self._app_status_sep.setFixedSize(1, 18)
        self._app_status_sep.setStyleSheet(
            f"background-color: {colors.BORDER}; border: none;"
        )

        self.app_status_pills_strip = StatusPillStrip(self._app_summary_bar, spacing=6)
        self.app_status_metrics_label = BodyLabel(self._app_summary_bar)
        self.app_status_metrics_label.setFixedHeight(28)
        self.app_status_metrics_label.setTextFormat(Qt.TextFormat.RichText)
        self.app_status_metrics_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )
        self.app_status_metrics_label.setStyleSheet(
            f"color: {colors.TEXT_SECONDARY}; font-size: 12px;"
        )
        self.app_status_metrics_label.hide()

        self.app_status_detail_label = CaptionLabel(self._app_summary_bar)
        self.app_status_detail_label.setStyleSheet(
            f"color: {colors.TEXT_SECONDARY};"
        )
        self.app_status_detail_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

        summary_layout.addWidget(self.app_status_context_label, 0)
        summary_layout.addWidget(self._app_status_sep, 0)
        summary_layout.addWidget(self.app_status_pills_strip, 0)
        summary_layout.addStretch(1)
        summary_layout.addWidget(self.app_status_detail_label, 0)
        self.app_status_stack.addWidget(self._app_summary_bar)

        # Keep FluentWindow's navigation rail and title-bar top margin intact while
        # stacking the shared status bar cleanly beneath ``stackedWidget``.
        self.widgetLayout.removeWidget(self.stackedWidget)
        self._content_vbox = QVBoxLayout()
        self._content_vbox.setContentsMargins(0, 0, 0, 0)
        self._content_vbox.setSpacing(0)
        self._content_vbox.addWidget(self.stackedWidget, 1)
        self._content_vbox.addWidget(self.app_status_bar, 0)
        self.widgetLayout.addLayout(self._content_vbox, 1)

        self._watched_make_data_editors: set[int] = set()
        self._last_make_data_status_sig: tuple[object, ...] | None = None
        self._make_data_status_timer = QTimer(self)
        self._make_data_status_timer.setInterval(500)
        self._make_data_status_timer.timeout.connect(self._poll_make_data_status)

        make_stack = getattr(self.make_data_workspace, "stack", None)
        if make_stack is not None and hasattr(make_stack, "currentChanged"):
            make_stack.currentChanged.connect(self._on_make_data_tab_changed)
        self._watch_make_data_editor(
            getattr(self.make_data_workspace, "primary_editor", None)
        )

    @staticmethod
    def _format_status_pills(
        parts: list[str],
        styles: tuple[tuple[str, str], ...],
    ) -> str:
        """Render rich-text status pills matching ShowNepWidget's counter badges."""
        styled = [
            f"<span style='background-color:{bg}; color:{fg}; "
            f"font-weight:600; padding:2px 8px; border-radius:5px;'>{part}</span>"
            for part, (fg, bg) in zip(parts, styles)
        ]
        return " &nbsp;".join(styled)

    def _set_app_status_pills(
        self,
        pill_items: list[tuple[str, str, str, str]],
        *,
        fallback_text: str,
        tooltip: str,
    ) -> None:
        """Update both the visible QSS pill strip and compatibility metrics label."""
        if pill_items:
            parts = [item[0] for item in pill_items]
            styles = tuple((item[1], item[2]) for item in pill_items)
            self.app_status_metrics_label.setText(
                self._format_status_pills(parts, styles)
            )
        else:
            self.app_status_metrics_label.setText(fallback_text)
        self.app_status_metrics_label.setToolTip(tooltip)
        pills_strip = getattr(self, "app_status_pills_strip", None)
        if pills_strip is not None:
            pills_strip.set_pills(pill_items)
            pills_strip.setToolTip(tooltip)

    def _watch_make_data_editor(self, editor) -> None:
        """Connect lightweight change signals for a Make Dataset tab editor once."""
        if editor is None:
            return
        watched = getattr(self, "_watched_make_data_editors", None)
        if watched is None:
            watched = set()
            self._watched_make_data_editors = watched
        editor_id = id(editor)
        if editor_id in watched:
            return
        watched.add(editor_id)
        card_area = getattr(editor, "workspace_card_widget", None)
        workflow_sig = getattr(card_area, "workflowChanged", None)
        if workflow_sig is not None and hasattr(workflow_sig, "connect"):
            workflow_sig.connect(self._refresh_app_status_bar)
        undo_stack = getattr(editor, "undo_stack", None)
        index_sig = getattr(undo_stack, "indexChanged", None)
        if index_sig is not None and hasattr(index_sig, "connect"):
            index_sig.connect(self._refresh_app_status_bar)

    def _on_make_data_tab_changed(self, *_args) -> None:
        """Watch newly activated Make Dataset tabs and sync the status bar."""
        workspace = getattr(self, "make_data_workspace", None)
        stack = getattr(workspace, "stack", None)
        editor = (
            stack.currentWidget()
            if stack is not None and callable(getattr(stack, "currentWidget", None))
            else getattr(workspace, "primary_editor", None)
        )
        self._watch_make_data_editor(editor)
        self._refresh_app_status_bar()

    def _make_dataset_summary_snapshot(self) -> tuple[str, int, int, int]:
        """Return ``(tab_title, seed_count, card_count, output_count)`` for Make Dataset."""
        workspace = getattr(self, "make_data_workspace", None)
        editor = None
        tab_title = ""
        if workspace is not None:
            stack = getattr(workspace, "stack", None)
            if stack is not None and callable(getattr(stack, "currentWidget", None)):
                editor = stack.currentWidget()
            if editor is None:
                editor = getattr(workspace, "primary_editor", None)
            tabs = getattr(workspace, "tabs", None)
            if tabs is not None:
                items = getattr(tabs, "items", None)
                current_idx = (
                    tabs.currentIndex()
                    if callable(getattr(tabs, "currentIndex", None))
                    else -1
                )
                if isinstance(items, (list, tuple)) and 0 <= current_idx < len(items):
                    current_item = items[current_idx]
                    if callable(getattr(current_item, "text", None)):
                        tab_title = str(current_item.text() or "").strip()
        if editor is None:
            editor = getattr(self, "make_data_interface", None)
        if editor is None:
            return tab_title, 0, 0, 0
        self._watch_make_data_editor(editor)
        dataset = getattr(editor, "dataset", None)
        seed_count = len(dataset) if dataset is not None else 0
        card_widget = getattr(editor, "workspace_card_widget", None)
        cards = getattr(card_widget, "cards", None) or []
        card_count = len(cards)
        output_count = 0
        cards_for_export = getattr(editor, "_cards_for_export", None)
        if callable(cards_for_export):
            try:
                output_cards = cards_for_export(False)
            except Exception:
                output_cards = []
            for card in output_cards:
                output_count += len(getattr(card, "result_dataset", None) or ())
        else:
            for card in reversed(cards):
                if getattr(card, "check_state", True):
                    res = getattr(card, "result_dataset", None) or ()
                    if res:
                        output_count = len(res)
                        break
        return tab_title, int(seed_count), int(card_count), int(output_count)

    def _poll_make_data_status(self) -> None:
        """Refresh Make Dataset status only when counts or active tab change."""
        if getattr(self, "stackedWidget", None) is None:
            return
        if self.stackedWidget.currentWidget() is not getattr(self, "make_data_workspace", None):
            timer = getattr(self, "_make_data_status_timer", None)
            if timer is not None:
                timer.stop()
            return
        sig = self._make_dataset_summary_snapshot()
        if sig != getattr(self, "_last_make_data_status_sig", None):
            self._refresh_app_status_bar()

    def _refresh_app_status_bar(self, *_args) -> None:
        """Sync the application-wide bottom status bar with the active page and dataset."""
        if getattr(self, "app_status_bar", None) is None:
            return
        if getattr(self, "app_status_stack", None) is None:
            return
        stacked = getattr(self, "stackedWidget", None)
        current = stacked.currentWidget() if stacked is not None else None
        show_nep = getattr(self, "show_nep_interface", None)
        make_ws = getattr(self, "make_data_workspace", None)

        timer = getattr(self, "_make_data_status_timer", None)
        if timer is not None:
            if current is make_ws and make_ws is not None:
                if not timer.isActive():
                    timer.start()
            elif timer.isActive():
                timer.stop()

        if current is show_nep and show_nep is not None and hasattr(show_nep, "status_bar"):
            self.app_status_stack.setCurrentWidget(show_nep.status_bar)
            return

        self.app_status_stack.setCurrentWidget(self._app_summary_bar)
        page_titles = getattr(self, "_page_titles", {})
        page_title = str(page_titles.get(current, "") or "")

        self.app_status_detail_label.clear()
        self._app_status_sep.setVisible(current is not self.setting_interface)
        if current in (self.validation_page, self.data_manager_interface):
            if current is self.validation_page:
                snap = current.library_widget.status_summary_snapshot()
                scope = snap["suite_name"]
                counts = [
                    self.tr("{models} models · {items} items").format(**snap),
                    self.tr("Completed {completed}/{total}").format(**snap),
                    self.tr("Running {run_done}/{run_total}").format(**snap) if snap["running"]
                    else self.tr("Pending {pending}").format(**snap),
                ]
            else:
                snap = current.status_summary_snapshot()
                scope = " · ".join(filter(None, (snap["project"], snap["suite"])))
                counts = [
                    self.tr("Showing {visible}/{total}").format(**snap),
                    self.tr("Selected {selected}").format(**snap),
                ]
                if snap["scanning"]:
                    counts.append(self.tr("Scanning folders…"))
            self.app_status_context_label.setText(" · ".join(filter(None, (page_title, scope))))
            pills = [(part, colors.TEXT_SECONDARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE)
                     for part in counts]
            pills[1] = (counts[1], colors.ACCENT_PRESSED, colors.ACCENT_SOFT, colors.ACCENT_BORDER)
            self._set_app_status_pills(pills, fallback_text="", tooltip=" · ".join(counts))
            return

        if current is make_ws and make_ws is not None:
            tab_title, seeds, cards, outputs = self._make_dataset_summary_snapshot()
            self._last_make_data_status_sig = (tab_title, seeds, cards, outputs)
            context_text = (
                f"{page_title} · {tab_title}"
                if page_title and tab_title
                else (page_title or tab_title)
            )
            self.app_status_context_label.setText(context_text)
            metrics_text = self.tr(
                "Seeds {seeds:,} | Cards {cards:,} | Output {outputs:,}"
            ).format(seeds=seeds, cards=cards, outputs=outputs)
            parts = [part.strip() for part in metrics_text.split("|")]
            if len(parts) == 3:
                pill_styles = (
                    (colors.TEXT_PRIMARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE),
                    (colors.ACCENT_PRESSED, colors.ACCENT_SOFT, colors.ACCENT_BORDER),
                    (
                        (colors.SUCCESS, colors.SUCCESS_SOFT, colors.SUCCESS_BORDER)
                        if outputs > 0
                        else (colors.TEXT_SECONDARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE)
                    ),
                )
                pill_items = [
                    (part, fg, bg, border)
                    for part, (fg, bg, border) in zip(parts, pill_styles)
                ]
            else:
                pill_items = [
                    (metrics_text, colors.TEXT_PRIMARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE)
                ]
            self._set_app_status_pills(
                pill_items,
                fallback_text=metrics_text,
                tooltip=metrics_text,
            )
            return

        if current is not self.training_set_audit_host:
            self.app_status_context_label.setText(page_title)
            self._set_app_status_pills([], fallback_text="", tooltip="")
            return

        dataset_snap = show_nep.status_summary_snapshot()
        if dataset_snap["loaded"]:
            source_name = str(dataset_snap["source_name"] or "")
            context_text = (
                f"{page_title} · {source_name}"
                if page_title and source_name
                else (page_title or source_name)
            )
            self.app_status_context_label.setText(context_text)
            total = int(dataset_snap["total"])
            active = int(dataset_snap["active"])
            selected = int(dataset_snap["selected"])
            removed = int(dataset_snap["removed"])
            rejected = int(dataset_snap["rejected"])
            frame = int(dataset_snap["current_frame"])
            metrics_text = self.tr(
                "Total {total:,} | Active {active:,} | Sel {selected:,} | Frame #{frame}"
            ).format(total=total, active=active, selected=selected, frame=frame)
            parts = [part.strip() for part in metrics_text.split("|")]
            if len(parts) == 4:
                pill_styles = (
                    (colors.TEXT_PRIMARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE),
                    (colors.ACCENT_PRESSED, colors.ACCENT_SOFT, colors.ACCENT_BORDER),
                    (
                        ("#C2410C", "#FFF4E6", "#FED7AA")
                        if selected > 0
                        else (colors.TEXT_SECONDARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE)
                    ),
                    (colors.INFO, colors.INFO_SOFT, colors.INFO_BORDER),
                )
                pill_items = [
                    (part, fg, bg, border)
                    for part, (fg, bg, border) in zip(parts, pill_styles)
                ]
            else:
                pill_items = [
                    (metrics_text, colors.TEXT_PRIMARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE)
                ]
            info_label = getattr(show_nep, "dataset_info_label", None)
            tooltip = info_label.toolTip() if info_label is not None and callable(getattr(info_label, "toolTip", None)) else ""
            self._set_app_status_pills(
                pill_items,
                fallback_text=metrics_text,
                tooltip=tooltip or metrics_text,
            )
            self.app_status_detail_label.setText(
                self.tr("Rm {removed:,} · Bad {rejected:,}").format(
                    removed=removed,
                    rejected=rejected,
                )
            )
        else:
            self.app_status_context_label.setText(page_title)
            empty_label = self.tr("No dataset loaded")
            self._set_app_status_pills(
                [(empty_label, colors.TEXT_SECONDARY, colors.SURFACE_SUBTLE, colors.BORDER_SUBTLE)],
                fallback_text=empty_label,
                tooltip="",
            )
            self.app_status_detail_label.setText("")

    def init_widget(self) -> None:
        """Instantiate the page widgets used by the navigation interface."""
        self.show_nep_interface = ShowNepWidget(self)
        self.training_set_audit_host = TrainingSetAuditHost(self)
        self.training_set_audit_interface = TrainingSetAuditWidget(
            self.training_set_audit_host
        )
        self.training_set_audit_host.attach(self.training_set_audit_interface)
        self.training_set_audit_window = TrainingSetAuditWindow(self)
        from NepTrainKit.ui.pages.makedata_workspace import MakeDataWorkspace
        self.make_data_workspace = MakeDataWorkspace(self)
        self.make_data_interface = self.make_data_workspace.primary_editor
        self.setting_interface = SettingsWidget(self)
        from NepTrainKit.ui.pages.data_manager import ValidationPage
        self.validation_page = ValidationPage(self)
        self.data_manager_interface = DataManagerWidget(
            self, validation_page=self.validation_page
        )
        self.show_nep_interface.modelRegistryChanged.connect(
            self.data_manager_interface.registry_changed
        )
        self.data_manager_interface.navigateRequested.connect(self.switchTo)
        self.validation_page.navigateRequested.connect(self.switchTo)
        self.validation_page.toolbarActionsChanged.connect(self._refresh_page_actions)
        self.validation_page.samplingWorkflowRequested.connect(
            self.open_eos_sampling_workflow
        )
        self._connect_page_handoff_signals(
            self.validation_page,
            self.data_manager_interface,
        )
        self._audited_result_data = None
        self._audited_result_signature = None
        self._audited_result = None
        self._training_set_audit_token = None
        self._training_set_phase_thread = None
        self._training_set_phase_result = None
        self._training_set_phase_token = None
        self._make_dataset_handoff_thread = None
        self._make_dataset_handoff_token = None
        self._connect_training_set_audit_signals()
        self.make_data_workspace.finalOutputRequestedSignal.connect(
            self.open_make_dataset_output
        )

    def open_eos_sampling_workflow(self, payload: dict) -> None:
        """Open the sampling draft within the third module, preserving other tabs."""
        editor = self.make_data_workspace.open_sampling(payload)
        watch = getattr(self, "_watch_make_data_editor", None)
        if callable(watch):
            watch(editor)
        self.switchTo(self.make_data_workspace)
        refresh = getattr(self, "_refresh_app_status_bar", None)
        if callable(refresh):
            refresh()

    def _connect_page_handoff_signals(self, *pages) -> None:
        """Connect optional cross-page handoff signals unless the page self-handles them."""
        for page in pages:
            if page is None:
                continue
            inspect_sig = getattr(page, "inspectStructuresRequested", None)
            if inspect_sig is not None and not hasattr(
                page, "_handle_inspect_structures_requested"
            ):
                inspect_sig.connect(self._handle_inspect_structures_request)
            send_sig = getattr(page, "sendToMakeDatasetRequested", None)
            if send_sig is not None and not hasattr(
                page, "_handle_send_to_make_dataset_requested"
            ):
                send_sig.connect(self._handle_send_to_make_dataset_request)
            open_model_sig = getattr(page, "openModelInShowNepRequested", None)
            if open_model_sig is not None and not hasattr(
                page, "_handle_open_model_in_show_nep"
            ):
                open_model_sig.connect(self._handle_open_model_in_show_nep_request)

    def _connect_training_set_audit_signals(self) -> None:
        """Wire Training Set Audit page actions back into the main window."""
        self.training_set_audit_interface.selectStructuresSignal.connect(
            self.handle_training_set_audit_selection
        )
        send_make_sig = getattr(
            self.training_set_audit_interface, "sendToMakeDatasetSignal", None
        )
        if send_make_sig is not None:
            send_make_sig.connect(self.handle_training_set_audit_send_to_make_dataset)
        open_phase_sig = getattr(
            self.training_set_audit_interface, "openPhaseSpaceSignal", None
        )
        if open_phase_sig is not None:
            open_phase_sig.connect(self.handle_training_set_audit_open_phase_space)
        self.training_set_audit_interface.rerunAuditSignal.connect(
            lambda: self.open_training_set_audit(force=True)
        )
        self.training_set_audit_interface.requestDatasetOpenSignal.connect(
            self.open_dataset_for_training_set_audit
        )
        self.training_set_audit_interface.requestStructureEvidenceSignal.connect(
            self._request_training_set_structure_evidence
        )
        self.training_set_audit_interface.detachRequestedSignal.connect(
            self.toggle_training_set_audit_window
        )
        self.training_set_audit_host.locateRequested.connect(
            self.training_set_audit_window.show_owned
        )
        self.training_set_audit_host.restoreRequested.connect(
            self.restore_training_set_audit
        )
        self.training_set_audit_window.returnRequested.connect(
            self.restore_training_set_audit
        )

    def handle_training_set_audit_open_phase_space(self) -> None:
        """Jump from Training Set Audit to Show NEP Phase Space only when the dataset matches."""
        tr = getattr(self, "tr", lambda text: text)
        current_data = getattr(self.show_nep_interface, "nep_result_data", None)
        if current_data is None:
            MessageManager.send_info_message(
                tr("Please load a dataset in Dataset Display before opening Phase Space.")
            )
            return
        audited_data = getattr(self, "_audited_result_data", None)
        audited_sig = getattr(self, "_audited_result_signature", None)
        sig_fn = getattr(self, "_training_set_audit_signature", None)
        current_sig = sig_fn(current_data) if callable(sig_fn) else None
        if audited_data is not None and (
            current_data is not audited_data or current_sig != audited_sig
        ):
            MessageManager.send_info_message(
                tr(
                    "Training Set Audit results are stale. Please rerun the audit for the current dataset."
                )
            )
            return

        color_by = None
        highlight_group_id = None
        audit_iface = getattr(self, "training_set_audit_interface", None)
        get_group = getattr(audit_iface, "selected_phase_space_group", None)
        if callable(get_group):
            try:
                sel_color, sel_gid = get_group()
                color_by = sel_color or None
                highlight_group_id = sel_gid or None
            except Exception:
                pass

        open_fn = getattr(self.show_nep_interface, "open_phase_space_view", None)
        if not callable(open_fn):
            return
        try:
            opened = bool(
                open_fn(
                    color_by=color_by,
                    highlight_group_id=highlight_group_id,
                )
            )
        except TypeError:
            opened = bool(open_fn())
        if not opened:
            MessageManager.send_info_message(
                tr("Phase Space is not available for the current dataset.")
            )
            return
        self.switchTo(self.show_nep_interface)
        self.raise_()
        self.activateWindow()

    def _show_training_set_audit_surface(self) -> None:
        """Show the audit in its current host without creating another instance."""
        floating = getattr(self, "training_set_audit_window", None)
        if floating is not None and floating.is_detached:
            floating.show_owned()
            return
        host = getattr(
            self,
            "training_set_audit_host",
            self.training_set_audit_interface,
        )
        self.switchTo(host)

    def toggle_training_set_audit_window(self) -> None:
        """Move the shared audit page between the navigation page and child window."""
        if self.training_set_audit_window.is_detached:
            self.restore_training_set_audit()
        else:
            self.detach_training_set_audit()

    def detach_training_set_audit(self) -> None:
        """Pop the audit into a non-modal window owned by this main window."""
        if self.training_set_audit_window.is_detached:
            self.training_set_audit_window.show_owned()
            return
        widget = self.training_set_audit_host.take()
        if widget is None:
            return
        self.training_set_audit_window.attach(widget)
        self.training_set_audit_interface.set_detached_state(True)
        self.training_set_audit_window.show_owned()
        self.switchTo(self.show_nep_interface)

    def restore_training_set_audit(self) -> None:
        """Dock the audit page back into navigation and focus it."""
        widget = self.training_set_audit_window.take()
        if widget is None:
            return
        self.training_set_audit_window.remember_geometry()
        self.training_set_audit_window.hide()
        self.training_set_audit_host.attach(widget)
        self.training_set_audit_interface.set_detached_state(False)
        self.switchTo(self.training_set_audit_host)

    def _request_training_set_structure_evidence(self) -> None:
        """Run optional structure and magnetic evidence for the active audit."""
        if getattr(getattr(self, "_thread_shutdown", None), "closing", False):
            return
        data = getattr(self, "_audited_result_data", None)
        result = getattr(self, "_audited_result", None)
        if data is None or result is None:
            return
        if getattr(self.show_nep_interface, "nep_result_data", None) is not data:
            return
        self._start_training_set_phase_analysis(data, result)

    def _schedule_training_set_structure_evidence(self) -> None:
        """Start deferred audit evidence automatically when enabled."""
        if Config.getboolean(
            "training_set_audit", "auto_structure_evidence", True
        ):
            QTimer.singleShot(0, self._request_training_set_structure_evidence)

    def initWindow(self) -> None:
        """Configure top-level window parameters such as size and title."""
        desktop = self.screen().availableGeometry()
        self.resize(min(1360, desktop.width() - 32), min(820, desktop.height() - 32))
        self.setWindowIcon(_application_icon())
        self.setWindowTitle('NepTrainKit')
        self.move(
            desktop.x() + (desktop.width() - self.width()) // 2,
            desktop.y() + (desktop.height() - self.height()) // 2,
        )

    def _is_interactive_window(self) -> bool:
        """Return True when this window is currently visible to the user."""
        try:
            return bool(self.isVisible())
        except RuntimeError:
            return False

    def _has_unsaved_show_nep_changes(self) -> bool:
        """Return True when Dataset Display holds unexported edits or in-memory output."""
        viewer = getattr(self, "show_nep_interface", None)
        data = getattr(viewer, "nep_result_data", None)
        return bool(data is not None and getattr(data, "is_dirty", False))

    def _has_unsaved_make_dataset_changes(self) -> bool:
        """Return True when any Make Dataset tab has unsaved workflow changes."""
        editors = []
        workspace = getattr(self, "make_data_workspace", None)
        stack = getattr(workspace, "stack", None)
        if stack is not None and callable(getattr(stack, "count", None)):
            for index in range(stack.count()):
                editor = stack.widget(index)
                if editor is not None:
                    editors.append(editor)
        elif workspace is not None:
            primary = getattr(workspace, "primary_editor", None)
            if primary is not None:
                editors.append(primary)
        else:
            primary = getattr(self, "make_data_interface", None)
            if primary is not None:
                editors.append(primary)
        for editor in editors:
            if not bool(getattr(editor, "_workflow_dirty", False)):
                continue
            card_widget = getattr(editor, "workspace_card_widget", None)
            if card_widget is not None:
                cards = getattr(card_widget, "cards", None)
                if cards is not None and len(cards) == 0:
                    continue
            return True
        return False

    def _unsaved_close_reasons(self) -> list[str]:
        """Collect human-readable unsaved-change reasons before closing."""
        reasons: list[str] = []
        if self._has_unsaved_show_nep_changes():
            data = getattr(
                getattr(self, "show_nep_interface", None),
                "nep_result_data",
                None,
            )
            if getattr(data, "_is_unsaved_in_memory", False):
                reasons.append(
                    self.tr("Dataset Display contains an unsaved in-memory dataset.")
                )
            else:
                reasons.append(
                    self.tr("Dataset Display has unexported dataset edits.")
                )
        if self._has_unsaved_make_dataset_changes():
            reasons.append(
                self.tr("Make Dataset has unsaved workflow changes.")
            )
        return reasons

    def _confirm_close_with_unsaved_changes(self, reasons: list[str]) -> bool:
        """Ask the user to confirm closing when unsaved changes exist."""
        details = "\n".join(f"- {reason}" for reason in reasons)
        box = MessageBox(
            self.tr("Unsaved changes"),
            self.tr(
                "There are unsaved changes that will be lost if you close:\n{details}\n\n"
                "Do you want to close anyway?"
            ).format(details=details),
            self,
        )
        return bool(box.exec())

    def _confirm_replace_dirty_dataset(self) -> bool:
        """Ask the user before overwriting dirty Dataset Display data with workflow output."""
        box = MessageBox(
            self.tr("Unsaved changes"),
            self.tr(
                "Dataset Display currently has unexported changes. "
                "Opening Make Dataset output will replace it.\n"
                "Do you want to continue?"
            ),
            self,
        )
        return bool(box.exec())

    def closeEvent(self, event) -> None:
        """Drain workers before destroying their Qt owners."""
        if (
            not getattr(self._thread_shutdown, "closing", False)
            and self._is_interactive_window()
        ):
            reasons = self._unsaved_close_reasons()
            if reasons and not self._confirm_close_with_unsaved_changes(reasons):
                event.ignore()
                return
        if not self._thread_shutdown.request_close():
            event.ignore()
            return
        timer = getattr(self, "_make_data_status_timer", None)
        if timer is not None:
            timer.stop()
        floating = getattr(self, "training_set_audit_window", None)
        if floating is not None:
            floating.shutdown()
        try:
            from qfluentwidgets.common.router import qrouter

            stacked = getattr(self, "stackedWidget", None)
            if stacked is not None:
                stacked_targets = {stacked, getattr(stacked, "view", None)} - {None}
                for target in stacked_targets:
                    qrouter.stackHistories.pop(target, None)
                qrouter.history = [
                    item
                    for item in qrouter.history
                    if getattr(item, "stacked", None) not in stacked_targets
                ]
        except Exception:
            pass
        super().closeEvent(event)

    def open_file_dialog(self) -> None:
        """Delegate to the current widget's ``open_file`` handler when available."""
        widget = self.stackedWidget.currentWidget()
        action = getattr(widget, "toolbar_actions", lambda: {})().get("open")
        if action is not None:
            if action.isEnabled():
                action.trigger()
            return
        handler = getattr(widget, "open_file", None)
        if callable(handler):
            handler()

    def export_file_dialog(self) -> None:
        """Delegate to the current widget's ``export_file`` handler when available."""
        widget = self.stackedWidget.currentWidget()
        action = getattr(widget, "toolbar_actions", lambda: {})().get("save")
        if action is not None:
            if action.isEnabled():
                action.trigger()
            return
        handler = getattr(widget, "export_file", None)
        if callable(handler):
            handler()

    def _audit_on_page_entry(self, *_args) -> None:
        """Treat opening the audit page as a request to audit the loaded data.

        Uses the same path as the Dataset Display toolbar button, so an
        unchanged dataset reuses its cached result instead of re-running.
        """
        if getattr(getattr(self, "_thread_shutdown", None), "closing", False):
            return
        if self.stackedWidget.currentWidget() is not self.training_set_audit_host:
            return
        if self.training_set_audit_window.is_detached:
            return
        if getattr(self.show_nep_interface, "nep_result_data", None) is None:
            return
        if getattr(self, "_training_set_audit_thread", None) is not None:
            return

        def open_if_current():
            if (self.stackedWidget.currentWidget() is self.training_set_audit_host
                    and not self.training_set_audit_window.is_detached
                    and getattr(self, "_training_set_audit_thread", None) is None
                    and self.show_nep_interface.nep_result_data is not None):
                self.open_training_set_audit()

        QTimer.singleShot(0, open_if_current)

    def _refresh_page_actions(self, *_args) -> None:
        """Enable global actions only when the active page implements them."""
        widget = self.stackedWidget.currentWidget()
        actions = getattr(widget, "toolbar_actions", lambda: {})()
        open_action, save_action = actions.get("open"), actions.get("save")
        can_open = open_action.isEnabled() if open_action is not None else callable(getattr(widget, "open_file", None))
        can_save = save_action.isEnabled() if save_action is not None else callable(getattr(widget, "export_file", None))
        self.open_dir_button.setEnabled(can_open)
        menu_action = actions.get("save_menu")
        can_save_menu = can_save or (menu_action is not None and menu_action.isEnabled())
        self.save_dir_button.setEnabled(can_save_menu)
        self.save_dir_button.button.setEnabled(can_save)
        self.open_dir_button.setToolTip(
            open_action.toolTip() if open_action is not None else (
                self.tr("Open data for this page") if can_open
                else self.tr("Open is not available on this page")
            )
        )
        self.save_dir_button.setToolTip(
            save_action.toolTip() if save_action is not None else (
                self.tr("Save data from this page") if can_save
                else self.tr("Save is not available on this page")
            )
        )

    def open_dataset_for_training_set_audit(self) -> None:
        """Switch to Dataset Display and open a file for a future audit."""
        self.switchTo(self.show_nep_interface)
        self.show_nep_interface.open_file()

    def _handle_inspect_structures_request(self, payload, source_name: str = "") -> None:
        if isinstance(payload, Mapping):
            structures = list(payload.get("structures") or ())
            resolved_name = str(
                payload.get("source_name") or payload.get("title") or source_name or ""
            )
        else:
            structures = list(payload) if payload is not None else []
            resolved_name = str(source_name or "")
        self.open_structures_in_show_nep(structures, source_name=resolved_name)

    def _handle_send_to_make_dataset_request(
        self,
        payload,
        title: str = "",
        workflow: dict | None = None,
    ) -> None:
        if isinstance(payload, Mapping):
            structures = list(payload.get("structures") or ())
            resolved_title = str(payload.get("title") or payload.get("name") or title or "")
            resolved_workflow = payload.get("workflow", workflow)
        else:
            structures = list(payload) if payload is not None else []
            resolved_title = str(title or "")
            resolved_workflow = workflow
        self.open_seed_structures_in_make_dataset(
            structures,
            title=resolved_title,
            workflow=resolved_workflow,
        )

    def _handle_open_model_in_show_nep_request(
        self,
        payload,
        dataset_path: str | Path | object | None = None,
    ) -> None:
        if isinstance(payload, Mapping):
            model_path = str(payload.get("model_path") or payload.get("path") or "")
            resolved_dataset = payload.get("dataset_path", dataset_path)
        else:
            model_path = str(payload or "")
            resolved_dataset = dataset_path
        self.open_model_in_show_nep(model_path, dataset_path=resolved_dataset)

    def open_structures_in_show_nep(
        self,
        structures: list,
        *,
        source_name: str = "",
        _empty_message: str | None = None,
    ) -> None:
        """Convert ``ase.Atoms`` or ``Structure`` objects in memory and open them in Show NEP."""
        if not structures:
            MessageManager.send_info_message(
                _empty_message or self.tr("No structures available to display.")
            )
            return
        thread = getattr(self, "_make_dataset_handoff_thread", None)
        try:
            handoff_running = thread is not None and thread.isRunning()
        except RuntimeError:
            # run_in_thread deletes its QThread after completion.  Do not keep
            # querying a stale PySide wrapper on the next handoff request.
            self._make_dataset_handoff_thread = None
            handoff_running = False
        if handoff_running:
            MessageManager.send_info_message(
                self.tr("Dataset handoff is already in progress.")
            )
            return

        if self._has_unsaved_show_nep_changes() and self._is_interactive_window():
            if not self._confirm_replace_dirty_dataset():
                return

        handoff_token = object()
        self._make_dataset_handoff_token = handoff_token
        MessageManager.send_info_message(
            self.tr("Preparing the workflow output for display...")
        )

        source_structures = list(structures)
        display_name = str(source_name or "").strip() or self.tr("Imported structures")

        def _prepare_handoff() -> list:
            converted = []
            for item in source_structures:
                if isinstance(item, Structure):
                    converted.append(copy(item))
                else:
                    converted.append(ase_atoms_to_structure(item))
            return converted

        def _open_handoff(converted: list) -> None:
            if self._make_dataset_handoff_token is not handoff_token:
                return
            self._make_dataset_handoff_thread = None
            self._make_dataset_handoff_token = None
            self.switchTo(self.show_nep_interface)
            self.show_nep_interface.check_nep_result(
                structures=converted,
                cache_outputs=False,
                source_name=display_name,
            )

        def _handoff_failed(message: str) -> None:
            if self._make_dataset_handoff_token is handoff_token:
                self._make_dataset_handoff_token = None
                self._make_dataset_handoff_thread = None
            MessageManager.send_error_message(
                self.tr("Failed to prepare workflow output: {message}").format(
                    message=message
                )
            )

        self._make_dataset_handoff_thread = run_in_thread(
            self,
            _prepare_handoff,
            on_finished=_open_handoff,
            on_error=_handoff_failed,
        )

    def open_make_dataset_output(self, structures: list) -> None:
        """Convert card outputs in memory and open them in Dataset Display."""
        self.open_structures_in_show_nep(
            structures,
            source_name=self.tr("Make Dataset output"),
            _empty_message=self.tr("The workflow output is empty."),
        )

    def open_seed_structures_in_make_dataset(
        self,
        structures: list,
        *,
        title: str = "",
        workflow: dict | None = None,
    ):
        """Convert structures to ASE Atoms and load them as seeds in Make Dataset."""
        if not structures:
            MessageManager.send_info_message(
                self.tr("No structures available to send to Make Dataset.")
            )
            return None
        atoms_list = [structure_to_ase(item, copy=True) for item in structures]
        workspace = getattr(self, "make_data_workspace", None)
        editor = None
        if workspace is not None and callable(getattr(workspace, "open_seed_structures", None)):
            editor = workspace.open_seed_structures(
                atoms_list,
                title=title,
                workflow=workflow,
            )
        else:
            editor = getattr(self, "make_data_interface", None)
            if editor is None and workspace is not None:
                editor = getattr(workspace, "primary_editor", None)
            if editor is None:
                MessageManager.send_warning_message(
                    self.tr("Make Dataset page is not available.")
                )
                return None
            invalidate = getattr(editor, "_invalidate_workflow_results", None)
            if callable(invalidate):
                invalidate()
            editor.dataset = atoms_list
            refresh_sampling = getattr(editor, "_refresh_sampling_context", None)
            if callable(refresh_sampling):
                refresh_sampling()
            refresh_previews = getattr(editor, "_refresh_input_count_previews", None)
            if callable(refresh_previews):
                refresh_previews()
            info_label = getattr(editor, "dataset_info_label", None)
            if info_label is not None and callable(getattr(info_label, "setText", None)):
                if title:
                    info_label.setText(
                        self.tr("Loaded {count} seed structures ({title}).").format(
                            count=len(atoms_list),
                            title=title,
                        )
                    )
                else:
                    info_label.setText(
                        self.tr("Success load {count} structures.").format(
                            count=len(atoms_list)
                        )
                    )
            if workflow is not None:
                importer = getattr(editor, "import_workflow_document", None) or getattr(
                    editor, "import_ai_workflow_document", None
                )
                if callable(importer):
                    importer(workflow, replace=False)
            if workspace is not None:
                stack = getattr(workspace, "stack", None)
                if stack is not None and callable(getattr(stack, "indexOf", None)):
                    idx = stack.indexOf(editor)
                    if idx >= 0:
                        if callable(getattr(stack, "setCurrentIndex", None)):
                            stack.setCurrentIndex(idx)
                        tabs = getattr(workspace, "tabs", None)
                        if tabs is not None and callable(getattr(tabs, "setCurrentIndex", None)):
                            tabs.setCurrentIndex(idx)
        target_page = workspace if workspace is not None else editor
        if target_page is not None:
            self.switchTo(target_page)
        watch = getattr(self, "_watch_make_data_editor", None)
        if callable(watch):
            watch(editor)
        refresh = getattr(self, "_refresh_app_status_bar", None)
        if callable(refresh):
            refresh()
        MessageManager.send_success_message(
            self.tr("Sent {count} structure(s) to Make Dataset.").format(
                count=len(atoms_list)
            )
        )
        return editor

    def import_workflow_to_make_dataset(
        self,
        workflow_doc: dict,
        replace: bool = False,
    ) -> bool:
        """Import a validated workflow document into Make Dataset and switch to it."""
        workspace = getattr(self, "make_data_workspace", None)
        editor = None
        if workspace is not None:
            stack = getattr(workspace, "stack", None)
            if stack is not None and callable(getattr(stack, "currentWidget", None)):
                editor = stack.currentWidget()
            if editor is None:
                editor = getattr(workspace, "primary_editor", None)
        if editor is None:
            editor = getattr(self, "make_data_interface", None)
        importer = (
            getattr(editor, "import_workflow_document", None)
            if editor is not None
            else None
        )
        if not callable(importer):
            MessageManager.send_warning_message(
                self.tr("Make Dataset page is not available.")
            )
            return False
        imported = bool(importer(workflow_doc, replace=replace))
        if imported:
            self.switchTo(workspace if workspace is not None else editor)
            watch = getattr(self, "_watch_make_data_editor", None)
            if callable(watch):
                watch(editor)
            refresh = getattr(self, "_refresh_app_status_bar", None)
            if callable(refresh):
                refresh()
        return imported

    def open_model_in_show_nep(
        self,
        model_path: str,
        dataset_path: str | Path | object | None = None,
    ) -> None:
        """Switch to Show NEP and load/reload with the requested NEP model file."""
        raw_model = str(model_path or "").strip()
        if not raw_model:
            MessageManager.send_warning_message(self.tr("No NEP model path was provided."))
            return
        resolved_model = Path(raw_model).expanduser()
        if not resolved_model.is_file():
            MessageManager.send_warning_message(
                self.tr("NEP file does not exist: {model_path}").format(
                    model_path=str(resolved_model)
                )
            )
            return
        resolved_model = resolved_model.resolve()
        viewer = self.show_nep_interface
        self.switchTo(viewer)

        explicit_dataset_path: Path | None = None
        label = resolved_model.name
        if isinstance(dataset_path, (str, Path)):
            raw_dataset = str(dataset_path).strip()
            if raw_dataset:
                explicit_dataset_path = Path(raw_dataset).expanduser()
        elif dataset_path is not None:
            model_name = getattr(dataset_path, "name", None)
            if model_name is not None and str(model_name).strip():
                label = str(model_name).strip()

        if explicit_dataset_path is not None and explicit_dataset_path.exists():
            viewer._next_nep_file = resolved_model
            viewer.set_work_path(str(explicit_dataset_path))
            return

        active_data = getattr(viewer, "nep_result_data", None)
        if active_data is not None and getattr(active_data, "load_flag", True):
            active_path = getattr(active_data, "data_xyz_path", None)
            viewer._reload_with_nep_file(
                str(active_path) if active_path is not None else "",
                resolved_model,
            )
            return

        viewer._next_nep_file = resolved_model
        update_combo = getattr(viewer, "_update_nep_model_combo", None)
        if callable(update_combo):
            update_combo()
        viewer._next_nep_file = resolved_model
        available = getattr(viewer, "_available_nep_files", None)
        combo = getattr(viewer, "nep_model_combo", None)
        if available and combo is not None and callable(getattr(combo, "setCurrentIndex", None)):
            matched_index = next(
                (
                    idx
                    for idx, entry in enumerate(available)
                    if isinstance(entry, (str, Path))
                    and Path(entry).resolve() == resolved_model
                ),
                None,
            )
            if matched_index is not None:
                block_signals = getattr(combo, "blockSignals", None)
                blocked = block_signals(True) if callable(block_signals) else None
                try:
                    combo.setCurrentIndex(matched_index)
                finally:
                    if callable(block_signals) and blocked is not None:
                        block_signals(blocked)
        MessageManager.send_info_message(
            self.tr(
                "Selected potential {name} in Dataset Display. Open a dataset to evaluate with it."
            ).format(name=label)
        )

    def _training_set_audit_signature(self, result_data) -> tuple[object, ...]:
        """Return a cheap snapshot for safe reuse of an unchanged audit run."""
        versions: list[object | None] = []
        for attribute in ("structure", "energy", "_force_vector_dataset", "virial"):
            try:
                dataset = getattr(result_data, attribute)
                versions.append(getattr(dataset.data, "version", None))
            except Exception:
                versions.append(None)
        indices: tuple[int, ...] = ()
        try:
            raw_indices = getattr(result_data.structure, "now_indices", ())
            indices = tuple(int(index) for index in raw_indices)
        except Exception:
            indices = ()
        file_signatures = []
        for attribute in ("data_xyz_path", "nep_txt_path"):
            try:
                target = Path(getattr(result_data, attribute))
                stat = target.stat()
                file_signatures.append((str(target), stat.st_size, stat.st_mtime_ns))
            except Exception:
                file_signatures.append(None)
        return (
            tuple(versions),
            int(getattr(result_data, "_content_revision", 0) or 0),
            indices,
            tuple(file_signatures),
        )

    def open_model_scorecard(self, suite_id: int | None, model_id: int | None = None, *, draft=None, expected_hash=None) -> None:
        """Show the validation scorecard requested by the viewer status chip."""
        validation_page = getattr(self, "validation_page", None)
        if validation_page is not None:
            validation_page.open_scorecard(suite_id, model_id, draft=draft, expected_hash=expected_hash)
            return
        self.data_manager_interface.open_scorecard(suite_id, model_id, draft=draft, expected_hash=expected_hash)

    def open_training_set_audit(
        self,
        result_data=None,
        *,
        initial_section: str = "summary",
        force: bool = False,
        activate: bool = True,
    ) -> None:
        """Build and show Training Set Audit for ``result_data`` or the current dataset."""
        if getattr(getattr(self, "_thread_shutdown", None), "closing", False):
            return
        data = result_data if result_data is not None else getattr(self.show_nep_interface, "nep_result_data", None)
        if data is None:
            MessageManager.send_info_message(
                self.tr("Please load a dataset before running Training Set Audit.")
            )
            return
        dataset_id = str(getattr(data, "data_xyz_path", self.tr("current dataset")))
        signature = self._training_set_audit_signature(data)
        token = object()
        self._training_set_audit_token = token
        cached_result = getattr(self, "_audited_result", None)
        if (
            not force
            and cached_result is not None
            and getattr(self, "_audited_result_data", None) is data
            and getattr(self, "_audited_result_signature", None) == signature
        ):
            self._training_set_audit_thread = None
            if getattr(self.training_set_audit_interface, "_result", None) is not cached_result:
                self.training_set_audit_interface.set_result(cached_result)
            if getattr(cached_result, "phase_inventory", None) is not None:
                self.show_nep_interface.set_phase_inventory(
                    cached_result.phase_inventory,
                    data,
                )
            self.training_set_audit_interface.set_distribution_context(
                data=data,
                run_analysis_callback=self.show_nep_interface.run_distribution_analysis,
                apply_selection_callback=self.show_nep_interface.apply_distribution_selection,
            )
            if initial_section == "distribution":
                self.training_set_audit_interface.show_distribution_explorer()
            if activate:
                self._show_training_set_audit_surface()
            self._schedule_training_set_structure_evidence()
            return
        self.training_set_audit_interface.set_distribution_context(data=None)
        self.training_set_audit_interface.set_loading(dataset_id)
        if activate:
            self._show_training_set_audit_surface()

        def still_current() -> bool:
            if token is not self._training_set_audit_token:
                return False
            self._training_set_audit_thread = None
            if self.show_nep_interface.nep_result_data is not data:
                self.training_set_audit_interface._set_empty_state()
                self._audit_on_page_entry()
                return False
            if self._training_set_audit_signature(data) != signature:
                self.open_training_set_audit(data, initial_section=initial_section, force=True, activate=False)
                return False
            return True

        def apply_result(result) -> None:
            if not still_current():
                return
            self._audited_result_data = data
            self._audited_result_signature = signature
            self._audited_result = result
            self.training_set_audit_interface.set_result(result)
            self.training_set_audit_interface.set_distribution_context(
                data=data,
                run_analysis_callback=self.show_nep_interface.run_distribution_analysis,
                apply_selection_callback=self.show_nep_interface.apply_distribution_selection,
            )
            if initial_section == "distribution":
                self.training_set_audit_interface.show_distribution_explorer()
            self._schedule_training_set_structure_evidence()

        def report_error(message: str) -> None:
            if not still_current():
                return
            self.training_set_audit_interface.set_error(message)
            MessageManager.send_warning_message(
                self.tr("Training Set Audit failed: {message}").format(message=message)
            )

        self._training_set_audit_thread = run_in_thread(
            self,
            build_training_set_audit,
            data,
            dataset_id=dataset_id,
            include_phase_inventory=False,
            include_magnetic_inventory=False,
            on_finished=apply_result,
            on_error=report_error,
        )

    def handle_training_set_audit_selection(self, indices) -> None:
        """Apply Training Set Audit indices only when the source dataset is still current."""
        current_data = getattr(self.show_nep_interface, "nep_result_data", None)
        current_signature = None if current_data is None else self._training_set_audit_signature(current_data)
        if (
            current_data is None
            or current_data is not self._audited_result_data
            or current_signature != self._audited_result_signature
        ):
            MessageManager.send_info_message(
                self.tr(
                    "Training Set Audit results are stale. Please rerun the audit for the current dataset."
                )
            )
            return
        self.show_nep_interface.select_structure_indices(indices)
        self.switchTo(self.show_nep_interface)

    def handle_training_set_audit_send_to_make_dataset(
        self,
        indices,
        title: str = "",
    ) -> None:
        """Send structures for an audited topic to Make Dataset when still current."""
        current_data = getattr(self.show_nep_interface, "nep_result_data", None)
        current_signature = (
            None
            if current_data is None
            else self._training_set_audit_signature(current_data)
        )
        if (
            current_data is None
            or current_data is not self._audited_result_data
            or current_signature != self._audited_result_signature
        ):
            MessageManager.send_info_message(
                self.tr(
                    "Training Set Audit results are stale. Please rerun the audit for the current dataset."
                )
            )
            return
        all_structures = getattr(getattr(current_data, "structure", None), "all_data", ())
        total = len(all_structures)
        clean = sorted({int(index) for index in indices if 0 <= int(index) < total})
        structures = [all_structures[index] for index in clean]
        self.open_seed_structures_in_make_dataset(structures, title=str(title or ""))

    def _start_training_set_phase_analysis(self, data, result) -> None:
        """Analyze every structure in the audited scope without blocking the page."""
        if getattr(result, "inventory", None) is None:
            return
        phase_complete = getattr(result, "phase_inventory", None) is not None
        magnetic_meta = result.overview_metrics.get("magnetic_inventory", {})
        magnetic_complete = getattr(result, "magnetic_inventory", None) is not None or (
            isinstance(magnetic_meta, Mapping)
            and magnetic_meta.get("status") == "no-spin"
        )
        sro_meta = result.overview_metrics.get("chemical_sro_inventory", {})
        inventory = getattr(result, "inventory", None)
        chemical_sro_complete = (
            getattr(result, "chemical_sro_inventory", None) is not None
            or (
                isinstance(sro_meta, Mapping)
                and sro_meta.get("status") == "single-element"
            )
            or (
                inventory is not None
                and len(getattr(inventory, "elements", ())) < 2
            )
        )
        if phase_complete and magnetic_complete and chemical_sro_complete:
            return
        if self._training_set_phase_result is result:
            return
        token = object()
        self._training_set_phase_token = token
        self._training_set_phase_result = result
        self.training_set_audit_interface.start_phase_analysis(
            result.inventory.structure_count
        )

        def report_progress(completed, total):
            if token is self._training_set_phase_token:
                self.training_set_audit_interface.phaseAnalysisProgressSignal.emit(completed, total)

        def apply_completed(updated_result) -> None:
            if token is not self._training_set_phase_token:
                return
            self._training_set_phase_thread = None
            self._training_set_phase_result = None
            if (
                getattr(self.show_nep_interface, "nep_result_data", None) is not data
                or self._training_set_audit_signature(data) != self._audited_result_signature
                or self._audited_result is not result
            ):
                return
            self._audited_result = updated_result
            self.show_nep_interface.set_phase_inventory(updated_result.phase_inventory, data)
            self.training_set_audit_interface.finish_phase_analysis(updated_result)

        def report_error(message: str) -> None:
            if token is not self._training_set_phase_token:
                return
            self._training_set_phase_thread = None
            self._training_set_phase_result = None
            self.training_set_audit_interface.fail_phase_analysis(message)
            MessageManager.send_warning_message(
                self.tr("Full phase analysis failed: {message}").format(
                    message=message
                )
            )

        self._training_set_phase_thread = run_in_thread(
            self,
            lambda: complete_structure_evidence(data, result, progress=report_progress),
            on_finished=apply_completed,
            on_error=report_error,
        )

    def _ensure_update_badge(self) -> None:
        """Create the persistent update badge on the Settings navigation item."""
        if self._update_badge is not None:
            return
        try:
            target = self.navigationInterface.widget(self.setting_interface.objectName())
        except Exception:
            return
        self._update_badge = InfoBadge.error(
            "New",
            parent=self.navigationInterface,
            target=target,
            position=InfoBadgePosition.NAVIGATION_ITEM,
        )
        self._update_badge.setCustomBackgroundColor("#E81123", "#E81123")
        self._update_badge.setFixedHeight(13)
        self._update_badge.adjustSize()
        self._update_badge.hide()

    def refresh_update_indicators(self) -> None:
        """Refresh update indicators in navigation and settings page."""
        self._ensure_update_badge()
        pending_version = get_pending_update_version()
        has_update = bool(pending_version)
        if self._update_badge is not None:
            self._update_badge.setVisible(has_update)
            if has_update and getattr(self._update_badge, "manager", None) is not None:
                self._update_badge.move(self._update_badge.manager.position())
        if hasattr(self.setting_interface, "refresh_update_hint"):
            self.setting_interface.refresh_update_hint()


def global_exception_handler(exc_type, exc_value, exc_traceback) -> None:
    """Log uncaught exceptions through ``loguru`` for post-mortem analysis."""
    error_message = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    logger.error(error_message)


def set_light_theme(app: QApplication) -> None:
    """Apply a light colour palette to ``app``."""
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(colors.CANVAS_BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(colors.TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Base, QColor(colors.SURFACE))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(colors.SURFACE_SUBTLE))
    palette.setColor(QPalette.ColorRole.Text, QColor(colors.TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Button, QColor(colors.SURFACE_SUBTLE))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(colors.TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(colors.ACCENT_PRESSED))
    palette.setColor(QPalette.ColorRole.HighlightedText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(colors.SURFACE))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(colors.TEXT_PRIMARY))
    app.setPalette(palette)
    app.setStyle("Fusion")


def _load_theme_stylesheet() -> str:
    """Load ``theme.qss`` from disk first for live styling updates, with resource fallback."""
    disk_qss = Path(__file__).resolve().parent / "src" / "qss" / "theme.qss"
    if disk_qss.is_file():
        try:
            return disk_qss.read_text(encoding="utf-8")
        except Exception:
            pass
    theme_file = QFile(":/theme/src/qss/theme.qss")
    if theme_file.open(QFile.OpenModeFlag.ReadOnly):
        theme = theme_file.readAll().data().decode("utf-8")  # pyright: ignore[reportArgumentType]
        theme_file.close()
        return theme
    return ""


def _platform_fallback_fonts(platform: str | None = None) -> tuple[str, ...]:
    """Return UI fallback font families ordered for the target platform."""
    target = sys.platform if platform is None else platform
    if target == "darwin":
        return (
            "PingFang SC",
            "Helvetica Neue",
            "Noto Sans CJK SC",
            "Noto Sans",
            "Arial",
        )
    if target.startswith("win"):
        return (
            "Segoe UI",
            "Microsoft YaHei UI",
            "PingFang SC",
            "Noto Sans CJK SC",
            "Noto Sans",
            "Arial",
        )
    return (
        "Noto Sans CJK SC",
        "Noto Sans",
        "DejaVu Sans",
        "PingFang SC",
        "Arial",
    )


def configure_app(app: QApplication) -> None:
    """Apply the same theme, font, stylesheet, and translator used by the desktop app."""
    _try_import_src_rc()
    _register_gui_integrations()
    setThemeColor(colors.ACCENT_PRESSED, save=False)
    set_light_theme(app)
    app.setApplicationName("NepTrainKit")
    install_translator(app)
    icon = _application_icon()
    app.setWindowIcon(icon)
    _set_macos_dock_icon(app, icon)
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    # Arial has no CJK glyphs; prefer native UI fonts so Latin and Chinese
    # text render with matching metrics on every platform.
    available_fonts = set(QFontDatabase.families())
    fallback_fonts = _platform_fallback_fonts()
    families = list(dict.fromkeys([
        font.family(), *[name for name in fallback_fonts if name in available_fonts],
    ]))
    font.setFamilies(families)
    # Fluent controls set their own font, independently of QApplication.
    setFontFamilies(families, save=False)
    font.setPointSize(11)
    app.setFont(font)
    keep_created_styles_alive()
    ensure_fluent_tooltips(app)

    theme = _load_theme_stylesheet()
    if theme:
        app.setStyleSheet(theme)


def create_app(argv: list[str] | None = None) -> QApplication:
    """Create or configure the shared Qt application instance."""
    apply_startup_opengl_preference(config=Config)
    setTheme(Theme.LIGHT)
    setThemeColor(colors.ACCENT_PRESSED, save=False)
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv if argv is None else argv)
    configure_app(app)
    return app


def create_main_window(*, show: bool = True) -> NepTrainKitMainWindow:
    """Create the main window used by both the app and documentation tools."""
    window = NepTrainKitMainWindow()
    if show:
        window.show()
    return window


def main() -> None:
    """Launch the NepTrainKit GUI application."""
    sys.excepthook = global_exception_handler

    update_zip = Path("update.zip")
    update_tar = Path("update.tar.gz")
    if update_zip.exists() or update_tar.exists():
        unzip()

    app = create_app(sys.argv)
    window = create_main_window(show=True)
    window.refresh_update_indicators()
    window.auto_update_notifier = AutoUpdateNotifier(window)
    QTimer.singleShot(3000, window.auto_update_notifier.start_if_due)

    if len(sys.argv) == 2:
        dir_path = sys.argv[1]
        resolved = as_path(dir_path).resolve()
        window.show_nep_interface.set_work_path(str(resolved))

    app.exec()


if __name__ == "__main__":
    main()
