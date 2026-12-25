#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/8/27 17:18
# @email    : 1747193328@qq.com
from pathlib import Path
import sqlite3

from PySide6.QtCore import QCoreApplication, Qt, Signal
from PySide6.QtWidgets import QDialog, QFrame, QLabel, QSplitter, QVBoxLayout, QWidget
from sqlalchemy.exc import SQLAlchemyError

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.dataset.seed import seed_nep_data_git
from NepTrainKit.core.dataset.services import ModelService, ProjectService, TagService
from NepTrainKit.core.validation.library import get_library
from NepTrainKit.core.validation.service import ValidationService, find_model_files
from NepTrainKit.ui.messages import translate_runtime_message
from NepTrainKit.ui.views import ModelItemWidget, ProjectWidget
from NepTrainKit.ui.views.validation_workspace import ValidationWorkspace
from NepTrainKit.ui.widgets.validation_dialogs import ImportModelDialog


def _dropped_models(mime_data):
    if not mime_data.hasUrls():
        return []
    return list(
        dict.fromkeys(
            model
            for url in mime_data.urls()
            if url.isLocalFile()
            for model in find_model_files(url.toLocalFile())
        )
    )


class _ModelDropPage(QWidget):
    modelsDropped = Signal(list)

    def add_library_error_label(self):
        self.library_error = QLabel(self)
        self.library_error.setWordWrap(True)
        self.library_error.setTextFormat(Qt.TextFormat.PlainText)
        self.library_error.hide()
        self.layout().insertWidget(0, self.library_error)

    def set_library_error(self, message, content):
        has_error = bool(message)
        if self.library_error.text() != message:
            self.library_error.setText(message)
        if (not self.library_error.isHidden()) != has_error:
            self.library_error.setVisible(has_error)
        if (not content.isHidden()) != (not has_error):
            content.setVisible(not has_error)
        if self.acceptDrops() != (not has_error):
            self.setAcceptDrops(not has_error)

    def dragEnterEvent(self, event):
        """Accept TXT files or folders containing recognisable NEP model headers."""
        if _dropped_models(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        """Route recognised models to the active page after the native drop."""
        paths = _dropped_models(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        self.modelsDropped.emit(paths)


def _library_open_error_message(error) -> str:
    return QCoreApplication.translate(
        "DataManagerWidget",
        "Cannot open the model library. Check the library location in Settings.\n{error}",
    ).format(error=translate_runtime_message(error))


class ValidationPage(_ModelDropPage):
    """Independent top-level validation workbench page."""

    toolbarActionsChanged = Signal()
    opening = Signal()
    navigateRequested = Signal(QWidget)
    scorecardChanged = Signal()
    samplingWorkflowRequested = Signal(object)
    inspectStructuresRequested = Signal(list, str)
    sendToMakeDatasetRequested = Signal(list, str)

    def __init__(self, parent=None, service: ValidationService | None = None):
        super().__init__(parent)
        self._parent = parent
        self._opened_database = None
        self.setObjectName("ValidationPage")
        self.setAcceptDrops(True)
        self.library_widget = (
            ValidationWorkspace(self) if service is None else ValidationWorkspace(self, service)
        )
        self.library_widget.hide()
        self.modelsDropped.connect(self.library_widget.add_temporary_models, Qt.ConnectionType.QueuedConnection)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.library_widget)
        self.add_library_error_label()
        self.library_widget.toolbarContextChanged.connect(self.toolbarActionsChanged)
        self.library_widget.scorecardChanged.connect(self.scorecardChanged)
        self.library_widget.samplingWorkflowRequested.connect(self.samplingWorkflowRequested)
        self.library_widget.inspectStructuresRequested.connect(self.inspectStructuresRequested)
        self.library_widget.sendToMakeDatasetRequested.connect(self.sendToMakeDatasetRequested)
        self.inspectStructuresRequested.connect(self._handle_inspect_structures_requested)
        self.sendToMakeDatasetRequested.connect(self._handle_send_to_make_dataset_requested)
        for action in (
            self.library_widget.accuracy_action,
            self.library_widget.import_action,
            self.library_widget.save_action,
            self.library_widget.import_files_action,
            self.library_widget.import_folder_action,
            self.library_widget.star_action,
            self.library_widget.import_package_action,
            self.library_widget.export_package_action,
            self.library_widget.diagnostic_action,
            self.library_widget.edit_diagnostic_action,
            self.library_widget.save_plan_action,
        ):
            action.changed.connect(self.toolbarActionsChanged)

    def open_library(self) -> bool:
        """Verify the shared model library is readable before showing the workbench."""
        try:
            service = self.library_widget._service
            library = service.library if service is not None else get_library()
            database = library.database
            if (
                database is self._opened_database
                and self.library_error.isHidden()
                and not self.library_widget.isHidden()
            ):
                return True
            self._opened_database = database
            message = ""
        except (OSError, RuntimeError, ValueError, sqlite3.Error, SQLAlchemyError) as error:
            self._opened_database = None
            message = _library_open_error_message(error)
        self.set_library_error(message, self.library_widget)
        return not message

    def open_scorecard(
        self,
        suite_id,
        model_id=None,
        *,
        draft=None,
        expected_hash=None,
        navigate: bool = True,
    ) -> None:
        """Open the validation workbench with ``suite_id`` and ``model_id`` selected."""
        if self.open_library():
            self.library_widget.open_scorecard(
                suite_id, model_id, draft=draft, expected_hash=expected_hash
            )
        if navigate:
            self.navigateRequested.emit(self)

    def refresh_registered_models(self, model_id=None) -> None:
        """Reload registered models after edits in the Projects registry or viewer."""
        if self.open_library():
            self.library_widget.refresh_registered_models(model_id)

    def apply_canvas_mode(self, mode) -> None:
        self.library_widget.apply_canvas_mode(mode)

    def running_model_ids(self, library_root):
        return self.library_widget.running_model_ids(library_root)

    def registry_scorecard(self, suite_id):
        return self.library_widget.registry_scorecard(suite_id)

    def select_registry_model(self, suite_id, model_id=None, role="open"):
        return self.library_widget.select_registry_model(suite_id, model_id, role)

    def _handle_inspect_structures_requested(self, structures: list, source_label: str) -> None:
        if not structures or self._parent is None:
            return
        handler = getattr(self._parent, "open_structures_in_show_nep", None)
        if callable(handler):
            handler(structures, source_name=source_label)
            return
        fallback = getattr(self._parent, "open_make_dataset_output", None)
        if callable(fallback):
            fallback(structures)
            return
        viewer = getattr(self._parent, "show_nep_interface", None)
        if viewer is not None and callable(getattr(viewer, "check_nep_result", None)):
            from NepTrainKit.core.io.importers import ase_atoms_to_structure
            from NepTrainKit.core.structure import Structure

            converted = [
                item if isinstance(item, Structure) else ase_atoms_to_structure(item)
                for item in structures
            ]
            self.navigateRequested.emit(viewer)
            viewer.check_nep_result(
                structures=converted,
                cache_outputs=False,
                source_name=source_label or self.tr("Validation frames"),
            )

    def _handle_send_to_make_dataset_requested(self, structures: list, draft_title: str) -> None:
        if not structures or self._parent is None:
            return
        handler = getattr(self._parent, "open_seed_structures_in_make_dataset", None)
        if callable(handler):
            handler(structures, title=draft_title)
            return
        workspace = getattr(self._parent, "make_data_workspace", None)
        if workspace is None:
            return
        open_seeds = getattr(workspace, "open_seed_structures", None)
        if callable(open_seeds):
            open_seeds(structures, title=draft_title)
            self.navigateRequested.emit(workspace)
            return
        add_editor = getattr(workspace, "_add_editor", None)
        if callable(add_editor):
            title = draft_title or self.tr("Validation seeds")
            editor = add_editor(title)
            editor.dataset = [
                atoms.copy() if hasattr(atoms, "copy") else atoms for atoms in structures
            ]
            if callable(getattr(editor, "_set_active_workflow", None)):
                editor._set_active_workflow(None, dirty=True, display_name=title)
            if hasattr(editor, "dataset_info_label"):
                editor.dataset_info_label.setText(
                    editor.tr("Success load {count} structures.").format(count=len(editor.dataset))
                )
            if callable(getattr(editor, "_refresh_input_count_previews", None)):
                editor._refresh_input_count_previews()
            if hasattr(workspace, "tabs"):
                workspace.tabs.show()
            self.navigateRequested.emit(workspace)

    def toolbar_actions(self):
        """Expose validation defaults only for the validation page."""
        library = self.library_widget
        if not self.library_error.isHidden():
            return {}
        editing = not library.editor_scroll.isHidden()
        temporary = library.current_suite_id() is not None and library.current_suite_id() < 0
        return {
            "open": library.import_action,
            "save": library.save_plan_action if editing or temporary else library.save_action,
            "save_menu": library.save_action if temporary else library.export_package_action,
        }

    def _sync_toolbar_actions(self, *_args):
        active = self.isVisible() and self.library_error.isHidden()
        for menu_name, actions in (
            (
                "load_menu",
                (
                    self.library_widget.accuracy_action,
                    self.library_widget.diagnostic_action,
                    self.library_widget.edit_diagnostic_action,
                    self.library_widget.import_action,
                    self.library_widget.import_files_action,
                    self.library_widget.import_folder_action,
                    self.library_widget.import_package_action,
                ),
            ),
            (
                "save_menu",
                (
                    self.library_widget.save_action,
                    self.library_widget.star_action,
                    self.library_widget.save_plan_action,
                    self.library_widget.export_package_action,
                ),
            ),
        ):
            menu = getattr(self._parent, menu_name, None)
            if menu is None:
                continue
            current = list(menu.actions())
            action_set = set(actions)
            present = [act for act in current if act in action_set]
            if active:
                if present == list(actions):
                    continue
                for action in present:
                    menu.removeAction(action)
                for action in actions:
                    menu.addAction(action)
            elif present:
                for action in present:
                    menu.removeAction(action)
        self.toolbarActionsChanged.emit()

    def showEvent(self, event):
        super().showEvent(event)
        self.open_library()
        self.opening.emit()
        self._sync_toolbar_actions()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._sync_toolbar_actions()


class DataManagerWidget(_ModelDropPage):
    """Project registry and model handoff to the independent validation page."""

    navigateRequested = Signal(QWidget)
    modelRegistryChanged = Signal(object)
    openModelInShowNepRequested = Signal(str, object)

    def __init__(self, parent=None, *, validation_page: ValidationPage | None = None):
        """Initialise database services and connect child widgets.

        Parameters
        ----------
        parent : QWidget | None
            Optional owner widget that holds this page.
        validation_page : ValidationPage | None
            Peer validation page managed by the host window. When omitted, a
            fallback page is created lazily on demand for standalone callers.
        """
        super().__init__(parent)
        self._parent = parent
        self.setObjectName("DataManagerWidget")
        self.setAcceptDrops(True)
        self._db = None
        self._displayed_database = None
        self._displayed_db_signature = None
        self._projects_dirty = True
        self._validation_page: ValidationPage | None = None
        self._owns_validation_page = False
        # Finish the native drop before entering the modal import dialog.
        self.modelsDropped.connect(self._import_models, Qt.ConnectionType.QueuedConnection)
        self.openModelInShowNepRequested.connect(self._handle_open_model_in_show_nep)
        self.init_ui()
        self.add_library_error_label()
        if validation_page is not None:
            self.bind_validation_page(validation_page)

    def bind_validation_page(self, page: ValidationPage) -> None:
        """Connect this registry to an independent peer ``ValidationPage``."""
        if self._validation_page is page:
            return
        if self._validation_page is not None:
            try:
                self.modelRegistryChanged.disconnect(self._validation_page.refresh_registered_models)
            except (RuntimeError, TypeError):
                pass
            try:
                self._validation_page.scorecardChanged.disconnect(self._active_scorecard_changed)
            except (RuntimeError, TypeError):
                pass
        self._validation_page = page
        self.modelRegistryChanged.connect(page.refresh_registered_models)
        page.scorecardChanged.connect(
            self._active_scorecard_changed, Qt.ConnectionType.QueuedConnection
        )

    def _ensure_validation_page(self) -> ValidationPage:
        if self._validation_page is None:
            fallback = ValidationPage(self._parent or self)
            fallback.hide()
            self._owns_validation_page = True
            self.bind_validation_page(fallback)
        return self._validation_page

    @property
    def validation_page(self) -> ValidationPage:
        return self._ensure_validation_page()

    @property
    def library_widget(self) -> ValidationWorkspace:
        return self.validation_page.library_widget

    def import_model_path(self, path):
        paths = find_model_files(path)
        if not paths:
            MessageManager.send_error_message(
                self.tr("No valid NEP model header was found in this path.")
            )
            return
        self._import_models(paths)

    def _import_models(self, paths):
        self.show_projects()
        if not self.open_library():
            return
        project = self.data_item_widget.project
        service = ValidationService(get_library())
        dialog = ImportModelDialog(
            self.window(), service, paths, project_name=project.name if project else ""
        )
        dialog.finished.connect(lambda result: self._finish_model_import(dialog, result))
        dialog.open()

    def _finish_model_import(self, dialog, result):
        try:
            if result != QDialog.DialogCode.Accepted:
                return
            record = dialog.save_model(dialog.draft)
        except (OSError, ValueError, SQLAlchemyError) as error:
            MessageManager.send_error_message(self.tr("Import failed: {error}").format(error=error))
            return
        finally:
            dialog.deleteLater()
        if self.open_library():
            self.data_item_widget.project = self.project_service.get_project_by_id(record["project_id"])
            self.data_item_widget.search_params = None
            self.registry_changed(record["id"])
        MessageManager.send_success_message(self.tr("Model imported: {name}").format(name=record["name"]))

    def show_projects(self):
        """Open the registry and refresh its project list."""
        if self.isVisible():
            self._refresh_projects()
        else:
            self.navigateRequested.emit(self)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.open_library():
            return
        if (
            self._projects_dirty
            or self._displayed_database is not self._db
            or self._library_db_signature() != self._displayed_db_signature
        ):
            self._refresh_projects()

    def _library_db_signature(self):
        db = self._db
        db_path = getattr(db, "path", None)
        if db_path is None:
            return None
        stats = []
        for candidate in (db_path, db_path.parent / f"{db_path.name}-wal"):
            try:
                st = candidate.stat()
                stats.append((st.st_mtime_ns, st.st_size))
            except OSError:
                stats.append(None)
        return (str(db_path), tuple(stats))

    def open_library(self):
        """Open services on first use and restore both pages after a library switch."""
        try:
            database = get_library().database
            if self._db is not database:
                model_service = ModelService(database)
                project_service = ProjectService(database)
                if self._db is None:
                    seed_nep_data_git(database, project_service, model_service)
                self._db = database
                self._projects_dirty = True
                self.model_service, self.project_service = model_service, project_service
                self.tag_service = TagService(database)
                for widget in (self.project_widget, self.data_item_widget):
                    widget.db = database
                    widget.model_service = model_service
                    widget.project_service = project_service
                    widget.tag_service = self.tag_service
                self.data_item_widget.project = None
            message = ""
        except (OSError, RuntimeError, ValueError, sqlite3.Error, SQLAlchemyError) as error:
            self._projects_dirty = True
            message = _library_open_error_message(error)
            self.project_sidebar.hide()
        self.set_library_error(message, self.content_splitter)
        return not message

    def _refresh_projects(self):
        if not self.open_library():
            return
        library_changed = self._displayed_database is not None and self._displayed_database is not self._db
        self._displayed_database = self._db
        view = self.data_item_widget
        self.project_widget.load_all_projects()
        projects = self.project_widget.project_item_dict
        view.project_names = {key: project.name for key, project in projects.items()}
        selected = view.project.project_id if view.project else None
        picker = view.project_filter
        picker.blockSignals(True)
        picker.clear()
        picker.addItem(self.tr("All projects"))
        for key, project in projects.items():
            picker.addItem(project.name, userData=key)
        picker.setCurrentIndex(max(0, picker.findData(selected)))
        picker.blockSignals(False)
        if view.search_params is not None and not library_changed:
            view.refresh_models()
        else:
            self._select_project(projects.get(selected))

        library = self.library_widget
        suites = library.service().suites()
        picker = view.suite_filter
        preferred = [picker.currentData()] if not library_changed else []
        if library.is_suite_loaded(library.current_suite_id()):
            preferred.append(library.current_suite_id())
        if not library_changed:
            preferred.append(Config.getint("validation", "suite", 0))
        picker.blockSignals(True)
        picker.clear()
        for suite in suites:
            picker.addItem(suite["name"], userData=suite["id"])
        if not suites:
            picker.addItem(self.tr("No validation suite"))
        suite_ids = [suite["id"] for suite in suites]
        picker.setCurrentIndex(next((suite_ids.index(key) for key in preferred if key in suite_ids), 0))
        picker.blockSignals(False)
        self._update_suite_summary()
        self._projects_dirty = False
        self._displayed_db_signature = self._library_db_signature()

    def _select_project(self, project):
        view = self.data_item_widget
        key = project.project_id if project else None
        view.project_filter.blockSignals(True)
        search = view.project_filter.findData("search")
        if search >= 0:
            view.project_filter.removeItem(search)
        view.project_filter.setCurrentIndex(max(0, view.project_filter.findData(key)))
        view.project_filter.blockSignals(False)
        view.load_models_by_project(project)

    def _update_suite_summary(self, *_):
        view = self.data_item_widget
        suite_id = view.suite_filter.currentData()
        card = self.validation_page.registry_scorecard(suite_id)
        view.baseline_id = card["baseline_id"]
        view.current_id = card["current_id"]
        view.comparison_ids = card["comparison_ids"]
        view.set_suite_results(card["rows"], card["columns"])

    def _active_scorecard_changed(self):
        if not self.isVisible():
            self._projects_dirty = True
            return
        if (
            self._validation_page is not None
            and self.data_item_widget.isVisible()
            and self._validation_page.library_widget.current_suite_id()
            == self.data_item_widget.suite_filter.currentData()
        ):
            self._update_suite_summary()

    def _open_registry_suite(self):
        suite = self.data_item_widget.suite_filter.currentData()
        page = self.validation_page
        if page.select_registry_model(suite):
            self.navigateRequested.emit(page)

    def _set_registry_role(self, key, role):
        suite = self.data_item_widget.suite_filter.currentData()
        page = self.validation_page
        if not page.select_registry_model(suite, key, role):
            return False
        if role == "open":
            self.navigateRequested.emit(page)
        else:
            self._update_suite_summary()
        return True

    def open_scorecard(self, suite_id, model_id=None, *, draft=None, expected_hash=None):
        """Open the validation page with ``suite_id`` and ``model_id`` selected."""
        self.open_library()
        page = self.validation_page
        page.open_scorecard(
            suite_id, model_id, draft=draft, expected_hash=expected_hash, navigate=False
        )
        self.navigateRequested.emit(page)

    def validate_registered_model(self, model_id: int) -> None:
        """Open the selected registered model directly as the Current Model in the validation workbench."""
        if self._set_registry_role(model_id, "current"):
            self.navigateRequested.emit(self.validation_page)

    def compare_registered_model(self, model_id: int) -> None:
        self._set_registry_role(model_id, "compare")

    def open_model_in_show_nep(self, model_id: int) -> bool:
        """Emit a handoff request to open/apply a registered model in ``Show NEP``."""
        model = self.data_item_widget.model_item_dict.get(model_id)
        resolved = self.data_item_widget._resolve_model_open_path(model)
        if resolved is None:
            MessageManager.send_info_message(
                self.tr("No readable local model file or library snapshot is available for this version.")
            )
            return False
        self.openModelInShowNepRequested.emit(resolved, model)
        return True

    def _handle_open_model_in_show_nep(self, model_path: str, model_obj: object) -> None:
        if self._parent is None:
            return
        handler = getattr(self._parent, "open_model_in_show_nep", None)
        if callable(handler):
            handler(model_path, model_obj)
            return
        viewer = getattr(self._parent, "show_nep_interface", None)
        if viewer is None:
            return
        nep_path = Path(model_path).resolve()
        self.navigateRequested.emit(viewer)
        if getattr(viewer, "nep_result_data", None) is not None:
            viewer._next_nep_file = nep_path
            if callable(getattr(viewer, "_update_nep_model_combo", None)):
                viewer._update_nep_model_combo()
            available = getattr(viewer, "_available_nep_files", ())
            if nep_path in available and hasattr(viewer, "nep_model_combo"):
                viewer.nep_model_combo.setCurrentIndex(available.index(nep_path))
            elif callable(getattr(viewer, "_reload_with_nep_file", None)):
                viewer._reload_with_nep_file(str(viewer.nep_result_data.data_xyz_path), nep_path)
            return
        viewer._next_nep_file = nep_path
        if callable(getattr(viewer, "_update_nep_model_combo", None)):
            viewer._update_nep_model_combo()
        available = getattr(viewer, "_available_nep_files", ())
        if nep_path in available and hasattr(viewer, "nep_model_combo"):
            viewer.nep_model_combo.setCurrentIndex(available.index(nep_path))
        else:
            viewer._next_nep_file = nep_path
        label = getattr(model_obj, "name", None) or nep_path.name
        MessageManager.send_info_message(
            self.tr("Selected potential {name} in Dataset Display. Open a dataset to evaluate with it.").format(
                name=label
            )
        )

    def toggle_project_sidebar(self) -> None:
        """Show or hide the dockable project tree sidebar beside the model registry."""
        opening = self.project_sidebar.isHidden()
        self.project_sidebar.setVisible(opening)
        if opening:
            total = max(self.width(), 780)
            sidebar_w = min(300, max(240, total // 3))
            self.content_splitter.setSizes([sidebar_w, max(480, total - sidebar_w)])

    def _on_local_registry_changed(self, model_id=None):
        """Apply edits originating from this page or its project dialog immediately."""
        self.registry_changed(model_id, force_refresh=True)

    def registry_changed(self, model_id=None, *, force_refresh: bool = False):
        """Keep the project counts and validation selectors in sync after edits."""
        self._projects_dirty = True
        if not self.open_library():
            return
        self.modelRegistryChanged.emit(model_id)
        if force_refresh or self.isVisible():
            self._refresh_projects()

    def init_ui(self):
        """Keep project organization available as a dockable inline sidebar."""
        self.gridLayout = QVBoxLayout(self)
        self.gridLayout.setObjectName("DataManagerWidget_gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)

        def running_model_ids():
            if self._validation_page is None or self._db is None:
                return frozenset()
            return self._validation_page.running_model_ids(self._db.path.parent)

        self.content_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.content_splitter.setChildrenCollapsible(False)
        self.content_splitter.setHandleWidth(5)

        self.project_sidebar = QFrame(self.content_splitter)
        self.project_sidebar.setObjectName("projectSidebar")
        self.project_sidebar.setStyleSheet(
            f"#projectSidebar {{ background: {palette.SURFACE}; border-right: 1px solid {palette.BORDER}; }}"
        )
        self.project_sidebar.setMinimumWidth(240)
        self.project_sidebar.setMaximumWidth(380)
        self.project_dialog = self.project_sidebar

        self.project_widget = ProjectWidget(self, running_model_ids=running_model_ids)
        self.project_widget.set_docked_mode(True)
        sidebar_layout = QVBoxLayout(self.project_sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.addWidget(self.project_widget)
        self.project_widget.setObjectName("project_widget")
        self.project_widget.setAutoFillBackground(True)
        self.project_sidebar.hide()

        self.data_item_widget = ModelItemWidget(self, running_model_ids=running_model_ids)

        view = self.data_item_widget
        view.project_filter.currentIndexChanged.connect(lambda _: self._select_project(
            self.project_widget.project_item_dict.get(view.project_filter.currentData())))
        view.suite_filter.currentIndexChanged.connect(self._update_suite_summary)
        view.manageProjectsRequested.connect(self.toggle_project_sidebar)
        view.open_validation.clicked.connect(self._open_registry_suite)
        view.roleRequested.connect(self._set_registry_role)
        self.project_widget.projectChangedSignal.connect(self._select_project)
        self.project_widget.allProjectsRequested.connect(lambda: self._select_project(None))
        self.project_widget.closeRequested.connect(self.project_sidebar.hide)
        self.data_item_widget.importRequested.connect(self.import_model_path)
        self.data_item_widget.validateModelRequested.connect(self.validate_registered_model)
        self.data_item_widget.compareModelRequested.connect(self.compare_registered_model)
        self.data_item_widget.openInShowNepRequested.connect(self.open_model_in_show_nep)

        self.content_splitter.addWidget(self.project_sidebar)
        self.content_splitter.addWidget(view)
        self.content_splitter.setStretchFactor(0, 0)
        self.content_splitter.setStretchFactor(1, 1)
        self.gridLayout.addWidget(self.content_splitter)
        self.data_item_widget.modelsChanged.connect(self._on_local_registry_changed)
        self.project_widget.projectsChanged.connect(self._on_local_registry_changed)
