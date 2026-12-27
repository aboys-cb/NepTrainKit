#!/usr/bin/env python
# -*- coding: utf-8 -*-
import unittest
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QModelIndex, QPoint, QTranslator, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QHeaderView, QWidget

import NepTrainKit.ui.pages.data_manager as data_manager_module
import NepTrainKit.ui.views.project_view as project_view_module
from NepTrainKit.ui.views.dataset_widget import ModelItemWidget
from NepTrainKit.ui.views.project_view import ProjectWidget
from NepTrainKit.ui.widgets.dialog import ModelInfoMessageBox
from NepTrainKit.core.dataset.services import ModelItem
from test_validation_ui import _wait_until, scored as scored, make_service as make_service


def test_project_parent_picker_excludes_self_and_descendants(tmp_path):
    from qfluentwidgets import ComboBox
    from NepTrainKit.core.dataset.database import Database
    from NepTrainKit.core.dataset.services import ProjectService

    service = ProjectService(Database(tmp_path / "projects.db"))
    root = service.create_project("root", notes="training")
    child = service.create_project("child", parent_id=root.id)
    service.create_project("grandchild", parent_id=child.id)
    other = service.create_project("other")
    with patch.object(project_view_module.QTimer, "singleShot"):
        widget = ProjectWidget()
    widget.project_service = service
    widget.load_all_projects()
    index = widget._model.index(0, 0)
    assert index.data() == "root"
    assert index.data(Qt.ToolTipRole) == f"root  ·  ID {root.id}\ntraining"
    assert widget.project_count.text() == "4 projects"
    widget._view.setCurrentIndex(index)
    dialog = MagicMock()
    dialog.parent_combox = ComboBox()
    dialog.exec_.return_value = False
    with patch.object(project_view_module, "ProjectInfoMessageBox", return_value=dialog):
        widget.create_project(modify=True)
    choices = [dialog.parent_combox.itemData(index) for index in range(dialog.parent_combox.count())]
    assert choices == [None, other.id]
    widget.close()


class _Url:
    def __init__(self, path: str):
        self._path = path

    def isLocalFile(self):
        return True

    def toLocalFile(self):
        return self._path


class _MimeData:
    def __init__(self, urls):
        self._urls = urls

    def hasUrls(self):
        return bool(self._urls)

    def urls(self):
        return self._urls


class _DropEvent:
    def __init__(self, urls):
        self._mime_data = _MimeData(urls)
        self.accepted = False
        self.ignored = False

    def mimeData(self):
        return self._mime_data

    def acceptProposedAction(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True


class TestDataManagerUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_project_and_model_actions_are_visible_without_context_menu(self):
        with patch.object(project_view_module.QTimer, "singleShot"):
            project_widget = ProjectWidget()
        model_widget = ModelItemWidget()

        self.assertEqual(project_widget.new_project_button.text(), "New project")
        self.assertFalse(project_widget.modify_project_button.isEnabled())
        self.assertFalse(project_widget.delete_project_button.isEnabled())
        self.assertEqual(model_widget.new_model_button.text(), "New model")
        self.assertEqual(
            model_widget._model.headerData(4, Qt.Orientation.Horizontal),
            "F RMSE\nmeV/Å",
        )
        self.assertEqual(model_widget.search_button.text(), "Search")
        self.assertTrue(model_widget.new_model_button.isEnabled())
        self.assertFalse(model_widget.open_folder_button.isEnabled())

    def test_selecting_project_enables_new_model_action(self):
        model_widget = ModelItemWidget()
        model_widget.model_service = SimpleNamespace(
            get_models_by_project_id=MagicMock(return_value=[])
        )
        project = SimpleNamespace(project_id=7)

        model_widget.load_models_by_project(project)

        self.assertTrue(model_widget.new_model_button.isEnabled())

    def test_model_table_keeps_created_at_header_visible(self):
        model_widget = ModelItemWidget()
        header = model_widget._view.header()

        self.assertFalse(header.stretchLastSection())
        # Created-at column is permanently moved into the selected-potential details card & tooltip
        # so toggling the left sidebar never shifts visible table columns.
        self.assertTrue(model_widget._view.isColumnHidden(7))

    def test_model_row_click_emits_own_project_id_from_any_column(self):
        model_widget = ModelItemWidget()
        model_widget.model_item_dict = {}
        model_widget.project = SimpleNamespace(project_id=7)
        models = [
            ModelItem(
                model_id=model_id, model_type="NEP", name="PbTe-v2",
                data_size=0, energy=0.0, force=0.0, virial=0.0,
                parent_id=None, project_id=project_id, model_path="",
                notes="", created_at=datetime(2026, 1, 1),
            )
            for model_id, project_id in ((11, 7), (12, 83))
        ]
        # Search results can include models outside the selected project.
        model_widget.add_models_to_table(models)
        spy = QSignalSpy(model_widget.projectChangedSignal)
        expected_ids = []
        for row, model in enumerate(models):
            for column in range(model_widget._model.columnCount()):
                index = model_widget._model.index(row, column)
                model_widget._view.clicked.emit(index)
                expected_ids.append(model.project_id)

        self.assertEqual(spy.count(), len(expected_ids))
        self.assertEqual(
            [spy.at(i)[0] for i in range(spy.count())], expected_ids
        )
        model_widget._view.clicked.emit(QModelIndex())
        self.assertEqual(spy.count(), len(expected_ids))

    def test_suite_warnings_count_sets_and_keep_failures_visible(self):
        widget = ModelItemWidget()
        widget.score_columns = [{"set_id": key} for key in (1, 1, 2)]
        widget.score_rows[7] = dict(total_sets=2, completed_sets=1, failed_sets=1, regressions=2,
                                    cells=[{"verdict": "worse"}, {"verdict": "worse"}, {"verdict": None}])
        self.assertEqual(widget.coverage_text(7), ("1 / 2 computed", "1 failed · 1 regression"))

    def test_new_model_routes_to_the_shared_import_dialog(self):
        model_widget = ModelItemWidget()
        model_widget.project = SimpleNamespace(project_id=7)
        model_widget.model_item_dict = {}
        spy = QSignalSpy(model_widget.importRequested)
        with patch(
            "NepTrainKit.ui.views.dataset_widget.ModelInfoMessageBox"
        ) as box_class:
            box = box_class.return_value
            box.exec_.return_value = False

            model_widget.create_model(initial_path="/tmp/training-run")

        box_class.assert_not_called()
        self.assertEqual(spy.count(), 1)
        self.assertEqual(spy.at(0)[0], "/tmp/training-run")

    def test_open_folder_opens_model_parent_or_existing_directory(self):
        model_widget = ModelItemWidget()
        index = MagicMock()
        index.internalPointer.return_value.data.return_value = 11
        with tempfile.TemporaryDirectory() as tmp_dir:
            folder = Path(tmp_dir) / "模型 files #1"
            folder.mkdir()
            model_file = folder / "nep.txt"
            model_file.write_text("test model", encoding="utf-8")
            with patch.object(model_widget, "_current_index", return_value=index), patch(
                "NepTrainKit.ui.views.dataset_widget.QDesktopServices.openUrl"
            ) as open_url:
                for model_path in (model_file, folder):
                    with self.subTest(model_path=model_path):
                        model_widget.model_item_dict = {
                            11: SimpleNamespace(model_path=str(model_path))
                        }
                        open_url.reset_mock()

                        model_widget.open_folder()

                        open_url.assert_called_once()
                        url = open_url.call_args.args[0]
                        self.assertTrue(url.isLocalFile())
                        # QUrl renders separators as "/" on every platform, so
                        # compare resolved paths rather than raw strings.
                        self.assertEqual(Path(url.toLocalFile()), folder)

    def test_chinese_catalog_translates_visible_data_manager_actions(self):
        catalog = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "NepTrainKit"
            / "translations"
            / "neptrainkit_zh_CN.qm"
        )
        translator = QTranslator(self._app)
        self.assertTrue(translator.load(str(catalog)))
        self._app.installTranslator(translator)
        try:
            with patch.object(project_view_module.QTimer, "singleShot"):
                project_widget = ProjectWidget()
            model_widget = ModelItemWidget()
            self.assertEqual(project_widget.new_project_button.text(), "新建项目")
            self.assertEqual(model_widget.new_model_button.text(), "新建模型")
        finally:
            self._app.removeTranslator(translator)

    def test_incomplete_nep_outputs_keep_manual_metrics_without_crashing(self):
        parent = QWidget()
        parent.resize(900, 700)
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            (model_dir / "nep.txt").write_text("nep4 1 H\n")
            (model_dir / "train.xyz").write_text(
                '1\nLattice="1 0 0 0 1 0 0 0 1" '
                'Properties=species:S:1:pos:R:3 pbc="T T T"\nH 0 0 0\n',
                encoding="utf-8",
            )
            box = ModelInfoMessageBox(parent)
            box.train_path_edit.setText(str(model_dir))
            box.energy_spinBox.setText("1.5")
            box.force_spinBox.setText("2.5")
            box.virial_spinBox.setText("3.5")

            with patch(
                "NepTrainKit.ui.widgets.dialog.MessageManager.send_message_box"
            ) as message:
                box.check_path()

        self.assertEqual(box.energy_spinBox.text(), "1.5")
        self.assertEqual(box.force_spinBox.text(), "2.5")
        self.assertEqual(box.virial_spinBox.text(), "3.5")
        self.assertEqual(message.call_count, 0)

    def test_unrecognised_folder_drop_does_not_open_a_dialog(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            data_manager_module, "ImportModelDialog"
        ) as dialog:
            event = _DropEvent([_Url(folder)])
            page = data_manager_module.DataManagerWidget()
            with patch.object(data_manager_module.MessageManager, "send_info_message") as feedback:
                page.dropEvent(event)
                self.assertTrue(_wait_until(lambda: page._scan_task is None))
                feedback.assert_called_once()
            page.close()
            page.deleteLater()
        dialog.assert_not_called()
        self.assertTrue(event.accepted)


if __name__ == "__main__":
    unittest.main()


def test_registry_filters_projects_and_shares_live_validation_roles(scored, monkeypatch):
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    page = data_manager_module.DataManagerWidget()
    page.resize(750, 600)
    page.show()
    QApplication.processEvents()
    view = page.data_item_widget
    assert view.project_filter.currentData() is None
    assert scored.new["id"] in view.model_item_dict
    assert view.score_rows[scored.new["id"]]["completed_sets"] == 2
    assert view.coverage_text(scored.new["id"])[0] == "2 / 2 computed"
    assert view.coverage_text(scored.fresh["id"]) == ("Not run", "")
    assert view.role(scored.old["id"]) == "baseline"
    view.quick_search.setText("FRESH")
    assert view.count_label.text() == "1 version"
    index = next(view._model.index(i, 9) for i in range(view._model.rowCount())
                 if not view._view.isRowHidden(i, QModelIndex()))
    fresh = scored.fresh["id"]
    assert index.internalPointer().data(0) == fresh
    with patch.object(page.library_widget.service(), "evaluate") as predict:
        QTest.mouseClick(view._view.viewport(), Qt.MouseButton.LeftButton, pos=view._view.visualRect(index).center())
        assert view.role(fresh) == "compare"
        assert fresh in page.library_widget.selected_model_ids()
        QTest.mouseClick(view._view.viewport(), Qt.MouseButton.LeftButton, pos=view._view.visualRect(index).center())
        assert view.role(fresh) == "hidden"
        view.roleRequested.emit(fresh, "baseline")
        assert view.role(fresh) == "baseline"
        assert scored.service.get_suite(scored.suite["id"])["baseline_model_id"] == fresh
        predict.assert_not_called()
    assert view._view.horizontalScrollBar().maximum() == 0
    page.close()
    page.deleteLater()


def test_registry_refresh_preserves_its_own_suite(scored, monkeypatch):
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    other = scored.service.create_suite("EOS only", [scored.eos["id"]])
    page = data_manager_module.DataManagerWidget()
    page.show()
    page.library_widget.refresh(scored.suite["id"])
    page.show_projects()
    view = page.data_item_widget
    view.suite_filter.setCurrentIndex(view.suite_filter.findData(other["id"]))
    page.show_projects()
    assert view.suite_filter.currentData() == other["id"]
    assert {col["set_id"] for col in view.score_columns} == {scored.eos["id"]}
    page.close()
    page.deleteLater()


def test_registry_header_sorts_all_versions_and_restores_tree():
    widget = ModelItemWidget()
    widget.resize(1100, 600)
    widget.show()
    def model(key, force):
        return ModelItem(model_id=key, model_type="NEP", name=str(key), data_size=None, energy=None,
                         force=force, virial=None, parent_id=None, project_id=1, model_path="", notes="", created_at=None)
    parent, child, missing, zero = model(1, 20.), model(2, 3.), model(3, None), model(4, 0.)
    parent.children.append(child)
    widget.add_models_to_table([parent, missing, zero])
    header = widget._view.header()
    x = header.sectionViewportPosition(4) + header.sectionSize(4) // 2
    def click():
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(x, header.height() // 2))
    def ids():
        return [widget._model.index(i, 0).data() for i in range(widget._model.rowCount())]
    widget._view.setCurrentIndex(widget._model.index(0, 1, widget._model.index(0, 0)))
    click()
    assert ids() == [4, 2, 1, 3]
    click()
    assert ids() == [1, 2, 4, 3]
    click()
    assert ids() == [1, 3, 4]
    assert widget._selected_model_id() == child.model_id
    assert widget._view.currentIndex().parent().data() == parent.model_id
    widget.close()


def test_registry_metric_picker_uses_the_same_cached_metric_for_every_model(scored, monkeypatch):
    from PySide6.QtWidgets import QMenu

    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    page = data_manager_module.DataManagerWidget()
    page.show()
    QApplication.processEvents()
    view = page.data_item_widget
    i = next(i for i, c in enumerate(view.score_columns)
             if c["set_id"] == scored.efv["id"] and c["metric"] == "force_rmse")
    with patch.object(page.library_widget.service(), "evaluate") as predict:
        view.metric_button.click()
        menu = QApplication.activePopupWidget()
        assert isinstance(menu, QMenu)
        submenu = next(group for group in menu.findChildren(QMenu) if group.title() == scored.efv["name"])
        action = next(action for action in submenu.actions() if action.data() == i)
        action.trigger()
        menu.close()
        header = view._model.headerData(8, Qt.Orientation.Horizontal)
        assert scored.efv["name"] in header and "Force RMSE" in header
        assert view.metric_text(scored.fresh["id"]) == ("Not run", "")
        old = view.score_rows[scored.old["id"]]["cells"][i]["value"]
        new = view.score_rows[scored.new["id"]]["cells"][i]["value"]
        assert view.metric_text(scored.new["id"]) == (f"{new:.4g} meV/Å", f"vs baseline {new-old:+.4g} meV/Å")
        assert view._model.index(0, 0).data() == scored.new["id"]
        assert view._model.index(view._model.rowCount()-1, 0).data() == scored.fresh["id"]
        predict.assert_not_called()
    page.close()
    page.deleteLater()


def test_registry_sizes_metric_for_label_and_preserves_version_space():
    from PySide6.QtGui import QFont, QFontMetrics

    view = ModelItemWidget()
    font = QFont(view._view.header().font())
    font.setPixelSize(15)
    view._view.header().setFont(font)
    view.resize(1032, 600)
    view.show()
    try:
        view.set_has_suites(True)
        title = "曲线 RMSE（去除常数偏移）"
        view.set_suite_results([], [dict(set_id=1, metric="curve", display_label=title,
                                         set_name="eos", unit="meV/atom")])
        font.setWeight(QFont.Weight.DemiBold)
        wide = view._view.columnWidth(8)
        assert wide >= QFontMetrics(font).horizontalAdvance(title) + 32
        view.resize(604, 600)
        QApplication.processEvents()
        assert 0 < view._view.columnWidth(8) <= wide
        assert view._view.columnWidth(1) >= 170
        assert view._view.horizontalScrollBar().maximum() == 0
        view.resize(1032, 600)
        QApplication.processEvents()
        assert view._view.columnWidth(8) == wide
    finally:
        view.close()
        view.deleteLater()


def test_projects_localization_uses_english_sources_and_services_messages(scored, tmp_path):
    from NepTrainKit.core.dataset.services import ModelService
    from test_validation_framework import MODEL_HEADER

    widget = ModelItemWidget()
    assert widget.validate_model_button.text() == "Open validation as current model"
    assert widget.compare_model_button.text() == "Add to validation comparison"
    assert widget.open_show_nep_button.text() == "Open in Dataset Display"
    assert not widget.open_show_nep_button.isEnabled()

    api = ModelService(scored.service.db)
    import pytest

    with pytest.raises(ValueError, match="Cannot change the model type of a snapshotted model version"):
        api.modify_model(scored.old["id"], model_type="DP")

    replacement = tmp_path / "updated.txt"
    replacement.write_text(MODEL_HEADER + "brand new weights")
    created = api.modify_model(scored.old["id"], model_path=str(replacement))
    assert created.id != scored.old["id"]
    assert created.name.endswith(" · new version")
    widget.close()
    widget.deleteLater()


def test_projects_open_in_show_nep_and_dockable_project_sidebar(scored, monkeypatch):
    from NepTrainKit.ui.pages.show_nep import ShowNepWidget

    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))

    class CustomHost(QWidget):
        def __init__(self):
            super().__init__()
            self.opened_models = []

        def open_model_in_show_nep(self, model_path, model_obj):
            self.opened_models.append((model_path, model_obj))

    host = CustomHost()
    host.resize(1100, 700)
    page = data_manager_module.DataManagerWidget(host)
    page.resize(1100, 700)
    host.show()
    page.show()
    QApplication.processEvents()
    view = page.data_item_widget

    # Dockable project sidebar toggles inline without opening a floating dialog.
    assert page.project_sidebar.isHidden()
    assert page.project_sidebar.parentWidget() is page.content_splitter
    view.manage_projects.click()
    QApplication.processEvents()
    assert not page.project_sidebar.isHidden()
    assert not page.project_widget.all_projects_button.isHidden()
    page.project_widget.close_sidebar_button.click()
    QApplication.processEvents()
    assert page.project_sidebar.isHidden()

    # Selecting a registered model enables Open in Dataset Display and delegates to host.
    matches = view._model.match(
        view._model.index(0, 0),
        Qt.ItemDataRole.DisplayRole,
        scored.new["id"],
        1,
        Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive,
    )
    assert matches
    view._view.setCurrentIndex(matches[0].siblingAtColumn(1))
    assert view.open_show_nep_button.isEnabled()
    view.open_show_nep_button.trigger()
    assert len(host.opened_models) == 1
    opened_path, opened_model = host.opened_models[0]
    assert Path(opened_path).is_file()
    assert opened_model.model_id == scored.new["id"]

    # Model with neither snapshot nor existing local path disables the action.
    view.model_item_dict[9999] = ModelItem(
        model_id=9999,
        model_type="NEP",
        name="missing-model",
        data_size=None,
        energy=None,
        force=None,
        virial=None,
        parent_id=None,
        project_id=1,
        model_path="/nonexistent/path/nep.txt",
        notes="",
        created_at=None,
        content_hash=None,
    )
    assert view._resolve_model_open_path(view.model_item_dict[9999]) is None

    # Fallback host without open_model_in_show_nep switches to ShowNepWidget and selects the potential.
    class FallbackHost(QWidget):
        def __init__(self):
            super().__init__()
            self.show_nep_interface = ShowNepWidget(self)
            self.navigated = []

    fallback_host = FallbackHost()
    fallback_page = data_manager_module.DataManagerWidget(fallback_host)
    fallback_page.navigateRequested.connect(fallback_host.navigated.append)
    fallback_host.show()
    fallback_page.show()
    QApplication.processEvents()
    with patch.object(data_manager_module.MessageManager, "send_info_message"):
        assert fallback_page.open_model_in_show_nep(scored.new["id"])
    assert fallback_host.navigated == [fallback_host.show_nep_interface]
    snapshot = scored.service.library.object_path(scored.new["content_hash"]).resolve()
    assert snapshot in fallback_host.show_nep_interface._available_nep_files
    assert fallback_host.show_nep_interface._next_nep_file == snapshot

    fallback_page.close()
    fallback_host.close()
    page.close()
    host.close()


def test_fresh_potential_library_starts_empty_without_nep_data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(tmp_path / "fresh-library"))
    page = data_manager_module.DataManagerWidget()
    page.show()
    QApplication.processEvents()
    try:
        assert page.project_service.search_projects() == []
        assert page.data_item_widget.model_item_dict == {}
        assert not page.data_item_widget.empty_hint.isHidden()
    finally:
        page.close()
        page.deleteLater()


def test_potential_library_inline_filters_and_multi_select_compare(scored, monkeypatch):
    from PySide6.QtCore import QItemSelectionModel

    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    page = data_manager_module.DataManagerWidget()
    navigated = []
    page.navigateRequested.connect(navigated.append)
    page.resize(1120, 640)
    page.show()
    QApplication.processEvents()
    view = page.data_item_widget
    try:
        # Empty history and tag columns make room for the version and the selected metric.
        assert not view._view.isColumnHidden(2)
        assert all(view._view.isColumnHidden(col) for col in (3, 4, 5, 6))

        # Quick search matches elements directly without needing a redundant element filter control.
        view.quick_search.setText("Pb Te")
        assert view.count_label.text().endswith("versions") or view.count_label.text() == "1 version"
        assert view.count_label.text() != "0 versions"
        view.quick_search.setText("Au")
        assert view.count_label.text() == "0 versions"
        view.quick_search.clear()
        assert view.count_label.text() != "0 versions"

        # Multi-selecting 2+ potentials surfaces Compare selected and hands off to Validation.
        assert view.compare_selected_button.isHidden()
        selection = view._view.selectionModel()
        selection.clearSelection()
        selection.select(
            view._model.index(0, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        selection.select(
            view._model.index(1, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        QApplication.processEvents()
        assert not view.compare_selected_button.isHidden()
        assert "(2)" in view.compare_selected_button.text()
        selected_ids = view.selected_model_ids()
        assert len(selected_ids) == 2

        view.compare_selected_button.click()
        QApplication.processEvents()
        assert navigated == [page.validation_page]
        active_ids = set(page.library_widget.comparison_curve_ids())
        assert set(selected_ids) <= active_ids
    finally:
        page.close()
        page.deleteLater()


def test_project_sidebar_smooth_animation(scored, monkeypatch):
    from PySide6.QtCore import QEventLoop, QTimer

    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    page = data_manager_module.DataManagerWidget()
    page.resize(1120, 640)
    page.show()
    QApplication.processEvents()
    try:
        assert page.project_sidebar.isHidden()
        page.set_project_sidebar_open(True, animate=True)
        assert page._sidebar_anim is not None
        assert not page.project_sidebar.isHidden()
        assert page.data_item_widget.manage_projects.isChecked()

        loop = QEventLoop()
        page._sidebar_anim.finished.connect(loop.quit)
        QTimer.singleShot(10000, loop.quit)
        loop.exec()
        for _ in range(10):
            QApplication.processEvents()
            if page._sidebar_anim is None:
                break
        assert page._sidebar_anim is None
        assert not page.project_sidebar.isHidden()
        assert page.project_sidebar.width() >= 220

        page.set_project_sidebar_open(False, animate=True)
        assert page._sidebar_anim is not None
        assert not page.data_item_widget.manage_projects.isChecked()
        loop = QEventLoop()
        page._sidebar_anim.finished.connect(loop.quit)
        QTimer.singleShot(10000, loop.quit)
        loop.exec()
        for _ in range(10):
            QApplication.processEvents()
            if page._sidebar_anim is None:
                break
        assert page._sidebar_anim is None
        assert page.project_sidebar.isHidden()
    finally:
        page.close()
        page.deleteLater()


def test_role_dropdown_menu_stays_open_and_triggers_role_change(scored, monkeypatch):
    from qfluentwidgets import RoundMenu

    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    page = data_manager_module.DataManagerWidget()
    page.resize(1120, 640)
    page.show()
    QApplication.processEvents()
    view = page.data_item_widget
    try:
        target_id = scored.fresh["id"]
        role_index = next(
            view._model.index(row, 9)
            for row in range(view._model.rowCount())
            if view._model.index(row, 0).data() == target_id
        )
        rect = view._view.visualRect(role_index)
        dropdown_pos = QPoint(rect.right() - 20, rect.center().y())
        QTest.mouseClick(view._view.viewport(), Qt.MouseButton.LeftButton, pos=dropdown_pos)
        QTest.qWait(60)
        QApplication.processEvents()

        menu = view._active_popup_menu
        assert isinstance(menu, RoundMenu)
        assert menu.isVisible()

        baseline_action = next(
            action for action in menu.actions() if action.text() == "Set as baseline"
        )
        baseline_action.trigger()
        menu.close()
        QApplication.processEvents()

        assert view.role(target_id) == "baseline"
        assert view._active_popup_menu is None
    finally:
        page.close()
        page.deleteLater()


def test_potential_library_streamlined_ui_detail_card_and_batch_ops(scored, tmp_path, monkeypatch):
    from PySide6.QtCore import QItemSelectionModel
    from NepTrainKit.core.dataset.services import ModelService, ProjectService, TagService
    from NepTrainKit.ui.widgets.project_registry import is_unrecorded_zero_rmse

    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    db = scored.service.db
    ps = ProjectService(db)
    ms = ModelService(db)
    ts = TagService(db)
    target_project = ps.create_project("Archive", "Archived potentials")
    ts.create_tag("candidate", "#0F766E")

    # Add a note and dataset path to one model so the detail card renders rich content.
    train_xyz = tmp_path / "train.xyz"
    train_xyz.write_text(
        '1\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 pbc="T T T"\nPb 0 0 0\n',
        encoding="utf-8",
    )
    ms.modify_model(scored.new["id"], notes="Added liquid snapshots", dataset_path=str(train_xyz))

    # Legacy all-zero placeholder without accuracy_source is treated as unrecorded.
    zero_placeholder = ModelItem(
        model_id=8888,
        model_type="NEP",
        name="legacy-zero",
        data_size=0,
        energy=0.0,
        force=0.0,
        virial=0.0,
        parent_id=None,
        project_id=1,
        model_path="",
        notes="",
        created_at=None,
        accuracy_source=None,
    )
    assert is_unrecorded_zero_rmse(zero_placeholder)

    page = data_manager_module.DataManagerWidget()
    page.resize(1240, 700)
    page.show()
    QApplication.processEvents()
    view = page.data_item_widget
    try:
        # Created-at column (7) stays permanently hidden even on wide screens.
        assert view._view.isColumnHidden(7)
        # With suites present, suite controls & column 8 are visible; without suites they hide cleanly.
        assert not view.suite_filter.isHidden()
        assert not view._view.isColumnHidden(8)
        view.set_has_suites(False)
        assert view.suite_filter.isHidden()
        assert view.metric_button.isHidden()
        assert view._view.isColumnHidden(8)
        view.set_has_suites(True)
        assert not view.suite_filter.isHidden()

        # Opening the left sidebar hides the redundant project_filter combobox.
        assert not view.project_filter.isHidden()
        page.set_project_sidebar_open(True, animate=False)
        assert view.project_filter.isHidden()
        page.set_project_sidebar_open(False, animate=False)
        assert not view.project_filter.isHidden()

        # Comparing-only quick filter appears when models have comparison roles and filters rows.
        assert not view.comparing_only_button.isHidden()
        total_before = view.count_label.text()
        view.comparing_only_button.setChecked(True)
        QApplication.processEvents()
        assert view.count_label.text() != total_before
        view.comparing_only_button.setChecked(False)
        QApplication.processEvents()
        assert view.count_label.text() == total_before

        # Single selection surfaces the compact detail card with notes and dataset action.
        row_idx = next(
            view._model.index(row, 1)
            for row in range(view._model.rowCount())
            if view._model.index(row, 0).data() == scored.new["id"]
        )
        view._view.setCurrentIndex(row_idx)
        QApplication.processEvents()
        assert not view.detail_card.isHidden()
        assert "Added liquid snapshots" in view.detail_notes.text()
        assert not view.detail_dataset_dir_btn.isHidden()
        view.detail_close_btn.click()
        assert view.detail_card.isHidden()
        view.detail_toggle_button.click()
        assert not view.detail_card.isHidden()

        # Multi-selecting 2 rows hides single-model detail card and shows batch actions.
        sel = view._view.selectionModel()
        sel.clearSelection()
        sel.select(
            view._model.index(0, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        sel.select(
            view._model.index(1, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        QApplication.processEvents()
        assert view.detail_card.isHidden()
        assert not view.batch_actions_button.isHidden()

        # Batch tag and batch move update DB cleanly.
        selected_ids = view.selected_model_ids()
        with patch.object(data_manager_module.MessageManager, "send_success_message"):
            view.tag_selected_models("candidate")
            view.move_selected_models(target_project.id)
        reloaded = {m.model_id: m for m in ms.get_models_by_project_id(None)}
        for mid in selected_ids:
            assert reloaded[mid].project_id == target_project.id
            assert any(t.name == "candidate" for t in reloaded[mid].tags)

        # Batch deletion service preview + atomic delete removes selected models cleanly.
        impact = ms.remove_models([scored.fresh["id"]], dry_run=True)
        assert scored.fresh["id"] in impact.model_ids
        ms.remove_models([scored.fresh["id"]], reviewed=impact)
        assert scored.fresh["id"] not in {m.model_id for m in ms.get_models_by_project_id(None)}
    finally:
        page.close()
        page.deleteLater()


def test_edit_dialog_persists_dataset_path_and_search_uses_project_names(scored, tmp_path, monkeypatch):
    from NepTrainKit.core.dataset.services import ModelService
    from NepTrainKit.ui.widgets.dialogs.project_dialogs import AdvancedModelSearchDialog

    train_xyz = tmp_path / "train.xyz"
    train_xyz.write_text(
        '1\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 pbc="T T T"\nFe 0 0 0\n',
        encoding="utf-8",
    )
    service = ModelService(scored.service.db)
    service.modify_model(scored.new["id"], dataset_path=str(train_xyz))
    reloaded = next(
        m for m in service.get_models_by_project_id(None) if m.model_id == scored.new["id"]
    )
    assert reloaded.dataset_ref["path"] == str(train_xyz.resolve())
    assert "Pb" in reloaded.elements

    # Element-aware advanced search works by project name and elements instead of raw IDs.
    parent = QWidget()
    parent.resize(800, 600)
    dialog = AdvancedModelSearchDialog(parent, projects=[(reloaded.project_id, "PbTeProject")])
    dialog.projectCombo.setCurrentIndex(dialog.projectCombo.findData(reloaded.project_id))
    dialog.elementsEdit.setText("Pb, Te")
    params = dialog.build_params()
    assert params["project_id"] == reloaded.project_id
    assert params["elements_all"] == ["Pb", "Te"]
    found = service.search_models_advanced(**params)
    assert any(m.model_id == scored.new["id"] for m in found)
    none_found = service.search_models_advanced(elements_all=["Au"])
    assert none_found == []
    dialog.close()
    dialog.deleteLater()
    parent.close()
    parent.deleteLater()


def test_batch_actions_button_click_opens_menu_without_bool_error(scored, monkeypatch):
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    page = data_manager_module.DataManagerWidget()
    page.resize(1120, 640)
    page.show()
    QApplication.processEvents()
    try:
        table = page.data_item_widget
        view = table._view
        root_model = table._model
        assert root_model.rowCount() >= 2
        view.selectAll()
        QApplication.processEvents()
        assert not table.batch_actions_button.isHidden()
        # Clicking emits clicked(bool); must not pass bool as QPoint to RoundMenu.exec!
        table.batch_actions_button.click()
        QApplication.processEvents()
        assert table._active_popup_menu is not None
        table._active_popup_menu.close()
        QApplication.processEvents()
    finally:
        page.close()
        page.deleteLater()


def test_validation_page_drops_extxyz_files_and_folders(scored, tmp_path):
    from PySide6.QtCore import QMimeData, QPointF, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent

    xyz_file = tmp_path / "sample.xyz"
    xyz_file.write_text(
        '1\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 energy=-4.0 pbc="T T T"\nFe 0 0 0\n',
        encoding="utf-8",
    )
    folder = tmp_path / "batch_dir"
    folder.mkdir()
    (folder / "a.xyz").write_text(xyz_file.read_text(encoding="utf-8"), encoding="utf-8")
    (folder / "b.extxyz").write_text(xyz_file.read_text(encoding="utf-8"), encoding="utf-8")

    page = data_manager_module.ValidationPage(service=scored.service)
    page.resize(1000, 700)
    page.show()
    QApplication.processEvents()
    dropped = []
    page.referencesDropped.disconnect(page.library_widget.import_dropped_references)
    page.referencesDropped.connect(lambda paths, from_folder: dropped.append((paths, from_folder)))
    try:
        # Single .xyz file drop
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(xyz_file))])
        enter = QDragEnterEvent(QPointF(200, 200).toPoint(), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        page.dragEnterEvent(enter)
        assert enter.isAccepted()
        assert not page.drop_overlay.isHidden()
        drop = QDropEvent(QPointF(200, 200), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        page.dropEvent(drop)
        assert drop.isAccepted()
        assert page.drop_overlay.isHidden()
        assert dropped == [([str(xyz_file)], False)]

        # Folder containing .xyz & .extxyz drop
        dropped.clear()
        mime_dir = QMimeData()
        mime_dir.setUrls([QUrl.fromLocalFile(str(folder))])
        drop_dir = QDropEvent(QPointF(200, 200), Qt.DropAction.CopyAction, mime_dir, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        import threading
        scans = []
        discover = data_manager_module._discover_drop

        def scan(*args):
            scans.append(threading.current_thread() is threading.main_thread())
            return discover(*args)

        with patch.object(data_manager_module, "_discover_drop", scan):
            page.dragEnterEvent(QDragEnterEvent(QPoint(1, 1), Qt.CopyAction, mime_dir, Qt.LeftButton, Qt.NoModifier))
            assert scans == []
            page.dropEvent(drop_dir)
        assert drop_dir.isAccepted()
        assert _wait_until(lambda: len(dropped) == 1)
        assert scans == [False]
        assert dropped[0][1] is True
        assert sorted(Path(p).name for p in dropped[0][0]) == ["a.xyz", "b.extxyz"]
    finally:
        page.close()
        page.deleteLater()


def test_opening_library_preserves_user_edits_in_legacy_nep_data(tmp_path, monkeypatch):
    from NepTrainKit.core.dataset.services import ModelService, ProjectService
    from NepTrainKit.core.validation.library import Library

    library = Library(tmp_path / "existing")
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(library.root))
    root = "https://gitlab.com/brucefan1983/nep-data"
    project = ProjectService(library.database).create_project("NEP-Data", "Catalog nep-data@2026.07.23. " + root)
    service = ModelService(library.database)
    model = service.add_version(project.id, "PbTe", "NEP", root + "/-/tree/main/PbTe")
    service.modify_model(model.id, notes="my result", tags=["recheck"], energy=2.5)

    page = data_manager_module.DataManagerWidget()
    assert page.open_library()
    saved, = page.model_service.get_models_by_project_id(None)
    assert (saved.notes, saved.energy, saved.tags[0].name) == ("my result", 2.5, "recheck")
    page.deleteLater()


def test_show_nep_handoff_requires_the_registered_bytes(scored, monkeypatch):
    library = scored.service.library
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(library.root))
    page = data_manager_module.DataManagerWidget()
    assert page.open_library()
    view = page.data_item_widget
    view.load_models_by_project(None)
    model = view.model_item_dict[scored.new["id"]]
    opened = QSignalSpy(page.openModelInShowNepRequested)
    source = Path(model.source_path)
    original = source.read_bytes()
    snapshot = library.object_path(model.content_hash)
    library.delete_object(model.content_hash)
    source.write_bytes(original + b"other weights")
    with patch.object(data_manager_module.MessageManager, "send_info_message"):
        assert not page.open_model_in_show_nep(model.model_id)
        assert not snapshot.exists()
        source.write_bytes(original)
        assert page.open_model_in_show_nep(model.model_id)
        assert Path(opened.at(0)[0]) == snapshot and snapshot.read_bytes() == original
        snapshot.chmod(0o600)
        snapshot.write_bytes(original + b"corrupt")
        assert not page.open_model_in_show_nep(model.model_id)
        assert opened.count() == 1
    page.deleteLater()


def test_advanced_search_keeps_matching_descendants_and_excludes_temporary(tmp_path, monkeypatch):
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(tmp_path / "library"))
    page = data_manager_module.DataManagerWidget()
    assert page.open_library()
    path = tmp_path / "nep.txt"
    path.write_text("nep4 2 Fe Co\n")
    project = page.project_service.create_project("FeCo")
    parent = page.model_service.add_version(project.id, "parent", "NEP", path)
    child = page.model_service.add_version(project.id, "child", "NEP", path, parent_id=parent.id)
    path.write_text("nep4 2 Fe Co\ntemporary")
    page.library_widget.service().capture_model(path, temporary=True)
    page._refresh_projects()
    view = page.data_item_widget
    view.on_search({"elements_all": ["Fe", "Co"]})
    assert list(view.model_item_dict) == [parent.id, child.id]
    assert view.model_item_dict[parent.id].children[0].model_id == child.id
    assert not view.filter_summary.isHidden() and "Fe" in view.filter_caption.text()
    view.clear_filters_button.click()
    assert view.search_params is None
    page.deleteLater()


def test_filter_summary_counts_and_actions_track_visible_selection(tmp_path, monkeypatch):
    from PySide6.QtCore import QItemSelectionModel

    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(tmp_path / "library"))
    page = data_manager_module.DataManagerWidget()
    page.resize(1220, 680)
    page.show()
    project = page.project_service.create_project("Demo")
    for name in ("alpha", "beta", "gamma"):
        page.model_service.add_version(project.id, name, "NEP", "/missing", tags=[name], force=0.0)
    page._refresh_projects()
    view = page.data_item_widget
    assert not view._view.isColumnHidden(4) and not view._view.isColumnHidden(6)
    assert view._view.isColumnHidden(3) and view._view.isColumnHidden(5)
    updates = QSignalSpy(page.statusSummaryChanged)
    view._view.setCurrentIndex(view._model.index(0, 1))
    # Ctrl-deselecting the focused row keeps the keyboard cursor on that row.
    selection = view._view.selectionModel()
    selection.select(view._model.index(1, 1), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    selection.select(view._model.index(0, 1), QItemSelectionModel.Deselect | QItemSelectionModel.Rows)
    assert view._selected_model_id() == view.selected_model_ids()[0] == view._model.index(1, 0).data()
    selection.clearSelection()
    assert view._selected_model_id() is None
    view._view.selectAll()
    assert page.status_summary_snapshot()["selected"] == 3
    view.tag_filter.setCurrentIndex(view.tag_filter.findData("gamma"))
    assert page.status_summary_snapshot()["selected"] == 1
    assert view.compare_selected_button.isHidden() and view.batch_actions_button.isHidden()
    assert view.detail_title.text() == "gamma"
    page.resize(825, 680)
    QApplication.processEvents()
    assert view.tag_filter.isHidden() and not view.filter_summary.isHidden()
    assert "gamma" in view.filter_caption.text()
    view.clear_filters_button.click()
    assert page.status_summary_snapshot()["visible"] == 3
    assert len(view.selected_model_ids()) == 1
    view.current_id = view.selected_model_ids()[0]
    view.set_suite_results([], [])
    view.comparing_only_button.setChecked(True)
    assert page.status_summary_snapshot()["visible"] == 1
    view.current_id = None
    view.set_suite_results([], [])
    assert not view.comparing_only_button.isChecked()
    assert page.status_summary_snapshot()["visible"] == 3
    assert updates.count() > 0
    page.close()
    page.deleteLater()


def test_reference_folder_picker_discovers_sources_in_batch_worker(scored, tmp_path, monkeypatch):
    import threading
    from NepTrainKit.ui.views import validation_controller
    from NepTrainKit.ui.widgets import reference_batch

    root = tmp_path / "experiments"
    for subdir in ("nested", ".hidden"):
        folder = root / subdir
        folder.mkdir(parents=True)
        (folder / "frames.EXTXYZ").write_text("invalid dataset")
    page = data_manager_module.ValidationPage(service=scored.service)
    monkeypatch.setattr(validation_controller, "run_native_file_dialog", lambda *args: str(root))
    discover = reference_batch.reference_files_in_folder
    scans = []

    def scan(*args):
        scans.append(threading.current_thread() is threading.main_thread())
        return discover(*args)

    def preview(dialog):
        assert _wait_until(lambda: dialog.task is None)
        assert [Path(row["path"]) for row in dialog.rows] == [root / "nested" / "frames.EXTXYZ"]
        assert dialog.suite.text() == root.name
        return False

    monkeypatch.setattr(reference_batch, "reference_files_in_folder", scan)
    monkeypatch.setattr(reference_batch.ReferenceBatchDialog, "exec", preview)
    page.library_widget.import_reference_batch(folder=True)
    assert scans == [False]
    page.deleteLater()
