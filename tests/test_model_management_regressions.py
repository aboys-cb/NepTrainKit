"""Model identity, registry edits, shared history and bounded scorecard queries."""

import datetime as dt
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget
from qfluentwidgets import ComboBox
from sqlalchemy import event, select
from test_validation_framework import MODEL_HEADER, _import, efv_frames
from test_validation_framework import make_service as make_service
from test_validation_framework import model_file as model_file

from NepTrainKit.config import Config
from NepTrainKit.core.dataset.models import BenchmarkRun, ModelVersion
from NepTrainKit.core.dataset.services import ModelService, ProjectService
from NepTrainKit.core.validation.library import VIEWER_MODEL_SECTION, sha256_file
from NepTrainKit.core.validation.service import ModelDraft
from NepTrainKit.ui.pages import show_nep
from NepTrainKit.ui.views import dataset_widget
from NepTrainKit.ui.widgets.dialog import ModelInfoMessageBox


@pytest.mark.parametrize("reason", ["unchanged", "weights", "dataset", "same_model", "missing"])
def test_viewer_cache_requires_current_dataset_and_weights(tmp_path, reason):
    path = tmp_path / "nep.txt"
    path.write_text(MODEL_HEADER + "old")
    data_path = tmp_path / "train.xyz"
    data_path.touch()
    structure = SimpleNamespace(now_indices=[0, 1])
    cached = SimpleNamespace(nep_txt_path=path, data_xyz_path=data_path, structure=structure,
                             _loaded_model_hash=sha256_file(path), select_index={0})
    current = SimpleNamespace(nep_txt_path=tmp_path / "nep_other.txt", data_xyz_path=data_path,
                              structure=structure, _loaded_model_hash="other", select_index=[1], reject_index={0})
    if reason in {"weights", "same_model"}:
        path.write_text(MODEL_HEADER + "updated")
    if reason == "same_model":
        current = cached
    if reason == "dataset":
        current.data_xyz_path = tmp_path / "test.xyz"
        current.data_xyz_path.touch()
    if reason == "missing":
        path.unlink()
    viewer = SimpleNamespace(nep_result_data=current, _available_nep_files=[path], _load_relay=None,
        _updating_nep_combo=False, _update_default_model_button=Mock(), _select_loaded_model=Mock(),
        _nep_result_cache={path.resolve(): cached}, _checked_potential=lambda path: path,
        struct_index_spinbox=SimpleNamespace(value=lambda: 1),
        set_dataset=Mock(side_effect=lambda **_: cached.select_index.clear()),
        _restore_selection=lambda selected: viewer.nep_result_data.select_index.update(selected),
        _reload_with_nep_file=Mock())
    show_nep.ShowNepWidget._on_nep_model_changed(viewer, 0)
    if reason == "unchanged":
        assert viewer.nep_result_data is cached
        viewer.set_dataset.assert_called_once_with(frame_index=1)
        assert cached.select_index == {1}
        assert cached.reject_index == {0}
        viewer._reload_with_nep_file.assert_not_called()
    else:
        viewer._reload_with_nep_file.assert_called_once_with(str(current.data_xyz_path), path)
        viewer.set_dataset.assert_not_called()
        assert not viewer._nep_result_cache


def test_explicit_dataset_load_clears_model_cache_even_in_same_folder(tmp_path, monkeypatch):
    path = tmp_path / "test.xyz"
    path.touch()
    viewer = SimpleNamespace(_nep_result_cache={tmp_path / "nep.txt": object()},
        _invalidate_background_jobs=Mock(), _refresh_export_actions=Mock(), _stop_playback=Mock(),
        _nep_options_for_open=Mock(), tr=lambda text: text)
    def cancel(_path, **kwargs):
        raise show_nep.DumpImportCancelled()
    monkeypatch.setattr(show_nep, "load_result_data", cancel)
    with patch.object(show_nep.MessageManager, "send_info_message"):
        show_nep.ShowNepWidget.check_nep_result(viewer, str(path))
    assert viewer._nep_result_cache == {}


def test_viewer_chooses_saved_potentials_and_persists_only_explicit_default(
    make_service, model_file, monkeypatch, tmp_path,
):
    service = make_service()
    saved = service.capture_model(model_file, name="Baseline")
    snapshot = service.library.object_path(saved["content_hash"])
    model_file.write_text(MODEL_HEADER + "next model")
    other = service.capture_model(model_file, name="Next")
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(service.library.root))
    viewer = show_nep.ShowNepWidget()
    manager = dataset_widget.ModelItemWidget()
    digest = saved["content_hash"]
    key = show_nep._DEFAULT_NEP_MODEL
    manager.model_item_dict[saved["id"]] = SimpleNamespace(model_kind="nep4", content_hash=digest)
    manager.model_item_dict[other["id"]] = SimpleNamespace(model_kind="nep4", content_hash=other["content_hash"])
    monkeypatch.setattr(manager, "_selected_model_id", lambda: other["id"])

    def open_row_menu(*, shown, enabled=True):
        class InspectMenu(dataset_widget.RoundMenu):
            def exec(self, _position):
                visibility = self.actions()[-1]
                icon = dataset_widget.FluentIcon.HIDE if shown and enabled else dataset_widget.FluentIcon.VIEW
                assert visibility.fluentIcon is icon
                assert not visibility.isCheckable()
                if not enabled:
                    assert visibility.text() == "Show in Show NEP (default potential)"
                else:
                    assert visibility.text() == ("Hide from Show NEP" if shown else "Show in Show NEP")
                assert visibility.isEnabled() == enabled
                if enabled:
                    visibility.trigger()

        with patch.object(dataset_widget, "RoundMenu", InspectMenu):
            manager.show_role_menu(saved["id"], QPoint())

    try:
        raw = tmp_path / "raw.xyz"
        assert viewer.nep_model_combo.isEnabled()
        assert snapshot not in viewer._available_nep_files
        assert viewer._nep_options_for_open(raw) == {"default_nep_path": show_nep.get_bundled_nep89_path()}
        open_row_menu(shown=False)
        assert Config.get(VIEWER_MODEL_SECTION, other["content_hash"]) is None
        viewer._update_nep_model_combo()
        assert snapshot in viewer._available_nep_files
        assert len(viewer._library_nep_models) == 1

        viewer.nep_model_combo.setCurrentIndex(viewer._available_nep_files.index(snapshot))
        assert viewer._nep_options_for_open(raw) == {"nep_txt_path": snapshot}
        assert Config.get("nep", key) is None
        QTest.mouseClick(viewer.default_model_button, Qt.MouseButton.LeftButton)
        assert Config.get("nep", key) == digest
        open_row_menu(shown=True, enabled=False)

        viewer.nep_model_combo.setCurrentIndex(0)
        assert viewer._nep_options_for_open(None) == {"default_nep_path": snapshot}
        assert "Baseline" in viewer.nep_model_combo.currentText()
        local = tmp_path / "nep.txt"
        local.touch()
        assert viewer._nep_options_for_open(raw) == {"nep_txt_path": local}
        QTest.mouseClick(viewer.default_model_button, Qt.MouseButton.LeftButton)
        assert Config.get("nep", key) is None
        open_row_menu(shown=True)
        viewer._update_nep_model_combo()
        assert snapshot not in viewer._available_nep_files

        viewer.nep_model_combo.setCurrentIndex(viewer._available_nep_files.index(show_nep._OUTPUTS_ONLY))
        assert viewer._nep_options_for_open(raw) == {"outputs_only": True}
    finally:
        Config.delete("nep", key)
        Config.delete(VIEWER_MODEL_SECTION, digest)
        manager.deleteLater()
        viewer.deleteLater()


@pytest.mark.parametrize("source", ["changed", "deleted"])
def test_viewer_never_associates_old_predictions_with_new_model_bytes(make_service, model_file, monkeypatch, source):
    service = make_service()
    old = service.capture_model(model_file)
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(service.library.root))
    if source == "changed":
        model_file.write_text(MODEL_HEADER + "retrained")
        service.capture_model(model_file)
    else:
        model_file.unlink()
    viewer = SimpleNamespace(nep_result_data=SimpleNamespace(
        nep_txt_path=model_file, _loaded_model_hash=old["content_hash"]), refresh_validation_chip=Mock())
    show_nep.ShowNepWidget._associate_model_version(viewer)
    assert viewer._validation_model_id == old["id"]
    assert viewer._validation_draft is None


@pytest.mark.parametrize("parent", ["self", "child", "grandchild", "missing"])
def test_model_rejects_parent_cycles_atomically(make_service, model_file, parent):
    service = make_service()
    root = service.capture_model(model_file)
    api = ModelService(service.db)
    child = api.add_version(root["project_id"], "child", "NEP", str(model_file), parent_id=root["id"])
    grandchild = api.add_version(root["project_id"], "grandchild", "NEP", str(model_file), parent_id=child.id)
    parent_id = {"self": root["id"], "child": child.id, "grandchild": grandchild.id, "missing": 999}[parent]
    with pytest.raises(ValueError):
        api.modify_model(root["id"], parent_id=parent_id, name="must not change", tags=["must not persist"])
    assert service.get_model(root["id"])["name"] == root["name"]
    tree = api.get_models_by_project_id(root["project_id"])
    assert [row.model_id for row in tree] == [root["id"]]
    assert tree[0].children[0].children[0].model_id == grandchild.id
    api.modify_model(grandchild.id, parent_id=root["id"])
    api.modify_model(child.id, parent_id=None)
    assert len(api.get_models_by_project_id(root["project_id"])) == 2


def test_parent_picker_excludes_model_and_descendants(make_service, model_file):
    service = make_service()
    root = service.capture_model(model_file)
    api = ModelService(service.db)
    child = api.add_version(root["project_id"], "child", "NEP", str(model_file), parent_id=root["id"])
    other = api.add_version(root["project_id"], "other", "NEP", str(model_file))
    host = QWidget()
    widget = dataset_widget.ModelItemWidget(host)
    widget.model_service = api
    widget.load_models_by_project(ProjectService(service.db).get_project_by_id(root["project_id"]))
    widget._view.setCurrentIndex(widget._model.index(0, 0))
    box = MagicMock()
    box.parent_combox = ComboBox()
    box.exec_.return_value = False
    with patch.object(dataset_widget, "ModelInfoMessageBox", return_value=box):
        widget.create_model(modify=True)
    assert [box.parent_combox.itemData(i) for i in range(box.parent_combox.count())] == [None, other.id]
    assert child.id in widget.model_item_dict
    host.close()


@pytest.mark.parametrize("parent_id,model_id", [(999, None), (999, 999)])
def test_model_creation_rejects_missing_or_self_parent(make_service, model_file, parent_id, model_id):
    service = make_service()
    original = service.capture_model(model_file)
    with pytest.raises(ValueError):
        ModelService(service.db).add_version(original["project_id"], "invalid", "NEP", str(model_file),
                                             parent_id=parent_id, id=model_id, tags=["rollback"])
    assert [row["id"] for row in service.models()] == [original["id"]]


def test_edit_from_ancestor_project_preserves_model_owner(make_service, model_file):
    service = make_service()
    projects = ProjectService(service.db)
    parent = projects.create_project("parent")
    child = projects.create_project("child", parent_id=parent.id)
    original = service.capture_model(model_file, project_id=child.id)
    ModelService(service.db).modify_model(original["id"], data_size=1234)
    host = QWidget()
    widget = dataset_widget.ModelItemWidget(host)
    widget.model_service = ModelService(service.db)
    widget.load_models_by_project(projects.get_project_by_id(parent.id))
    widget._view.setCurrentIndex(widget._model.index(0, 0))
    box = MagicMock()
    box.exec_.return_value = True
    box.get_dict.return_value = dict(name="renamed", model_type="NEP", model_path=str(model_file),
                                    notes="updated", tags=[], parent_id=None, data_size=None)
    with patch.object(dataset_widget, "ModelInfoMessageBox", return_value=box), \
         patch.object(dataset_widget.MessageManager, "send_success_message"):
        widget.create_model(modify=True)
    saved = service.get_model(original["id"])
    assert saved["project_id"] == child.id and saved["notes"] == "updated"
    assert saved["data_size"] == 1234
    host.close()


def test_missing_training_data_keeps_manual_errors_and_unknown_values(tmp_path):
    (tmp_path / "nep.txt").write_text(MODEL_HEADER)
    host = QWidget()
    box = ModelInfoMessageBox(host)
    box.train_path_edit.setText(str(tmp_path))
    assert all(box.get_dict()[key] is None for key in ("energy", "force", "virial", "data_size"))
    for control, value in ((box.energy_spinBox, "1.2"), (box.force_spinBox, "3.4"), (box.virial_spinBox, "5.6")):
        control.setText(value)
    with patch("NepTrainKit.ui.widgets.dialog.MessageManager.send_message_box"):
        box.check_path()
    assert [box.get_dict()[key] for key in ("energy", "force", "virial")] == [1.2, 3.4, 5.6]
    host.close()


@pytest.mark.parametrize("all_tags,any_tags,none_tags,expected", [
    (["Fe"], ["spin"], [], True),
    (["Fe", "spin"], ["spin", "Co"], [], True),
    (["Fe"], ["Co"], [], False),
    (["Fe", "Co"], ["spin"], [], False),
    (["Fe"], ["spin"], ["spin"], False),
    (["fe", "FE"], ["SPIN"], ["Co"], True),
])
def test_combined_tag_filters_are_independent(make_service, model_file, all_tags, any_tags, none_tags, expected):
    service = make_service()
    model = service.capture_model(model_file)
    api = ModelService(service.db)
    api.modify_model(model["id"], tags=["Fe", "spin"])
    found = api.search_models_advanced(tags_all=all_tags, tags_any=any_tags, tags_none=none_tags)
    assert [row.model_id for row in found] == ([model["id"]] if expected else [])


@pytest.mark.parametrize("action", ["gc", "model", "project"])
def test_deletion_preserves_shared_baseline_history(make_service, model_file, tmp_path, action):
    service = make_service()
    original = service.capture_model(model_file)
    benchmark = _import(service, tmp_path, efv_frames(), "shared")
    run = service.evaluate(original["id"], benchmark["id"])
    saved = service.save_model(ModelDraft.from_file(model_file), project_name="manual", name="v1")
    suite = service.create_suite("protected baseline", [benchmark["id"]])
    service.set_baseline(suite["id"], saved["id"])
    with service.db.session() as session:
        session.get(ModelVersion, original["id"]).last_seen_at = dt.datetime.utcnow() - dt.timedelta(days=90)
        session.commit()
    before = service.run_details(run)
    if action == "gc":
        preview = service.collect_garbage()
        assert preview["models"] == 1 and preview["results"] == 0
        assert service.latest_run(saved["id"], benchmark["id"])["model_id"] == original["id"]
        assert service.collect_garbage(dry_run=False) == {**preview, "dry_run": False}
    elif action == "model":
        ModelService(service.db).remove_model(original["id"])
    else:
        ProjectService(service.db).remove_project(original["project_id"])
    retained = service.latest_run(saved["id"], benchmark["id"])
    assert retained["id"] == run["id"] and retained["model_id"] == saved["id"]
    assert service.run_details(retained) == before
    assert service.get_suite(suite["id"])["baseline_model_id"] == saved["id"]
    assert service.library.open_object(saved["content_hash"]).is_file()


def test_deleting_model_subtree_never_transfers_runs_to_a_deleted_child(make_service, model_file, tmp_path):
    service = make_service()
    root = service.capture_model(model_file)
    api = ModelService(service.db)
    child = api.add_version(root["project_id"], "child", "NEP", str(model_file), parent_id=root["id"])
    service.snapshot_registered_models()
    survivor = service.save_model(ModelDraft.from_file(model_file), project_name="survivor", name="kept")
    benchmark = _import(service, tmp_path, efv_frames(), "subtree")
    first = service.evaluate(root["id"], benchmark["id"])
    second = service.evaluate(child.id, benchmark["id"], force=True)
    api.remove_model(root["id"])
    with service.db.session() as session:
        rows = list(session.scalars(select(BenchmarkRun)))
    assert {row.id for row in rows} == {first["id"], second["id"]}
    assert {row.model_id for row in rows} == {survivor["id"]}


def test_failed_delete_rolls_back_shared_run_transfer(make_service, model_file, tmp_path, monkeypatch):
    service = make_service()
    old = service.capture_model(model_file)
    benchmark = _import(service, tmp_path, efv_frames(), "rollback")
    run = service.evaluate(old["id"], benchmark["id"])
    new = service.save_model(ModelDraft.from_file(model_file), project_name="saved", name="kept")
    def fail_commit(_session):
        raise OSError("commit failed")
    with monkeypatch.context() as scoped:
        scoped.setattr(service.db.Session.class_, "commit", fail_commit)
        with pytest.raises(OSError):
            ModelService(service.db).remove_model(old["id"])
    assert service.get_model(old["id"])["id"] == old["id"]
    assert service.latest_run(new["id"], benchmark["id"])["model_id"] == old["id"]
    assert service.run_details(run)


def test_scorecard_batches_queries_and_matches_individual_history(make_service, model_file, tmp_path):
    service = make_service()
    models = []
    for i in range(20):
        model_file.write_text(MODEL_HEADER + str(i))
        models.append(service.capture_model(model_file))
    shared = service.save_model(ModelDraft.from_file(model_file), project_name="copy", name="shared")
    benchmarks = [_import(service, tmp_path, efv_frames(count=i + 1), str(i)) for i in range(3)]
    suite = service.create_suite("batch", [b["id"] for b in benchmarks])
    service.set_baseline(suite["id"], models[0]["id"])
    service.evaluate(models[0]["id"], benchmarks[0]["id"])
    service.evaluate(models[-1]["id"], benchmarks[0]["id"])
    with patch.object(service, "predictor_factory", side_effect=RuntimeError("failed prediction")):
        service.evaluate(models[1]["id"], benchmarks[1]["id"])
    queries = []
    def counted(*args):
        queries.append(args[2])
    event.listen(service.db.engine, "before_cursor_execute", counted)
    try:
        card = service.scorecard(suite["id"])
    finally:
        event.remove(service.db.engine, "before_cursor_execute", counted)
    assert len(queries) < 20
    assert shared["id"] in {row["model_id"] for row in card["rows"]}
    for row in card["rows"]:
        for column, cell in zip(card["columns"], row["cells"]):
            run = service.latest_run(row["model_id"], column["set_id"], protocol_version=column["protocol_version"])
            assert cell["status"] == (run["status"] if run else "missing")
            assert cell["run_id"] == (run["id"] if run else None)
            value = run["metrics"].get(column["metric"]) if run and run["status"] == "succeeded" else None
            assert cell["value"] == value


def test_search_models_advanced_avoids_n_plus_1_and_duplicate_children(make_service, model_file):
    service = make_service()
    projects = ProjectService(service.db)
    api = ModelService(service.db)
    proj = projects.create_project("lineage")

    root = api.add_version(proj.id, "root_model", "NEP", str(model_file), tags=["base"])
    child = api.add_version(proj.id, "child_model", "NEP", str(model_file), parent_id=root.id, tags=["base", "special"])
    grandchild = api.add_version(proj.id, "grandchild_model", "NEP", str(model_file), parent_id=child.id, tags=["base"])
    sibling = api.add_version(proj.id, "sibling_model", "NEP", str(model_file), tags=["base"])

    queries = []
    listener = lambda *args: queries.append(args[2])
    event.listen(service.db.engine, "before_cursor_execute", listener)
    try:
        found = api.search_models_advanced(project_id=proj.id)
    finally:
        event.remove(service.db.engine, "before_cursor_execute", listener)

    # Constant query count (models + selectin tags), zero N+1 lazy child queries.
    assert len(queries) <= 3
    # Children must be nested under root rather than duplicated at top level.
    assert [item.model_id for item in found] == [root.id, sibling.id]
    assert [c.model_id for c in found[0].children] == [child.id]
    assert [c.model_id for c in found[0].children[0].children] == [grandchild.id]

    # When only a child matches a filter, it surfaces as a top-level match.
    only_child = api.search_models_advanced(project_id=proj.id, tags_all=["special"])
    assert [item.model_id for item in only_child] == [child.id]
    assert only_child[0].children == []


def test_modify_model_commits_once_via_write_session(make_service, model_file, monkeypatch):
    service = make_service()
    saved = service.capture_model(model_file)
    api = ModelService(service.db)

    commits = []
    original_commit = service.db.Session.class_.commit

    def tracked_commit(self):
        commits.append(1)
        return original_commit(self)

    monkeypatch.setattr(service.db.Session.class_, "commit", tracked_commit)
    updated = api.modify_model(saved["id"], notes="single commit")
    assert updated.notes == "single commit"
    assert len(commits) == 1
