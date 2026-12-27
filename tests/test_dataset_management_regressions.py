"""Ownership, transactional imports, library publication and registry refresh."""

import datetime as dt
from hashlib import sha256
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import select

from test_validation_framework import FakePredictor, MODEL_HEADER, efv_frames, eos_frames, write_xyz, _import
from test_validation_framework import make_service as make_service, model_file as model_file
from NepTrainKit.core.dataset.catalog import import_dataset_catalog, parse_dataset_catalog
from NepTrainKit.core.dataset.models import BenchmarkRun, ModelVersion, Project, Tag
from NepTrainKit.core.dataset.services import ModelService, ProjectService
from NepTrainKit.core.validation import Library, ValidationService
from NepTrainKit.core.validation.service import ModelRemovedDuringValidation
from NepTrainKit.ui.pages import data_manager
from NepTrainKit.ui.views import dataset_widget
from NepTrainKit.ui.widgets.dialog import ModelInfoMessageBox
from NepTrainKit.ui.widgets.validation_dialogs import BenchmarkImportDialog


def test_version_deletion_stops_at_project_boundary_and_confirms_actual_losses(make_service, model_file, tmp_path):
    service = make_service()
    models, projects = ModelService(service.db), ProjectService(service.db)
    owner, outside = (projects.create_project(name) for name in ("owner", "outside"))
    root = service.capture_model(model_file, project_id=owner.id)
    child = models.add_version(owner.id, "child", "NEP", "/child", parent_id=root["id"])
    external = models.add_version(outside.id, "external", "NEP", "/external", parent_id=child.id)
    copy = service.capture_model(model_file, project_id=outside.id)
    benchmark = _import(service, tmp_path, efv_frames(), "ref", protocol="efv")
    with service.db.write_session() as session:
        for key in (root["id"], child.id):
            session.add(BenchmarkRun(id=str(key), model_id=key, set_id=benchmark["id"],
                                     protocol_version=1, status="failed"))
    impact = models.remove_model(root["id"], dry_run=True)
    assert impact.model_ids == {root["id"], child.id} and not impact.project_ids and impact.run_count == 1
    project_impact = projects.remove_project(owner.id, dry_run=True)
    assert project_impact.project_ids == {owner.id} and project_impact.run_count == 1
    extra = models.add_version(owner.id, "added during confirmation", "NEP", "/extra", parent_id=child.id)
    with pytest.raises(ValueError, match="selection has changed"):
        models.remove_model(root["id"], reviewed=impact)
    assert service.get_model(extra.id)["name"] == "added during confirmation"
    models.remove_model(root["id"], reviewed=models.remove_model(root["id"], dry_run=True))
    with service.db.session() as session:
        assert session.get(ModelVersion, external.id).parent_id is None
        assert session.get(BenchmarkRun, str(root["id"])).model_id == copy["id"]
        assert session.get(BenchmarkRun, str(child.id)) is None


def test_search_survives_tag_manager_and_page_navigation(registry):
    project = registry.project_service.create_project("project")
    for name in ("alpha", "beta"):
        registry.model_service.add_version(project.id, name, "NEP", "/missing", tags=[name])
    registry._refresh_projects()
    view = registry.data_item_widget
    view.on_search({"tags_any": ["alpha"]})
    with patch.object(dataset_widget, "TagManageDialog", return_value=Mock()):
        view.manage_tags()
    assert [row.name for row in view.model_item_dict.values()] == ["alpha"]
    registry.tag_service.update_tag(registry.tag_service.get_tags(name="alpha")[0].tag_id, name="renamed")
    registry._refresh_projects()
    assert not view.model_item_dict and view.project_filter.currentData() == "search"
    view.project_filter.setCurrentIndex(view.project_filter.findData(project.id))
    assert set(row.name for row in view.model_item_dict.values()) == {"alpha", "beta"}
    assert view.search_params is None


def test_running_job_protects_its_version_and_project_in_registry(registry, model_file):
    service = registry.library_widget.service()
    row = service.save_model(model_file, project_name="busy", name="running")
    other = service.save_model(model_file, project_name="independent", name="available")
    registry._refresh_projects()
    view, tree, workspace = registry.data_item_widget, registry.project_widget, registry.library_widget
    workspace._library_root = service.library.root
    workspace._run_names = {(row["id"], "reference"): "running"}
    with patch.object(workspace, "_run_task", object()), patch("NepTrainKit.ui.widgets.project_registry.MessageBox") as confirm:
        tree._view.setCurrentIndex(tree._model.index(0, 0))
        assert tree._view.currentIndex().internalPointer().data(1) == row["project_id"]
        tree.remove_project()
        view.load_models_by_project(registry.project_service.get_project_by_id(row["project_id"]))
        view._view.setCurrentIndex(view._model.index(0, 1))
        view.remove_model()
        assert service.get_model(row["id"])["name"] == "running"
        confirm.assert_not_called()
        view.load_models_by_project(registry.project_service.get_project_by_id(other["project_id"]))
        view._view.setCurrentIndex(view._model.index(0, 1))
        confirm.return_value.exec.return_value = 1
        view.remove_model()
        assert confirm.call_args.args[1].splitlines()[1:] == [
            "Projects to delete: 0", "Model versions to delete: 1", "Validation records to delete: 0",
        ]
        with pytest.raises(ValueError, match="Unknown model"):
            service.get_model(other["id"])


def test_deletion_during_prediction_discards_output_and_continues_other_jobs(make_service, tmp_path, model_file):
    from test_validation_ui import _wait_until
    from NepTrainKit.ui.views.model_library import ModelLibraryWidget

    service = make_service()
    other = service.save_model(model_file, project_name="batch", name="other")
    model_file.write_text(MODEL_HEADER + "delete")
    removed = service.save_model(model_file, project_name="batch", name="going away")
    first = _import(service, tmp_path, efv_frames(), "first", protocol="efv")
    second = _import(service, tmp_path, efv_frames(2), "second", protocol="efv")
    suite = service.create_suite("batch", [first["id"], second["id"]])
    start, resume = threading.Event(), threading.Event()
    class WaitingPredictor(FakePredictor):
        def predict(self, frames):
            start.set()
            assert resume.wait(10)
            return super().predict(frames)
    service.predictor_factory = lambda *_: WaitingPredictor()
    widget = ModelLibraryWidget(service=service)
    widget.open_scorecard(suite["id"], removed["id"])
    jobs = [(removed["id"], first["id"]), (removed["id"], second["id"]), (other["id"], second["id"])]
    task = widget._run_validation(jobs=jobs)
    try:
        assert task and _wait_until(start.is_set)
        ModelService(service.db).remove_model(removed["id"])
        model_file.write_text(MODEL_HEADER + "different weights")
        replacement = service.save_model(model_file, project_name="batch", name="reused ID")
        assert replacement["id"] == removed["id"]
    finally:
        resume.set()
    assert _wait_until(lambda: widget._run_task is None)
    assert [run["status"] for _, run in widget._run_records] == ["failed", "failed", "succeeded"]
    assert not widget._failed_jobs
    with service.db.session() as session:
        runs = session.scalars(select(BenchmarkRun)).all()
        assert len(runs) == 1 and runs[0].model_id == other["id"]
        assert {path.name for path in service.library.results_dir.glob("*.json")} == {Path(runs[0].result_path).name}
    widget.close()


@pytest.mark.parametrize("boundary", ["cached_result", "next_suite_item"])
def test_cached_and_queued_suite_results_check_version_identity(make_service, model_file, tmp_path, boundary):
    service = make_service()
    model = service.save_model(model_file, project_name="p", name="old")
    first = _import(service, tmp_path, efv_frames(), "first", protocol="efv")
    second = _import(service, tmp_path, efv_frames(2), "second", protocol="efv")
    suite = service.create_suite("two", [first["id"], second["id"]])
    assert service.evaluate(model["id"], first["id"])["status"] == "succeeded"

    def replace():
        ModelService(service.db).remove_model(model["id"])
        model_file.write_text(MODEL_HEADER + "replacement")
        same_id = service.save_model(model_file, project_name="p", name="new")
        assert same_id["id"] == model["id"]

    if boundary == "cached_result":
        def swap_before_cache_hit(*_):
            replace()
            return FakePredictor()
        service.predictor_factory = swap_before_cache_hit
        with pytest.raises(ModelRemovedDuringValidation):
            service.evaluate(model["id"], first["id"])
    else:
        def progress(index, *_):
            if index == 1:
                replace()
        with pytest.raises(ModelRemovedDuringValidation):
            service.run_suite(model["id"], suite["id"], progress=progress)
    assert service.latest_run(model["id"], second["id"]) is None


def test_project_delete_keeps_external_lineage_and_shared_history(make_service, model_file, tmp_path):
    service = make_service()
    projects, models = ProjectService(service.db), ModelService(service.db)
    a, b, c = (projects.create_project(name) for name in ("A", "B", "C"))
    nested = projects.create_project("A/nested", parent_id=a.id)
    owned = service.capture_model(model_file, project_id=a.id)
    local = models.add_version(project_id=nested.id, name="local", model_type="NEP", model_path="/local", parent_id=owned["id"])
    external = service.capture_model(model_file, project_id=b.id, auto=False)
    with service.db.session() as session:
        session.get(ModelVersion, external["id"]).parent_id = owned["id"]
        session.commit()
    other = models.add_version(project_id=b.id, name="other", model_type="NEP", model_path="/other", parent_id=local.id)
    descendant = models.add_version(project_id=c.id, name="descendant", model_type="NEP", model_path="/descendant", parent_id=external["id"])
    # A version may re-enter the deleted project after an external ancestor.
    reentered = models.add_version(project_id=a.id, name="reentered", model_type="NEP", model_path="/reentered", parent_id=external["id"])
    reference = _import(service, tmp_path, efv_frames(), "reference", protocol="efv")
    suite = service.create_suite("baseline survives", [reference["id"]])
    service.set_baseline(suite["id"], external["id"])
    with service.db.session() as session:
        session.add(BenchmarkRun(id="shared-run", model_id=owned["id"], set_id=reference["id"], protocol_version=1,
                                 status="succeeded", metrics={"energy_rmse": 0.}))
        session.commit()
    projects.remove_project(a.id)
    with service.db.session() as session:
        assert all(session.get(ModelVersion, key) is None for key in (owned["id"], local.id, reentered.id))
        assert session.get(ModelVersion, external["id"]).parent_id is None
        assert session.get(ModelVersion, other.id).parent_id is None
        assert session.get(ModelVersion, descendant.id).parent_id == external["id"]
        assert session.get(BenchmarkRun, "shared-run").model_id == external["id"]
    assert projects.get_project_by_id(a.id) is None
    assert projects.get_project_by_id(nested.id) is None
    assert projects.get_project_by_id(b.id).model_num == 2
    assert projects.get_project_by_id(c.id).model_num == 1
    assert service.get_suite(suite["id"])["baseline_model_id"] == external["id"]


def test_suite_membership_is_deduplicated_and_rolled_back_atomically(make_service, tmp_path):
    service = make_service()
    first = _import(service, tmp_path, efv_frames(), "first", protocol="efv")
    second = _import(service, tmp_path, efv_frames(2), "second", protocol="efv")
    for name in ("new", "new again"):
        with pytest.raises(ValueError, match="Unknown benchmark set"):
            service.create_suite(name, [first["id"], "missing"])
    assert service.suites() == []
    suite = service.create_suite("new", iter([first["id"], first["id"]]))
    service.add_to_suite(suite["id"], [first["id"], second["id"], second["id"]])
    assert [item["id"] for item in service.suite_sets(suite["id"])] == [first["id"], second["id"]]
    third = _import(service, tmp_path, efv_frames(3), "third", protocol="efv")
    with pytest.raises(ValueError, match="Unknown benchmark set"):
        service.add_to_suite(suite["id"], [third["id"], "missing"])
    assert [item["id"] for item in service.suite_sets(suite["id"])] == [first["id"], second["id"]]


@pytest.mark.parametrize("preserve_ids", [False, True])
def test_catalog_failure_rolls_back_project_models_and_tags_then_retries(make_service, monkeypatch, preserve_ids):
    service = make_service()
    projects, models = ProjectService(service.db), ModelService(service.db)
    previous = projects.create_project("previous")
    models.add_version(project_id=previous.id, name="keep", model_type="NEP", model_path="/keep", tags=["keep"], id=1000000)
    catalog = parse_dataset_catalog(
        {
            "schema_version": 1,
            "catalog_id": "rollback-test",
            "catalog_version": "1.0.0",
            "source": {"url": "https://example.invalid/catalog"},
            "project": {"name": "Rollback", "notes": "test"},
            "models": [
                {
                    "id": 1,
                    "name": "first",
                    "model_type": "NEP",
                    "model_path": "/first",
                    "tags": ["first"],
                },
                {
                    "id": 2,
                    "parent_id": 1,
                    "name": "second",
                    "model_type": "NEP",
                    "model_path": "/second",
                    "tags": ["second"],
                },
            ],
        }
    )
    original = models.add_version
    calls = []
    def fail_second(**kwargs):
        created = original(**kwargs)
        calls.append(created.id)
        if len(calls) == 2:
            raise OSError("injected after flush")
        return created
    with monkeypatch.context() as scoped:
        scoped.setattr(models, "add_version", fail_second)
        with pytest.raises(OSError, match="after flush"):
            import_dataset_catalog(catalog, projects, models, preserve_catalog_ids=preserve_ids)
    with service.db.session() as session:
        assert [row.name for row in session.scalars(select(Project))] == ["previous"]
        assert [row.name for row in session.scalars(select(ModelVersion))] == ["keep"]
        assert [row.name for row in session.scalars(select(Tag))] == ["keep"]
    result = import_dataset_catalog(catalog, projects, models, preserve_catalog_ids=preserve_ids)
    assert result.imported_models == len(catalog.models)
    assert projects.get_project_by_id(previous.id).model_num == 1


@pytest.mark.parametrize("protocol,frames", [("response", efv_frames), ("eos", eos_frames)])
@pytest.mark.parametrize("change", [False, True])
def test_large_copy_confirmation_keeps_the_reviewed_bytes(make_service, tmp_path, monkeypatch, protocol, frames, change):
    service = make_service()
    path = write_xyz(tmp_path / "preview.xyz", frames())
    reviewed = path.read_bytes()
    dialog = BenchmarkImportDialog(suite_name="plan")
    dialog.protocol_combo.setCurrentIndex(dialog.protocol_combo.findData(protocol))
    dialog.load_file(path)
    if protocol == "response":
        dialog.analysis_editor.set_settings({"mode": "slices"})
    if protocol == "eos":
        dialog.group_field_combo.setCurrentIndex(dialog.group_field_combo.findData(""))
    assert dialog.yesButton.isEnabled()
    original = service.import_set
    monkeypatch.setattr(service, "import_set", lambda path, **kwargs: original(path, max_bytes=1, **kwargs))
    def confirm(_error):
        if change:
            write_xyz(path, frames()[:2])
        return True
    if change:
        with pytest.raises(ValueError, match="file changed"):
            dialog.import_into(service, confirm)
        assert service.sets() == service.suites() == []
    else:
        imported = dialog.import_into(service, confirm)
        assert imported[0]["object_hash"] == sha256(reviewed).hexdigest()
        assert len(service.set_frames(imported[0]["id"])) == len(frames())
        assert len(service.suite_sets(service.suites()[0]["id"])) == 1


def _collect_while_publishing(service, operation, method):
    collector = ValidationService(Library(service.library.root))
    published, release, started, done = (threading.Event() for _ in range(4))
    results, errors = [], []
    original = getattr(service.library, method)
    def pause(*args, **kwargs):
        result = original(*args, **kwargs)
        published.set()
        assert release.wait(10)
        return result
    def publish():
        try:
            results.append(operation())
        except BaseException as error:
            errors.append(error)
    def collect():
        started.set()
        try:
            collector.collect_garbage(dry_run=False)
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()
    with patch.object(service.library, method, pause):
        writer = threading.Thread(target=publish)
        cleanup = threading.Thread(target=collect)
        writer.start()
        try:
            assert published.wait(5)
            cleanup.start()
            assert started.wait(2)
            assert not done.wait(.1), "GC must wait for publication and its DB reference"
        finally:
            release.set()
            writer.join(10)
            if cleanup.ident is not None:
                cleanup.join(10)
    assert not writer.is_alive() and not cleanup.is_alive()
    assert not errors
    return results[0]


@pytest.mark.parametrize("kind", ["reference", "model", "result"])
def test_gc_waits_for_each_publication_and_registration(make_service, model_file, tmp_path, kind):
    service = make_service()
    if kind == "reference":
        path = write_xyz(tmp_path / "reference.xyz", efv_frames())
        record = _collect_while_publishing(service,
            lambda: service.import_set(path, name="reference", provenance={}, protocol="efv"), "put_bytes")
        assert len(service.set_frames(record["id"])) == 4
    elif kind == "model":
        record = _collect_while_publishing(service, lambda: service.capture_model(model_file, auto=False), "put_bytes")
        assert service.model_file(record["id"]).read_bytes() == model_file.read_bytes()
    else:
        model = service.capture_model(model_file, auto=False)
        reference = _import(service, tmp_path, efv_frames(), "reference", protocol="efv")
        record = _collect_while_publishing(service, lambda: service.evaluate(model["id"], reference["id"]), "write_result")
        assert record["status"] == "succeeded"
        assert service.run_details(record)["details"]


def test_cross_process_import_is_not_collected(make_service, tmp_path):
    service = make_service()
    path = write_xyz(tmp_path / "reference.xyz", efv_frames())
    marker = tmp_path / "published"
    script = '''
import runpy, sys
runpy.run_path('tests/conftest.py')
from pathlib import Path
from NepTrainKit.core.validation import Library, ValidationService
service = ValidationService(Library(sys.argv[1]))
original = service.library.put_bytes
def pause(data):
    digest = original(data)
    Path(sys.argv[3]).touch()
    assert sys.stdin.readline().strip() == 'continue'
    return digest
service.library.put_bytes = pause
record = service.import_set(sys.argv[2], name='cross-process', provenance={}, protocol='efv')
print(record['id'], flush=True)
'''
    process = subprocess.Popen([sys.executable, "-c", script, str(service.library.root), str(path), str(marker)],
        cwd=Path(__file__).resolve().parents[1], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    done, started = threading.Event(), threading.Event()
    errors = []
    def collect():
        started.set()
        try:
            service.collect_garbage(dry_run=False)
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()
    cleanup = threading.Thread(target=collect)
    try:
        deadline = time.monotonic() + 15
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert marker.exists()
        cleanup.start()
        assert started.wait(2)
        assert not done.wait(.1)
        output, error = process.communicate("continue\n", timeout=15)
        assert process.returncode == 0, error
        cleanup.join(10)
        assert not cleanup.is_alive() and not errors
        record = service.get_set(output.strip().splitlines()[-1])
        assert len(service.set_frames(record["id"])) == 4
    finally:
        if process.poll() is None:
            process.communicate("continue\n", timeout=15)
        if cleanup.ident is not None:
            cleanup.join(10)


def test_gc_deletion_failure_does_not_restore_pruned_model_rows(make_service, model_file, monkeypatch):
    service = make_service()
    model = service.capture_model(model_file)
    with service.db.session() as session:
        session.get(ModelVersion, model["id"]).last_seen_at = dt.datetime.utcnow() - dt.timedelta(days=40)
        session.commit()
    original = service.library.delete_object
    def delete_then_fail(digest):
        original(digest)
        raise OSError("injected cleanup failure")
    monkeypatch.setattr(service.library, "delete_object", delete_then_fail)
    with pytest.raises(OSError, match="cleanup failure"):
        service.collect_garbage(dry_run=False)
    with pytest.raises(ValueError, match="Unknown model"):
        service.get_model(model["id"])
    monkeypatch.setattr(service.library, "delete_object", original)
    assert service.collect_garbage(dry_run=False)["objects"] == 0


def test_gc_rechecks_publications_between_pruning_and_file_deletion(make_service, tmp_path, monkeypatch):
    service = make_service()
    publisher = ValidationService(Library(service.library.root))
    path = write_xyz(tmp_path / "new-reference.xyz", efv_frames())
    service.library.put_bytes(path.read_bytes())
    original = service.db.write_session
    calls, records = [], []
    @contextmanager
    def interleaved():
        calls.append(1)
        with original() as session:
            yield session
        if len(calls) == 1:
            records.append(publisher.import_set(path, name="new", provenance={}, protocol="efv"))
    monkeypatch.setattr(service.db, "write_session", interleaved)
    assert service.collect_garbage(dry_run=False)["objects"] == 0
    assert len(service.set_frames(records[0]["id"])) == 4


def test_result_write_failure_is_recorded_and_releases_transaction(make_service, model_file, tmp_path):
    service = make_service()
    model = service.capture_model(model_file, auto=False)
    reference = _import(service, tmp_path, efv_frames(), "reference", protocol="efv")
    with patch.object(service.library, "write_result", side_effect=OSError("injected disk full")):
        failed = service.evaluate(model["id"], reference["id"])
    assert failed["status"] == "failed" and "disk full" in failed["error"]
    assert failed["result_path"] == ""
    retried = service.evaluate(model["id"], reference["id"])
    assert retried["status"] == "succeeded"
    assert service.run_details(retried)["details"]


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(tmp_path / "ui-library"))
    page = data_manager.DataManagerWidget()
    assert page.open_library()
    page.library_widget.refresh = Mock()
    yield page
    page.close()
    page.deleteLater()


def test_duplicate_project_name_keeps_original_and_allows_retry(registry):
    from NepTrainKit.ui.widgets.dialog import ProjectInfoMessageBox

    projects = registry.project_service
    first = projects.create_project("A")
    projects.create_project("B")
    dialog = ProjectInfoMessageBox(registry)
    dialog.existing_names = {"B"}
    dialog.project_name.setText(" B ")
    assert not dialog.validate() and not dialog.name_error.isHidden()
    with pytest.raises(ValueError, match="Project name already exists"):
        projects.modify_project(first.id, "B")
    assert projects.get_project_by_id(first.id).name == "A"
    dialog.project_name.setText("C")
    assert dialog.validate() and dialog.name_error.isHidden()
    projects.modify_project(first.id, "C")
    assert projects.get_project_by_id(first.id).name == "C"


def test_moved_project_reloads_the_selected_scope(registry):
    projects, models = registry.project_service, registry.model_service
    parent, other = projects.create_project("Parent"), projects.create_project("Other")
    child = projects.create_project("Child", parent_id=parent.id)
    version = models.add_version(project_id=child.id, name="version", model_type="NEP", model_path="/unavailable")
    registry.project_widget.load_all_projects()
    registry.data_item_widget.load_models_by_project(projects.get_project_by_id(parent.id))
    assert version.id in registry.data_item_widget.model_item_dict
    projects.modify_project(child.id, "Child", parent_id=other.id)
    registry.project_widget.projectsChanged.emit()
    assert registry.data_item_widget.model_item_dict == {}
    assert registry.data_item_widget.project.model_num == 0
    registry.data_item_widget.load_models_by_project(projects.get_project_by_id(other.id))
    assert version.id in registry.data_item_widget.model_item_dict


@pytest.mark.parametrize("change", ["rename", "delete"])
def test_tag_manager_refresh_prevents_stale_tags_on_note_save(registry, change):
    project = registry.project_service.create_project("Project")
    version = registry.model_service.add_version(project_id=project.id, name="version", model_type="NEP", model_path="/unavailable", tags=["old"])
    registry.project_widget.load_all_projects()
    view = registry.data_item_widget
    view.load_models_by_project(registry.project_service.get_project_by_id(project.id))
    tag = registry.tag_service.get_tags(name="old")[0]
    dialog = Mock()
    if change == "rename":
        dialog.exec_.side_effect = lambda: registry.tag_service.update_tag(tag.tag_id, name="new")
    else:
        dialog.exec_.side_effect = lambda: registry.tag_service.remove_tag(tag.tag_id)
    with patch.object(dataset_widget, "TagManageDialog", return_value=dialog):
        view.manage_tags()
    expected = ["new"] if change == "rename" else []
    assert [item.name for item in view.model_item_dict[version.id].tags] == expected
    view._view.setCurrentIndex(view._model.index(0, 0))
    class NoteEditor(ModelInfoMessageBox):
        def exec_(self):
            self.model_note_edit.setPlainText("only notes edited")
            return True
    with patch.object(dataset_widget, "ModelInfoMessageBox", NoteEditor):
        view.create_model(modify=True)
    current = registry.model_service.get_models_by_project_id(project.id)[0]
    assert current.notes == "only notes edited"
    assert [item.name for item in current.tags] == expected
    assert not registry.tag_service.get_tags(name="old")


def test_database_enables_wal_mode_and_busy_timeout(tmp_path):
    import sqlite3
    from NepTrainKit.core.dataset.database import Database

    db_path = tmp_path / "wal_check.db"
    db = Database(db_path)
    try:
        with db.engine.connect() as conn:
            journal = conn.exec_driver_sql("PRAGMA journal_mode;").scalar_one()
            busy_timeout = conn.exec_driver_sql("PRAGMA busy_timeout;").scalar_one()
        assert str(journal).lower() == "wal"
        assert int(busy_timeout) == 5000
    finally:
        db.engine.dispose()

    # Re-opening an existing DB via migrate() also preserves WAL mode.
    legacy_path = tmp_path / "legacy_rollback.db"
    raw = sqlite3.connect(str(legacy_path))
    raw.execute("PRAGMA journal_mode=DELETE;")
    raw.execute("CREATE TABLE keep_me (id INTEGER PRIMARY KEY);")
    raw.execute("PRAGMA user_version=4;")
    raw.commit()
    raw.close()

    migrated = Database(legacy_path)
    try:
        with migrated.engine.connect() as conn:
            journal = conn.exec_driver_sql("PRAGMA journal_mode;").scalar_one()
        assert str(journal).lower() == "wal"
    finally:
        migrated.engine.dispose()


def test_legacy_mlpman_adoption_uses_sqlite_backup_with_open_wal_writer(tmp_path, monkeypatch):
    import sqlite3
    from NepTrainKit.core.dataset.database import Database
    import NepTrainKit.core.validation.library as library_module

    monkeypatch.delenv(library_module.ENV_VAR, raising=False)
    monkeypatch.setattr(library_module, "get_user_config_path", lambda *a, **kw: tmp_path)

    legacy_db_path = tmp_path / "mlpman.db"
    legacy_db = Database(legacy_db_path)
    ProjectService(legacy_db).create_project("baseline")

    # Open a second connection in WAL mode, write a committed row without checkpointing,
    # and hold a read transaction open so the committed frame remains in the -wal file.
    reader = sqlite3.connect(str(legacy_db_path))
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM projects").fetchone()
    ProjectService(legacy_db).create_project("in_wal_only")

    try:
        library = Library()
        adopted_projects = ProjectService(library.database).search_projects()
        names = {item.name for item in adopted_projects}
        assert {"baseline", "in_wal_only"} <= names
    finally:
        reader.rollback()
        reader.close()
        legacy_db.engine.dispose()
        if library._database is not None:
            library._database.engine.dispose()


def test_project_search_avoids_n_plus_1_and_duplicate_children(tmp_path):
    from sqlalchemy import event
    from NepTrainKit.core.dataset.database import Database

    db = Database(tmp_path / "project_tree.db")
    try:
        projects = ProjectService(db)
        models = ModelService(db)
        root_a = projects.create_project("root_a")
        child_a = projects.create_project("child_a", parent_id=root_a.id)
        grand_a = projects.create_project("grand_a", parent_id=child_a.id)
        root_b = projects.create_project("root_b")
        child_b = projects.create_project("child_b", parent_id=root_b.id)
        models.add_version(grand_a.id, "m1", "NEP", "/m1")
        models.add_version(child_a.id, "m2", "NEP", "/m2")
        models.add_version(child_b.id, "m3", "NEP", "/m3")

        queries: list[str] = []
        listener = lambda *args: queries.append(args[2])
        event.listen(db.engine, "before_cursor_execute", listener)
        try:
            unfiltered = projects.search_projects()
            unfiltered_query_count = len(queries)
            queries.clear()
            filtered_roots = projects.search_projects(parent_id=None)
            filtered_query_count = len(queries)
        finally:
            event.remove(db.engine, "before_cursor_execute", listener)

        assert unfiltered_query_count == 1
        assert filtered_query_count <= 3
        assert [p.name for p in unfiltered] == ["root_a", "root_b"]
        assert [p.name for p in filtered_roots] == ["root_a", "root_b"]
        assert unfiltered[0].model_num == 2
        assert unfiltered[0].children[0].name == "child_a"
        assert unfiltered[0].children[0].model_num == 2
        assert unfiltered[0].children[0].children[0].name == "grand_a"
        assert unfiltered[0].children[0].children[0].model_num == 1
        assert unfiltered[1].model_num == 1
        assert unfiltered[1].children[0].name == "child_b"

        sub = projects.get_project_by_id(child_a.id)
        assert sub is not None
        assert sub.name == "child_a"
        assert sub.model_num == 2
        assert [c.name for c in sub.children] == ["grand_a"]
    finally:
        db.engine.dispose()


def test_orm_timestamp_defaults_are_naive_utc_without_deprecation_warnings(tmp_path):
    import warnings
    from NepTrainKit.core.dataset.database import Database
    from NepTrainKit.core.dataset.models import Event

    db = Database(tmp_path / "timestamps.db")
    try:
        projects = ProjectService(db)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            proj = projects.create_project("ts_proj")
            with db.write_session() as session:
                session.add(Event(entity_type="project", entity_id=proj.id, action="test"))
        utcnow_warnings = [w for w in caught if "utcnow" in str(w.message)]
        assert utcnow_warnings == []
        with db.session() as session:
            stored = session.get(Project, proj.id)
            assert stored.created_at.tzinfo is None
            assert stored.updated_at.tzinfo is None
    finally:
        db.engine.dispose()
