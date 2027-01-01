"""ShowNEP load ownership, export snapshots, edits and navigation boundaries."""

import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.io import read
from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from NepTrainKit.config import Config
from NepTrainKit.core.io import NepTrainResultData
from NepTrainKit.core.io.base import NepPlotData, ResultData, SignalHook, StructureData, StructureSyncRule
from NepTrainKit.core.io.importers import ase_atoms_to_structure
from NepTrainKit.core.search import StructureFilterEngine
from NepTrainKit.core.types import FilterField, SearchType, StructureFilterCondition, StructureFilterSpec, TextMatchMode
from NepTrainKit.ui.controllers.structure_filter_controller import StructureFilterController
from NepTrainKit.ui.pages import show_nep


def test_frame_index_text_fits_and_accepts_keyboard_input(monkeypatch):
    app = QApplication.instance()
    monkeypatch.setattr(show_nep.ShowNepWidget, "show_current_structure", lambda *_: None)
    host = QWidget()
    widget = show_nep.ShowNepWidget(host)
    try:
        host.resize(1200, 720)
        widget.resize(host.size())
        host.show()
        widget.show()
        spin = widget.struct_index_spinbox
        spin.setEnabled(True)
        spin.setMaximum(2447)
        spin.setValue(2447)
        app.processEvents()
        editor = spin.lineEdit()
        assert editor.width() >= editor.fontMetrics().horizontalAdvance("2447") + 4

        editor.selectAll()
        QTest.keyClicks(editor, "1097")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        assert spin.value() == 1097
    finally:
        host.close()
        host.deleteLater()


class LoadHarness(show_nep.ShowNepWidget):
    def __init__(self):
        QWidget.__init__(self)
        self.nep_result_data = object()
        self.load_thread = self._load_relay = self._loading_data = self._pending_load = None
        self._initial_loading = self._load_cancel_requested = False

    def _stop_playback(self):
        pass

    def _invalidate_background_jobs(self):
        pass

    def _refresh_export_actions(self):
        pass


class GatedResult:
    def __init__(self, *, succeeds=True, released=False, status_message=None):
        self.loadFinishedSignal = SignalHook()
        self.predictionStatusSignal = SignalHook()
        self.updateInfoSignal = SignalHook()
        self.load_flag = False
        self.succeeds = succeeds
        self.status_message = status_message
        self.load_thread_id = None
        self.started = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()
        if released:
            self.release.set()

    def request_cancel(self):
        self.cancelled.set()

    def load(self):
        self.load_thread_id = threading.get_ident()
        self.started.set()
        if self.status_message is not None:
            self.predictionStatusSignal.emit(self.status_message)
        self.release.wait(3)
        self.load_flag = self.succeeds and not self.cancelled.is_set()
        self.loadFinishedSignal.emit()


class LoadTip(QObject):
    closedSignal = Signal()

    def __init__(self):
        super().__init__()
        self.closed = False
        self.success = False
        self.contents = []
        self.content_thread_ids = []

    def close(self):
        self.closed = True
        self.closedSignal.emit()

    def setState(self, value):
        self.success = value

    def setContent(self, message):
        self.contents.append(message)
        self.content_thread_ids.append(threading.get_ident())


def pump_until(predicate):
    deadline = time.monotonic() + 4
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.001)
    assert predicate()


def test_cancel_is_nonblocking_and_only_latest_load_publishes():
    main_tid = threading.get_ident()
    viewer = LoadHarness()
    old = viewer.nep_result_data
    first = GatedResult()
    skipped = GatedResult(released=True)
    latest = GatedResult(released=True, status_message="Running NEP prediction: 1/2 structures")
    tips = [LoadTip() for _ in range(3)]
    published = []
    publish_tids = []
    timer = QTimer()
    ticks = []
    timer.timeout.connect(lambda: ticks.append(1))
    try:
        viewer._start_result_load(first, tips[0], (lambda: published.append(first),))
        pump_until(first.started.is_set)
        viewer._queue_after_load(lambda: viewer._start_result_load(skipped, tips[1], ()))
        viewer._queue_after_load(
            lambda: viewer._start_result_load(
                latest,
                tips[2],
                (lambda: (published.append(latest), publish_tids.append(threading.get_ident())),),
            )
        )
        assert first.cancelled.is_set()
        assert not first.release.is_set()
        assert viewer.nep_result_data is old
        timer.start(1)
        pump_until(lambda: bool(ticks))
        assert not latest.started.is_set()
        first.release.set()
        pump_until(lambda: viewer._load_relay is None)
        assert not skipped.started.is_set()
        assert published == [latest]
        assert publish_tids == [main_tid]
        assert viewer.nep_result_data is latest
        assert tips[0].closed and tips[2].success
        assert first.load_thread_id != main_tid
        assert latest.load_thread_id != main_tid
        assert tips[2].contents == ["Running NEP prediction: 1/2 structures"]
        assert tips[2].content_thread_ids == [main_tid]
        # Relay detached its hooks on completion; late emits must not hit deleted QObject.
        QApplication.processEvents()
        latest.predictionStatusSignal.emit("late status after cleanup")
        latest.loadFinishedSignal.emit()
    finally:
        timer.stop()
        first.release.set()
        pump_until(lambda: viewer._load_relay is None)
        viewer.deleteLater()


def test_update_info_signal_marshals_cross_thread_emits_to_gui_thread():
    from NepTrainKit.ui.views.show_nep import loader as show_nep_loader

    main_tid = threading.get_ident()
    received_tids: list[int] = []
    relay = show_nep_loader._UpdateInfoRelay(lambda: received_tids.append(threading.get_ident()))
    signal = SignalHook()
    signal.connect(relay.notify)

    try:
        # Same-thread emit runs synchronously on GUI thread
        signal.emit()
        assert received_tids == [main_tid]

        # Background-thread emit marshals onto GUI thread via Qt QueuedConnection
        worker = threading.Thread(target=signal.emit)
        worker.start()
        worker.join(timeout=3)
        pump_until(lambda: len(received_tids) == 2)
        assert received_tids == [main_tid, main_tid]
    finally:
        signal.disconnect()
        relay.deleteLater()


@pytest.mark.parametrize("outcome", ["failure", "cancel", "closing"])
def test_failed_or_cancelled_load_preserves_displayed_dataset(outcome):
    viewer = LoadHarness()
    old = viewer.nep_result_data
    result = GatedResult(succeeds=outcome != "failure")
    tip = LoadTip()
    published = Mock()
    try:
        viewer._start_result_load(result, tip, (published,))
        pump_until(result.started.is_set)
        pending = Mock()
        if outcome == "cancel":
            tip.close()
        elif outcome == "closing":
            viewer._thread_shutdown = SimpleNamespace(closing=True)
            viewer._pending_load = pending
        result.release.set()
        pump_until(lambda: viewer._load_relay is None)
        assert viewer.nep_result_data is old
        assert tip.closed
        published.assert_not_called()
        pending.assert_not_called()
        assert not viewer._is_busy()
    finally:
        result.release.set()
        pump_until(lambda: viewer._load_relay is None)
        viewer.deleteLater()


def test_obsolete_completion_cannot_publish_and_always_releases_references():
    callback, finish = Mock(), Mock()
    relay = show_nep._LoadCompletionRelay(LoadTip(), SimpleNamespace(load_flag=True), (callback,),
        is_current=lambda: False, on_finished=finish)
    relay.handle_finished()
    callback.assert_not_called()
    finish.assert_called_once()
    assert relay._result_data is None


def test_cancelled_switch_restores_loaded_model_label(tmp_path):
    from qfluentwidgets import ComboBox
    viewer = LoadHarness()
    viewer.nep_model_combo = ComboBox(viewer)
    viewer._update_default_model_button = Mock()
    viewer._available_nep_files = [tmp_path / "A.txt", tmp_path / "B.txt"]
    viewer.nep_model_combo.addItems(["A", "B"])
    viewer.nep_model_combo.setCurrentIndex(1)
    viewer.nep_result_data = SimpleNamespace(nep_txt_path=viewer._available_nep_files[0])
    changed = Mock()
    viewer.nep_model_combo.currentIndexChanged.connect(changed)
    try:
        viewer._select_loaded_model()
        assert viewer.nep_model_combo.currentIndex() == 0
        changed.assert_not_called()
    finally:
        viewer.deleteLater()


def test_imported_deepmd_outputs_allow_selecting_the_same_potential_for_calculation(tmp_path):
    from qfluentwidgets import ComboBox

    model = tmp_path / "nep.txt"
    model.write_text("example weights", encoding="utf-8")
    data = SimpleNamespace(
        nep_txt_path=model, data_xyz_path=tmp_path, uses_imported_predictions=True,
        _loaded_model_hash=show_nep._model_file_digest(model),
    )
    viewer = LoadHarness()
    viewer.nep_result_data = data
    viewer.nep_model_combo = ComboBox(viewer)
    viewer.nep_model_combo.setPlaceholderText("View data only")
    viewer.nep_model_combo.addItem(model.name)
    viewer._available_nep_files = [model]
    viewer._nep_result_cache = {model: data}
    viewer._updating_nep_combo = False
    viewer._update_default_model_button = Mock()
    viewer._checked_potential = lambda path: path
    viewer._reload_with_nep_file = Mock()
    try:
        viewer._select_loaded_model()
        assert viewer.nep_model_combo.currentIndex() == -1
        assert viewer.nep_model_combo.text() == "View data only"
        viewer._on_nep_model_changed(0)
        viewer._reload_with_nep_file.assert_called_once_with(str(tmp_path), model)
        assert model not in viewer._nep_result_cache
    finally:
        viewer.deleteLater()


def test_tace_model_switch_preserves_predictions_isolates_cache_and_updates_descriptors(tmp_path):
    from qfluentwidgets import ComboBox
    from NepTrainKit.core.io.tace import TaceResultData

    xyz_path = tmp_path / "predict.xyz"
    shutil.copy(Path(__file__).parent / "data/tace/predict_no_mforce.xyz", xyz_path)
    model_a = tmp_path / "nep_a.txt"
    model_b = tmp_path / "nep_b.txt"
    model_a.write_text("nep4 model A\n", encoding="utf-8")
    model_b.write_text("nep4 model B\n", encoding="utf-8")

    tace_a = TaceResultData.from_path(xyz_path, nep_txt_path=model_a)
    tace_a.calculator_factory = lambda _: SimpleNamespace(
        descriptors=lambda frames, **kw: np.full((len(frames), 2), 1.0, dtype=np.float32),
        predict=lambda _frames: (_ for _ in ()).throw(AssertionError("TACE must never call NEP predict")),
    )
    tace_a.load()
    assert tace_a.load_flag
    tace_a._loaded_model_hash = show_nep._model_file_digest(model_a)

    viewer = LoadHarness()
    viewer.nep_result_data = tace_a
    viewer.nep_model_combo = ComboBox(viewer)
    viewer.nep_model_combo.setFixedWidth(220)
    viewer.default_model_button = Mock()
    viewer._library_nep_models = {}
    viewer._available_nep_files = [model_a.resolve(), model_b.resolve()]
    viewer.nep_model_combo.addItems([model_a.name, model_b.name])
    viewer._nep_result_cache = {}
    viewer._updating_nep_combo = False
    viewer._checked_potential = lambda path: path
    viewer._reload_with_nep_file = Mock()
    viewer.refresh_validation_chip = Mock()
    try:
        # Imported TACE predictions must not bind a NEP model to validation scorecard.
        viewer._associate_model_version()
        assert viewer._validation_draft is None
        assert viewer._validation_hash is None
        assert viewer._validation_model_id is None

        # Combo must not falsely select NEP as prediction model, and must explain provenance.
        viewer._select_loaded_model()
        assert viewer.nep_model_combo.currentIndex() == -1
        assert "TACE" in viewer.nep_model_combo.text()
        assert "imported TACE outputs" in viewer.nep_model_combo.toolTip()
        assert model_a.name in viewer.nep_model_combo.toolTip()

        # Selecting the same already-loaded descriptor model is a no-op for TACE.
        viewer._on_nep_model_changed(0)
        viewer._reload_with_nep_file.assert_not_called()

        # Even if a live NEP result is cached at bare model_b path, TACE must never reuse it.
        live_nep_stub = SimpleNamespace(
            nep_txt_path=model_b,
            data_xyz_path=xyz_path,
            structure=tace_a.structure,
            _loaded_model_hash=show_nep._model_file_digest(model_b),
            uses_imported_predictions=False,
            nep_switch_updates_descriptors_only=False,
        )
        viewer._nep_result_cache[model_b.resolve()] = live_nep_stub
        viewer._on_nep_model_changed(1)
        viewer._reload_with_nep_file.assert_called_once_with(str(xyz_path), model_b.resolve())
        assert show_nep._result_cache_key(tace_a, model_a) != model_a.resolve()
    finally:
        viewer.deleteLater()


def test_deepmd_fallback_and_imported_status_distinguish_sources_and_cache(tmp_path):
    from qfluentwidgets import ComboBox
    from NepTrainKit.core.io.deepmd import DeepmdResultData

    model = tmp_path / "nep_fallback.txt"
    model.write_text("nep4 fallback\n", encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    fallback_data = DeepmdResultData.from_path(data_dir, structures=[])
    fallback_data.nep_txt_path = model
    fallback_data._prediction_fallback_to_nep = True
    fallback_data._prediction_fallback_reason = "DeepMD prediction output files are missing"
    fallback_data._loaded_model_hash = show_nep._model_file_digest(model)

    viewer = LoadHarness()
    viewer.nep_result_data = fallback_data
    viewer.nep_model_combo = ComboBox(viewer)
    viewer.nep_model_combo.setFixedWidth(240)
    viewer.default_model_button = Mock()
    viewer._library_nep_models = {}
    viewer._available_nep_files = [model.resolve()]
    viewer.nep_model_combo.addItems([model.name])
    viewer._nep_result_cache = {}
    try:
        assert show_nep._can_store_result_in_cache(fallback_data) is False
        viewer._select_loaded_model()
        assert viewer.nep_model_combo.currentIndex() == 0
        assert "NEP fallback" in viewer.nep_model_combo.text()
        assert "not DeepMD outputs" in viewer.nep_model_combo.toolTip()
        assert "DeepMD prediction output files are missing" in viewer.nep_model_combo.toolTip()

        # Restoring imported DeepMD via _OUTPUTS_ONLY must not pass outputs_only=True to DeepmdResultData.from_path.
        imported_stub = DeepmdResultData(
            model,
            data_dir,
            tmp_path / "eval.e_peratom.out",
            tmp_path / "eval.fr.out",
            tmp_path / "eval.v_peratom.out",
            tmp_path / "descriptor.out",
            cached_outputs_only=True,
        )
        imported_stub._explicit_nep_model = True
        imported_stub._force_recalculate_outputs = True
        imported_stub.load_flag = False
        imported_stub._atoms_dataset = StructureData([])
        viewer.nep_result_data = imported_stub
        viewer.struct_index_spinbox = SimpleNamespace(value=lambda: 0)
        viewer._start_result_load = Mock()
        with patch.object(show_nep, "StateToolTip"):
            viewer._reload_with_nep_file(str(data_dir), show_nep._OUTPUTS_ONLY)
        reloaded = viewer._start_result_load.call_args.args[0]
        assert isinstance(reloaded, DeepmdResultData)
        assert reloaded._explicit_nep_model is False
    finally:
        viewer.deleteLater()


@pytest.fixture
def small_data(tmp_path):
    data = ResultData(tmp_path / "nep.txt", tmp_path / "train.xyz", tmp_path / "descriptor.out")
    frames = [ase_atoms_to_structure(Atoms(symbol, positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True))
              for symbol in ("H", "He")]
    for i, frame in enumerate(frames):
        frame.energy = i + 1.
        frame.forces = np.zeros((1, 3))
    data._atoms_dataset = StructureData(frames)
    data.select_index = {0}
    return data


@pytest.mark.parametrize(("scope", "entry"), [
    ("all", "export_all_structures"),
    ("active", "export_active_structures"),
    ("selected", "export_selected_structures"),
    ("removed", "export_removed_structures"),
])
@pytest.mark.parametrize("fmt", ["xyz", "deepmd/npy/mixed"])
def test_show_nep_export_entries_dispatch_the_chosen_scope(scope, entry, fmt, tmp_path):
    data = SimpleNamespace(
        structure=SimpleNamespace(now_data=[object()], remove_data=[object()]),
        select_index={0}, prepare_export=Mock(),
    )
    viewer = SimpleNamespace(
        nep_result_data=data, _dataset_ready=lambda: True,
        _choose_export_format=lambda: (fmt, False, 16),
    )
    viewer._export_structures = show_nep.ShowNepWidget._export_structures.__get__(viewer)
    with (
        patch.object(show_nep, "BackgroundTask") as worker,
        patch.object(show_nep, "call_path_dialog", return_value=str(tmp_path)) as dialog,
    ):
        getattr(show_nep.ShowNepWidget, entry)(viewer)

    npy = fmt == "deepmd/npy/mixed"
    data.prepare_export.assert_called_once_with(scope, **({"npy": True} if npy else {}))
    assert dialog.call_args.args[2] == ("directory" if npy or scope == "all" else "file")
    if not npy and scope != "all":
        assert dialog.call_args.kwargs["default_filename"] == f"{scope}_structures.xyz"
    options = {"npy_format": "mixed", "group_by_config_type": False, "mixed_atom_numb_pad": 16} if npy else {}
    worker.return_value.start_work.assert_called_once_with(data.prepare_export.return_value, str(tmp_path), **options)


@pytest.mark.parametrize("scope,npy", [(scope, npy) for scope in ("selected", "active", "removed", "all", "current")
                                     for npy in (False, True) if scope != "current" or npy])
def test_export_snapshot_freezes_frames_masks_labels_and_type_map(small_data, tmp_path, scope, npy):
    data = small_data
    data.structure.remove([1])
    writer = data.prepare_export(scope, npy=npy, index=0)
    data.select_index = {1}
    data.structure.all_data[0].energy = 100.
    data.structure.all_data[0].positions[:] = 2.
    data.structure.remove([0])
    data.structure.data.revoke()
    data.structure.group_array.revoke()
    if npy:
        from NepTrainKit.core.structure import save_npy_structure
        with patch("NepTrainKit.core.io.base.save_npy_structure", wraps=save_npy_structure) as save:
            writer(tmp_path, npy_format="mixed", group_by_config_type=False, mixed_atom_numb_pad=16)
        expected = {"all": [[1.], [2.]], "removed": [[2.]]}.get(scope, [[1.]])
        assert [[frame.energy for frame in call.args[1]] for call in save.call_args_list] == expected
        names = {
            "all": ["export_good_model", "export_remove_model"],
            "selected": ["export_selected_model"],
            "active": ["export_active_model"],
            "removed": ["export_remove_model"],
            "current": ["structure_0"],
        }
        assert [Path(call.args[0]).name for call in save.call_args_list] == names[scope]
        for call in save.call_args_list:
            assert call.kwargs == {"type_map": ["H", "He"], "format": "mixed",
                                   "group_by_config_type": False, "mixed_atom_numb_pad": 16}
            assert np.all(call.args[1][0].positions == 0.)
    else:
        path = tmp_path if scope == "all" else tmp_path / "frames.xyz"
        writer(path)
        target = path / "export_good_model.xyz" if scope == "all" else path
        frames = read(target, index=":")
        assert frames[0].get_chemical_formula() == ("He" if scope == "removed" else "H")
        assert frames[0].get_potential_energy() == (2. if scope == "removed" else 1.)


def test_descriptor_menu_exports_only_the_rows_selected_when_triggered(small_data, tmp_path):
    from qfluentwidgets import RoundMenu

    host = QWidget()
    host.save_menu = RoundMenu(parent=host)
    viewer = show_nep.ShowNepWidget(host)
    try:
        viewer.showEvent(None)
        action = viewer.export_descriptor_action
        assert host.save_menu.actions()[-1] is action
        assert not action.isEnabled()
        viewer.nep_result_data = small_data
        small_data.load_flag = True
        small_data._descriptor_dataset = NepPlotData([])
        viewer._refresh_export_actions()
        assert not action.isEnabled()
        small_data._descriptor_dataset = NepPlotData([[1., 2.], [3., 4.]])
        small_data.select_index.clear()
        viewer._refresh_export_actions()
        assert not action.isEnabled()
        small_data.select_index.add(1)
        viewer._initial_loading = True
        viewer._refresh_export_actions()
        assert not action.isEnabled()
        viewer._initial_loading = False
        viewer._refresh_export_actions()
        assert action.isEnabled() and "(1)" in action.text()
        path = tmp_path / "selected.out"
        with (
            patch.object(show_nep, "call_path_dialog", return_value=str(path)),
            patch.object(show_nep, "BackgroundTask") as worker,
        ):
            action.trigger()
        small_data.select_index.clear()
        small_data.select_index.add(0)
        call = worker.return_value.start_work.call_args
        writer, *args = call.args
        writer(*args, **call.kwargs)
        np.testing.assert_array_equal(np.loadtxt(path, ndmin=2), [[3., 4.]])
    finally:
        viewer.hideEvent(None)
        host.deleteLater()


def test_current_xyz_callback_keeps_original_dataset_and_frame(small_data, tmp_path):
    viewer = SimpleNamespace(nep_result_data=small_data, _dataset_ready=lambda: True,
        _choose_export_format=lambda: ("xyz", True, None),
        struct_index_spinbox=SimpleNamespace(value=lambda: 0), tr=lambda text: text)
    viewer._export_current_xyz = show_nep.ShowNepWidget._export_current_xyz.__get__(viewer)
    worker = Mock()
    path = tmp_path / "current.xyz"
    with patch.object(show_nep, "BackgroundTask", return_value=worker), \
         patch.object(show_nep, "call_path_dialog", return_value=str(path)):
        show_nep.ShowNepWidget.export_current_structure(viewer)
    viewer.nep_result_data = None
    small_data.structure.all_data[0].energy = 100.
    func, *args = worker.start_work.call_args.args
    func(*args)
    assert read(path).get_potential_energy() == 1.


@pytest.fixture(scope="module")
def external_outputs(tmp_path_factory):
    # A clean checkout has no .out files. Never inherit a developer's prediction cache.
    work = tmp_path_factory.mktemp("external-nep")
    source = Path(__file__).parent / "data/nep"
    shutil.copyfile(source / "nep.txt", work / "nep.txt")
    lines = (source / "train.xyz").read_text().splitlines()
    for index, line in enumerate(lines):
        if line.startswith("energy="):
            lines[index] = f'{line} virial="{index} 0 0 0 0 0 0 0 0"'
    (work / "train.xyz").write_text("\n".join(lines) + "\n")
    Config.set("nep", "backend", "cpu")
    generated = NepTrainResultData.from_path(work / "train.xyz")
    try:
        generated.load()
        assert generated.load_flag
    finally:
        if generated.nep_calc is not None:
            generated.nep_calc.close()
    generated.prediction_meta_path.unlink()
    return work


@pytest.fixture
def loaded_data(tmp_path, external_outputs):
    work = tmp_path / "dataset"
    shutil.copytree(external_outputs, work)
    Config.set("nep", "backend", "cpu")
    data = NepTrainResultData.from_path(work / "train.xyz")
    data.load()
    assert data.load_flag
    yield data
    if data.nep_calc is not None:
        data.nep_calc.close()


def test_unverified_nep_outputs_offer_in_memory_recalculation_with_same_weights(loaded_data):
    from qfluentwidgets import ComboBox

    data = loaded_data
    assert data.nep_calc is None
    assert data.prediction_source == "nep_external"
    assert data.prediction_model_path is data.descriptor_model_path is None
    assert data._descriptor_model_identity() == "none"
    assert not data._loaded_model_hash
    directory = data.data_xyz_path.parent
    before = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    viewer = LoadHarness()
    viewer.nep_result_data = data
    viewer.nep_model_combo = ComboBox(viewer)
    viewer.nep_model_combo.setFixedWidth(240)
    viewer.default_model_button = Mock()
    viewer._next_nep_file = None
    viewer.refresh_validation_chip = Mock()
    viewer._start_result_load = Mock()
    viewer.struct_index_spinbox = SimpleNamespace(value=lambda: 0)
    recalculated = None
    try:
        viewer._associate_model_version()
        viewer._update_nep_model_combo(include_library=False)
        assert viewer._validation_hash is viewer._validation_draft is None
        assert viewer.nep_model_combo.currentIndex() == -1
        assert viewer.nep_model_combo.text() == "Unverified .out"
        index = viewer._available_nep_files.index(data.nep_txt_path.resolve())
        assert "Recalculate in memory" in viewer.nep_model_combo.itemText(index)
        with patch.object(show_nep, "StateToolTip"):
            viewer._on_nep_model_changed(index)
        recalculated = viewer._start_result_load.call_args.args[0]
        assert not recalculated.cache_outputs_enabled()
        assert not recalculated._cached_descriptors_are_usable()
        recalculated.load()
        assert recalculated.load_flag
        assert recalculated.prediction_source == "nep"
        assert recalculated.nep_calc is not None
        assert recalculated.prediction_model_path == data.nep_txt_path
        assert {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()} == before
    finally:
        if recalculated is not None and recalculated.nep_calc is not None:
            recalculated.nep_calc.close()
        viewer.deleteLater()


def test_cached_roundtrip_keeps_selection_frame_property_and_rejections(loaded_data, monkeypatch):
    from NepTrainKit.ui.canvas.vispy.canvas import VispyCanvas
    from NepTrainKit.ui.views import nep

    monkeypatch.setattr(nep, "create_result_canvas", lambda *_: (VispyCanvas(), False))
    monkeypatch.setattr(show_nep.ShowNepWidget, "show_current_structure", lambda *_: None)
    viewer = show_nep.ShowNepWidget()
    viewer._start_result_load = Mock()
    models = [loaded_data.nep_txt_path, loaded_data.nep_txt_path.with_name("nep_b.txt")]
    shutil.copy2(*models)
    try:
        for model in models:
            result = NepTrainResultData.from_path(
                loaded_data.data_xyz_path, structures=list(loaded_data.structure.all_data[:5]),
                nep_txt_path=model, cache_outputs=False,
            )
            result.load()
            assert result.load_flag
            viewer.nep_result_data = result
            viewer.set_dataset(frame_index=3)
        viewer._update_nep_model_combo(include_library=False)
        canvas = viewer.graph_widget.canvas
        canvas.activate_dataset_by_index(3)
        assert canvas.get_axes_dataset(canvas.current_axes).title == "virial"
        canvas.apply_selection_result([0, 2], "replace")
        result.reject_index = {1}
        for model in (models[0], models[1]):
            viewer._on_nep_model_changed(viewer._available_nep_files.index(model.resolve()))
            assert viewer.nep_result_data.nep_txt_path == model
            assert viewer.nep_result_data.select_index == {0, 2}
            assert viewer.nep_result_data.reject_index == {1}
            assert viewer.struct_index_spinbox.value() == 3
            assert canvas.get_axes_dataset(canvas.current_axes).title == "virial"
            assert canvas.current_axes._overlays["selected"].visible
        viewer._start_result_load.assert_not_called()
    finally:
        for result in viewer._nep_result_cache.values():
            result.nep_calc.close()
        viewer.close()
        viewer.graph_widget.canvas.close()
        viewer.deleteLater()


def test_missing_opengl_keeps_filter_selection_and_dataset_navigation(loaded_data, monkeypatch):
    from NepTrainKit.ui.canvas import canvas_factory

    monkeypatch.setattr(canvas_factory, "_create_vispy_result_canvas", Mock(side_effect=RuntimeError("OpenGL")))
    monkeypatch.setattr(show_nep.ShowNepWidget, "show_current_structure", lambda *_: None)
    viewer = show_nep.ShowNepWidget()
    try:
        viewer.nep_result_data = loaded_data
        viewer.set_dataset(frame_index=2)
        canvas = viewer.graph_widget.canvas
        assert canvas.is_placeholder
        assert viewer.graph_widget.stage_header.isHidden()
        assert viewer.graph_widget.spark_strip.isHidden()
        assert viewer.struct_index_spinbox.value() == 2
        assert not viewer._nep_result_cache
        canvas.set_search_highlight(np.array([1, 2]))
        canvas.clear_search_highlight()
        assert not canvas._search_highlight_indices
        assert canvas.apply_selection_result([1, 2], "replace")
        assert loaded_data.select_index == {1, 2}
        canvas.undo_selection()
        assert not loaded_data.select_index
    finally:
        viewer.close()
        viewer.deleteLater()


def test_metadata_edit_updates_references_queries_and_content_revision(loaded_data):
    data = loaded_data
    frame = data.structure.all_data[0]
    spec = StructureFilterSpec(conditions=(StructureFilterCondition(condition_id="tag",
        field=FilterField.CONFIG_TYPE, text_values=(frame.tag,), match_mode=TextMatchMode.EXACT),))
    controller = StructureFilterController()
    controller.set_dataset(data)
    controller.set_spec(spec)
    controller.state.result = StructureFilterEngine.evaluate(data, spec)
    data.structure.ensure_completer_cache()
    prediction = data.energy.y.copy()
    version = data.structure.data.version
    data.select([0])
    data.update_structure_metadata([], {"Config_type": "edited", "energy": str(len(frame) * 96.25)})
    assert data.structure.data.version > version
    assert data._content_revision == 1
    assert not controller.result_is_current()
    assert "edited" in data.structure.get_completer_cache(SearchType.TAG)
    assert data.energy.x[0] == pytest.approx(96.25)
    np.testing.assert_equal(data.energy.y, prediction)
    assert 0 not in StructureFilterEngine.evaluate(data, spec).indices


def test_metadata_content_refresh_discards_model_and_analysis_caches(loaded_data):
    data = loaded_data
    canvas = Mock()
    viewer = SimpleNamespace(nep_result_data=data, _dataset_ready=lambda: True,
        _structure_content_version_seen=0, _structure_mask_version_seen=data.structure.data.version,
        _nep_result_cache={"other-model": object()}, _structure_analysis_job_id=3,
        _structure_analysis_cache={"old": object()}, _arrow_vector_lookup_cache={"old": object()},
        _phase_evidence_dataset_id=id(data), _phase_evidence_lookup={0: object()},
        graph_widget=SimpleNamespace(canvas=canvas), _update_structure_filter_suggestions=Mock(),
        _active_reject_indices=lambda: [], dataset_info_label=Mock(), empty_hint=Mock(),
        _refresh_export_actions=Mock(), structure_filter_controller=Mock(), tr=lambda text: text)
    data.select([0])
    data.update_structure_metadata([], {"Config_type": "new-tag"})
    for _ in range(2):
        show_nep.ShowNepWidget.update_dataset_info(viewer)
    canvas.plot_nep_result.assert_called_once_with(preserve_selection=True)
    assert not viewer._nep_result_cache
    assert not viewer._structure_analysis_cache
    assert not viewer._arrow_vector_lookup_cache
    assert not viewer._phase_evidence_lookup
    assert viewer._structure_analysis_job_id == 4
    viewer._update_structure_filter_suggestions.assert_called_once()
    viewer.structure_filter_controller.invalidate_result.assert_called_once()


@pytest.mark.parametrize("reordered", [False, True])
def test_model_reload_keeps_edited_references_even_with_existing_official_outputs(loaded_data, reordered):
    data = loaded_data
    data.select([0])
    data.update_structure_metadata([], {"virial": "[100, 0, 0, 0, 200, 0, 0, 0, 300]"})
    expected = data.virial.all_data[0, data.virial.x_cols].copy()
    if reordered:
        np.savetxt(data.virial_out_path, np.loadtxt(data.virial_out_path)[::-1])
    viewer = SimpleNamespace(nep_result_data=data, _start_result_load=Mock(),
        struct_index_spinbox=SimpleNamespace(value=lambda: 0), set_dataset=Mock(),
        _restore_reject=Mock(), _restore_selection=Mock(), tr=lambda text: text)
    with patch.object(show_nep, "StateToolTip"):
        show_nep.ShowNepWidget._reload_with_nep_file(viewer, str(data.data_xyz_path), data.nep_txt_path)
    reloaded, _, callbacks = viewer._start_result_load.call_args.args
    try:
        reloaded.load()
        assert reloaded.load_flag
        assert reloaded.nep_calc is None
        if reordered:
            assert reloaded.virial.num == 0
            for callback in callbacks:
                callback()
            assert reloaded.virial.num == 0
            return
        assert not np.allclose(reloaded.virial.all_data[0, reloaded.virial.x_cols], expected)
        for callback in callbacks:
            callback()
        np.testing.assert_allclose(reloaded.virial.all_data[0, reloaded.virial.x_cols], expected)
        assert "virial" in reloaded._modified_reference_fields
    finally:
        if reloaded.nep_calc is not None:
            reloaded.nep_calc.close()


def test_force_metadata_rename_updates_norm_plot_and_raw_arrows(loaded_data):
    data = loaded_data
    frame = data.structure.all_data[0]
    raw = data._force_vector_dataset
    # Match the normal force-norm display, whose values do not share raw storage.
    data._force_dataset = NepPlotData(np.zeros((data.structure.num, 6)), title="force")
    frame.atomic_properties["replacement_force"] = np.full_like(frame.forces, .25)
    frame.properties.append({"name": "replacement_force", "type": "R", "count": 3})
    data.select([0])
    data.update_structure_metadata([], {}, {"replacement_force": frame.force_label})
    np.testing.assert_allclose(data.force.all_data[0, data.force.x_cols], np.sqrt(len(frame)) * .25)
    np.testing.assert_allclose(raw.all_data[raw.convert_index([0]), raw.x_cols], .25)


@pytest.mark.parametrize("field", ["energy", "virial", "force"])
def test_removing_reference_labels_clears_plotted_values(loaded_data, field):
    data = loaded_data
    frame = data.structure.all_data[0]
    data.select([0])
    data.update_structure_metadata([frame.force_label if field == "force" else field], {})
    dataset = getattr(data, field)
    rows = dataset.convert_index([0])
    assert np.isnan(dataset.all_data[rows, dataset.x_cols]).all()
    if field == "virial":
        assert np.isnan(data.stress.all_data[0, data.stress.x_cols]).all()
    if field == "force":
        raw = data._force_vector_dataset
        assert np.isnan(raw.all_data[raw.convert_index([0]), raw.x_cols]).all()


def test_reference_sync_invalidates_max_error_cache():
    energy = NepPlotData(np.array([[0., 10.], [0., 1.]]), title="energy")
    assert energy.get_max_error_index(1) == [0]
    rule = StructureSyncRule("energy", "x_cols", lambda *args: (np.array([0, 1]), np.array([[0.], [20.]])))
    assert rule.apply(SimpleNamespace(energy=energy))
    assert energy.get_max_error_index(1) == [1]


@pytest.mark.parametrize("active,busy,selection,current,expected", [
    ([], False, set(), 0, None), ([0], True, set(), 0, None),
    ([0], False, set(), 0, 0), ([0, 2], False, {1, 2}, 2, 2),
    ([0, 2], False, set(), 0, 2),
])
def test_navigation_empty_loading_removed_selection_and_end(active, busy, selection, current, expected):
    spin = SimpleNamespace(value=lambda: current, setValue=Mock())
    viewer = SimpleNamespace(nep_result_data=SimpleNamespace(select_index=selection,
        structure=SimpleNamespace(group_array=SimpleNamespace(now_data=np.array(active)))),
        _dataset_ready=lambda: True, _is_busy=lambda: busy, struct_index_spinbox=spin,
        _stop_playback=Mock())
    for name in ("_navigation_indices", "to_next_structure"):
        setattr(viewer, name, getattr(show_nep.ShowNepWidget, name).__get__(viewer))
    show_nep.ShowNepWidget.to_last_structure(viewer)
    spin.setValue.reset_mock()
    show_nep.ShowNepWidget.play_show_structures(viewer)
    if expected is None or expected == current:
        spin.setValue.assert_not_called()
    else:
        spin.setValue.assert_called_once_with(expected)
    viewer._stop_playback.assert_called_once()


def test_start_play_with_no_available_frames_stops_timer():
    button = Mock()
    button.isChecked.return_value = True
    viewer = SimpleNamespace(auto_switch_button=button, play_timer=Mock(),
        _navigation_indices=lambda: np.empty(0, dtype=np.int64), tr=lambda text: text)
    show_nep.ShowNepWidget.start_play(viewer)
    viewer.play_timer.start.assert_not_called()
    viewer.play_timer.stop.assert_called_once()
    button.setChecked.assert_called_once_with(False)


def test_dirty_lifecycle_tracks_edits_and_resets_after_export(loaded_data, tmp_path):
    data = loaded_data
    assert data.is_dirty is False

    # Delete marks dirty; exporting all resets clean
    data.remove(0)
    assert data.is_dirty is True
    out_dir = tmp_path / "export_all"
    out_dir.mkdir()
    data.export_model_xyz(out_dir)
    assert data.is_dirty is False

    # Revoke marks dirty; exporting active resets clean
    data.revoke()
    assert data.is_dirty is True
    data.export_active_xyz(tmp_path / "active.xyz")
    assert data.is_dirty is False

    # Metadata edit marks dirty
    data.select([0])
    data.update_structure_metadata([], {"Config_type": "dirty_tag"})
    assert data.is_dirty is True

    # Background UI export resets clean only when no newer edit occurred mid-export
    callbacks = []

    class FakeTask:
        def __init__(self, *_a, **_kw):
            self.succeeded = SimpleNamespace(connect=callbacks.append)
            self.start_work = Mock()

    viewer = SimpleNamespace(
        nep_result_data=data,
        _dataset_ready=lambda: True,
        _choose_export_format=lambda: ("xyz", True, None),
        isVisible=lambda: False,
    )
    viewer._export_structures = show_nep.ShowNepWidget._export_structures.__get__(viewer)
    with (
        patch.object(show_nep, "BackgroundTask", FakeTask),
        patch.object(show_nep, "call_path_dialog", return_value=str(tmp_path / "ui_active.xyz")),
    ):
        show_nep.ShowNepWidget.export_active_structures(viewer)

    assert len(callbacks) == 1
    # Newer edit happens while background export is in flight
    data.remove(1)
    callbacks[0](None)
    assert data.is_dirty is True

    # Next export without mid-flight edits clears dirty on completion
    callbacks.clear()
    with (
        patch.object(show_nep, "BackgroundTask", FakeTask),
        patch.object(show_nep, "call_path_dialog", return_value=str(tmp_path / "ui_active2.xyz")),
    ):
        show_nep.ShowNepWidget.export_active_structures(viewer)
    callbacks[0](None)
    assert data.is_dirty is False


def test_set_work_path_guards_unsaved_in_memory_dataset_when_interactive(tmp_path):
    from PySide6.QtCore import QUrl

    xyz = tmp_path / "new.xyz"
    xyz.write_text("", encoding="utf-8")
    in_memory_data = SimpleNamespace(load_flag=True, _is_unsaved_in_memory=True, is_dirty=True)

    viewer = SimpleNamespace(
        path_label=SimpleNamespace(getUrl=lambda: QUrl()),
        nep_result_data=in_memory_data,
        check_nep_result=Mock(),
        isVisible=lambda: True,
        tr=lambda s: s,
    )

    class DeclinedBox:
        prompts = []

        def __init__(self, title, content, _parent=None):
            type(self).prompts.append((title, content))

        def exec_(self):
            return 0

        def result(self):
            return 0

    class AcceptedBox(DeclinedBox):
        def exec_(self):
            return 1

        def result(self):
            return 1

    with (
        patch.object(show_nep, "matches_result_loader", return_value=True),
        patch.object(show_nep, "MessageBox", DeclinedBox),
    ):
        show_nep.ShowNepWidget.set_work_path(viewer, str(xyz))
    viewer.check_nep_result.assert_not_called()
    assert DeclinedBox.prompts and "in-memory" in DeclinedBox.prompts[-1][1]

    with (
        patch.object(show_nep, "matches_result_loader", return_value=True),
        patch.object(show_nep, "MessageBox", AcceptedBox),
    ):
        show_nep.ShowNepWidget.set_work_path(viewer, str(xyz))
    viewer.check_nep_result.assert_called_once_with(str(xyz))

    # Headless (non-visible) real widget with unpatched MessageBox does not block
    viewer_hidden = SimpleNamespace(
        path_label=SimpleNamespace(getUrl=lambda: QUrl()),
        nep_result_data=in_memory_data,
        check_nep_result=Mock(),
        isVisible=lambda: False,
        tr=lambda s: s,
    )
    with patch.object(show_nep, "matches_result_loader", return_value=True):
        show_nep.ShowNepWidget.set_work_path(viewer_hidden, str(xyz))
    viewer_hidden.check_nep_result.assert_called_once_with(str(xyz))


def test_export_all_structures_prompts_before_overwriting_existing_xyz_files(tmp_path):
    (tmp_path / "export_good_model.xyz").write_text("existing\n", encoding="utf-8")
    data = SimpleNamespace(
        structure=SimpleNamespace(now_data=[object()], remove_data=[]),
        select_index=set(),
        prepare_export=Mock(return_value=Mock()),
    )
    viewer = SimpleNamespace(
        nep_result_data=data,
        _dataset_ready=lambda: True,
        _choose_export_format=lambda: ("xyz", True, None),
        isVisible=lambda: True,
        tr=lambda s: s,
    )
    viewer._export_structures = show_nep.ShowNepWidget._export_structures.__get__(viewer)

    class DeclinedBox:
        messages = []

        def __init__(self, _title, content, _parent=None):
            type(self).messages.append(content)

        def exec_(self):
            return 0

        def result(self):
            return 0

    class AcceptedBox(DeclinedBox):
        def exec_(self):
            return 1

        def result(self):
            return 1

    with (
        patch.object(show_nep, "call_path_dialog", return_value=str(tmp_path)),
        patch.object(show_nep, "BackgroundTask") as worker_cls,
        patch.object(show_nep, "MessageBox", DeclinedBox),
    ):
        show_nep.ShowNepWidget.export_all_structures(viewer)
    worker_cls.assert_not_called()
    assert DeclinedBox.messages and "export_good_model.xyz" in DeclinedBox.messages[-1]

    with (
        patch.object(show_nep, "call_path_dialog", return_value=str(tmp_path)),
        patch.object(show_nep, "BackgroundTask") as worker_cls,
        patch.object(show_nep, "MessageBox", AcceptedBox),
    ):
        show_nep.ShowNepWidget.export_all_structures(viewer)
    worker_cls.return_value.start_work.assert_called_once()


def test_main_window_close_and_handoff_guards_unsaved_changes():
    import NepTrainKit.main as main_module

    def _make_window(*, visible=True, show_nep_dirty=False, in_memory=False, workflow_dirty=False, closing=False):
        window = main_module.NepTrainKitMainWindow.__new__(main_module.NepTrainKitMainWindow)
        window.isVisible = lambda: visible
        window._thread_shutdown = SimpleNamespace(closing=closing, request_close=Mock(return_value=True))
        window.training_set_audit_window = None
        window._make_dataset_handoff_thread = None
        window._make_dataset_handoff_token = None
        window.switchTo = Mock()
        data = SimpleNamespace(is_dirty=show_nep_dirty, _is_unsaved_in_memory=in_memory)
        window.show_nep_interface = SimpleNamespace(nep_result_data=data, check_nep_result=Mock())
        editor = SimpleNamespace(_workflow_dirty=workflow_dirty, workspace_card_widget=SimpleNamespace(cards=[object()]))
        window.make_data_workspace = SimpleNamespace(
            stack=SimpleNamespace(count=lambda: 1, widget=lambda _i: editor)
        )
        return window

    # 1. Visible + dirty ShowNep + user declines close -> event ignored
    win = _make_window(visible=True, show_nep_dirty=True, in_memory=True)
    event = Mock()
    with patch.object(main_module, "MessageBox") as box_cls:
        box_cls.return_value.exec.return_value = 0
        main_module.NepTrainKitMainWindow.closeEvent(win, event)
    event.ignore.assert_called_once()
    win._thread_shutdown.request_close.assert_not_called()

    # 2. Visible + dirty MakeDataWorkspace + user declines close -> event ignored
    win_wf = _make_window(visible=True, workflow_dirty=True)
    event_wf = Mock()
    with patch.object(main_module, "MessageBox") as box_cls:
        box_cls.return_value.exec.return_value = 0
        main_module.NepTrainKitMainWindow.closeEvent(win_wf, event_wf)
    event_wf.ignore.assert_called_once()

    # 3. Hidden window (offscreen headless test) never prompts even when dirty
    win_hidden = _make_window(visible=False, show_nep_dirty=True, workflow_dirty=True)
    event_hidden = Mock()
    with (
        patch.object(main_module, "MessageBox") as box_cls,
        patch.object(main_module.FluentWindow, "closeEvent", lambda *_a: None),
    ):
        main_module.NepTrainKitMainWindow.closeEvent(win_hidden, event_hidden)
    box_cls.assert_not_called()
    win_hidden._thread_shutdown.request_close.assert_called_once()

    # 4. open_make_dataset_output guards overwriting dirty ShowNep dataset when visible
    win_handoff = _make_window(visible=True, show_nep_dirty=True)
    with (
        patch.object(main_module, "MessageBox") as box_cls,
        patch.object(main_module, "run_in_thread") as run_mock,
    ):
        box_cls.return_value.exec.return_value = 0
        main_module.NepTrainKitMainWindow.open_make_dataset_output(
            win_handoff,
            [Atoms("Fe", positions=[[0, 0, 0]])],
        )
    box_cls.assert_called_once()
    run_mock.assert_not_called()

    with (
        patch.object(main_module, "MessageBox") as box_cls,
        patch.object(main_module, "run_in_thread", return_value=SimpleNamespace(isRunning=lambda: False)) as run_mock,
    ):
        box_cls.return_value.exec.return_value = 1
        main_module.NepTrainKitMainWindow.open_make_dataset_output(
            win_handoff,
            [Atoms("Fe", positions=[[0, 0, 0]])],
        )
    box_cls.assert_called_once()
    run_mock.assert_called_once()


def test_select_structure_indices_uses_single_replace_and_jumps_3d_viewer():
    from NepTrainKit.ui.views.show_nep import actions as show_nep_actions

    apply_calls = []
    select_calls = []
    shown = []
    spin_values = []

    class FakeSpinBox:
        def __init__(self, initial=0):
            self._value = initial

        def value(self):
            return self._value

        def setValue(self, val):
            self._value = val
            spin_values.append(val)

    data = SimpleNamespace(select_index={0, 1})

    def fake_apply(indices, mode):
        apply_calls.append((list(indices), mode))
        data.select_index = set(indices)

    canvas = SimpleNamespace(
        apply_selection_result=fake_apply,
        select_index=lambda idxs, rev=False: select_calls.append((list(idxs), rev)),
    )
    filter_bar = SimpleNamespace(set_selection_count=Mock())
    viewer = SimpleNamespace(
        nep_result_data=data,
        graph_widget=SimpleNamespace(canvas=canvas),
        structure_filter_bar=filter_bar,
        struct_index_spinbox=FakeSpinBox(0),
        show_current_structure=lambda idx: shown.append(idx),
        _refresh_export_actions=Mock(),
    )

    # Jumping from frame 0 to [5, 2, 5] replaces selection in one call and updates spinbox to 2.
    show_nep_actions.select_structure_indices(viewer, [5, 2, 5, -1])
    assert apply_calls == [([2, 5], "replace")]
    assert select_calls == []
    assert spin_values == [2]
    assert shown == []
    filter_bar.set_selection_count.assert_called_with(2)
    viewer._refresh_export_actions.assert_called_once()

    # Selecting a subset starting at the already-active frame 2 refreshes the 3D view directly.
    show_nep_actions.select_structure_indices(viewer, [2, 7])
    assert apply_calls[-1] == ([2, 7], "replace")
    assert spin_values == [2]
    assert shown == [2]


def test_distribution_selection_uses_single_apply_and_emits_structure_index():
    from NepTrainKit.ui.views.nep import NepResultPlotWidget

    apply_calls = []
    emitted_indices = []
    data = SimpleNamespace(select_index={1, 3})

    def fake_apply(indices, mode):
        apply_calls.append((list(indices), mode))
        if mode == "add":
            data.select_index |= set(indices)
        else:
            data.select_index = set(indices)

    widget = NepResultPlotWidget.__new__(NepResultPlotWidget)
    widget.canvas = SimpleNamespace(apply_selection_result=fake_apply)
    widget.structureIndexChanged = SimpleNamespace(emit=emitted_indices.append)

    with patch("NepTrainKit.ui.views.nep.MessageManager.send_info_message"):
        NepResultPlotWidget._apply_distribution_selection(widget, data, [4, 2, 4], "replace")
        NepResultPlotWidget._apply_distribution_selection(widget, data, [1, 4], "intersect")
        NepResultPlotWidget._apply_distribution_selection(widget, data, [7], "add")

    assert apply_calls == [
        ([2, 4], "replace"),
        ([4], "replace"),
        ([7], "add"),
    ]
    assert emitted_indices == [2, 4, 7]


def test_show_nep_send_selected_structures_to_make_dataset_and_toolbar_sync():
    from NepTrainKit.ui.views.show_nep import actions as show_nep_actions
    from NepTrainKit.ui.views.toolbar import NepDisplayGraphicsToolBar

    app = QApplication.instance() or QApplication([])
    toolbar = NepDisplayGraphicsToolBar()
    assert "send_to_make_dataset" in toolbar._actions
    action_order = [
        key for key, act in toolbar._actions.items() if act in toolbar.actions()
    ]
    assert action_order.index("send_to_make_dataset") == action_order.index("edit_info") + 1
    toolbar.close()

    structures = [
        ase_atoms_to_structure(Atoms("Fe", positions=[[0, 0, 0]])),
        ase_atoms_to_structure(Atoms("Ni", positions=[[1, 0, 0]])),
        ase_atoms_to_structure(Atoms("Co", positions=[[2, 0, 0]])),
    ]
    data = SimpleNamespace(
        load_flag=True,
        select_index={0, 2},
        data_xyz_path=Path("FeNiCo.xyz"),
        structure=SimpleNamespace(
            all_data=structures,
            now_data=np.array(structures, dtype=object),
            now_indices=np.array([0, 1, 2], dtype=np.int64),
        ),
    )
    parent = SimpleNamespace(open_seed_structures_in_make_dataset=Mock())
    viewer = SimpleNamespace(
        _parent=parent,
        nep_result_data=data,
        _dataset_ready=lambda: True,
        tr=lambda s: s,
    )

    show_nep_actions.send_selected_structures_to_make_dataset(viewer)
    parent.open_seed_structures_in_make_dataset.assert_called_once()
    sent_structs = parent.open_seed_structures_in_make_dataset.call_args.args[0]
    sent_title = parent.open_seed_structures_in_make_dataset.call_args.kwargs["title"]
    assert [s.elements.tolist() for s in sent_structs] == [["Fe"], ["Co"]]
    assert "FeNiCo" in sent_title and "2" in sent_title

    # Toolbar enabled state tracks active selection count.
    data.structure.remove_data = np.array([], dtype=object)
    send_enabled = []
    viewer._is_busy = lambda: False
    viewer.graph_toolbar = SimpleNamespace(
        set_training_set_check_enabled=Mock(),
        set_send_to_make_dataset_enabled=send_enabled.append,
    )
    viewer.export_selected_action = Mock()
    viewer.export_removed_action = Mock()
    viewer.export_current_action = Mock()
    viewer.export_descriptor_action = Mock()
    viewer.export_all_action = Mock()
    viewer.open_file_action = Mock()
    viewer.open_ward_labels_action = Mock()
    viewer.open_folder_action = Mock()
    show_nep_actions.refresh_export_actions(viewer)
    assert send_enabled == [True]

    data.select_index = set()
    show_nep_actions.refresh_export_actions(viewer)
    assert send_enabled == [True, False]
    app.processEvents()


def test_main_window_cross_page_active_learning_bridge_methods(tmp_path):
    import NepTrainKit.main as main_module

    # 1. open_structures_in_show_nep accepts mixed Structure and ase.Atoms
    win = main_module.NepTrainKitMainWindow.__new__(main_module.NepTrainKitMainWindow)
    win.isVisible = lambda: False
    win._make_dataset_handoff_thread = None
    win._make_dataset_handoff_token = None
    win.show_nep_interface = SimpleNamespace(nep_result_data=None, check_nep_result=Mock())
    win.switchTo = Mock()
    win.tr = lambda s: s

    callbacks = {}

    def fake_run_in_thread(_parent, func, *args, on_finished=None, on_error=None, **kwargs):
        callbacks["func"] = func
        callbacks["finished"] = on_finished
        return SimpleNamespace(isRunning=lambda: False)

    struct_item = ase_atoms_to_structure(Atoms("Fe", positions=[[0.0, 0.0, 0.0]]))
    atoms_item = Atoms("O", positions=[[1.0, 0.0, 0.0]])
    with patch.object(main_module, "run_in_thread", side_effect=fake_run_in_thread):
        main_module.NepTrainKitMainWindow.open_structures_in_show_nep(
            win, [struct_item, atoms_item], source_name="Validation outliers"
        )
    converted = callbacks["func"]()
    callbacks["finished"](converted)
    assert len(converted) == 2
    assert converted[0] is not struct_item
    assert [c.elements.tolist() for c in converted] == [["Fe"], ["O"]]
    win.show_nep_interface.check_nep_result.assert_called_once_with(
        structures=converted,
        cache_outputs=False,
        source_name="Validation outliers",
    )

    # 2a. open_seed_structures_in_make_dataset prefers workspace.open_seed_structures
    ws_win = main_module.NepTrainKitMainWindow.__new__(main_module.NepTrainKitMainWindow)
    ws_win.switchTo = Mock()
    ws_win.tr = lambda s: s
    ws_win.make_data_workspace = SimpleNamespace(open_seed_structures=Mock(return_value="tab-editor"))
    workflow_doc = {"cards": [{"class": "SuperCellCard", "params": {}}]}
    with patch.object(main_module.MessageManager, "send_success_message"):
        result_editor = main_module.NepTrainKitMainWindow.open_seed_structures_in_make_dataset(
            ws_win, [struct_item, atoms_item], title="Audit seeds", workflow=workflow_doc
        )
    assert result_editor == "tab-editor"
    ws_win.make_data_workspace.open_seed_structures.assert_called_once()
    seed_atoms = ws_win.make_data_workspace.open_seed_structures.call_args.args[0]
    assert all(isinstance(a, Atoms) for a in seed_atoms)
    assert ws_win.make_data_workspace.open_seed_structures.call_args.kwargs == {
        "title": "Audit seeds",
        "workflow": workflow_doc,
    }
    ws_win.switchTo.assert_called_once_with(ws_win.make_data_workspace)

    # 2b. Fallback when workspace lacks open_seed_structures loads into make_data_interface + imports workflow
    fb_win = main_module.NepTrainKitMainWindow.__new__(main_module.NepTrainKitMainWindow)
    fb_win.switchTo = Mock()
    fb_win.tr = lambda s: s
    fb_editor = SimpleNamespace(
        dataset=[],
        _invalidate_workflow_results=Mock(),
        _refresh_sampling_context=Mock(),
        _refresh_input_count_previews=Mock(),
        dataset_info_label=SimpleNamespace(setText=Mock()),
        import_ai_workflow_document=Mock(return_value=True),
    )
    fb_win.make_data_workspace = SimpleNamespace(
        stack=SimpleNamespace(indexOf=lambda w: 0 if w is fb_editor else -1, setCurrentIndex=Mock()),
        tabs=SimpleNamespace(setCurrentIndex=Mock()),
    )
    fb_win.make_data_interface = fb_editor
    with patch.object(main_module.MessageManager, "send_success_message"):
        main_module.NepTrainKitMainWindow.open_seed_structures_in_make_dataset(
            fb_win, [struct_item], title="Fallback seed", workflow=workflow_doc
        )
    assert len(fb_editor.dataset) == 1 and isinstance(fb_editor.dataset[0], Atoms)
    fb_editor._invalidate_workflow_results.assert_called_once()
    fb_editor.import_ai_workflow_document.assert_called_once_with(workflow_doc, replace=False)
    fb_win.switchTo.assert_called_once_with(fb_win.make_data_workspace)

    # 3. open_model_in_show_nep handles dataset_path, active dataset reload, and empty viewer
    model_file = tmp_path / "nep.txt"
    model_file.write_text("nep4 1 Fe\n", encoding="utf-8")
    ds_file = tmp_path / "train.xyz"
    ds_file.write_text("1\n\nFe 0 0 0\n", encoding="utf-8")

    m_win = main_module.NepTrainKitMainWindow.__new__(main_module.NepTrainKitMainWindow)
    m_win.switchTo = Mock()
    m_win.tr = lambda s: s
    combo_mock = SimpleNamespace(
        blockSignals=Mock(return_value=False),
        setCurrentIndex=Mock(),
    )
    viewer = SimpleNamespace(
        nep_result_data=None,
        _next_nep_file=None,
        _available_nep_files=[None, object(), model_file.resolve()],
        nep_model_combo=combo_mock,
        set_work_path=Mock(),
        _reload_with_nep_file=Mock(),
        _update_nep_model_combo=Mock(),
        open_file=Mock(),
    )
    m_win.show_nep_interface = viewer

    # 3a. With explicit existing dataset_path
    main_module.NepTrainKitMainWindow.open_model_in_show_nep(m_win, str(model_file), str(ds_file))
    assert viewer._next_nep_file == model_file.resolve()
    viewer.set_work_path.assert_called_once_with(str(ds_file))
    m_win.switchTo.assert_called_with(viewer)

    # 3b. With active dataset loaded and a ModelItem-like object as 2nd arg -> _reload_with_nep_file
    model_item = SimpleNamespace(name="FeNi-v2")
    viewer.nep_result_data = SimpleNamespace(load_flag=True, data_xyz_path=ds_file)
    viewer.set_work_path.reset_mock()
    main_module.NepTrainKitMainWindow.open_model_in_show_nep(m_win, str(model_file), model_item)
    viewer.set_work_path.assert_not_called()
    viewer._reload_with_nep_file.assert_called_once_with(str(ds_file), model_file.resolve())

    # 3c. With no active dataset and a ModelItem-like 2nd arg -> non-blocking combo selection + info toast
    viewer.nep_result_data = None
    viewer._next_nep_file = None
    with patch.object(main_module.MessageManager, "send_info_message") as info_mock:
        main_module.NepTrainKitMainWindow.open_model_in_show_nep(m_win, str(model_file), model_item)
    assert viewer._next_nep_file == model_file.resolve()
    viewer._update_nep_model_combo.assert_called_once()
    combo_mock.setCurrentIndex.assert_called_once_with(2)
    viewer.open_file.assert_not_called()
    info_mock.assert_called_once_with(
        "Selected potential FeNi-v2 in Dataset Display. Open a dataset to evaluate with it."
    )

    # 4. Optional signal adapter methods unpack dict payloads and forward cleanly
    adapter_win = main_module.NepTrainKitMainWindow.__new__(main_module.NepTrainKitMainWindow)
    adapter_win.open_structures_in_show_nep = Mock()
    adapter_win.open_seed_structures_in_make_dataset = Mock()
    adapter_win.open_model_in_show_nep = Mock()
    main_module.NepTrainKitMainWindow._handle_inspect_structures_request(
        adapter_win, {"structures": [atoms_item], "source_name": "From validation"}
    )
    main_module.NepTrainKitMainWindow._handle_send_to_make_dataset_request(
        adapter_win, {"structures": [atoms_item], "title": "Seed", "workflow": workflow_doc}
    )
    main_module.NepTrainKitMainWindow._handle_open_model_in_show_nep_request(
        adapter_win, {"model_path": str(model_file), "dataset_path": str(ds_file)}
    )
    adapter_win.open_structures_in_show_nep.assert_called_once_with([atoms_item], source_name="From validation")
    adapter_win.open_seed_structures_in_make_dataset.assert_called_once_with(
        [atoms_item], title="Seed", workflow=workflow_doc
    )
    adapter_win.open_model_in_show_nep.assert_called_once_with(str(model_file), dataset_path=str(ds_file))

    # 5. _connect_page_handoff_signals skips signals already self-handled on the page
    self_handled_page = SimpleNamespace(
        inspectStructuresRequested=SimpleNamespace(connect=Mock()),
        sendToMakeDatasetRequested=SimpleNamespace(connect=Mock()),
        openModelInShowNepRequested=SimpleNamespace(connect=Mock()),
        _handle_inspect_structures_requested=lambda *_a: None,
        _handle_send_to_make_dataset_requested=lambda *_a: None,
        _handle_open_model_in_show_nep=lambda *_a: None,
    )
    external_page = SimpleNamespace(
        inspectStructuresRequested=SimpleNamespace(connect=Mock()),
        sendToMakeDatasetRequested=SimpleNamespace(connect=Mock()),
        openModelInShowNepRequested=SimpleNamespace(connect=Mock()),
    )
    wire_win = main_module.NepTrainKitMainWindow.__new__(main_module.NepTrainKitMainWindow)
    wire_win._handle_inspect_structures_request = Mock()
    wire_win._handle_send_to_make_dataset_request = Mock()
    wire_win._handle_open_model_in_show_nep_request = Mock()
    main_module.NepTrainKitMainWindow._connect_page_handoff_signals(
        wire_win, self_handled_page, external_page
    )
    self_handled_page.inspectStructuresRequested.connect.assert_not_called()
    self_handled_page.sendToMakeDatasetRequested.connect.assert_not_called()
    self_handled_page.openModelInShowNepRequested.connect.assert_not_called()
    external_page.inspectStructuresRequested.connect.assert_called_once_with(
        wire_win._handle_inspect_structures_request
    )
    external_page.sendToMakeDatasetRequested.connect.assert_called_once_with(
        wire_win._handle_send_to_make_dataset_request
    )
    external_page.openModelInShowNepRequested.connect.assert_called_once_with(
        wire_win._handle_open_model_in_show_nep_request
    )


def test_show_nep_toolbar_overflow_follows_plot_pane():
    from qfluentwidgets.components.widgets.command_bar import CommandViewMenu

    app = QApplication.instance() or QApplication([])
    widget = show_nep.ShowNepWidget()
    try:
        widget.resize(1660, 740)
        widget.show()
        graph, structure = widget.graph_toolbar, widget.structure_toolbar
        bar = graph.bar
        assert len(bar.commandButtons) == 20
        assert len(structure.bar.commandButtons) == 7

        def resize_plot(width):
            widget.splitter.setSizes([width, widget.splitter.width() - width - widget.splitter.handleWidth()])
            app.processEvents()
            assert all(b.isVisible() for b in structure.bar.commandButtons)
            assert not structure.bar.moreButton.isVisible()
            assert all(bar.rect().contains(b.geometry()) for b in bar.commandButtons if b.isVisible())
            hidden = [b.action() for b in bar.commandButtons if b.isHidden()]
            assert bar.moreButton.isVisible() == bool(hidden)
            return hidden

        hidden = resize_plot(480)
        assert 0 < len(hidden) < len(bar.commandButtons)
        assert bar.rect().contains(bar.moreButton.geometry())
        assert graph._actions["find_max_error"] not in hidden
        positions = [b.x() for b in bar.commandButtons if b.isVisible()]
        graph.set_frame_scope(True, 3)
        assert [b.x() for b in bar.commandButtons if b.isVisible()] == positions
        with patch.object(CommandViewMenu, "exec", autospec=True) as popup:
            bar.moreButton.click()
        menu = popup.call_args.args[0]
        assert menu.actions() == hidden
        assert graph._actions["send_to_make_dataset"] in hidden
        assert "3" in graph._actions["delete"].toolTip()
        menu.closedSignal.emit()

        assert 0 < len(resize_plot(670)) < len(hidden)
        assert not resize_plot(1140)
        assert resize_plot(480) == hidden
        structure.set_reject_count(2)
        assert structure._actions["drop_rejected"].isEnabled()
        assert "2" in structure._actions["drop_rejected"].toolTip()
        structure.set_reject_count(0)
        assert not structure._actions["drop_rejected"].isEnabled()
    finally:
        widget.close()
        widget.deleteLater()


def test_show_nep_unified_status_bar_layout_and_live_updates(loaded_data, monkeypatch):
    from PySide6.QtWidgets import QLabel, QSizePolicy

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(show_nep.ShowNepWidget, "_flush_current_structure_update", lambda *_: None)
    host = QWidget()
    widget = show_nep.ShowNepWidget(host)
    summary_events: list[int] = []
    widget.statusSummaryChanged.connect(lambda: summary_events.append(1))
    try:
        host.resize(1360, 760)
        widget.resize(host.size())
        host.show()
        widget.show()
        app.processEvents()

        # Unified full-width bottom status bar below aligned splitter panes.
        assert widget.status_bar.objectName() == "unifiedWorkspaceStatusBar"
        assert widget.status_bar.height() == 40
        bar_margins = widget.status_bar_layout.contentsMargins()
        assert (bar_margins.left(), bar_margins.top(), bar_margins.right(), bar_margins.bottom()) == (16, 4, 16, 4)
        assert widget.splitter.handleWidth() == 4
        plot_margins = widget.plot_widget_layout.contentsMargins()
        struct_margins = widget.struct_widget_layout.contentsMargins()
        assert (plot_margins.left(), plot_margins.top(), plot_margins.right(), plot_margins.bottom()) == (10, 8, 6, 8)
        assert (struct_margins.left(), struct_margins.top(), struct_margins.right(), struct_margins.bottom()) == (6, 8, 10, 8)
        assert widget.plot_widget_layout.spacing() == 8
        assert widget.struct_widget_layout.spacing() == 8
        assert widget.gridLayout.indexOf(widget.splitter) >= 0
        assert widget.gridLayout.indexOf(widget.status_bar) >= 0
        assert widget.status_bar.width() == widget.width()
        assert widget.status_bar.y() >= widget.splitter.geometry().bottom()
        assert widget.plot_widget_layout.itemAtPosition(0, 0).widget() is widget.graph_toolbar
        assert widget.struct_widget_layout.itemAtPosition(0, 0).widget() is widget.structure_toolbar
        assert widget.status_bar.isAncestorOf(widget.path_container)
        assert widget.status_bar.isAncestorOf(widget.dataset_info_label)
        assert widget.status_bar.isAncestorOf(widget.dataset_pills_strip)
        assert widget.status_bar.isAncestorOf(widget.struct_index_widget)
        assert not widget.plot_widget.isAncestorOf(widget.path_container)
        assert not widget.struct_widget.isAncestorOf(widget.struct_index_widget)

        # Validation badge slot collapses cleanly when hidden and hugs validation_button when shown.
        assert widget._validation_badge_slot.isHidden()
        assert widget._validation_badge_slot.minimumWidth() == 0
        widget._show_validation_badge("dot")
        app.processEvents()
        assert not widget._validation_badge_slot.isHidden()
        assert widget._validation_badge_slot.width() < 20
        val_right = widget.validation_button.mapTo(widget, widget.validation_button.rect().topRight()).x()
        slot_left = widget._validation_badge_slot.mapTo(widget, widget._validation_badge_slot.rect().topLeft()).x()
        assert 0 <= slot_left - val_right <= 4
        widget._show_validation_badge(None)
        app.processEvents()
        assert widget._validation_badge_slot.isHidden()

        plot_bottom = widget.plot_widget.mapTo(widget, widget.plot_widget.rect().bottomLeft()).y()
        struct_bottom = widget.struct_widget.mapTo(widget, widget.struct_widget.rect().bottomLeft()).y()
        assert abs(plot_bottom - struct_bottom) <= 1

        # Preserved public attributes & dynamic Preferred size policy on counter label.
        for attr in (
            "path_label",
            "path_container",
            "nep_model_combo",
            "default_model_button",
            "validation_button",
            "validation_count_badge",
            "validation_dot_badge",
            "dataset_info_label",
            "dataset_pills_strip",
            "struct_index_widget",
            "struct_index_label",
            "struct_index_spinbox",
            "struct_count_label",
            "previous_structure_button",
            "next_structure_button",
            "auto_switch_button",
        ):
            assert hasattr(widget, attr), f"Missing preserved attribute {attr}"
        assert widget.dataset_info_label.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Preferred
        assert widget.dataset_info_label.maximumWidth() > 10000

        # Short filename stays grouped snugly beside nep_model_combo without internal stretch starvation.
        widget._publish_loaded_path_label(
            in_memory=False,
            file_name="all.xyz",
            show_path=str(loaded_data.data_xyz_path),
        )
        app.processEvents()
        path_right = widget.path_label.mapTo(widget, widget.path_label.rect().topRight()).x()
        combo_left = widget.nep_model_combo.mapTo(widget, widget.nep_model_combo.rect().topLeft()).x()
        assert 0 <= combo_left - path_right <= 20

        # Live updates on dataset load, selection change, deletion, and current-frame change.
        total = int(loaded_data.atoms_num_list.shape[0])
        assert total >= 3
        widget.nep_result_data = loaded_data
        widget._publish_loaded_path_label(
            in_memory=False,
            file_name="FeNiCoCrMn_train.xyz",
            show_path=str(loaded_data.data_xyz_path),
        )
        widget.set_dataset()
        app.processEvents()

        # The filename only needs its natural width on platforms with compact fonts.
        label = widget.path_label
        assert label.width() >= min(200, label.sizeHint().width())
        if label.width() >= label.sizeHint().width():
            assert label.text() == "Current file: FeNiCoCrMn_train.xyz"
        assert f"/ {total:,} frames" == widget.struct_count_label.text()
        info_html = widget.dataset_info_label.text()
        assert f"Total {total:,}" in info_html
        assert f"Active {total:,}" in info_html
        assert "Sel 0" in info_html
        assert "Rm 0" in info_html
        assert "Bad 0" in info_html

        # Real QSS QLabel pill badges match counters and sit centered between flexible stretches.
        pills = widget.dataset_pills_strip.pill_labels()
        assert len(pills) == 5
        assert all(isinstance(pill, QLabel) and not pill.isHidden() for pill in pills)
        assert [pill.text() for pill in pills] == [
            f"Total {total:,}",
            f"Active {total:,}",
            "Sel 0",
            "Rm 0",
            "Bad 0",
        ]
        assert all("border-radius: 5px;" in pill.styleSheet() and "padding: 2px 8px;" in pill.styleSheet() for pill in pills)
        assert widget.dataset_pills_strip.toolTip() == widget.dataset_info_label.toolTip()
        assert all(pill.toolTip() == widget.dataset_info_label.toolTip() for pill in pills)
        left_end = widget.path_container.mapTo(widget, widget.path_container.rect().topRight()).x()
        sep_left_x = widget._status_sep_left.mapTo(widget, widget._status_sep_left.rect().topLeft()).x()
        sep_right_x = widget._status_sep_right.mapTo(widget, widget._status_sep_right.rect().topRight()).x()
        nav_left = widget.struct_index_widget.mapTo(widget, widget.struct_index_widget.rect().topLeft()).x()
        assert left_end < sep_left_x
        assert sep_right_x < nav_left
        assert abs((sep_left_x - left_end) - (nav_left - sep_right_x)) <= 4
        assert summary_events

        before_select = len(summary_events)
        loaded_data.select([0, 1])
        app.processEvents()
        assert "Sel 2" in widget.dataset_info_label.text()
        assert widget.dataset_pills_strip.pill_labels()[2].text() == "Sel 2"
        assert "#FED7AA" in widget.dataset_pills_strip.pill_labels()[2].styleSheet()
        assert len(summary_events) > before_select

        loaded_data.remove([0])
        widget.update_dataset_info()
        app.processEvents()
        assert widget.dataset_pills_strip.pill_labels()[1].text() == f"Active {total - 1:,}"
        assert widget.dataset_pills_strip.pill_labels()[3].text() == "Rm 1"
        assert "#FCD34D" in widget.dataset_pills_strip.pill_labels()[3].styleSheet()

        before_frame = len(summary_events)
        widget.struct_index_spinbox.setValue(2)
        app.processEvents()
        assert widget.status_summary_snapshot()["current_frame"] == 2
        assert len(summary_events) > before_frame
    finally:
        widget.close()
        host.close()
        app.processEvents()
        widget.deleteLater()
        host.deleteLater()
        app.processEvents()


def test_main_window_unified_status_bar_syncs_across_pages_and_i18n(loaded_data, monkeypatch):
    from PySide6.QtCore import QCoreApplication
    import NepTrainKit.main as main_module
    from NepTrainKit import i18n
    from NepTrainKit.core.message import MessageManager as CoreMessageManager

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_module.NepTrainKitMainWindow, "updateFrameless", lambda self: self.winId(), raising=False)
    monkeypatch.setattr(
        main_module.NepTrainKitMainWindow,
        "setSystemTitleBarButtonVisible",
        lambda self, visible: None,
        raising=False,
    )
    monkeypatch.setattr(show_nep.ShowNepWidget, "_flush_current_structure_update", lambda *_: None)

    prev_msg_instance = main_module.MessageManager._instance
    window = main_module.NepTrainKitMainWindow()
    try:
        window.resize(1360, 820)
        window.layout().activate()
        app.processEvents()

        # Software-wide status bar docked flush beneath stackedWidget beside navigation rail.
        assert window.app_status_bar.objectName() == "nepMainWindowStatusBar"
        assert window.app_status_bar.height() == 40
        summary_margins = window._app_summary_bar.layout().contentsMargins()
        assert (
            summary_margins.left(),
            summary_margins.top(),
            summary_margins.right(),
            summary_margins.bottom(),
        ) == (16, 4, 16, 4)
        nav_rect = window.navigationInterface.geometry()
        stack_rect = window.stackedWidget.geometry()
        bar_rect = window.app_status_bar.geometry()
        assert stack_rect.x() == nav_rect.right() + 1
        assert bar_rect.x() == stack_rect.x()
        assert bar_rect.width() == stack_rect.width()
        assert bar_rect.y() == stack_rect.bottom() + 1
        assert window.app_status_stack.currentWidget() is window.show_nep_interface.status_bar
        assert window.show_nep_interface.gridLayout.indexOf(window.show_nep_interface.status_bar) == -1

        # Switching to Audit before any dataset loads shows clean unloaded summary pill.
        window.switchTo(window.training_set_audit_host)
        app.processEvents()
        assert window.app_status_stack.currentWidget() is window._app_summary_bar
        assert "Training Set Audit" in window.app_status_context_label.text()
        assert "No dataset loaded" in window.app_status_metrics_label.text()
        unloaded_pills = window.app_status_pills_strip.pill_labels()
        assert [p.text() for p in unloaded_pills] == ["No dataset loaded"]
        assert "border-radius: 5px;" in unloaded_pills[0].styleSheet()

        # Load dataset & navigate frames -> Audit status summary mirrors live counts & frame.
        total = int(loaded_data.atoms_num_list.shape[0])
        viewer = window.show_nep_interface
        viewer.nep_result_data = loaded_data
        viewer._publish_loaded_path_label(
            in_memory=False,
            file_name="train.xyz",
            show_path=str(loaded_data.data_xyz_path),
        )
        viewer.set_dataset()
        loaded_data.select([0, 1])
        viewer.struct_index_spinbox.setValue(1)
        app.processEvents()

        assert "train.xyz" in window.app_status_context_label.text()
        metrics_html = window.app_status_metrics_label.text()
        assert f"Total {total:,}" in metrics_html
        assert f"Active {total:,}" in metrics_html
        assert "Sel 2" in metrics_html
        assert "Frame #1" in metrics_html
        assert [p.text() for p in window.app_status_pills_strip.pill_labels()] == [
            f"Total {total:,}",
            f"Active {total:,}",
            "Sel 2",
            "Frame #1",
        ]
        assert "Rm 0" in window.app_status_detail_label.text()
        assert "Bad 0" in window.app_status_detail_label.text()

        # Live signal updates summary while remaining on Training Set Audit.
        loaded_data.select([2])
        viewer.struct_index_spinbox.setValue(2)
        app.processEvents()
        metrics_html = window.app_status_metrics_label.text()
        assert "Sel 3" in metrics_html
        assert "Frame #2" in metrics_html
        assert [p.text() for p in window.app_status_pills_strip.pill_labels()][2:] == [
            "Sel 3",
            "Frame #2",
        ]

        # Switching to Make Dataset displays seed/card/output pills + synced dataset summary.
        window.switchTo(window.make_data_workspace)
        app.processEvents()
        assert window.app_status_stack.currentWidget() is window._app_summary_bar
        assert "Make Dataset" in window.app_status_context_label.text()
        assert "Original workflow" in window.app_status_context_label.text()
        assert "Seeds 0" in window.app_status_metrics_label.text()
        assert "Cards 0" in window.app_status_metrics_label.text()
        assert "Output 0" in window.app_status_metrics_label.text()
        assert [p.text() for p in window.app_status_pills_strip.pill_labels()] == [
            "Seeds 0",
            "Cards 0",
            "Output 0",
        ]
        assert window.app_status_detail_label.text() == ""
        for page, metric in ((window.validation_page, "Completed"), (window.data_manager_interface, "Showing")):
            window.switchTo(page)
            app.processEvents()
            assert "train.xyz" not in window.app_status_context_label.text()
            assert metric in window.app_status_metrics_label.text()
            assert window.app_status_detail_label.text() == ""
        window.switchTo(window.make_data_workspace)
        app.processEvents()

        editor = window.make_data_workspace.primary_editor
        editor.dataset = [Atoms("Fe"), Atoms("Ni")]
        card = editor.add_card("SuperCellCard")
        assert card is not None
        app.processEvents()
        assert "Seeds 2" in window.app_status_metrics_label.text()
        assert "Cards 1" in window.app_status_metrics_label.text()
        assert [p.text() for p in window.app_status_pills_strip.pill_labels()][:2] == [
            "Seeds 2",
            "Cards 1",
        ]

        card.result_dataset = [Atoms("Fe")] * 5
        card.run_outcome = "succeeded"
        card._results_invalidated = False
        editor._last_completed_card_index = 0
        window._poll_make_data_status()
        app.processEvents()
        make_metrics = window.app_status_metrics_label.text()
        assert "Seeds 2" in make_metrics
        assert "Cards 1" in make_metrics
        assert "Output 5" in make_metrics
        assert [p.text() for p in window.app_status_pills_strip.pill_labels()] == [
            "Seeds 2",
            "Cards 1",
            "Output 5",
        ]

        # Returning to Show NEP restores the docked live status bar and stops Make Dataset timer.
        window.switchTo(window.show_nep_interface)
        app.processEvents()
        assert window.app_status_stack.currentWidget() is window.show_nep_interface.status_bar
        assert not window._make_data_status_timer.isActive()

        # Verify zh_CN catalog translations for unified status bar labels.
        i18n.install_translator(app, "zh_CN")
        try:
            assert (
                QCoreApplication.translate(
                    "ShowNepWidget",
                    "Total {orig} | Active {now} | Sel {selected} | Rm {removed} | Bad {rejected}",
                )
                == "总帧 {orig} | 有效 {now} | 选中 {selected} | 剔除 {removed} | 坏帧 {rejected}"
            )
            assert (
                QCoreApplication.translate(
                    "NepTrainKitMainWindow",
                    "Total {total:,} | Active {active:,} | Sel {selected:,} | Frame #{frame}",
                )
                == "总帧数 {total:,} | 有效帧 {active:,} | 选中 {selected:,} | 当前帧 #{frame}"
            )
            assert (
                QCoreApplication.translate(
                    "NepTrainKitMainWindow",
                    "Seeds {seeds:,} | Cards {cards:,} | Output {outputs:,}",
                )
                == "输入种子 {seeds:,} | 卡片 {cards:,} | 输出帧 {outputs:,}"
            )
        finally:
            i18n.install_translator(app, "en_US")
    finally:
        window.close()
        app.processEvents()
        window.deleteLater()
        app.processEvents()
        main_module.MessageManager._instance = prev_msg_instance
        if prev_msg_instance is None:
            CoreMessageManager.reset_sink()
