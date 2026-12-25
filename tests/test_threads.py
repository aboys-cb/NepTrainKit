import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, QThread
from PySide6.QtWidgets import QApplication

from NepTrainKit.core.io.base import ResultData
from NepTrainKit.ui.threads import BackgroundTask, LoadingThread, run_in_thread


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    app = QApplication.instance() or QApplication([])
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def test_loading_thread_uses_larger_stack_for_numpy_workers():
    thread = LoadingThread(show_tip=False)
    assert thread.stackSize() >= 8 * 1024 * 1024


def test_background_task_reports_failure_without_success():
    task = BackgroundTask(show_tip=False)
    outcomes: list[str] = []
    task.succeeded.connect(lambda _result: outcomes.append("succeeded"))
    task.failed.connect(lambda message: outcomes.append(f"failed:{message}"))

    task.start_work(lambda: (_ for _ in ()).throw(ValueError("boom")))

    assert _wait_until(task.isFinished)
    assert _wait_until(lambda: bool(outcomes))
    assert task.outcome == "failed"
    assert task.error_message == "boom"
    assert outcomes == ["failed:boom"]


def test_background_task_cancels_generator_cooperatively():
    task = BackgroundTask(show_tip=False)
    outcomes: list[str] = []
    task.canceled.connect(lambda: outcomes.append("canceled"))

    def work():
        for index in range(1000):
            time.sleep(0.001)
            yield index

    task.start_work(work)
    assert _wait_until(lambda: task.isRunning())
    task.stop_work()

    assert _wait_until(task.isFinished)
    assert _wait_until(lambda: bool(outcomes))
    assert task.outcome == "canceled"
    assert outcomes == ["canceled"]


def test_run_in_thread_finished_callback_runs_on_parent_thread():
    app = QApplication.instance() or QApplication([])
    parent = QObject()
    main_thread = parent.thread()
    main_ident = threading.get_ident()
    state: dict[str, object] = {}

    def work():
        return threading.get_ident()

    def on_finished(worker_ident):
        state["worker_ident"] = worker_ident
        state["callback_ident"] = threading.get_ident()
        state["callback_thread"] = QThread.currentThread()

    thread = run_in_thread(parent, work, on_finished=on_finished)
    assert thread.stackSize() >= 8 * 1024 * 1024
    assert _wait_until(lambda: "callback_ident" in state)
    app.processEvents()

    assert state["worker_ident"] != main_ident
    assert state["callback_ident"] == main_ident
    assert state["callback_thread"] is main_thread


def test_run_in_thread_error_callback_runs_on_parent_thread():
    app = QApplication.instance() or QApplication([])
    parent = QObject()
    main_thread = parent.thread()
    main_ident = threading.get_ident()
    state: dict[str, object] = {}

    def work():
        raise ValueError("boom")

    def on_error(message):
        state["message"] = message
        state["callback_ident"] = threading.get_ident()
        state["callback_thread"] = QThread.currentThread()

    thread = run_in_thread(parent, work, on_error=on_error)
    assert _wait_until(lambda: "message" in state)
    app.processEvents()

    assert state["message"] == "boom"
    assert state["callback_ident"] == main_ident
    assert state["callback_thread"] is main_thread


def test_run_in_thread_repeated_cleanup_stays_on_parent_thread():
    QApplication.instance() or QApplication([])
    parent = QObject()
    main_ident = threading.get_ident()
    callback_threads: list[int] = []
    target = 100

    def launch_next() -> None:
        run_in_thread(
            parent,
            lambda: None,
            on_finished=lambda _result: handle_finished(),
        )

    def handle_finished() -> None:
        callback_threads.append(threading.get_ident())
        if len(callback_threads) < target:
            launch_next()

    launch_next()
    assert _wait_until(lambda: len(callback_threads) == target, timeout=30.0)
    assert callback_threads == [main_ident] * target


def test_result_data_returns_to_origin_thread_after_background_load():
    app = QApplication.instance() or QApplication([])
    data = ResultData(Path("nep.txt"), Path("train.xyz"), Path("descriptor.out"))
    origin = data.thread()
    loader = QThread()

    data.move_to_load_thread(loader)
    assert data.thread() is loader
    loader.started.connect(data._restore_load_thread_affinity)
    loader.started.connect(loader.quit)
    loader.start()

    assert _wait_until(loader.isFinished)
    app.processEvents()
    assert data.thread() is origin
    loader.deleteLater()


def test_background_task_retains_while_running_and_releases_call_refs():
    import gc
    import weakref
    from NepTrainKit.ui import threads as threads_module

    app = QApplication.instance() or QApplication([])
    started = threading.Event()
    release = threading.Event()

    class _Payload:
        def __init__(self, items):
            self.items = items

    payload = _Payload([object() for _ in range(4)])
    payload_ref = weakref.ref(payload)

    def work(box):
        started.set()
        assert release.wait(5.0)
        return len(box.items)

    task = BackgroundTask(parent=None, show_tip=False)
    task.start_work(work, payload)
    del payload
    assert started.wait(2.0)
    assert task in threads_module._active_threads

    release.set()
    assert _wait_until(task.isFinished)
    assert _wait_until(lambda: task not in threads_module._active_threads)
    app.processEvents()

    assert task.outcome == "succeeded"
    assert task.result == 4
    assert task._func is None
    assert task._args == ()
    assert task._kwargs == {}
    gc.collect()
    assert payload_ref() is None


def test_background_task_auto_delete_clears_result_after_slots():
    from PySide6.QtCore import QEvent

    app = QApplication.instance() or QApplication([])
    parent = QObject()
    seen: list[object] = []

    task = BackgroundTask(parent=parent, show_tip=False, auto_delete=True)
    task.succeeded.connect(lambda result: seen.append((result, task.result, task.outcome)))
    task.start_work(lambda: {"ok": True})

    assert _wait_until(lambda: bool(seen))
    assert seen == [({"ok": True}, {"ok": True}, "succeeded")]
    # Process deferred auto-delete cleanup timer.
    assert _wait_until(lambda: task not in parent.findChildren(QThread))
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    parent.deleteLater()


def test_cooperative_operation_cancellation_and_intra_structure_progress():
    from NepTrainKit.core.cards.operation import DatasetOperation, StructureOperation
    from NepTrainKit.ui.threads import DataProcessingThread, FilterProcessingThread

    started = threading.Event()
    progress_updates: list[int] = []
    errors: list[object] = []

    class SlowStructureOp(StructureOperation):
        def run_structure(self, structure, params):
            self.report_progress(25)
            started.set()
            for step in range(200):
                self.check_interrupted()
                if step == 1:
                    self.report_progress(50)
                time.sleep(0.005)
            return [structure]

    thread = DataProcessingThread(["s1", "s2"], SlowStructureOp())
    thread.progressSignal.connect(progress_updates.append)
    thread.errorSignal.connect(errors.append)
    thread.start()

    assert started.wait(2.0)
    thread.requestInterruption()
    assert _wait_until(thread.isFinished)
    assert thread.outcome == "canceled"
    assert errors == []
    assert any(0 < pct < 50 for pct in progress_updates)

    ds_started = threading.Event()
    ds_errors: list[object] = []

    class SlowDatasetOp(DatasetOperation):
        def run_dataset(self, dataset, params):
            self.report_progress(30)
            ds_started.set()
            for _ in range(200):
                self.check_interrupted()
                time.sleep(0.005)
            return list(dataset)

    ds_thread = FilterProcessingThread(dataset=["s1"], operation=SlowDatasetOp())
    ds_thread.errorSignal.connect(ds_errors.append)
    ds_thread.start()
    assert ds_started.wait(2.0)
    ds_thread.requestInterruption()
    assert _wait_until(ds_thread.isFinished)
    assert ds_thread.outcome == "canceled"
    assert ds_errors == []


def test_sparse_point_background_progress_dialog_supports_cancel():
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QProgressDialog, QPushButton, QWidget
    import NepTrainKit.ui.views.nep as nep_view_module
    from NepTrainKit.core.cards.operation import check_interrupted

    QApplication.instance() or QApplication([])
    started = threading.Event()

    def slow_sparse(**_kwargs):
        started.set()
        for _ in range(200):
            check_interrupted()
            time.sleep(0.005)
        return ([0], False)

    class _Control:
        def __init__(self, value, items=None):
            self._value = value
            self._items = list(items or [])

        def value(self):
            return self._value

        def setValue(self, value):
            self._value = value

        def currentIndex(self):
            return self._value

        def setCurrentIndex(self, value):
            self._value = value

        def currentData(self):
            return self._items[self._value] if self._items else self._value

        def findData(self, value):
            return self._items.index(value) if value in self._items else -1

        def text(self):
            return self._value

        def setText(self, value):
            self._value = value

        def isChecked(self):
            return bool(self._value)

    box = SimpleNamespace(
        intSpinBox=_Control(5),
        doubleSpinBox=_Control(0.1),
        coverageRadiusSpinBox=_Control(0.25),
        regionCheck=_Control(False),
        descriptorCombo=_Control(0, ["reduced", "raw"]),
        modeCombo=_Control(0, ["count", "r2"]),
        strategyCombo=_Control(0, ["global", "element_set", "physics"]),
        physicsCountModeCombo=_Control(0, ["limit", "automatic"]),
        r2SpinBox=_Control(0.9),
        trainingPathEdit=_Control(""),
        trainingOverlayCheck=_Control(False),
        exec=lambda: True,
    )

    widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
    QWidget.__init__(widget)
    widget._parent = None
    data = SimpleNamespace(
        structure=SimpleNamespace(num=10),
        sparse_point_selection=slow_sparse,
    )
    widget.canvas = SimpleNamespace(nep_result_data=data, select_index=MagicMock())
    created_dialogs: list[QProgressDialog] = []
    real_progress_dialog = QProgressDialog

    def make_dialog(*args, **kwargs):
        dlg = real_progress_dialog(*args, **kwargs)
        created_dialogs.append(dlg)

        def click_cancel_when_started():
            if started.is_set():
                btn = dlg.findChild(QPushButton)
                assert btn is not None
                btn.click()
            else:
                QTimer.singleShot(10, click_cancel_when_started)

        QTimer.singleShot(10, click_cancel_when_started)
        return dlg

    try:
        with (
            patch.object(nep_view_module, "SPARSE_BACKGROUND_THRESHOLD", 4),
            patch.object(nep_view_module, "SparseMessageBox", return_value=box),
            patch.object(nep_view_module, "QProgressDialog", side_effect=make_dialog),
            patch.object(nep_view_module.MessageManager, "send_info_message") as info_msg,
        ):
            nep_view_module.NepResultPlotWidget.sparse_point(widget)

        assert len(created_dialogs) == 1
        assert created_dialogs[0].findChild(QPushButton) is not None
        widget.canvas.select_index.assert_not_called()
        assert any("canceled" in call.args[0].lower() for call in info_msg.call_args_list)
    finally:
        for dlg in created_dialogs:
            dlg.close()
            dlg.deleteLater()
        widget.deleteLater()


def test_training_overlay_pca_runs_off_gui_thread_and_surfaces_errors(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch
    from PySide6.QtWidgets import QWidget
    import numpy as np
    import NepTrainKit.ui.views.nep as nep_view_module
    from NepTrainKit.ui.widgets.dialogs.training_overlay import TrainingOverlayDialog

    QApplication.instance() or QApplication([])
    gui_ident = threading.get_ident()
    worker_idents: list[int] = []

    def recording_pca(**_kwargs):
        worker_idents.append(threading.get_ident())
        return {
            "training_pca": np.array([[0.0, 0.0]], dtype=np.float32),
            "current_pca": np.array([[1.0, 1.0]], dtype=np.float32),
            "selected_current_indices": np.array([0], dtype=np.int32),
        }

    shown_dialogs: list[object] = []

    class _FakeOverlayDialog:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        compute_pca_data = staticmethod(recording_pca)

        def show(self):
            shown_dialogs.append(self)

    widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
    QWidget.__init__(widget)
    widget._parent = None
    try:
        with patch.object(nep_view_module, "TrainingOverlayDialog", _FakeOverlayDialog):
            widget._launch_training_overlay("train.xyz", object(), [0])

        assert len(worker_idents) == 1
        assert worker_idents[0] != gui_ident
        assert len(shown_dialogs) == 1

        # Real TrainingOverlayDialog.compute_pca_data must surface load errors via warning message.
        missing_train = tmp_path / "does_not_exist.xyz"
        fake_data = SimpleNamespace(
            descriptor=SimpleNamespace(
                now_data=np.array([[0.0, 0.1], [1.0, 1.1]], dtype=np.float32),
                data=SimpleNamespace(now_indices=np.array([0, 1], dtype=np.int32)),
            ),
            _descriptor_raw_all=None,
            nep_calc=None,
        )
        with patch.object(nep_view_module.MessageManager, "send_warning_message") as warn_msg:
            widget._launch_training_overlay(str(missing_train), fake_data, [0])

        warn_msg.assert_called_once()
        assert "failed" in warn_msg.call_args.args[0].lower()

        # Direct async helper also works off the GUI thread.
        async_errors: list[str] = []
        task = TrainingOverlayDialog.compute_pca_data_async(
            None,
            str(missing_train),
            fake_data,
            [0],
            on_failed=async_errors.append,
        )
        assert _wait_until(task.isFinished)
        assert _wait_until(lambda: bool(async_errors))
        assert task.outcome == "failed"
    finally:
        widget.deleteLater()
