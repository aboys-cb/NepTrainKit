#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations


import time
import traceback
import weakref
from collections.abc import Iterable
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, QThread, QTimer, Qt, Signal, Slot
from qfluentwidgets import StateToolTip
from ase.build.tools import sort as ase_sort
from loguru import logger

from NepTrainKit.ui.messages import translate_runtime_error
from NepTrainKit.core.cards.operation import (
    DatasetOperation,
    GeneratorOperation,
    OperationCanceledError,
    StructureOperation,
    operation_execution_context,
)


_NUMPY_WORKER_STACK_SIZE = 8 * 1024 * 1024
_task_threads = weakref.WeakSet()
_active_threads: set[QThread] = set()


class ThreadShutdownGuard(QObject):
    """Keep the window/event loop alive until application workers stop.

    The registry includes unparented processing tasks. Plain loader QThreads
    are found through the window's QObject tree. Never terminate native work.
    """

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.closing = False
        self.timer = QTimer(self)
        self.timer.setInterval(25)
        self.timer.timeout.connect(self._retry_close)
        QCoreApplication.instance().aboutToQuit.connect(self.wait_for_workers)

    def _workers(self):
        threads = set(self.window.findChildren(QThread)) | set(_task_threads) | set(_active_threads)
        active = []
        for thread in threads:
            try:
                # wait(0) also checks thread-local teardown after finished.
                if not thread.wait(0):
                    thread._shutdown_requested = True
                    thread.requestInterruption()
                    thread.quit()
                    active.append(thread)
                else:
                    _active_threads.discard(thread)
            except RuntimeError:
                _active_threads.discard(thread)  # A finished job's deferred deletion has already run.
        return active

    def request_close(self):
        self.closing = True
        if not self._workers():
            self.timer.stop()
            return True
        self.window.setEnabled(False)
        self.timer.start()
        return False

    @Slot()
    def _retry_close(self):
        if not self._workers():
            self.timer.stop()
            self.window.close()

    @Slot()
    def wait_for_workers(self):
        """Cover app.quit()/OS quit, where another close event is not assured."""
        self.closing = True
        self.timer.stop()
        for thread in self._workers():
            thread.wait()
            _active_threads.discard(thread)


class BackgroundTask(QThread):
    """Run one callable without blocking the GUI thread.

    Cancellation is cooperative: generator-style jobs stop between yielded
    items, while a blocking callable is allowed to return normally.  The task
    never uses ``QThread.terminate()``, which can leave Python, Qt, or native
    library state locked.
    """

    progressSignal = Signal(int)
    succeeded = Signal(object)
    failed = Signal(str)
    canceled = Signal()

    def __init__(self, parent=None, show_tip=True, title='running', *, auto_delete: bool = False):
        super().__init__(parent)
        _task_threads.add(self)
        self.setStackSize(_NUMPY_WORKER_STACK_SIZE)
        self.show_tip = show_tip
        self.title = self.tr("Running") if title == "running" else title
        self._parent = parent
        self._auto_delete = bool(auto_delete)
        self._tip_signals_connected = False
        self.tip: StateToolTip | None = None
        self._kwargs: Any = {}
        self._args: Any = ()
        self._func: Any = None
        self._outcome = "idle"
        self._result: Any = None
        self._error_message = ""
        self.finished.connect(
            self._on_thread_finished,
            Qt.ConnectionType.QueuedConnection,
        )

    def start(self, *args, **kwargs):
        _active_threads.add(self)
        try:
            super().start(*args, **kwargs)
        except Exception:
            _active_threads.discard(self)
            raise

    @Slot()
    def _on_thread_finished(self) -> None:
        try:
            if self.isRunning():
                self.wait()
        except RuntimeError:
            pass
        _active_threads.discard(self)
        self._func = None
        self._args = ()
        self._kwargs = {}
        if self._auto_delete:
            QTimer.singleShot(0, self, self._cleanup_auto_delete)

    @Slot()
    def _cleanup_auto_delete(self) -> None:
        try:
            if self.isRunning():
                return
            self._result = None
            self.deleteLater()
        except RuntimeError:
            pass

    @property
    def outcome(self) -> str:
        """Return ``idle``, ``running``, ``succeeded``, ``failed``, or ``canceled``."""
        return self._outcome

    @property
    def result(self) -> Any:
        return self._result

    @property
    def error_message(self) -> str:
        return self._error_message

    def run(self):
        self._outcome = "running"
        func = self._func
        args = self._args
        kwargs = self._kwargs
        try:
            with operation_execution_context(
                is_canceled=self.isInterruptionRequested,
                report_progress=self.progressSignal.emit,
            ):
                result = func(*args, **kwargs)
                if isinstance(result, Iterable):
                    for i, _ in enumerate(result):
                        if self.isInterruptionRequested():
                            close = getattr(result, "close", None)
                            if callable(close):
                                close()
                            self._outcome = "canceled"
                            self.canceled.emit()
                            return
                        self.progressSignal.emit(i)
            if self.isInterruptionRequested():
                self._outcome = "canceled"
                self.canceled.emit()
                return
        except OperationCanceledError:
            self._outcome = "canceled"
            self.canceled.emit()
            return
        except Exception as exc:  # noqa: BLE001
            self._outcome = "failed"
            self._error_message = str(exc)
            logger.debug(traceback.format_exc())
            self.failed.emit(self._error_message)
            return
        finally:
            self._func = None
            self._args = ()
            self._kwargs = {}

        self._result = result
        self._outcome = "succeeded"
        self.succeeded.emit(result)

    def start_work(self, func, *args, **kwargs):
        if self.isRunning():
            raise RuntimeError("Background task is already running.")
        if self.show_tip:
            self.tip = StateToolTip(self.title, self.tr("Please wait patiently..."), self._parent)
            self.tip.show()
            if not self._tip_signals_connected:
                self.succeeded.connect(self.__finished_work)
                self.failed.connect(self.__failed_work)
                self.canceled.connect(self.__canceled_work)
                self._tip_signals_connected = True
            self.tip.closedSignal.connect(self.stop_work)
        else:
            self.tip = None
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self._result = None
        self._error_message = ""
        self.start()

    def __finished_work(self, _result=None):
        tip = self.tip
        if tip is not None:
            self.tip = None
            tip.setContent(self.tr("Success"))
            tip.setState(True)

    def __failed_work(self, message: str):
        tip = self.tip
        if tip is not None:
            self.tip = None
            tip.setContent(self.tr("Failed: {message}").format(message=translate_runtime_error(message)))
            tip.setState(True)

    def __canceled_work(self):
        tip = self.tip
        if tip is not None:
            self.tip = None
            tip.setContent(self.tr("Canceled"))
            tip.setState(True)

    def stop_work(self):
        """Request cooperative cancellation without killing the native thread."""
        if self.isRunning():
            self.requestInterruption()

    cancel = stop_work


# Compatibility for external extensions.  Application code uses BackgroundTask.
LoadingThread = BackgroundTask


class DataProcessingThread(QThread):

    progressSignal = Signal(int)
    finishSignal = Signal()
    errorSignal = Signal(object)

    def __init__(self, dataset, process_func, params=None):
        super().__init__()
        _task_threads.add(self)
        self.dataset = dataset
        self.process_func = process_func
        self.params = params
        self.result_dataset = []
        self.elapsed_seconds = 0.0
        self.outcome = "idle"
        self.setStackSize(_NUMPY_WORKER_STACK_SIZE)
        self.finished.connect(
            self._on_thread_finished,
            Qt.ConnectionType.QueuedConnection,
        )

    def start(self, *args, **kwargs):
        _active_threads.add(self)
        try:
            super().start(*args, **kwargs)
        except Exception:
            _active_threads.discard(self)
            raise

    @Slot()
    def _on_thread_finished(self) -> None:
        try:
            if self.isRunning():
                self.wait()
        except RuntimeError:
            pass
        _active_threads.discard(self)

    def run(self):
        start = time.perf_counter()
        self.outcome = "running"
        try:
            total = len(self.dataset)
            self.progressSignal.emit(0)
            from NepTrainKit.config import Config  # Lazy import to avoid cycles
            sort_atoms = Config.getboolean("widget", "sort_atoms", False)
            for index, structure in enumerate(self.dataset):
                if self.isInterruptionRequested():
                    self.outcome = "canceled"
                    break

                def _report_subprogress(sub_pct: int, *, idx: int = index, count: int = total) -> None:
                    if count <= 0:
                        return
                    sub = max(0, min(100, int(sub_pct)))
                    overall = int((idx + sub / 100.0) / count * 100)
                    self.progressSignal.emit(max(0, min(100, overall)))

                with operation_execution_context(
                    is_canceled=self.isInterruptionRequested,
                    report_progress=_report_subprogress,
                ):
                    if isinstance(self.process_func, StructureOperation):
                        processed = self.process_func.run_structure(structure, self.params)
                    else:
                        processed = self.process_func(structure)
                if sort_atoms:
                    processed = [ase_sort(s) for s in processed]
                self.result_dataset.extend(processed)
                self.progressSignal.emit(int((index + 1) / total * 100))
                if self.isInterruptionRequested():
                    self.outcome = "canceled"
                    break
            self.elapsed_seconds = time.perf_counter() - start
            if self.outcome != "canceled":
                self.outcome = "succeeded"
            self.finishSignal.emit()
        except OperationCanceledError:
            self.elapsed_seconds = time.perf_counter() - start
            self.outcome = "canceled"
            self.finishSignal.emit()
        except Exception as e:  # noqa: BLE001
            self.elapsed_seconds = time.perf_counter() - start
            self.outcome = "failed"
            logger.debug(traceback.format_exc())
            self.errorSignal.emit(e)


class FilterProcessingThread(QThread):

    progressSignal = Signal(int)
    finishSignal = Signal()
    errorSignal = Signal(object)

    def __init__(self, process_func=None, dataset=None, operation=None, params=None):
        super().__init__()
        _task_threads.add(self)
        self.process_func = process_func
        self.dataset = dataset
        self.operation = operation
        self.params = params
        self.result_dataset = []
        self.elapsed_seconds = 0.0
        self.outcome = "idle"
        self.setStackSize(_NUMPY_WORKER_STACK_SIZE)
        self.finished.connect(
            self._on_thread_finished,
            Qt.ConnectionType.QueuedConnection,
        )

    def start(self, *args, **kwargs):
        _active_threads.add(self)
        try:
            super().start(*args, **kwargs)
        except Exception:
            _active_threads.discard(self)
            raise

    @Slot()
    def _on_thread_finished(self) -> None:
        try:
            if self.isRunning():
                self.wait()
        except RuntimeError:
            pass
        _active_threads.discard(self)

    def run(self):
        start = time.perf_counter()
        self.outcome = "running"
        try:
            if self.isInterruptionRequested():
                self.outcome = "canceled"
                self.elapsed_seconds = time.perf_counter() - start
                self.finishSignal.emit()
                return
            self.progressSignal.emit(0)
            with operation_execution_context(
                is_canceled=self.isInterruptionRequested,
                report_progress=self.progressSignal.emit,
            ):
                if isinstance(self.operation, DatasetOperation):
                    self.result_dataset = self.operation.run_dataset(self.dataset, self.params)
                elif isinstance(self.operation, GeneratorOperation):
                    self.result_dataset = self.operation.generate(self.params)
                else:
                    result = self.process_func()
                    if result is not None:
                        self.result_dataset = result
            if self.isInterruptionRequested():
                self.outcome = "canceled"
                self.elapsed_seconds = time.perf_counter() - start
                self.finishSignal.emit()
                return
            self.progressSignal.emit(100)
            self.elapsed_seconds = time.perf_counter() - start
            self.outcome = "succeeded"
            self.finishSignal.emit()
        except OperationCanceledError:
            self.elapsed_seconds = time.perf_counter() - start
            self.outcome = "canceled"
            self.finishSignal.emit()
        except Exception as e:  # noqa: BLE001
            self.elapsed_seconds = time.perf_counter() - start
            self.outcome = "failed"
            logger.debug(traceback.format_exc())
            self.errorSignal.emit(e)


class FunctionWorker(QObject):
    """Run an arbitrary callable in a QThread and return its result via signals.

    Notes
    -----
    The callable must not touch Qt UI objects. It should only perform pure
    computation or IO and then return a Python object.
    """

    finished = Signal(object)
    error = Signal(str)

    def __init__(self, func, args=(), kwargs=None):
        super().__init__()
        self._func = func
        self._args = args or ()
        self._kwargs = kwargs or {}

    @Slot()
    def run(self) -> None:
        func = self._func
        args = self._args
        kwargs = self._kwargs
        try:
            result = func(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            logger.debug(traceback.format_exc())
            self.error.emit(str(e))
            return
        finally:
            self._func = None
            self._args = ()
            self._kwargs = {}
        self.finished.emit(result)


class CallbackRelay(QObject):
    """Forward worker results and final cleanup to the parent's thread."""

    def __init__(self, on_finished=None, on_error=None, parent=None):
        super().__init__(parent)
        self._on_finished = on_finished
        self._on_error = on_error
        self._thread: QThread | None = None
        self._worker: FunctionWorker | None = None
        self._outcome: tuple[str, object] | None = None
        self._thread_finished = False
        self._worker_destroyed = False

    def bind_job(self, thread: QThread, worker: FunctionWorker) -> None:
        """Retain the job objects until the worker thread has fully stopped."""
        self._thread = thread
        self._worker = worker

    @Slot(object)
    def capture_finished(self, result) -> None:
        self._outcome = ("finished", result)
        self._finalize_if_ready()

    @Slot(str)
    def capture_error(self, message: str) -> None:
        self._outcome = ("error", message)
        self._finalize_if_ready()

    @Slot()
    def handle_thread_finished(self) -> None:
        self._thread_finished = True
        self._finalize_if_ready()

    @Slot()
    def handle_worker_destroyed(self) -> None:
        self._worker_destroyed = True
        self._finalize_if_ready()

    def _finalize_if_ready(self) -> None:
        """Publish the result only after native thread and worker teardown."""
        if (
            self._outcome is None
            or not self._thread_finished
            or not self._worker_destroyed
        ):
            return

        thread = self._thread
        outcome, payload = self._outcome
        try:
            # ``QThread.finished`` is emitted before all thread-local cleanup is
            # complete.  Synchronize here before any owner can release QThread.
            if thread is not None:
                thread.wait()
                if getattr(thread, "_shutdown_requested", False):
                    return
            if outcome == "finished":
                if self._on_finished is not None:
                    self._on_finished(payload)
            elif self._on_error is not None:
                self._on_error(str(payload))
        finally:
            self._worker = None
            self._thread = None
            self._outcome = None
            self._on_finished = None
            self._on_error = None
            if thread is not None:
                _active_threads.discard(thread)
                thread.deleteLater()
            self.deleteLater()


def run_in_thread(parent, func, *args, on_finished=None, on_error=None, **kwargs) -> QThread:
    """Convenience helper to run ``func`` in a background QThread.

    Returns
    -------
    QThread
        Started thread. Caller should keep a reference until finished.
    """
    thread = QThread(parent)
    _task_threads.add(thread)
    # Qt's default macOS worker stack can be as small as 544 KiB.  NumPy/SciPy
    # routines used by background dataset analysis can exceed that limit.
    thread.setStackSize(_NUMPY_WORKER_STACK_SIZE)
    worker = FunctionWorker(func, args=args, kwargs=kwargs)
    worker.moveToThread(thread)
    relay = CallbackRelay(on_finished=on_finished, on_error=on_error, parent=parent)
    # The main-thread relay owns the Python references.  Never clear these from
    # a context-less ``QThread.finished`` lambda: that signal is emitted by the
    # worker thread and can race Shiboken wrapper destruction.
    relay.bind_job(thread, worker)

    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    worker.error.connect(thread.quit)

    worker.finished.connect(relay.capture_finished)
    worker.error.connect(relay.capture_error)

    # QThread guarantees that deferred deletions posted from ``finished`` are
    # processed before the native thread is fully torn down.
    thread.finished.connect(worker.deleteLater)
    worker.destroyed.connect(relay.handle_worker_destroyed)
    thread.finished.connect(relay.handle_thread_finished)

    _active_threads.add(thread)
    try:
        thread.start()
    except Exception:
        _active_threads.discard(thread)
        raise
    return thread


__all__ = [
    'BackgroundTask',
    'LoadingThread',
    'DataProcessingThread',
    'FilterProcessingThread',
    'FunctionWorker',
    'run_in_thread',
]
