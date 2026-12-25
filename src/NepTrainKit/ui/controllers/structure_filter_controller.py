"""Asynchronous state controller for the Show NEP structure filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal

from NepTrainKit.core.query_expr import (
    active_plot_context,
    expression_uses_plot_coordinates,
)
from NepTrainKit.core.search import StructureFilterEngine, StructureFilterValidationError
from NepTrainKit.core.types import FilterField, StructureFilterResult, StructureFilterSpec
from NepTrainKit.ui.threads import run_in_thread


@dataclass
class StructureFilterState:
    spec: StructureFilterSpec = StructureFilterSpec()
    result: StructureFilterResult | None = None
    error: StructureFilterValidationError | None = None
    running: bool = False
    stale: bool = False


class StructureFilterController(QObject):
    """Own the active query and reject superseded background results."""

    stateChanged = Signal(object)
    previewReady = Signal(object)
    previewFailed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = StructureFilterState()
        self._dataset = None
        self._plot_context_provider: Callable[[], Any] | None = None
        self._static_plot_context: Any = None
        self._result_plot_key: Any = None
        self._job_id = 0
        # Only one evaluation runs at a time; newer requests rerun it once.
        self._busy = False
        self._running_job_id = 0
        self._rerun = False

    def set_plot_context_provider(self, provider: Callable[[], Any] | None) -> None:
        """Register a GUI-thread callable returning the active plot coordinate snapshot."""
        self._plot_context_provider = provider
        self._static_plot_context = None

    def set_plot_context(self, context: Any) -> None:
        """Attach an explicit plot coordinate snapshot (for tests or headless callers)."""
        self._plot_context_provider = None
        self._static_plot_context = context

    def _resolve_plot_context(self) -> Any:
        provider = self._plot_context_provider
        if callable(provider):
            try:
                return provider()
            except Exception:
                return None
        return self._static_plot_context

    @staticmethod
    def _spec_uses_plot_coords(spec: StructureFilterSpec) -> bool:
        for condition in getattr(spec, "conditions", ()):
            if not getattr(condition, "enabled", True):
                continue
            if getattr(condition, "field", None) != FilterField.EXPRESSION:
                continue
            values = getattr(condition, "text_values", ())
            if values and expression_uses_plot_coordinates(str(values[0])):
                return True
        return False

    @staticmethod
    def _plot_context_key(context: Any) -> Any:
        if context is None:
            return None
        key = getattr(context, "plot_key", None)
        if key is not None:
            return key
        return id(context)

    @property
    def dataset(self):
        return self._dataset

    def set_dataset(self, dataset) -> None:
        self._job_id += 1
        self._rerun = False
        self._dataset = dataset
        self._result_plot_key = None
        self.state.result = None
        self.state.error = None
        self.state.running = False
        self.state.stale = False
        self.stateChanged.emit(self.state)

    def set_spec(self, spec: StructureFilterSpec) -> None:
        if spec == self.state.spec:
            return
        self._job_id += 1
        self.state.spec = spec
        self.state.error = None
        self.state.running = False
        self.state.stale = self.state.result is not None
        self.stateChanged.emit(self.state)

    def invalidate_result(self) -> None:
        self._job_id += 1
        self.state.running = False
        if self.state.result is not None:
            self.state.stale = True
        self.stateChanged.emit(self.state)

    def clear(self) -> None:
        self._job_id += 1
        self._rerun = False
        self._result_plot_key = None
        self.state = StructureFilterState()
        self.stateChanged.emit(self.state)

    def result_is_current(self) -> bool:
        result = self.state.result
        if result is None or self.state.stale or self._dataset is None:
            return False
        if self._spec_uses_plot_coords(self.state.spec):
            current_key = self._plot_context_key(self._resolve_plot_context())
            if current_key != self._result_plot_key:
                return False
        return (
            result.spec == self.state.spec
            and result.dataset_version == StructureFilterEngine.dataset_version(self._dataset)
        )

    def preview(self) -> None:
        dataset = self._dataset
        spec = self.state.spec
        if dataset is None:
            error = StructureFilterValidationError("invalid_dataset", "No dataset is loaded.")
            self.state.error = error
            self.previewFailed.emit(error)
            self.stateChanged.emit(self.state)
            return

        if self._busy:
            # Do not stack threads that share the dataset caches.  The running
            # job is still useful if nothing changed since it started.
            if self._job_id != self._running_job_id:
                self._rerun = True
            self.state.running = True
            self.state.error = None
            self.stateChanged.emit(self.state)
            return

        self._job_id += 1
        job_id = self._job_id
        self._running_job_id = job_id
        self._busy = True
        dataset_id = id(dataset)
        plot_context = self._resolve_plot_context()
        plot_key = self._plot_context_key(plot_context)
        self.state.running = True
        self.state.error = None
        self.stateChanged.emit(self.state)

        def _compute():
            try:
                with active_plot_context(plot_context):
                    return StructureFilterEngine.evaluate(dataset, spec)
            except StructureFilterValidationError as exc:
                return exc

        def _done(value) -> None:
            if self._finish_job():
                return
            if job_id != self._job_id or self._dataset is None or id(self._dataset) != dataset_id:
                return
            self.state.running = False
            if isinstance(value, StructureFilterValidationError):
                self.state.error = value
                self.state.stale = self.state.result is not None
                self.previewFailed.emit(value)
            else:
                self.state.result = value
                self._result_plot_key = plot_key
                self.state.error = None
                self.state.stale = False
                self.previewReady.emit(value)
            self.stateChanged.emit(self.state)

        def _failed(message: str) -> None:
            if self._finish_job():
                return
            if job_id != self._job_id:
                return
            error = StructureFilterValidationError("search_failed", message)
            self.state.running = False
            self.state.error = error
            self.state.stale = self.state.result is not None
            self.previewFailed.emit(error)
            self.stateChanged.emit(self.state)

        run_in_thread(self, _compute, on_finished=_done, on_error=_failed)

    def _finish_job(self) -> bool:
        """Release the worker slot; return True when a newer preview took over."""
        self._busy = False
        if not self._rerun:
            return False
        self._rerun = False
        self.preview()
        return True
