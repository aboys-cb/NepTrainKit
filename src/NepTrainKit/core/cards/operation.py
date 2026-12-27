"""Base operation contracts for Make Dataset cards."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import threading
from typing import Any


class OperationCanceledError(RuntimeError):
    """Raised when an operation aborts due to cooperative cancellation."""


_EXECUTION_STATE = threading.local()


@contextmanager
def operation_execution_context(
    *,
    is_canceled: Callable[[], bool] | None = None,
    report_progress: Callable[[int], None] | None = None,
):
    """Bind cooperative cancellation and progress callbacks to the current thread."""
    prev_is_canceled = getattr(_EXECUTION_STATE, "is_canceled", None)
    prev_report_progress = getattr(_EXECUTION_STATE, "report_progress", None)
    _EXECUTION_STATE.is_canceled = is_canceled
    _EXECUTION_STATE.report_progress = report_progress
    try:
        yield
    finally:
        _EXECUTION_STATE.is_canceled = prev_is_canceled
        _EXECUTION_STATE.report_progress = prev_report_progress


def is_operation_interrupted() -> bool:
    """Return ``True`` when the active worker thread has requested cancellation."""
    checker = getattr(_EXECUTION_STATE, "is_canceled", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return False
    return False


def check_interrupted() -> None:
    """Raise :class:`OperationCanceledError` if cooperative cancellation was requested."""
    if is_operation_interrupted():
        raise OperationCanceledError("Operation canceled.")


def report_operation_progress(progress: int) -> None:
    """Report intra-operation progress percentage (0-100) to the active worker."""
    reporter = getattr(_EXECUTION_STATE, "report_progress", None)
    if callable(reporter):
        try:
            clamped = max(0, min(100, int(progress)))
            reporter(clamped)
        except Exception:
            pass


class _CooperativeOperationMixin:
    """Shared cooperative cancellation and progress hooks for card operations."""

    @staticmethod
    def is_interrupted() -> bool:
        """Return ``True`` when the hosting worker requested cancellation."""
        return is_operation_interrupted()

    @staticmethod
    def check_interrupted() -> None:
        """Raise :class:`OperationCanceledError` when cancellation was requested."""
        check_interrupted()

    @staticmethod
    def report_progress(progress: int) -> None:
        """Forward intra-operation progress (0-100) to the hosting worker."""
        report_operation_progress(progress)


class StructureOperation(_CooperativeOperationMixin, ABC):
    """Operation that transforms one structure into zero or more structures."""

    @abstractmethod
    def run_structure(self, structure, params: Any) -> list:
        """Transform a single structure."""


class DatasetOperation(_CooperativeOperationMixin, ABC):
    """Operation that transforms or filters a whole dataset at once."""

    @abstractmethod
    def run_dataset(self, dataset, params: Any) -> list:
        """Transform a complete dataset."""


class GeneratorOperation(_CooperativeOperationMixin, ABC):
    """Operation that generates structures without an input dataset."""

    @abstractmethod
    def generate(self, params: Any) -> list:
        """Generate a dataset."""


def params_to_dict(params: Any) -> dict[str, Any]:
    """Serialize operation parameters to a plain dictionary."""
    if params is None:
        return {}
    if is_dataclass(params):
        return asdict(params)
    if isinstance(params, dict):
        return dict(params)
    raise TypeError(f"Unsupported params type: {type(params).__name__}")


__all__ = [
    "DatasetOperation",
    "GeneratorOperation",
    "OperationCanceledError",
    "StructureOperation",
    "check_interrupted",
    "is_operation_interrupted",
    "operation_execution_context",
    "params_to_dict",
    "report_operation_progress",
]
