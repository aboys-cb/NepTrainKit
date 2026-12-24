"""Pure-Python state container for the model validation workbench.

This module intentionally has zero Qt/PySide6 dependencies so workspace
selection, run scope, curve visibility, and comparison roles can be tested
and reasoned about independently of UI widgets.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

RUN_SCOPES: tuple[str, ...] = ("property", "selection", "suite")
RUN_SCOPE_ALIASES: dict[str, str] = {
    "current": "property",
    "selected": "selection",
    "all": "suite",
}
VALID_RUN_SCOPES: frozenset[str] = frozenset((*RUN_SCOPES, *RUN_SCOPE_ALIASES))
ACCURACY_PROPERTIES: tuple[str, ...] = ("energy", "force", "virial", "mforce")


@dataclass
class ValidationWorkspaceState:
    """Single source of truth for validation workbench selection and run state."""

    suite_id: int | None = None
    displayed_suite_id: int | None = None
    current_model_id: int | None = None
    comparison_model_ids: list[int] = field(default_factory=list)
    baseline_model_id: int | None = None
    baseline_note: str = ""
    tolerance: float | None = None
    property_kind: str = "eos"
    available_properties: tuple[str, ...] = ()
    accuracy_property: str = "force"
    run_scope: str = "property"
    curves_expanded: bool = False
    focused_reference_id: str | None = None
    selected_group_ids: list[str] = field(default_factory=list)
    checked_item_ids: set[str] = field(default_factory=set)
    topic_id: int | str | None = "all"
    search_filter: str = ""
    hidden_curves: set[int | None] = field(default_factory=set)
    available_model_ids: tuple[int, ...] = ()
    model_labels: dict[int, str] = field(default_factory=dict)

    @property
    def normalized_run_scope(self) -> str:
        """Map conceptual scope aliases (current/selected/all) to workbench scopes."""
        return RUN_SCOPE_ALIASES.get(self.run_scope, self.run_scope)

    def set_suite(self, suite_id: int | None) -> bool:
        changed = self.suite_id != suite_id
        self.suite_id = suite_id
        return changed

    def set_current_model(self, model_id: int | None) -> bool:
        changed = self.current_model_id != model_id
        self.current_model_id = model_id
        if model_id is not None and model_id in self.comparison_model_ids:
            self.comparison_model_ids = [
                key for key in self.comparison_model_ids if key != model_id
            ]
            changed = True
        return changed

    def set_comparison_models(
        self,
        model_ids: Iterable[int],
        *,
        eligible_ids: Iterable[int] | None = None,
    ) -> list[int]:
        eligible = None if eligible_ids is None else set(eligible_ids)
        cleaned: list[int] = []
        seen: set[int] = set()
        for key in model_ids:
            if key is None or key == self.current_model_id or key in seen:
                continue
            if eligible is not None and key not in eligible:
                continue
            seen.add(key)
            cleaned.append(key)
        self.comparison_model_ids = cleaned
        return list(self.comparison_model_ids)

    def remove_comparison_model(self, model_id: int) -> bool:
        if model_id not in self.comparison_model_ids:
            return False
        self.comparison_model_ids = [
            key for key in self.comparison_model_ids if key != model_id
        ]
        return True

    def selected_model_ids(self) -> list[int]:
        if self.current_model_id is None:
            return list(self.comparison_model_ids)
        return [self.current_model_id, *self.comparison_model_ids]

    def active_curve_model_ids(
        self,
        *,
        include_baseline: bool = False,
        preferred_order: Iterable[int] = (),
    ) -> list[int]:
        """Return ordered model IDs participating in curve overlays and model cards."""
        base = (self.baseline_model_id,) if include_baseline else ()
        active = list(
            dict.fromkeys(
                key
                for key in (self.current_model_id, *base, *self.comparison_model_ids)
                if key is not None
            )
        )
        retained = [key for key in preferred_order if key in active]
        return list(dict.fromkeys([*retained, *active]))

    def set_baseline(self, model_id: int | None, note: str = "") -> None:
        self.baseline_model_id = model_id
        self.baseline_note = note

    def set_tolerance(self, tolerance: float | None) -> None:
        self.tolerance = float(tolerance) if isinstance(tolerance, (int, float)) else None

    def set_property_kind(self, kind: str | None) -> bool:
        normalized = kind or "eos"
        changed = self.property_kind != normalized
        self.property_kind = normalized
        return changed

    def set_available_properties(self, kinds: Iterable[str]) -> str:
        unique = tuple(dict.fromkeys(kind for kind in kinds if kind))
        self.available_properties = unique
        if unique:
            if self.property_kind not in unique:
                self.property_kind = unique[0]
        else:
            self.property_kind = "eos"
        return self.property_kind

    def set_accuracy_property(self, prop: str) -> bool:
        if prop not in ACCURACY_PROPERTIES:
            raise ValueError(f"Unsupported accuracy property: {prop!r}")
        changed = self.accuracy_property != prop
        self.accuracy_property = prop
        return changed

    def set_run_scope(self, scope: str | None) -> bool:
        normalized = scope or "property"
        if normalized not in VALID_RUN_SCOPES:
            raise ValueError(f"Unsupported run scope: {normalized!r}")
        changed = self.run_scope != normalized
        self.run_scope = normalized
        return changed

    def set_curves_expanded(self, expanded: bool) -> bool:
        flag = bool(expanded)
        changed = self.curves_expanded != flag
        self.curves_expanded = flag
        return changed

    def set_focused_reference(self, reference_id: str | None) -> bool:
        changed = self.focused_reference_id != reference_id
        self.focused_reference_id = reference_id
        return changed

    def set_selected_groups(self, group_ids: Iterable[str]) -> list[str]:
        self.selected_group_ids = list(dict.fromkeys(group_ids))
        return list(self.selected_group_ids)

    def set_item_checked(self, item_id: str, checked: bool) -> bool:
        if checked:
            if item_id in self.checked_item_ids:
                return False
            self.checked_item_ids.add(item_id)
            return True
        if item_id not in self.checked_item_ids:
            return False
        self.checked_item_ids.discard(item_id)
        return True

    def check_items(self, item_ids: Iterable[str]) -> None:
        self.checked_item_ids.update(item_ids)

    def clear_checked_items(self) -> None:
        self.checked_item_ids.clear()

    def retain_checked_items(self, valid_ids: Iterable[str]) -> None:
        self.checked_item_ids.intersection_update(valid_ids)

    def set_topic(self, topic_id: int | str | None) -> bool:
        changed = self.topic_id != topic_id
        self.topic_id = topic_id
        return changed

    def set_search_filter(self, text: str) -> bool:
        normalized = text.strip().casefold()
        changed = self.search_filter != normalized
        self.search_filter = normalized
        return changed

    def set_curve_visible(self, key: int | None, visible: bool) -> bool:
        if visible:
            if key not in self.hidden_curves:
                return False
            self.hidden_curves.discard(key)
            return True
        if key in self.hidden_curves:
            return False
        self.hidden_curves.add(key)
        return True

    def is_curve_visible(self, key: int | None) -> bool:
        return key not in self.hidden_curves

    def visible_curves(
        self,
        candidates: Iterable[int | None] | None = None,
    ) -> set[int | None]:
        """Return the set of currently visible curve keys among ``candidates``."""
        keys = (
            [None, *self.active_curve_model_ids(include_baseline=True)]
            if candidates is None
            else candidates
        )
        return {key for key in keys if key not in self.hidden_curves}

    def set_hidden_curves(self, keys: Iterable[int | None]) -> None:
        self.hidden_curves = set(keys)

    def clear_hidden_curves(self) -> None:
        self.hidden_curves.clear()

    def sync_scorecard_metadata(
        self,
        *,
        suite_id: int | None,
        available_model_ids: Iterable[int],
        model_labels: Mapping[int, str],
        baseline_model_id: int | None,
        baseline_note: str = "",
        tolerance: float | None = None,
        current_model_id: int | None = None,
        comparison_model_ids: Iterable[int] = (),
    ) -> None:
        """Atomically update scorecard-derived state after loading a suite."""
        self.suite_id = suite_id
        self.displayed_suite_id = suite_id
        self.available_model_ids = tuple(available_model_ids)
        self.model_labels = dict(model_labels)
        self.baseline_model_id = baseline_model_id
        self.baseline_note = baseline_note
        self.set_tolerance(tolerance)
        self.current_model_id = current_model_id
        self.set_comparison_models(
            comparison_model_ids, eligible_ids=self.available_model_ids
        )

    def was_current_model_explicitly_empty(self, suite_id: int | None) -> bool:
        """True when the user cleared the current model on the already-loaded suite."""
        return (
            self.displayed_suite_id == suite_id
            and bool(self.available_model_ids)
            and self.current_model_id is None
        )

    def reset_for_library_switch(self) -> None:
        """Reset all library-scoped state when switching to another model library."""
        self.suite_id = None
        self.displayed_suite_id = None
        self.current_model_id = None
        self.comparison_model_ids.clear()
        self.baseline_model_id = None
        self.baseline_note = ""
        self.tolerance = None
        self.property_kind = "eos"
        self.available_properties = ()
        self.focused_reference_id = None
        self.selected_group_ids.clear()
        self.checked_item_ids.clear()
        self.topic_id = "all"
        self.hidden_curves.clear()
        self.available_model_ids = ()
        self.model_labels.clear()

    def reset_for_suite_switch(self, suite_id: int | None) -> None:
        """Reset suite-scoped item selections when changing validation suites."""
        self.suite_id = suite_id
        self.checked_item_ids.clear()
        self.topic_id = "all"
        self.focused_reference_id = None
        self.selected_group_ids.clear()

    def snapshot(self) -> dict[str, Any]:
        """Return a detached plain-Python snapshot for diagnostics and tests."""
        return {
            "suite_id": self.suite_id,
            "displayed_suite_id": self.displayed_suite_id,
            "current_model_id": self.current_model_id,
            "comparison_model_ids": list(self.comparison_model_ids),
            "baseline_model_id": self.baseline_model_id,
            "baseline_note": self.baseline_note,
            "tolerance": self.tolerance,
            "property_kind": self.property_kind,
            "available_properties": self.available_properties,
            "accuracy_property": self.accuracy_property,
            "run_scope": self.run_scope,
            "curves_expanded": self.curves_expanded,
            "focused_reference_id": self.focused_reference_id,
            "selected_group_ids": list(self.selected_group_ids),
            "checked_item_ids": set(self.checked_item_ids),
            "topic_id": self.topic_id,
            "search_filter": self.search_filter,
            "hidden_curves": set(self.hidden_curves),
            "visible_curves": self.visible_curves(),
            "available_model_ids": self.available_model_ids,
        }


class StateSelectorProxy:
    """Lightweight non-Qt combo-box adapter backed directly by ``ValidationWorkspaceState``.

    Used by ``ValidationWorkspace`` so legacy callers/tests that inspect
    ``model_combo``, ``scope_combo``, or ``property_combo`` continue to work
    without creating hidden QWidget containers.
    """

    def __init__(
        self,
        items_provider: Callable[[], list[tuple[str, Any]]],
        get_value: Callable[[], Any],
        set_value: Callable[[Any], None],
        *,
        is_enabled: Callable[[], bool] | None = None,
        tooltip: Callable[[], str] | None = None,
        on_clear: Callable[[], None] | None = None,
    ) -> None:
        self._items_provider = items_provider
        self._get_value = get_value
        self._set_value = set_value
        self._is_enabled = is_enabled
        self._tooltip = tooltip
        self._on_clear = on_clear
        self._signals_blocked = False
        self._enabled_override: bool | None = None
        self._cleared = False

    def _items(self) -> list[tuple[str, Any]]:
        return [] if self._cleared else list(self._items_provider())

    def reset_cleared(self) -> None:
        self._cleared = False

    def count(self) -> int:
        return len(self._items())

    def itemData(self, index: int) -> Any:
        items = self._items()
        return items[index][1] if 0 <= index < len(items) else None

    def itemText(self, index: int) -> str:
        items = self._items()
        return items[index][0] if 0 <= index < len(items) else ""

    def findData(self, value: Any) -> int:
        for index, (_, data) in enumerate(self._items()):
            if data == value:
                return index
        return -1

    def currentData(self) -> Any:
        if self._cleared:
            return None
        return self._get_value()

    def currentIndex(self) -> int:
        if self._cleared:
            return -1
        current = self._get_value()
        items = self._items()
        if current is None:
            for index, (_, data) in enumerate(items):
                if data is None:
                    return index
            return -1
        return self.findData(current)

    def currentText(self) -> str:
        return self.itemText(self.currentIndex())

    def setCurrentIndex(self, index: int) -> None:
        items = self._items()
        value = items[index][1] if 0 <= index < len(items) else None
        if not self._signals_blocked:
            self._set_value(value)

    def clear(self) -> None:
        self._cleared = True
        if self._on_clear is not None:
            self._on_clear()

    def blockSignals(self, blocked: bool) -> bool:
        previous = self._signals_blocked
        self._signals_blocked = bool(blocked)
        return previous

    def isEnabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return True if self._is_enabled is None else bool(self._is_enabled())

    def setEnabled(self, enabled: bool) -> None:
        self._enabled_override = bool(enabled)

    def toolTip(self) -> str:
        return "" if self._tooltip is None else str(self._tooltip())


class StateToggleProxy:
    """Lightweight non-Qt toggle adapter backed directly by ``ValidationWorkspaceState``."""

    def __init__(
        self,
        get_checked: Callable[[], bool],
        set_checked: Callable[[bool, bool], None],
        *,
        text: Callable[[], str] | None = None,
        is_enabled: Callable[[], bool] | None = None,
    ) -> None:
        self._get_checked = get_checked
        self._set_checked = set_checked
        self._text = text
        self._is_enabled = is_enabled
        self._signals_blocked = False
        self._enabled_override: bool | None = None

    def isChecked(self) -> bool:
        return bool(self._get_checked())

    def setChecked(self, checked: bool) -> None:
        self._set_checked(bool(checked), not self._signals_blocked)

    def click(self) -> None:
        self.setChecked(not self.isChecked())

    def text(self) -> str:
        return "" if self._text is None else str(self._text())

    def blockSignals(self, blocked: bool) -> bool:
        previous = self._signals_blocked
        self._signals_blocked = bool(blocked)
        return previous

    def isEnabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return True if self._is_enabled is None else bool(self._is_enabled())

    def setEnabled(self, enabled: bool) -> None:
        self._enabled_override = bool(enabled)


__all__ = [
    "ACCURACY_PROPERTIES",
    "RUN_SCOPES",
    "RUN_SCOPE_ALIASES",
    "StateSelectorProxy",
    "StateToggleProxy",
    "VALID_RUN_SCOPES",
    "ValidationWorkspaceState",
]
