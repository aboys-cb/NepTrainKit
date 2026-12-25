"""Visual editor for single-field and range numeric predicates, stored as expressions."""

from __future__ import annotations

import math
import re

from PySide6.QtCore import QCoreApplication, QLocale, Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, ComboBox, LineEdit


def _tr(text: str) -> str:
    return QCoreApplication.translate("NumericFilterEditor", text)


NUMERIC_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("natoms", "Atom count", "count"),
    ("energy_per_atom", "Energy per atom", "eV/atom"),
    ("energy", "Total energy", "eV"),
    ("volume", "Cell volume", "Å³"),
    ("x", "Active plot X", "plot"),
    ("y", "Active plot Y", "plot"),
    ("index", "Frame index", "index"),
    ("a", "Lattice a", "Å"),
    ("b", "Lattice b", "Å"),
    ("c", "Lattice c", "Å"),
)

_FIELD_INFO: dict[str, tuple[str, str]] = {
    key: (label, unit) for key, label, unit in NUMERIC_FIELDS
}
_FIELD_PATTERN = "|".join(re.escape(key) for key, _label, _unit in NUMERIC_FIELDS)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_SINGLE_RE = re.compile(
    rf"(?P<field>{_FIELD_PATTERN})\s*(?P<op><=|>=|==|!=|<|>)\s*(?P<value>{_NUMBER})"
)
_BETWEEN_RE = re.compile(
    rf"(?P<field>{_FIELD_PATTERN})\s*>=\s*(?P<lo>{_NUMBER})\s*"
    rf"(?:&&|\b(?:and|AND)\b)\s*(?P=field)\s*<=\s*(?P<hi>{_NUMBER})"
)
_VALID_SINGLE_OPS = frozenset({">", ">=", "<", "<=", "==", "!="})


def _is_finite_number(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped or not re.fullmatch(_NUMBER, stripped):
        return False
    try:
        return math.isfinite(float(stripped))
    except ValueError:
        return False


def numeric_field_label(field: str) -> str:
    """Return the translated human-readable label for a curated numeric field."""
    entry = _FIELD_INFO.get(str(field or "").strip())
    return _tr(entry[0]) if entry is not None else str(field or "")


def numeric_field_unit(field: str) -> str:
    """Return the display unit for a curated numeric field."""
    entry = _FIELD_INFO.get(str(field or "").strip())
    return entry[1] if entry is not None else ""


def parse_numeric_condition(expression: str) -> dict[str, str] | None:
    """Recognize single comparisons and inclusive ranges this editor reproduces losslessly."""
    text = str(expression or "").strip()
    if not text:
        return None
    between = _BETWEEN_RE.fullmatch(text)
    if between is not None:
        lo = between.group("lo")
        hi = between.group("hi")
        if not (_is_finite_number(lo) and _is_finite_number(hi)):
            return None
        if float(lo) > float(hi):
            return None
        return {
            "field": between.group("field"),
            "op": "between",
            "value": lo,
            "max_value": hi,
        }
    single = _SINGLE_RE.fullmatch(text)
    if single is not None:
        value = single.group("value")
        if not _is_finite_number(value):
            return None
        return {
            "field": single.group("field"),
            "op": single.group("op"),
            "value": value,
            "max_value": "",
        }
    return None


def numeric_condition_expression(values: dict[str, str]) -> str:
    """Serialize structured numeric values into a valid query_expr expression."""
    field = str(values.get("field", "")).strip()
    op = str(values.get("op", "")).strip()
    if field not in _FIELD_INFO:
        return ""
    if op == "between":
        lo = str(values.get("value", values.get("min", ""))).strip()
        hi = str(values.get("max_value", values.get("max", ""))).strip()
        if not (_is_finite_number(lo) and _is_finite_number(hi)):
            return ""
        if float(lo) > float(hi):
            return ""
        return f"{field} >= {lo} && {field} <= {hi}"
    if op in _VALID_SINGLE_OPS:
        threshold = str(values.get("value", "")).strip()
        if not _is_finite_number(threshold):
            return ""
        return f"{field} {op} {threshold}"
    return ""


def numeric_condition_summary(values: dict[str, str]) -> str:
    """Format a compact chip summary such as ``Atom count: 60 ~ 120``."""
    field = str(values.get("field", "")).strip()
    op = str(values.get("op", "")).strip()
    if not field:
        return ""
    label = numeric_field_label(field)
    if op == "between":
        lo = str(values.get("value", values.get("min", ""))).strip()
        hi = str(values.get("max_value", values.get("max", ""))).strip()
        if not (lo and hi):
            return ""
        return f"{label}: {lo} ~ {hi}"
    threshold = str(values.get("value", "")).strip()
    if op in _VALID_SINGLE_OPS and threshold:
        return f"{label}: {op} {threshold}"
    return ""


class NumericFilterEditor(QWidget):
    """Compact zero-code editor for scalar structure and plot numeric conditions."""

    changed = Signal()

    def __init__(self, suggestions=None, values=None, parent=None):
        super().__init__(parent)
        del suggestions
        self._syncing = True

        self.field_combo = ComboBox(self)
        for key, label, _unit in NUMERIC_FIELDS:
            self.field_combo.addItem(self.tr(label), userData=key)

        self.operator_combo = ComboBox(self)
        for label, op in (
            (self.tr("Greater than"), ">"),
            (self.tr("At least"), ">="),
            (self.tr("Less than"), "<"),
            (self.tr("At most"), "<="),
            (self.tr("Equal to"), "=="),
            (self.tr("Not equal to"), "!="),
            (self.tr("Between [min, max]"), "between"),
        ):
            text = label if op == "between" else f"{label} {op}"
            self.operator_combo.addItem(text, userData=op)

        self.value_edit = LineEdit(self)
        self.value_edit.setPlaceholderText(self.tr("Value"))
        self.value_edit.setMinimumWidth(64)
        self._install_validator(self.value_edit)

        self.range_separator = CaptionLabel("~", self)
        self.range_separator.setVisible(False)

        self.max_value_edit = LineEdit(self)
        self.max_value_edit.setPlaceholderText(self.tr("Max"))
        self.max_value_edit.setMinimumWidth(64)
        self._install_validator(self.max_value_edit)
        self.max_value_edit.setVisible(False)

        self.unit_label = CaptionLabel("", self)
        self.hint_label = CaptionLabel("", self)
        self.hint_label.setWordWrap(True)

        for combo in (self.field_combo, self.operator_combo):
            combo.setMinimumHeight(30)
            combo.setMinimumWidth(80)
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for edit in (self.value_edit, self.max_value_edit):
            edit.setMinimumHeight(30)
            edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 4)
        layout.setSpacing(6)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)

        field_caption = CaptionLabel(self.tr("Property"), self)
        field_caption.setBuddy(self.field_combo)
        self.field_combo.setAccessibleName(self.tr("Property"))

        op_caption = CaptionLabel(self.tr("Comparison"), self)
        op_caption.setBuddy(self.operator_combo)
        self.operator_combo.setAccessibleName(self.tr("Comparison"))

        self._value_caption = CaptionLabel(self.tr("Value"), self)
        self._value_caption.setBuddy(self.value_edit)
        self.value_edit.setAccessibleName(self.tr("Value"))
        self.max_value_edit.setAccessibleName(self.tr("Maximum value"))

        value_container = QWidget(self)
        value_layout = QHBoxLayout(value_container)
        value_layout.setContentsMargins(0, 0, 0, 0)
        value_layout.setSpacing(4)
        value_layout.addWidget(self.value_edit, 1)
        value_layout.addWidget(self.range_separator)
        value_layout.addWidget(self.max_value_edit, 1)
        value_layout.addWidget(self.unit_label)

        grid.addWidget(field_caption, 0, 0)
        grid.addWidget(self.field_combo, 1, 0)
        grid.addWidget(op_caption, 0, 1)
        grid.addWidget(self.operator_combo, 1, 1)
        grid.addWidget(self._value_caption, 0, 2)
        grid.addWidget(value_container, 1, 2)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(2, 3)
        layout.addLayout(grid)
        layout.addWidget(self.hint_label)

        if values:
            self.set_values(values)

        self.field_combo.currentIndexChanged.connect(self._changed)
        self.operator_combo.currentIndexChanged.connect(self._changed)
        self.value_edit.textChanged.connect(self._changed)
        self.max_value_edit.textChanged.connect(self._changed)
        self._syncing = False
        self._sync_mode_widgets()
        self._update_hint()

    @staticmethod
    def _install_validator(edit: LineEdit) -> None:
        validator = QDoubleValidator(edit)
        validator.setLocale(QLocale.c())
        edit.setValidator(validator)

    @staticmethod
    def _select(combo: ComboBox, data: str) -> None:
        for index in range(combo.count()):
            if combo.itemData(index) == data:
                combo.setCurrentIndex(index)
                return

    def set_suggestions(self, suggestions) -> None:
        """Accept dataset suggestions for interface parity with AtomicFilterEditor."""
        del suggestions

    def values(self) -> dict[str, str]:
        op = self.operator_combo.currentData() or ">"
        return {
            "field": self.field_combo.currentData() or "natoms",
            "op": op,
            "value": self.value_edit.text(),
            "max_value": self.max_value_edit.text() if op == "between" else "",
        }

    def set_values(self, values: dict[str, str]) -> None:
        was_syncing = self._syncing
        self._syncing = True
        self._select(self.field_combo, values.get("field", "natoms"))
        self._select(self.operator_combo, values.get("op", ">"))
        self.value_edit.setText(str(values.get("value", values.get("min", ""))))
        self.max_value_edit.setText(str(values.get("max_value", values.get("max", ""))))
        self._syncing = was_syncing
        self._sync_mode_widgets()
        self._update_hint()

    def expression(self) -> str:
        return numeric_condition_expression(self.values())

    def validation_message(self) -> str:
        """Return an error message only when user input is partial or invalid."""
        op = self.operator_combo.currentData() or ">"
        lo = self.value_edit.text().strip()
        hi = self.max_value_edit.text().strip()
        if op == "between":
            if not lo and not hi:
                return ""
            if not lo or not hi:
                return self.tr("Enter both minimum and maximum values.")
            if not (_is_finite_number(lo) and _is_finite_number(hi)):
                return self.tr("Enter finite numeric bounds.")
            if float(lo) > float(hi):
                return self.tr("Minimum value cannot exceed maximum value.")
            return ""
        if not lo:
            return ""
        if not _is_finite_number(lo):
            return self.tr("Enter a finite numeric value.")
        return ""

    def _sync_mode_widgets(self) -> None:
        is_between = self.operator_combo.currentData() == "between"
        self.range_separator.setVisible(is_between)
        self.max_value_edit.setVisible(is_between)
        if is_between:
            self._value_caption.setText(self.tr("Range [min, max]"))
            self.value_edit.setPlaceholderText(self.tr("Min"))
        else:
            self._value_caption.setText(self.tr("Value"))
            self.value_edit.setPlaceholderText(self.tr("Value"))
        field = self.field_combo.currentData() or ""
        self.unit_label.setText(numeric_field_unit(field))

    def _changed(self, *_args) -> None:
        self._sync_mode_widgets()
        self._update_hint()
        if not self._syncing:
            self.changed.emit()

    def _update_hint(self) -> None:
        field = self.field_combo.currentData() or ""
        self.field_combo.setToolTip(f"{self.field_combo.currentText()} ({field})")
        self.operator_combo.setToolTip(self.operator_combo.currentText())
        message = self.validation_message()
        if message:
            self.hint_label.setText(message)
            return
        label = numeric_field_label(field)
        if self.operator_combo.currentData() == "between":
            self.hint_label.setText(
                self.tr("Matches structures where {field} is between Min and Max (inclusive).").format(
                    field=label
                )
            )
        else:
            self.hint_label.setText(
                self.tr("Filters structures by {field} ({token}).").format(
                    field=label,
                    token=field,
                )
            )
