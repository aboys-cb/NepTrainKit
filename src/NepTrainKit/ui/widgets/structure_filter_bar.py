"""Compact composite structure filter used by the Show NEP page."""

from __future__ import annotations

import re
import uuid

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCompleter,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    ComboBox,
    DropDownPushButton,
    FluentIcon,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    PrimaryPushButton,
    PrimaryToolButton,
    PushButton,
    RoundMenu,
    StrongBodyLabel,
    SwitchButton,
    ToolButton,
    ToolTip,
    ToolTipPosition,
    TogglePushButton,
    TransparentToolButton,
    isDarkTheme,
    qconfig,
    setCustomStyleSheet,
    themeColor,
)
from qfluentwidgets.components.widgets.line_edit import CompleterMenu

from NepTrainKit.core.filter_presets import (
    delete_structure_filter_preset,
    list_structure_filter_preset_names,
    load_structure_filter_preset,
    rename_structure_filter_preset,
    save_structure_filter_preset,
    structure_filter_preset_exists,
)
from NepTrainKit.core.message import MessageManager
from NepTrainKit.core.query_expr import parse_expression
from NepTrainKit.core.search import StructureFilterValidationError
from NepTrainKit.core.structure import atomic_numbers
from NepTrainKit.core.types import (
    FilterField,
    FilterLogic,
    SearchType,
    StructureFilterCondition,
    StructureFilterSpec,
    TextMatchMode,
)
from NepTrainKit.ui.messages import translate_runtime_error
from NepTrainKit.ui.widgets.completer import CompleterModel, JoinDelegate
from NepTrainKit.ui.widgets.atomic_filter_editor import (
    AtomicFilterEditor,
    atomic_condition_summary,
    parse_atomic_condition,
)
from NepTrainKit.ui.widgets.numeric_filter_editor import (
    NumericFilterEditor,
    numeric_condition_summary,
    numeric_field_label,
    parse_numeric_condition,
)
from NepTrainKit.ui.widgets.fluent_overlays import (
    clip_popup_to_window,
    create_fluent_tooltip,
    drop_popup_shadow,
    install_fluent_tooltip,
    popup_shadows_allowed,
)

_TEXT_FIELDS = {FilterField.CONFIG_TYPE, FilterField.FORMULA}
_ELEMENT_FIELDS = {
    FilterField.ELEMENT_REQUIRED,
    FilterField.ELEMENT_EXCLUDED,
    FilterField.ELEMENT_ALLOWED,
}
_CHEMICAL_ELEMENT_SYMBOLS: frozenset[str] = frozenset(
    symbol
    for symbol, number in atomic_numbers.items()
    if isinstance(symbol, str) and 1 <= len(symbol) <= 2 and 1 <= int(number) <= 118
)
_QUICK_EXPRESSION_RE = re.compile(r"[><=!&|()]")


def parse_quick_filter_input(text: str) -> StructureFilterCondition:
    """Parse smart quick-add input into an expression, element, or config-type condition."""
    cleaned = str(text or "").strip()
    lowered = cleaned.lower()
    is_expression = bool(_QUICK_EXPRESSION_RE.search(cleaned)) or lowered.startswith(
        ("not ", "has.", "count.", "frac.")
    )
    if not is_expression and lowered.startswith("has_"):
        try:
            parse_expression(cleaned)
        except ValueError:
            pass  # Config tags can also begin with has_.
        else:
            is_expression = True
    if is_expression:
        return StructureFilterCondition(
            condition_id=str(uuid.uuid4()),
            field=FilterField.EXPRESSION,
            text_values=(cleaned,),
        )
    tokens = [tok for tok in re.split(r"[,\s]+", cleaned) if tok]
    if 1 <= len(tokens) <= 8:
        normalized = [
            tok[0].upper() + tok[1:].lower() if len(tok) >= 2 else tok.upper()
            for tok in tokens
        ]
        if all(symbol in _CHEMICAL_ELEMENT_SYMBOLS for symbol in normalized):
            if len(tokens) >= 2 or tokens[0] == normalized[0]:
                unique_symbols = tuple(dict.fromkeys(normalized))
                return StructureFilterCondition(
                    condition_id=str(uuid.uuid4()),
                    field=FilterField.ELEMENT_REQUIRED,
                    text_values=unique_symbols,
                )
    return StructureFilterCondition(
        condition_id=str(uuid.uuid4()),
        field=FilterField.CONFIG_TYPE,
        text_values=(cleaned,),
        match_mode=TextMatchMode.CONTAINS,
    )

_EXPRESSION_FIELD_UNITS: dict[str, str] = {
    "index": "index",
    "x": "plot",
    "y": "plot",
    "natoms": "count",
    "n_atoms": "count",
    "spin_natoms": "count",
    "volume": "Å³",
    "a": "Å",
    "b": "Å",
    "c": "Å",
    "alpha": "°",
    "beta": "°",
    "gamma": "°",
    "energy": "eV",
    "energy_per_atom": "eV/atom",
    "has_energy": "bool",
    "has_forces": "bool",
    "has_virial": "bool",
    "has_bec": "bool",
}

_EXPRESSION_UNIT_PREFIXES: tuple[tuple[str, str], ...] = (
    ("force", "eV/Å"),
    ("mforce", "eV/μB"),
    ("bec", "e"),
    ("stress", "GPa"),
    ("virial", "eV"),
    ("count.", "count"),
    ("frac.", "fraction"),
    ("has.", "bool"),
)


_ATOMIC_PROPERTY_UNITS: dict[str, str] = {
    "force": "eV/Å",
    "forces": "eV/Å",
    "pos": "Å",
    "spin_vec": "μB",
    "spin": "μB",
    "spin_scalar": "μB",
    "force_mag": "eV/μB",
    "mforce": "eV/μB",
    "magmom": "μB",
    "charge": "e",
    "bec": "e",
    "dipole": "e·Å",
    "velocity": "Å/fs",
}


def _detect_expression_unit(text: str) -> str:
    """Return the unit for the first field found in an expression string."""
    match = re.search(r"\b(?!(?:any|all|and|or|not)\b)([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*)", text)
    if not match:
        return ""
    field = match.group(1)
    unit = _EXPRESSION_FIELD_UNITS.get(field)
    if unit is not None:
        return unit
    for prefix, prefix_unit in _EXPRESSION_UNIT_PREFIXES:
        if field.startswith(prefix):
            return prefix_unit
    if field.startswith("atomic."):
        parts = field.split(".", 2)
        if len(parts) >= 2:
            prop = parts[1]
            return _ATOMIC_PROPERTY_UNITS.get(prop, "")
    return ""


def _condition_has_value(condition: StructureFilterCondition) -> bool:
    """Return whether ``condition`` carries at least one non-blank value."""
    return any(str(value).strip() for value in condition.text_values)


def _surface_colors() -> tuple[str, str, str, str]:
    """Return theme-aware surface, border, text, and muted-text colors."""
    if isDarkTheme():
        return "#2b2b2b", "#555555", "#f2f2f2", "#a6a6a6"
    return "#ffffff", "#d0d0d0", "#202020", "#707070"


class FilterChip(QFrame):
    """One compact condition summary with independent edit and remove actions."""

    editRequested = Signal(str)
    removeRequested = Signal(str)

    _MAX_VALUE_WIDTH = 140

    def __init__(self, condition_id: str, kind: str, value: str, enabled: bool, parent=None):
        super().__init__(parent)
        self.condition_id = condition_id
        self._raw_kind = self.tr("{kind}:").format(kind=kind)
        self._raw_value = value
        self.full_text = self.tr("{kind}: {value}").format(kind=kind, value=value)
        self.setObjectName("structureFilterChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 0, 2, 0)
        layout.setSpacing(3)
        self.kind_label = CaptionLabel(self._raw_kind, self)
        self.value_label = BodyLabel(self)
        value_font = self.value_label.font()
        value_font.setPixelSize(11)
        if not enabled:
            value_font.setStrikeOut(True)
        self.value_label.setFont(value_font)
        kind_font = self.kind_label.font()
        kind_font.setPixelSize(11)
        self.kind_label.setFont(kind_font)
        self._apply_value_elision(self._MAX_VALUE_WIDTH)
        tooltip = self.full_text if enabled else self.tr("Disabled: {text}").format(text=self.full_text)
        self.setToolTip(tooltip)
        install_fluent_tooltip(self)
        layout.addWidget(self.kind_label)
        layout.addWidget(self.value_label)
        self.close_button = TransparentToolButton(FluentIcon.CLOSE, self)
        self.close_button.setIconSize(QSize(9, 9))
        self.close_button.setFixedSize(16, 20)
        self.close_button.setToolTip(self.tr("Remove condition"))
        install_fluent_tooltip(self.close_button)
        self.close_button.setAccessibleName(self.tr("Remove condition"))
        self.close_button.clicked.connect(lambda: self.removeRequested.emit(self.condition_id))
        layout.addWidget(self.close_button)
        self.setProperty("disabledCondition", not enabled)
        self._refresh_style()

    def _apply_value_elision(self, max_value_width: int) -> None:
        metrics = self.value_label.fontMetrics()
        self.value_label.setText(
            metrics.elidedText(self._raw_value, Qt.TextElideMode.ElideRight, max(20, max_value_width))
        )

    def set_max_chip_width(self, max_width: int | None) -> None:
        """Clamp chip width cleanly by eliding text when horizontal space is tight."""
        if max_width is None:
            self.setMaximumWidth(16777215)
            self.kind_label.setText(self._raw_kind)
            self._apply_value_elision(self._MAX_VALUE_WIDTH)
            return
        limit = max(72, int(max_width))
        fixed_chrome = self.close_button.width() + 6 + 2 + 6 + 4
        text_budget = max(36, limit - fixed_chrome)
        kind_metrics = self.kind_label.fontMetrics()
        raw_kind_width = kind_metrics.horizontalAdvance(self._raw_kind)
        if raw_kind_width > text_budget - 26:
            kind_budget = max(24, text_budget // 2)
            self.kind_label.setText(
                kind_metrics.elidedText(self._raw_kind, Qt.TextElideMode.ElideRight, kind_budget)
            )
            used_kind = kind_metrics.horizontalAdvance(self.kind_label.text())
        else:
            self.kind_label.setText(self._raw_kind)
            used_kind = raw_kind_width
        value_budget = min(self._MAX_VALUE_WIDTH, max(20, text_budget - used_kind))
        self._apply_value_elision(value_budget)
        self.setMaximumWidth(limit)

    def _refresh_style(self) -> None:
        dark = isDarkTheme()
        text = "#F2F2F2" if dark else "#1E293B"
        muted = "#A0A6B1" if dark else "#64748B"
        accent = themeColor().name()
        label_color = muted if self.property("disabledCondition") else text
        chip_surface = "#2F3136" if dark else "#FFFFFF"
        chip_border = "#4E525A" if dark else "#CBD5E1"
        self.setStyleSheet(
            "QFrame#structureFilterChip {"
            f" background: {chip_surface}; border: 1px solid {chip_border}; border-radius: 6px; color: {text}; }}"
            f"QFrame#structureFilterChip:hover {{ border-color: {accent}; }}"
            f"QFrame#structureFilterChip[disabledCondition='true'] {{ color: {muted}; }}"
            f"QFrame#structureFilterChip QLabel {{ border: none; background: transparent; color: {label_color}; }}"
        )
        self.kind_label.setStyleSheet(
            f"color: {muted}; border: none; background: transparent; font-size: 11px;"
        )
        self.value_label.setStyleSheet(
            f"color: {label_color}; border: none; background: transparent; font-size: 11px; font-weight: 500;"
        )

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.editRequested.emit(self.condition_id)
        super().mouseReleaseEvent(event)


class _SuggestionLineEdit(LineEdit):
    """Fluent line edit with frequency-aware, token-aware suggestions."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._suggestion_data: dict[str, int] = {}
        self._token_separators = ""
        self._suggestion_model = CompleterModel({}, self)
        completer = QCompleter(self._suggestion_model, self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setMaxVisibleItems(8)
        self.setCompleter(completer)
        menu = CompleterMenu(self)
        if not popup_shadows_allowed():
            drop_popup_shadow(menu.view)
        self.setCompleterMenu(menu)
        self._suggestion_delegate = JoinDelegate(self, {})
        menu.view.setItemDelegate(self._suggestion_delegate)
        menu.view.setMaxVisibleItems(8)
        completer.activated[str].connect(self._accept_completion)

    def set_suggestions(self, data: dict[str, int] | None, *, token_separators: str = "") -> None:
        self._suggestion_data = data or {}
        self._token_separators = token_separators
        self._suggestion_model.set_data(self._suggestion_data)
        self._suggestion_delegate.data = self._suggestion_data
        if not self._suggestion_data and self._completerMenu is not None:
            self._completerMenu.close()

    def _token_start(self) -> int:
        cursor = self.cursorPosition()
        text = self.text()
        start = cursor
        while start > 0 and text[start - 1] not in self._token_separators:
            start -= 1
        return start

    def _completion_prefix(self) -> str:
        return self.text()[self._token_start() : self.cursorPosition()].strip()

    def _showCompleterMenu(self) -> None:
        if not self._suggestion_data or self.completer() is None:
            return
        self.completer().setCompletionPrefix(self._completion_prefix())
        changed = self._completerMenu.setCompletion(
            self.completer().completionModel(),
            self.completer().completionColumn(),
        )
        self._completerMenu.setMaxVisibleItems(self.completer().maxVisibleItems())
        if changed:
            self._completerMenu.popup()

    def _accept_completion(self, value: str) -> None:
        value = str(value or "")
        if not value:
            return
        cursor = self.cursorPosition()
        start = self._token_start()
        text = self.text()
        segment = text[start:cursor]
        leading_space = segment[: len(segment) - len(segment.lstrip())]
        updated = f"{text[:start]}{leading_space}{value}{text[cursor:]}"
        self.setText(updated)
        self.setCursorPosition(start + len(leading_space) + len(value))

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if self._suggestion_data:
            QTimer.singleShot(0, self._showCompleterMenu)


class _ConditionRow(QFrame):
    """Editable row that maps directly to one typed condition."""

    changed = Signal()
    removeRequested = Signal(object)
    submitRequested = Signal()

    def __init__(
        self,
        condition: StructureFilterCondition,
        suggestions: dict[SearchType, dict[str, int]] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.condition_id = condition.condition_id
        self._suggestions = suggestions or {}
        self._error = False
        self._local_error = ""
        self._input_hint = ""
        self.setObjectName("structureFilterConditionRow")

        self.enabled_switch = SwitchButton(self)
        self.enabled_switch.setOnText("")
        self.enabled_switch.setOffText("")
        self.enabled_switch.setFixedWidth(self.enabled_switch.sizeHint().width())
        self.enabled_switch.setChecked(condition.enabled)
        self.enabled_switch.setAccessibleName(self.tr("Enable condition"))

        self.not_button = TogglePushButton(self.tr("NOT"), self)
        self.not_button.setCheckable(True)
        self.not_button.setChecked(condition.negated)
        self.not_button.setFixedSize(max(48, self.not_button.sizeHint().width()), 28)
        self.not_button.setAccessibleName(self.tr("Invert condition"))
        self.not_button.setToolTip(self.tr("Invert: match structures that do not meet this condition"))
        install_fluent_tooltip(self.not_button)

        self.field_combo = ComboBox(self)
        self.field_combo.setFixedWidth(112)
        self.field_combo.setFixedHeight(30)
        self.field_combo.addItem(self.tr("Config type"), userData=FilterField.CONFIG_TYPE)
        self.field_combo.addItem(self.tr("Formula"), userData=FilterField.FORMULA)
        self.field_combo.addItem(self.tr("Elements"), userData=FilterField.ELEMENT_REQUIRED)
        self.field_combo.addItem(self.tr("Custom expression"), userData=FilterField.EXPRESSION)
        self.field_combo.addItem(self.tr("Numeric property"), userData="numeric")
        self.field_combo.addItem(self.tr("Atomic condition"), userData="atomic")

        self.mode_combo = ComboBox(self)
        self.mode_combo.setFixedWidth(124)
        self.mode_combo.setFixedHeight(30)

        self.case_button = TogglePushButton("Aa", self)
        self.case_button.setCheckable(True)
        self.case_button.setFixedSize(max(44, self.case_button.sizeHint().width()), 28)
        self.case_button.setAccessibleName(self.tr("Match case"))
        install_fluent_tooltip(self.case_button)

        self.value_edit = _SuggestionLineEdit(self)
        self.value_edit.setClearButtonEnabled(True)
        self.value_edit.setFixedHeight(30)
        self.value_edit.setMinimumWidth(120)
        self.value_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        install_fluent_tooltip(self.value_edit)

        self.unit_label = CaptionLabel("", self)
        self.unit_label.setFixedHeight(30)
        self.unit_label.setMinimumWidth(0)
        self.unit_label.setMaximumWidth(64)
        self.unit_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.unit_label.setStyleSheet("color: #888; font-size: 11px;")
        self.unit_label.setVisible(False)

        self.field_picker = TransparentToolButton(FluentIcon.CODE, self)
        self.field_picker.setFixedSize(28, 28)
        self.field_picker.setToolTip(self.tr("Insert a field from the current dataset"))
        self.field_picker.setAccessibleName(self.tr("Insert field"))
        install_fluent_tooltip(self.field_picker)
        self.field_picker.clicked.connect(self._show_field_menu)
        self.field_picker.setVisible(False)

        self.remove_button = TransparentToolButton(FluentIcon.CLOSE, self)
        self.remove_button.setIconSize(QSize(10, 10))
        self.remove_button.setFixedSize(24, 28)
        self.remove_button.setToolTip(self.tr("Remove condition"))
        install_fluent_tooltip(self.remove_button)
        self.remove_button.setAccessibleName(self.tr("Remove condition"))
        self.remove_button.clicked.connect(lambda: self.removeRequested.emit(self))

        widest_field = max(
            self.field_combo.fontMetrics().horizontalAdvance(self.field_combo.itemText(index))
            for index in range(self.field_combo.count())
        )
        self._wrapped_layout = widest_field + 46 > 176
        self.setFixedHeight(68 if self._wrapped_layout else 34)
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(4)
        self.controls = QWidget(self)
        root_layout.addWidget(self.controls)
        if self._wrapped_layout:
            layout = QVBoxLayout(self.controls)
            layout.setContentsMargins(2, 1, 2, 1)
            layout.setSpacing(2)
            selector_row = QHBoxLayout()
            selector_row.setSpacing(4)
            selector_row.addWidget(self.enabled_switch)
            selector_row.addWidget(self.not_button)
            selector_row.addWidget(self.field_combo)
            selector_row.addWidget(self.mode_combo)
            selector_row.addWidget(self.case_button)
            selector_row.addStretch()
            selector_row.addWidget(self.remove_button)
            layout.addLayout(selector_row)
            value_row = QHBoxLayout()
            value_row.setSpacing(4)
            value_row.addWidget(self.value_edit, 1)
            value_row.addWidget(self.unit_label)
            value_row.addWidget(self.field_picker)
            layout.addLayout(value_row)
        else:
            layout = QHBoxLayout(self.controls)
            layout.setContentsMargins(2, 1, 2, 1)
            layout.setSpacing(4)
            layout.addWidget(self.enabled_switch)
            layout.addWidget(self.not_button)
            layout.addWidget(self.field_combo)
            layout.addWidget(self.mode_combo)
            layout.addWidget(self.case_button)
            layout.addWidget(self.value_edit, 1)
            layout.addWidget(self.unit_label)
            layout.addWidget(self.field_picker)
            self.atomic_header_spacer = QWidget(self.controls)
            self.atomic_header_spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            layout.addWidget(self.atomic_header_spacer)
            layout.addWidget(self.remove_button)

        raw_expr = self._display_values(condition)
        atomic_values = parse_atomic_condition(raw_expr) if condition.field == FilterField.EXPRESSION else None
        numeric_values = (
            parse_numeric_condition(raw_expr)
            if condition.field == FilterField.EXPRESSION and not atomic_values
            else None
        )
        self.atomic_editor = AtomicFilterEditor(self._suggestions, atomic_values, self)
        root_layout.addWidget(self.atomic_editor)
        self.numeric_editor = NumericFilterEditor(self._suggestions, numeric_values, self)
        root_layout.addWidget(self.numeric_editor)
        self._atomic_active = bool(atomic_values)
        self._atomic_touched = False
        self._numeric_active = bool(numeric_values)
        self._numeric_touched = False
        if atomic_values:
            initial_field = "atomic"
        elif numeric_values:
            initial_field = "numeric"
        else:
            initial_field = condition.field
        if initial_field in _ELEMENT_FIELDS:
            initial_field = FilterField.ELEMENT_REQUIRED
        # Each field keeps its own draft so switching never leaks or drops values.
        self._current_field = initial_field
        self._drafts: dict[object, str] = {}
        if condition.field == FilterField.EXPRESSION:
            self._drafts[FilterField.EXPRESSION] = raw_expr
        # Only a changed raw expression may replace the visual editor's draft.
        self._atomic_source_expression = self._drafts.get(FilterField.EXPRESSION, "")
        self._numeric_source_expression = self._drafts.get(FilterField.EXPRESSION, "")
        for index in range(self.field_combo.count()):
            if self.field_combo.itemData(index) == initial_field:
                self.field_combo.setCurrentIndex(index)
                break
        self._fit_current_combo_width(self.field_combo, 112, padding=46)
        self._rebuild_modes(condition.field, condition.match_mode)
        self._update_case_button(condition.case_sensitive)
        self.value_edit.setText(raw_expr)
        self._update_placeholder()
        self._update_suggestions()

        self.enabled_switch.checkedChanged.connect(lambda _checked: self.changed.emit())
        self.not_button.toggled.connect(lambda _checked: self.changed.emit())
        self.value_edit.returnPressed.connect(self.submitRequested.emit)
        self.atomic_editor.value_edit.returnPressed.connect(self.submitRequested.emit)
        self.numeric_editor.value_edit.returnPressed.connect(self.submitRequested.emit)
        self.numeric_editor.max_value_edit.returnPressed.connect(self.submitRequested.emit)
        self.field_combo.currentIndexChanged.connect(self._on_field_changed)
        self.mode_combo.currentIndexChanged.connect(lambda _index: self.changed.emit())
        self.case_button.toggled.connect(self._on_case_toggled)
        self.value_edit.textChanged.connect(self._on_value_changed)
        self.atomic_editor.changed.connect(self._on_atomic_edited)
        self.numeric_editor.changed.connect(self._on_numeric_edited)
        self._refresh_style()
        self._update_unit_label()
        self._update_atomic_visibility()

    @staticmethod
    def _display_values(condition: StructureFilterCondition) -> str:
        if condition.field in _ELEMENT_FIELDS:
            return ", ".join(condition.text_values)
        if condition.field == FilterField.EXPRESSION:
            return condition.text_values[0] if condition.text_values else ""
        return "; ".join(condition.text_values)

    def _on_field_changed(self, _index=None):
        previous = self._current_field
        field = self.field_combo.currentData()
        self._current_field = field
        if previous not in ("atomic", "numeric"):
            # In visual modes the hidden line edit only mirrors the generated expression.
            self._drafts[previous] = self.value_edit.text()
        expression_draft = self._drafts.get(FilterField.EXPRESSION, "")
        atomic_expression = self.atomic_editor.expression()
        numeric_expression = self.numeric_editor.expression()
        if field == "atomic":
            if expression_draft != self._atomic_source_expression:
                self._atomic_source_expression = expression_draft
                values = parse_atomic_condition(expression_draft)
                if values:
                    self.atomic_editor.set_values(values)
                    atomic_expression = self.atomic_editor.expression()
                    self._atomic_touched = False
            text = atomic_expression
        elif field == "numeric":
            if expression_draft != self._numeric_source_expression:
                self._numeric_source_expression = expression_draft
                values = parse_numeric_condition(expression_draft)
                if values:
                    self.numeric_editor.set_values(values)
                    numeric_expression = self.numeric_editor.expression()
                    self._numeric_touched = False
            text = numeric_expression
        elif (
            field == FilterField.EXPRESSION
            and previous == "atomic"
            and atomic_expression
            and (self._atomic_touched or not expression_draft)
        ):
            # Edited visual conditions continue as raw expressions; an untouched
            # detour through the atomic editor restores the original expression.
            text = atomic_expression
        elif (
            field == FilterField.EXPRESSION
            and previous == "numeric"
            and numeric_expression
            and (self._numeric_touched or not expression_draft)
        ):
            text = numeric_expression
        else:
            text = self._drafts.get(field, "")
        self.value_edit.blockSignals(True)
        self.value_edit.setText(text)
        self.value_edit.blockSignals(False)
        self._fit_current_combo_width(self.field_combo, 112, padding=46)
        self._rebuild_modes(field, None)
        self._update_case_button(field == FilterField.FORMULA)
        self._update_placeholder()
        self._update_suggestions()
        self._update_unit_label()
        self._update_atomic_visibility()
        self.clear_error()
        self.changed.emit()

    def _update_atomic_visibility(self):
        current = self.field_combo.currentData()
        self._atomic_active = current == "atomic"
        self._numeric_active = current == "numeric"
        visual_active = self._atomic_active or self._numeric_active
        self.atomic_editor.setVisible(self._atomic_active)
        self.numeric_editor.setVisible(self._numeric_active)
        self.value_edit.setVisible(not visual_active)
        # Expressions and visual editors have no text/element match-mode dropdown.
        self.mode_combo.setVisible(
            not visual_active and current != FilterField.EXPRESSION
        )
        if hasattr(self, "atomic_header_spacer"):
            self.atomic_header_spacer.setVisible(visual_active)
        if self._atomic_active:
            self.unit_label.hide()
            self.atomic_editor.unit_label.setText(_detect_expression_unit(self.atomic_editor.values()["field"]))
            self.setFixedHeight(self.controls.sizeHint().height() + self.atomic_editor.sizeHint().height() + 4)
        elif self._numeric_active:
            self.unit_label.hide()
            self.setFixedHeight(self.controls.sizeHint().height() + self.numeric_editor.sizeHint().height() + 4)
        else:
            self.setFixedHeight(68 if self._wrapped_layout else 34)
        self._update_local_error()

    def _update_local_error(self) -> None:
        """Flag visual editor controls that cannot produce a condition yet."""
        if self._atomic_active:
            self._local_error = self.atomic_editor.validation_message()
            if not self._error:
                self.atomic_editor.setToolTip(self._local_error)
        elif self._numeric_active:
            self._local_error = self.numeric_editor.validation_message()
            if not self._error:
                self.numeric_editor.setToolTip(self._local_error)
        else:
            self._local_error = ""
        self._refresh_style()

    def _on_atomic_edited(self):
        self._atomic_touched = True
        self._on_atomic_changed()

    def _on_atomic_changed(self):
        self.atomic_editor.unit_label.setText(_detect_expression_unit(self.atomic_editor.values()["field"]))
        self.value_edit.blockSignals(True)
        self.value_edit.setText(self.atomic_editor.expression())
        self.value_edit.blockSignals(False)
        self._update_atomic_visibility()
        self.changed.emit()

    def _on_numeric_edited(self):
        self._numeric_touched = True
        self._on_numeric_changed()

    def _on_numeric_changed(self):
        self.value_edit.blockSignals(True)
        self.value_edit.setText(self.numeric_editor.expression())
        self.value_edit.blockSignals(False)
        self._update_atomic_visibility()
        self.changed.emit()

    def _expression_fields(self) -> list[str]:
        tokens = self._suggestions.get(SearchType.EXPRESSION) or {}
        return sorted(tokens, key=lambda token: (-int(tokens[token] or 0), token))

    def _update_field_picker(self) -> None:
        self.field_picker.setVisible(
            self.field_combo.currentData() == FilterField.EXPRESSION and bool(self._expression_fields())
        )

    def _show_field_menu(self) -> None:
        menu = RoundMenu(parent=self)
        menu.view.setMaxVisibleItems(12)
        for token in self._expression_fields():
            unit = _detect_expression_unit(token)
            text = f"{token}  ({unit})" if unit else token
            menu.addAction(Action(text, triggered=lambda _checked=False, value=token: self._insert_field(value)))
        menu.exec(self.field_picker.mapToGlobal(QPoint(0, self.field_picker.height())))

    def _insert_field(self, token: str) -> None:
        self.value_edit.insert(token)
        self.value_edit.setFocus(Qt.FocusReason.OtherFocusReason)

    def _update_unit_label(self) -> None:
        self._update_field_picker()
        field = self.field_combo.currentData()
        if field != FilterField.EXPRESSION:
            self.unit_label.setVisible(False)
            self.unit_label.setText("")
            return
        unit = _detect_expression_unit(self.value_edit.text())
        if unit:
            self.unit_label.setText(unit)
            self.unit_label.setVisible(True)
        else:
            self.unit_label.setText("")
            self.unit_label.setVisible(False)

    def _on_case_toggled(self, _checked: bool) -> None:
        self._update_case_tooltip()
        self.changed.emit()

    def _on_value_changed(self, _text: str) -> None:
        self._update_unit_label()
        self.changed.emit()

    def _update_case_button(self, checked: bool) -> None:
        is_text = self.field_combo.currentData() in _TEXT_FIELDS
        self.case_button.setVisible(is_text)
        self.case_button.blockSignals(True)
        self.case_button.setChecked(bool(checked) if is_text else False)
        self.case_button.blockSignals(False)
        self._update_case_tooltip()

    def _update_case_tooltip(self) -> None:
        if self.case_button.isChecked():
            tooltip = self.tr("Match case: on")
        else:
            tooltip = self.tr("Match case: off")
        self.case_button.setToolTip(tooltip)

    def _rebuild_modes(self, field: FilterField, selected) -> None:
        self.mode_combo.blockSignals(True)
        self.mode_combo.clear()
        if field == FilterField.CONFIG_TYPE:
            options = (
                (self.tr("Contains"), TextMatchMode.CONTAINS),
                (self.tr("Equals"), TextMatchMode.EXACT),
                (self.tr("Starts with"), TextMatchMode.PREFIX),
                (self.tr("Ends with"), TextMatchMode.SUFFIX),
                (self.tr("Regex"), TextMatchMode.REGEX),
            )
            selected = selected or TextMatchMode.CONTAINS
        elif field == FilterField.FORMULA:
            options = (
                (self.tr("Equals"), TextMatchMode.EXACT),
                (self.tr("Contains"), TextMatchMode.CONTAINS),
                (self.tr("Starts with"), TextMatchMode.PREFIX),
                (self.tr("Ends with"), TextMatchMode.SUFFIX),
                (self.tr("Regex"), TextMatchMode.REGEX),
            )
            selected = selected or TextMatchMode.EXACT
        elif field in _ELEMENT_FIELDS:
            options = (
                (self.tr("Must contain"), FilterField.ELEMENT_REQUIRED),
                (self.tr("Must not contain"), FilterField.ELEMENT_EXCLUDED),
                (self.tr("Allow only"), FilterField.ELEMENT_ALLOWED),
            )
            selected = selected if selected in _ELEMENT_FIELDS else field
        else:
            options = ((self.tr("Expression"), FilterField.EXPRESSION),)
            selected = FilterField.EXPRESSION
        for text, value in options:
            self.mode_combo.addItem(text, userData=value)
        for index in range(self.mode_combo.count()):
            if self.mode_combo.itemData(index) == selected:
                self.mode_combo.setCurrentIndex(index)
                break
        self._fit_combo_width(self.mode_combo, 124, 280)
        self.mode_combo.blockSignals(False)

    @staticmethod
    def _fit_current_combo_width(combo: ComboBox, minimum: int, *, padding: int = 42) -> None:
        text_width = combo.fontMetrics().horizontalAdvance(combo.currentText())
        combo.setFixedWidth(max(minimum, text_width + padding))

    @staticmethod
    def _fit_combo_width(combo: ComboBox, minimum: int, maximum: int, *, padding: int = 42) -> None:
        text_width = max(
            (combo.fontMetrics().horizontalAdvance(combo.itemText(index)) for index in range(combo.count())),
            default=0,
        )
        combo.setFixedWidth(max(minimum, min(maximum, text_width + padding)))

    def _update_placeholder(self) -> None:
        field = self.field_combo.currentData()
        if field == FilterField.CONFIG_TYPE:
            placeholder = self.tr("e.g. surface; bulk")
            hint = self.tr("Separate multiple values with ;. Use Aa to control letter case.")
        elif field == FilterField.FORMULA:
            placeholder = self.tr("e.g. Fe2O3; FeO")
            hint = self.tr("Separate multiple values with ;. Use Aa to control letter case.")
        elif field in _ELEMENT_FIELDS:
            placeholder = self.tr("e.g. Fe, O")
            hint = self.tr("Element symbols are normalized (fe → Fe). Use commas or spaces. Example: Fe, O")
        else:
            placeholder = self.tr("e.g. natoms > 100")
            hint = self.tr("Expressions must be conditions. Add a comparison, for example: natoms > 100")
        self._input_hint = hint
        self.value_edit.setPlaceholderText(placeholder)
        self.value_edit.setToolTip(hint)

    def _update_suggestions(self) -> None:
        field = self.field_combo.currentData()
        if field == FilterField.CONFIG_TYPE:
            search_type = SearchType.TAG
            separators = ";"
        elif field == FilterField.FORMULA:
            search_type = SearchType.FORMULA
            separators = ";"
        elif field in _ELEMENT_FIELDS:
            search_type = SearchType.ELEMENTS
            separators = ", \t"
        else:
            search_type = SearchType.EXPRESSION
            separators = " \t()><=!&|+-*/,"
        self.value_edit.set_suggestions(self._suggestions.get(search_type), token_separators=separators)

    def set_suggestions(self, suggestions: dict[SearchType, dict[str, int]]) -> None:
        previous_expression = self.atomic_editor.expression()
        self._suggestions = suggestions
        self._update_suggestions()
        self._update_field_picker()
        self.atomic_editor.set_suggestions(suggestions)
        self.numeric_editor.set_suggestions(suggestions)
        self._update_atomic_visibility()
        if self._atomic_active and self.atomic_editor.expression() != previous_expression:
            self._on_atomic_changed()

    def to_condition(self) -> StructureFilterCondition:
        selected_field = self.field_combo.currentData()
        mode_data = self.mode_combo.currentData()
        raw = self.value_edit.text().strip()
        if selected_field == "atomic":
            raw = self.atomic_editor.expression()
        elif selected_field == "numeric":
            raw = self.numeric_editor.expression()
        if selected_field in _ELEMENT_FIELDS:
            field = mode_data
            values = tuple(value for value in re.split(r"[,\s]+", raw) if value)
            match_mode = None
        elif selected_field in _TEXT_FIELDS:
            field = selected_field
            values = tuple(value.strip() for value in raw.split(";") if value.strip())
            match_mode = mode_data
        else:
            field = FilterField.EXPRESSION
            values = (raw,) if raw else ()
            match_mode = None
        return StructureFilterCondition(
            condition_id=self.condition_id,
            field=field,
            enabled=self.enabled_switch.isChecked(),
            text_values=values,
            match_mode=match_mode,
            case_sensitive=self.case_button.isChecked() if field in _TEXT_FIELDS else False,
            negated=self.not_button.isChecked(),
        )

    def set_error(self, message: str) -> None:
        self._error = True
        self.value_edit.setToolTip(message)
        self.atomic_editor.setToolTip(message)
        self.numeric_editor.setToolTip(message)
        self._refresh_style()

    def clear_error(self) -> None:
        self._error = False
        self.value_edit.setToolTip(self._input_hint)
        self.atomic_editor.setToolTip(self._local_error if self._atomic_active else "")
        self.numeric_editor.setToolTip(self._local_error if self._numeric_active else "")
        self._refresh_style()

    def _refresh_style(self) -> None:
        dark = isDarkTheme()
        if self._error or self._local_error:
            border = "#a7545b" if dark else "#d95763"
            background = "#40292c" if dark else "#fff6f6"
        else:
            border = "transparent"
            background = "transparent"
        self.setStyleSheet(
            "QFrame#structureFilterConditionRow {"
            f" background: {background}; border: 1px solid {border}; border-radius: 6px; }}"
        )


class _PresetNameDialog(MessageBoxBase):
    """Small Fluent dialog used only to name or rename a saved filter."""

    def __init__(self, title: str, prompt: str, accept_text: str, initial: str = "", parent=None):
        super().__init__(parent)
        self.title_label = StrongBodyLabel(title, self)
        self.prompt_label = CaptionLabel(prompt, self)
        self.name_edit = LineEdit(self)
        self.name_edit.setMaxLength(80)
        self.name_edit.setText(initial)
        self.name_edit.selectAll()
        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.prompt_label)
        self.viewLayout.addWidget(self.name_edit)
        self.yesButton.setText(accept_text)
        self.cancelButton.setText(self.tr("Cancel"))
        self.yesButton.setEnabled(bool(initial.strip()))
        self.name_edit.textChanged.connect(lambda text: self.yesButton.setEnabled(bool(text.strip())))
        self.widget.setMinimumWidth(360)

    def value(self) -> str:
        return self.name_edit.text().strip()


class StructureFilterEditorPopup(QFrame):
    """Anchored, non-modal editor for a flat AND/OR condition list."""

    specChanged = Signal(object)
    previewRequested = Signal()
    _MAX_VISIBLE_ROWS = 5
    _ROW_SPACING = 4

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("structureFilterEditorPopup")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowFlag(Qt.WindowType.NoDropShadowWindowHint, True)
        self.setMinimumWidth(620)
        self.setMaximumWidth(704)
        self._rows: list[_ConditionRow] = []
        self._suggestions: dict[SearchType, dict[str, int]] = {}
        self._syncing = False
        self._was_visible = False
        self._external_quick_filter_handler = False
        # Errors from previews started while typing are shown quietly; only an
        # explicit Done/Enter/Preview highlights the offending row.
        self._auto_preview = False
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(280)
        self._debounce.timeout.connect(self._auto_preview_requested)
        self._build_ui()
        qconfig.themeChangedFinished.connect(self._refresh_style)

    def _build_ui(self) -> None:
        shell = QVBoxLayout(self)
        shell.setContentsMargins(10, 8, 10, 14)
        shell.setSpacing(0)
        self.card = QFrame(self)
        self.card.setObjectName("structureFilterEditorCard")
        shell.addWidget(self.card)
        if popup_shadows_allowed():
            shadow = QGraphicsDropShadowEffect(self.card)
            shadow.setBlurRadius(28)
            shadow.setOffset(0, 5)
            shadow.setColor(QColor(32, 45, 65, 64))
            self.card.setGraphicsEffect(shadow)

        outer = QVBoxLayout(self.card)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(6)

        self.title_label = StrongBodyLabel(self.tr("Edit structure filter"), self)
        self.preset_button = DropDownPushButton(FluentIcon.FILTER, self.tr("Saved filters"), self)
        self.preset_button.setFixedHeight(30)
        self.preset_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.preset_button.setToolTip(self.tr("Load or save frequently used filter conditions"))
        install_fluent_tooltip(self.preset_button)
        self.preset_button.setAccessibleName(self.tr("Saved filters"))
        self.preset_menu = None
        self.logic_combo = ComboBox(self)
        self.logic_combo.setFixedHeight(30)
        self.logic_combo.addItem(self.tr("Match all conditions (AND)"), userData=FilterLogic.ALL)
        self.logic_combo.addItem(self.tr("Match any condition (OR)"), userData=FilterLogic.ANY)
        logic_text_width = max(
            self.logic_combo.fontMetrics().horizontalAdvance(
                self.logic_combo.itemText(index)
            )
            for index in range(self.logic_combo.count())
        )
        self.logic_combo.setFixedWidth(logic_text_width + 48)
        self.logic_combo.currentIndexChanged.connect(lambda _index: self._emit_spec())

        header_width = self.minimumWidth() - 40
        header_spacing = 6
        single_row_width = (
            self.title_label.sizeHint().width()
            + self.preset_button.sizeHint().width()
            + self.logic_combo.width()
            + 2 * header_spacing
        )
        if single_row_width <= header_width:
            header = QHBoxLayout()
            header.setSpacing(header_spacing)
            header.addWidget(self.title_label)
            header.addStretch()
            header.addWidget(self.preset_button)
            header.addWidget(self.logic_combo)
            outer.addLayout(header)
        else:
            title_row = QHBoxLayout()
            title_row.setSpacing(header_spacing)
            title_row.addWidget(self.title_label)
            title_row.addStretch()
            title_row.addWidget(self.preset_button)
            outer.addLayout(title_row)

            logic_row = QHBoxLayout()
            logic_row.addStretch()
            logic_row.addWidget(self.logic_combo)
            outer.addLayout(logic_row)

        self.quick_filter_edit = _SuggestionLineEdit(self)
        self.quick_filter_edit.setObjectName("structureQuickFilterEdit")
        self.quick_filter_edit.setFixedHeight(30)
        self.quick_filter_edit.setMinimumWidth(120)
        self.quick_filter_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.quick_filter_edit.setClearButtonEnabled(True)
        self.quick_filter_edit.setPlaceholderText(
            self.tr("Quick add: config tag (slab), elements (Fe, O), or expression (natoms > 100), press Enter…")
        )
        self.quick_filter_edit.setToolTip(
            self.tr(
                "Quick add (Ctrl+F): type a config tag, element symbols (Fe, O), "
                "or expression (natoms > 100) and press Enter to append"
            )
        )
        self.quick_filter_edit.setAccessibleName(self.tr("Quick add filter"))
        install_fluent_tooltip(self.quick_filter_edit)
        self.quick_filter_edit.returnPressed.connect(self._on_quick_filter_return)
        outer.addWidget(self.quick_filter_edit)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.rows_widget = QWidget(self.scroll)
        self.rows_widget.setObjectName("structureFilterRows")
        self.rows_layout = QVBoxLayout(self.rows_widget)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(self._ROW_SPACING)
        self.rows_layout.addStretch(1)
        self.scroll.setWidget(self.rows_widget)
        outer.addWidget(self.scroll)

        self.error_label = CaptionLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        outer.addWidget(self.error_label)

        separator = QFrame(self)
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFixedHeight(1)
        separator.setStyleSheet("background: rgba(128, 128, 128, 0.18); border: none;")
        outer.addWidget(separator)

        footer = QHBoxLayout()
        self.add_button = ToolButton(FluentIcon.ADD, self)
        self.add_button.setFixedSize(30, 30)
        self.add_button.setToolTip(self.tr("Add condition"))
        self.add_button.setAccessibleName(self.tr("Add condition"))
        install_fluent_tooltip(self.add_button)
        self.add_button.clicked.connect(self.add_condition)
        footer.addWidget(self.add_button)
        self.estimate_label = CaptionLabel(self.tr("Set conditions to preview matches"), self)
        # Long status text must elide-by-clipping instead of widening the popup.
        self.estimate_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        install_fluent_tooltip(self.estimate_label)
        footer.addWidget(self.estimate_label, 1)
        self.clear_button = TransparentToolButton(FluentIcon.DELETE, self)
        self.clear_button.setFixedSize(30, 30)
        self.clear_button.setToolTip(self.tr("Clear"))
        self.clear_button.setAccessibleName(self.tr("Clear"))
        install_fluent_tooltip(self.clear_button)
        self.clear_button.clicked.connect(self._request_clear)
        footer.addWidget(self.clear_button)
        self.done_button = PrimaryPushButton(self.tr("Done and preview"), self)
        self.done_button.setFixedHeight(30)
        self.done_button.clicked.connect(self._done)
        footer.addWidget(self.done_button)
        outer.addLayout(footer)
        self._refresh_preset_menu()
        self._refresh_style()

    def showEvent(self, event):
        self._was_visible = True
        super().showEvent(event)

    def hideEvent(self, event):
        was_visible = self._was_visible
        self._was_visible = False
        super().hideEvent(event)
        if was_visible and not self._syncing:
            self._prune_blank_rows(emit=True)

    def _prune_blank_rows(self, *, emit: bool = True) -> bool:
        """Drop untouched blank draft rows without disturbing filled conditions."""
        blank_rows = [
            row for row in self._rows
            if not row._local_error and not _condition_has_value(row.to_condition())
        ]
        if not blank_rows:
            return False
        for row in blank_rows:
            self.rows_layout.removeWidget(row)
            self._rows.remove(row)
            row.hide()
            row.deleteLater()
        self._update_content_height()
        spec = self.spec()
        if hasattr(self, "_save_preset_action"):
            self._save_preset_action.setEnabled(not spec.is_empty())
        if spec.is_empty():
            self._debounce.stop()
            self.set_estimate(None, None)
        if emit:
            self.specChanged.emit(spec)
        return True

    def validate_drafts(self, *, report: bool = True) -> bool:
        """Keep invalid visual inputs editable instead of dropping their empty expressions."""
        for row in self._rows:
            if row.enabled_switch.isChecked() and row._local_error:
                if report:
                    self._debounce.stop()
                    self.mark_explicit_preview()
                    self.set_error(
                        StructureFilterValidationError("invalid_condition", row._local_error, row.condition_id)
                    )
                    self.focus_condition(row.condition_id)
                return False
        return True

    def resizeEvent(self, event):
        """Keep the Windows paint region inside the popup rect."""
        super().resizeEvent(event)
        clip_popup_to_window(self)

    def _refresh_style(self) -> None:
        surface, border, text, muted = _surface_colors()
        self.setStyleSheet(
            "QFrame#structureFilterEditorPopup { background: transparent; border: none; }"
            "QFrame#structureFilterEditorCard {"
            f" background: {surface}; border: 1px solid {border}; border-radius: 10px; color: {text}; }}"
        )
        self.scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.scroll.viewport().setStyleSheet("background: transparent;")
        self.rows_widget.setStyleSheet("QWidget#structureFilterRows { background: transparent; }")
        self.title_label.setStyleSheet(f"color: {text}; border: none; background: transparent;")
        self.estimate_label.setStyleSheet(f"color: {muted}; border: none; background: transparent;")
        error_color = "#ff8a8a" if isDarkTheme() else "#b10e1e"
        self.error_label.setStyleSheet(f"color: {error_color}; border: none; background: transparent;")
        for row in self._rows:
            row._refresh_style()

    def _refresh_preset_menu(self) -> None:
        names = list_structure_filter_preset_names()
        old_menu = self.preset_menu
        self.preset_menu = RoundMenu(parent=self)
        self.preset_menu.view.setMaxVisibleItems(10)
        self.preset_button.setMenu(self.preset_menu)
        self._append_preset_menu = None
        self._manage_preset_menu = None
        self._rename_preset_menu = None
        self._delete_preset_menu = None
        if names:
            for name in names:
                action = Action(
                    FluentIcon.FILTER,
                    name,
                    triggered=lambda _checked=False, preset_name=name: self._load_preset(preset_name),
                )
                self.preset_menu.addAction(action)
        else:
            empty = Action(FluentIcon.FILTER, self.tr("No saved filters"))
            empty.setEnabled(False)
            self.preset_menu.addAction(empty)

        self.preset_menu.addSeparator()
        self._save_preset_action = Action(
            FluentIcon.SAVE,
            self.tr("Save current conditions…"),
            triggered=lambda _checked=False: self._save_current_preset(),
        )
        self._save_preset_action.setEnabled(not self.spec().is_empty())
        self.preset_menu.addAction(self._save_preset_action)

        if names:
            append_menu = RoundMenu(self.tr("Add to current conditions"), self.preset_menu)
            self._append_preset_menu = append_menu
            for name in names:
                append_menu.addAction(
                    Action(
                        FluentIcon.ADD,
                        name,
                        triggered=lambda _checked=False, preset_name=name: self._load_preset(
                            preset_name, append=True
                        ),
                    )
                )
            self.preset_menu.addMenu(append_menu)
            manage_menu = RoundMenu(self.tr("Manage saved filters"), self.preset_menu)
            rename_menu = RoundMenu(self.tr("Rename"), manage_menu)
            delete_menu = RoundMenu(self.tr("Delete"), manage_menu)
            self._manage_preset_menu = manage_menu
            self._rename_preset_menu = rename_menu
            self._delete_preset_menu = delete_menu
            for name in names:
                rename_menu.addAction(
                    Action(
                        FluentIcon.EDIT,
                        name,
                        triggered=lambda _checked=False, preset_name=name: self._rename_preset(preset_name),
                    )
                )
                delete_menu.addAction(
                    Action(
                        FluentIcon.DELETE,
                        name,
                        triggered=lambda _checked=False, preset_name=name: self._delete_preset(preset_name),
                    )
                )
            manage_menu.addMenu(rename_menu)
            manage_menu.addMenu(delete_menu)
            self.preset_menu.addMenu(manage_menu)

        if old_menu is not None:
            old_menu.close()
            old_menu.deleteLater()

    def refresh_presets(self) -> None:
        """Refresh the menu from the user configuration database."""
        self._refresh_preset_menu()

    def _dialog_parent(self):
        owner = self.parentWidget()
        return owner.window() if owner is not None else self

    def _prompt_preset_name(self, title: str, accept_text: str, initial: str = "") -> str | None:
        dialog = _PresetNameDialog(
            title,
            self.tr("Preset name"),
            accept_text,
            initial,
            self._dialog_parent(),
        )
        if not dialog.exec():
            return None
        return dialog.value()

    def _confirm(self, title: str, message: str, accept_text: str) -> bool:
        box = MessageBox(title, message, self._dialog_parent())
        box.yesButton.setText(accept_text)
        box.cancelButton.setText(self.tr("Cancel"))
        return bool(box.exec())

    def _restore_after_dialog(self) -> None:
        owner = self.parentWidget()
        if owner is not None and hasattr(owner, "open_editor"):
            QTimer.singleShot(0, owner.open_editor)

    def _load_preset(self, name: str, *, append: bool = False) -> None:
        if append and not self.validate_drafts():
            return
        spec = load_structure_filter_preset(name)
        if spec is None:
            MessageManager.send_warning_message(
                self.tr("Saved filter '{name}' is unavailable or damaged.").format(name=name)
            )
            self._refresh_preset_menu()
            return
        if append:
            # Appended rows join the current AND/OR relation; drop blank drafts.
            current = self.spec()
            kept = tuple(condition for condition in current.conditions if _condition_has_value(condition))
            spec = StructureFilterSpec(conditions=kept + spec.conditions, logic=current.logic)
        self.set_spec(spec)
        self._emit_spec()
        message = (
            self.tr("Added saved filter: {name}") if append else self.tr("Loaded saved filter: {name}")
        )
        MessageManager.send_success_message(message.format(name=name))

    def _save_current_preset(self) -> None:
        spec = self.spec()
        try:
            name = self._prompt_preset_name(
                self.tr("Save current conditions"),
                self.tr("Save"),
            )
            if not name:
                return
            if structure_filter_preset_exists(name) and not self._confirm(
                self.tr("Overwrite saved filter?"),
                self.tr("A saved filter named '{name}' already exists.").format(name=name),
                self.tr("Overwrite"),
            ):
                return
            save_structure_filter_preset(name, spec)
            self._refresh_preset_menu()
            MessageManager.send_success_message(
                self.tr("Saved filter: {name}").format(name=name)
            )
        except ValueError:
            MessageManager.send_warning_message(
                self.tr("Complete or remove empty conditions before saving.")
            )
        finally:
            self._restore_after_dialog()

    def _rename_preset(self, old_name: str) -> None:
        try:
            new_name = self._prompt_preset_name(
                self.tr("Rename saved filter"),
                self.tr("Rename"),
                old_name,
            )
            if not new_name or new_name == old_name:
                return
            if structure_filter_preset_exists(new_name) and not self._confirm(
                self.tr("Overwrite saved filter?"),
                self.tr("A saved filter named '{name}' already exists.").format(name=new_name),
                self.tr("Overwrite"),
            ):
                return
            if not rename_structure_filter_preset(old_name, new_name):
                MessageManager.send_warning_message(self.tr("Saved filter could not be renamed."))
                return
            self._refresh_preset_menu()
            MessageManager.send_success_message(
                self.tr("Renamed saved filter to: {name}").format(name=new_name)
            )
        except ValueError:
            MessageManager.send_warning_message(self.tr("Saved filter could not be renamed."))
        finally:
            self._restore_after_dialog()

    def _delete_preset(self, name: str) -> None:
        try:
            if not self._confirm(
                self.tr("Delete saved filter?"),
                self.tr("Delete saved filter '{name}'?").format(name=name),
                self.tr("Delete"),
            ):
                return
            if not delete_structure_filter_preset(name):
                MessageManager.send_warning_message(self.tr("Saved filter could not be deleted."))
                return
            self._refresh_preset_menu()
            MessageManager.send_success_message(
                self.tr("Deleted saved filter: {name}").format(name=name)
            )
        finally:
            self._restore_after_dialog()

    def set_spec(self, spec: StructureFilterSpec) -> None:
        self._syncing = True
        try:
            for row in self._rows:
                self.rows_layout.removeWidget(row)
                row.hide()
                row.deleteLater()
            self._rows.clear()
            self.logic_combo.setCurrentIndex(0 if spec.logic == FilterLogic.ALL else 1)
            for condition in spec.conditions:
                self._append_row(condition)
        finally:
            self._syncing = False
        self.clear_error()
        self._update_content_height()
        if hasattr(self, "_save_preset_action"):
            self._save_preset_action.setEnabled(not spec.is_empty())

    def _append_row(self, condition: StructureFilterCondition) -> _ConditionRow:
        row = _ConditionRow(condition, self._suggestions, self.rows_widget)
        row.changed.connect(self._emit_spec)
        row.submitRequested.connect(self._done)
        row.removeRequested.connect(self._remove_row)
        self.rows_layout.insertWidget(len(self._rows), row)
        self._rows.append(row)
        if not self._syncing:
            self._update_content_height()
        return row

    def set_suggestions(self, suggestions: dict[SearchType, dict[str, int]]) -> None:
        self._suggestions = dict(suggestions)
        for row in self._rows:
            row.set_suggestions(self._suggestions)
        merged_quick: dict[str, int] = {}
        for kind in (SearchType.EXPRESSION, SearchType.ELEMENTS, SearchType.TAG):
            for token, count in (self._suggestions.get(kind) or {}).items():
                merged_quick[token] = max(int(count or 0), merged_quick.get(token, 0))
        self.quick_filter_edit.set_suggestions(
            merged_quick,
            token_separators=" \t()><=!&|+-*/,",
        )

    def _on_quick_filter_return(self) -> None:
        """Append a quick-parsed condition when the popup is used standalone."""
        if self._external_quick_filter_handler:
            return
        text = self.quick_filter_edit.text().strip()
        if not text:
            return
        condition = parse_quick_filter_input(text)
        self.quick_filter_edit.blockSignals(True)
        self.quick_filter_edit.clear()
        self.quick_filter_edit.blockSignals(False)
        self._append_row(condition)
        self._emit_spec()

    def add_condition(self) -> None:
        condition = StructureFilterCondition(
            condition_id=str(uuid.uuid4()),
            field=FilterField.CONFIG_TYPE,
            text_values=(),
            match_mode=TextMatchMode.CONTAINS,
        )
        row = self._append_row(condition)
        row.value_edit.setFocus(Qt.FocusReason.TabFocusReason)
        QTimer.singleShot(0, lambda: self._reveal_new_row(row))
        if not self._syncing:
            self._emit_spec()

    def _reveal_new_row(self, row: _ConditionRow) -> None:
        if row not in self._rows:
            return
        self.scroll.ensureWidgetVisible(row, 0, 4)
        row.value_edit.setFocus(Qt.FocusReason.TabFocusReason)

    def _remove_row(self, row: _ConditionRow) -> None:
        if row not in self._rows:
            return
        self.rows_layout.removeWidget(row)
        self._rows.remove(row)
        row.hide()
        row.deleteLater()
        self._update_content_height()
        self._emit_spec()

    def _request_clear(self) -> None:
        """Ask before discarding filled-in conditions; blank drafts clear at once."""
        if self.spec().is_empty():
            self.clear_rows()
            return
        try:
            if self._confirm(
                self.tr("Clear all conditions?"),
                self.tr("This removes every filter condition and the match highlight. The current selection is not changed."),
                self.tr("Clear"),
            ):
                self.clear_rows()
        finally:
            self._restore_after_dialog()

    def clear_rows(self) -> None:
        for row in list(self._rows):
            self.rows_layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._rows.clear()
        self.clear_error()
        self._update_content_height()
        self._emit_spec()

    def _update_content_height(self) -> None:
        """Show up to five full rows, then keep a stable scroll viewport."""
        row_heights = [row.height() for row in self._rows]
        content_height = sum(row_heights) + max(0, len(self._rows) - 1) * self._ROW_SPACING
        self.rows_widget.setMinimumHeight(content_height)
        visible_rows = min(len(self._rows), self._MAX_VISIBLE_ROWS)
        self.scroll.setVisible(visible_rows > 0)
        if visible_rows:
            height = sum(row_heights[:visible_rows]) + (visible_rows - 1) * self._ROW_SPACING + 2
            self.scroll.setFixedHeight(height)
        self.card.layout().invalidate()
        self.card.adjustSize()
        self.layout().invalidate()
        self.layout().activate()
        if self.isVisible():
            target_height = self.sizeHint().height()
            screen = self.screen().availableGeometry() if self.screen() is not None else None
            if screen is not None:
                target_height = min(target_height, screen.height())
            self.resize(self.width(), target_height)

    def spec(self) -> StructureFilterSpec:
        logic = self.logic_combo.currentData() or FilterLogic.ALL
        return StructureFilterSpec(
            conditions=tuple(row.to_condition() for row in self._rows),
            logic=logic,
        )

    def _emit_spec(self) -> None:
        if self._syncing:
            return
        self.clear_error()
        spec = self.spec()
        if hasattr(self, "_save_preset_action"):
            self._save_preset_action.setEnabled(not spec.is_empty())
        self.specChanged.emit(spec)
        if spec.is_empty() or not self.validate_drafts(report=False):
            self._debounce.stop()
            self.set_estimate(None, None)
        else:
            self.set_estimate(None, None, self.tr("Updating estimate…"))
            self._debounce.start()

    def _auto_preview_requested(self) -> None:
        self._auto_preview = True
        self.previewRequested.emit()

    def mark_explicit_preview(self) -> None:
        """The next error belongs to a preview the user asked for."""
        self._auto_preview = False

    def _done(self) -> None:
        self._debounce.stop()
        self.mark_explicit_preview()
        if not self.validate_drafts():
            return
        self._prune_blank_rows(emit=False)
        spec = self.spec()
        if hasattr(self, "_save_preset_action"):
            self._save_preset_action.setEnabled(not spec.is_empty())
        self.specChanged.emit(spec)
        if not spec.is_empty():
            self.previewRequested.emit()
        self.close()

    def focus_condition(self, condition_id: str | None) -> None:
        if not condition_id:
            return
        for row in self._rows:
            if row.condition_id == condition_id:
                self.scroll.ensureWidgetVisible(row)
                if row._atomic_active:
                    target = row.atomic_editor.element_combo
                elif row._numeric_active:
                    target = row.numeric_editor.value_edit
                else:
                    target = row.value_edit
                target.setFocus(Qt.FocusReason.OtherFocusReason)
                return

    def set_estimate(self, matched: int | None, active: int | None, status: str = "") -> None:
        self._set_estimate_text(matched, active, status)
        self.estimate_label.setToolTip(self.estimate_label.text())

    def _set_estimate_text(self, matched: int | None, active: int | None, status: str) -> None:
        if status:
            self.estimate_label.setText(status)
        elif matched is None or active is None:
            self.estimate_label.setText(self.tr("Set conditions to preview matches"))
        else:
            self.estimate_label.setText(
                self.tr("Estimated matches: {matched:,} / {active:,} structures").format(
                    matched=matched,
                    active=active,
                )
            )

    def set_error(self, error: StructureFilterValidationError) -> None:
        self.clear_error()
        message = translate_runtime_error(error.message)
        if self._auto_preview and self.isVisible():
            # The user may still be typing: report quietly without flagging rows.
            self.set_estimate(None, None, self.tr("Not evaluated yet: {message}").format(message=message))
            return
        self.error_label.setText(message)
        self.error_label.setVisible(True)
        if error.condition_id:
            for row in self._rows:
                if row.condition_id == error.condition_id:
                    row.set_error(message)
                    self.scroll.ensureWidgetVisible(row)
                    break
        self._update_content_height()

    def clear_error(self) -> None:
        self.error_label.setVisible(False)
        for row in self._rows:
            row.clear_error()
        self._update_content_height()


class StructureFilterBar(QFrame):
    """Unified single-track pill-stream filter bar with live preview and 1-click split apply."""

    specChanged = Signal(object)
    previewRequested = Signal()
    applyRequested = Signal(str)
    quickFilterSubmitted = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("structureFilterBar")
        self.setFixedHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._spec = StructureFilterSpec()
        self._chips: list[FilterChip] = []
        self._chip_revision = 0
        self._overflow_button: PushButton | None = None
        self._empty_entry: PushButton | None = None
        self.logic_button: PushButton | None = None
        self.logic_label: PushButton | None = None
        self.inline_add_button: ToolButton | None = None
        self.inline_clear_button: TransparentToolButton | None = None
        self._match_count: int | None = None
        self._active_count: int | None = None
        self._elapsed_ms: float | None = None
        self._selection_count = 0
        self._result_current = False
        self._match_state = "idle"
        self._error_condition_id: str | None = None
        self._result_tip: ToolTip | None = None
        self._bar_debounce = QTimer(self)
        self._bar_debounce.setSingleShot(True)
        self._bar_debounce.setInterval(180)
        self._bar_debounce.timeout.connect(self._on_bar_auto_preview)
        self._popup = StructureFilterEditorPopup(self)
        self._popup._external_quick_filter_handler = True
        self.quick_filter_edit = self._popup.quick_filter_edit
        self.quick_filter_edit.returnPressed.connect(self._submit_quick_filter)
        self._popup.specChanged.connect(self._on_popup_spec_changed)
        self._popup.previewRequested.connect(self._on_popup_preview_requested)
        self._build_ui()
        self._rebuild_chips()
        self._refresh()
        self._refresh_theme()
        qconfig.themeChangedFinished.connect(self._refresh_theme)

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 8, 4)
        layout.setSpacing(8)

        self.chip_view = QWidget(self)
        self.chip_view.setObjectName("structureFilterChipView")
        self.chip_view.setMinimumWidth(60)
        self.chip_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.chip_view.setStyleSheet("QWidget#structureFilterChipView { background: transparent; border: none; }")
        self.chip_view.installEventFilter(self)
        self.chip_layout = QHBoxLayout(self.chip_view)
        self.chip_layout.setContentsMargins(0, 0, 0, 0)
        self.chip_layout.setSpacing(6)
        layout.addWidget(self.chip_view, 1)

        self.match_button = PushButton(self.tr("Matches —"), self)
        self.match_button.setObjectName("structureFilterMatchBadge")
        self.match_button.setFixedHeight(28)
        self.match_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.match_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.match_button.clicked.connect(self._show_result_details)
        install_fluent_tooltip(self.match_button)
        layout.addWidget(self.match_button)

        self.preview_button = TransparentToolButton(FluentIcon.SYNC, self)
        self.preview_button.setObjectName("structureFilterRefreshButton")
        self.preview_button.setFixedSize(28, 28)
        self.preview_button.setIconSize(QSize(13, 13))
        self.preview_button.setToolTip(self.tr("Refresh preview"))
        self.preview_button.setAccessibleName(self.tr("Refresh preview"))
        install_fluent_tooltip(self.preview_button)
        self.preview_button.clicked.connect(self._request_preview)
        layout.addWidget(self.preview_button)

        self.apply_group = QWidget(self)
        self.apply_group.setObjectName("structureFilterApplyGroup")
        self.apply_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.apply_group.setStyleSheet("QWidget#structureFilterApplyGroup { background: transparent; border: none; }")
        apply_layout = QHBoxLayout(self.apply_group)
        apply_layout.setContentsMargins(0, 0, 0, 0)
        apply_layout.setSpacing(0)

        self.apply_button = PrimaryPushButton(self.tr("Select matches"), self.apply_group)
        self.apply_button.setObjectName("structureFilterApplyButton")
        self.apply_button.setFixedHeight(28)
        self.apply_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.apply_button.clicked.connect(lambda: self._emit_apply_mode("replace"))
        install_fluent_tooltip(self.apply_button)
        apply_layout.addWidget(self.apply_button)

        self.apply_mode_button = PrimaryToolButton(FluentIcon.CHEVRON_DOWN_MED, self.apply_group)
        self.apply_mode_button.setObjectName("structureFilterApplyModeButton")
        self.apply_mode_button.setFixedSize(24, 28)
        self.apply_mode_button.setIconSize(QSize(10, 10))
        self.apply_mode_button.setToolTip(self.tr("More selection actions"))
        self.apply_mode_button.setAccessibleName(self.tr("More selection actions"))
        install_fluent_tooltip(self.apply_mode_button)
        self.apply_mode_button.clicked.connect(self._show_apply_menu)
        apply_layout.addWidget(self.apply_mode_button)

        self._refresh_split_apply_style(False, False)

        layout.addWidget(self.apply_group)

    @property
    def spec(self) -> StructureFilterSpec:
        return self._spec

    def _prepare_filter_action(self) -> bool:
        self._bar_debounce.stop()
        self._popup._debounce.stop()
        self._popup.mark_explicit_preview()
        if not self._popup.validate_drafts():
            self.open_editor()
            return False
        return True

    def _request_preview(self) -> None:
        if self._prepare_filter_action():
            self.previewRequested.emit()

    def _on_bar_auto_preview(self) -> None:
        if self._spec.is_empty():
            return
        self._popup._auto_preview = True
        self.previewRequested.emit()

    def _on_popup_preview_requested(self) -> None:
        self._bar_debounce.stop()
        self.previewRequested.emit()

    def _emit_apply_mode(self, mode: str) -> None:
        if mode == "clear" or self._prepare_filter_action():
            self.applyRequested.emit(mode)

    @property
    def editor_is_open(self) -> bool:
        """Whether the anchored condition editor is currently visible."""
        return self._popup.isVisible()

    def set_spec(self, spec: StructureFilterSpec) -> None:
        self._apply_spec(spec, sync_popup=True)

    def _on_popup_spec_changed(self, spec: StructureFilterSpec) -> None:
        self._apply_spec(spec, sync_popup=False)

    def _apply_spec(
        self,
        spec: StructureFilterSpec,
        *,
        sync_popup: bool,
        auto_preview: bool = True,
    ) -> None:
        if spec == self._spec:
            return
        self._spec = spec
        self._result_current = False
        if sync_popup:
            self._popup.set_spec(spec)
        self._rebuild_chips()
        self.specChanged.emit(spec)
        self._refresh()
        if spec.is_empty():
            self._bar_debounce.stop()
            self._popup._debounce.stop()
        elif sync_popup and auto_preview:
            self._popup._debounce.stop()
            self._bar_debounce.start()
        elif not sync_popup:
            self._bar_debounce.stop()

    def set_selection_count(self, count: int) -> None:
        self._selection_count = max(0, int(count))
        self._refresh_actions()

    def set_suggestions(self, suggestions: dict[SearchType, dict[str, int]]) -> None:
        """Apply dataset-backed completion candidates to every editor row and quick add."""
        self._popup.set_suggestions(suggestions)

    def focus_quick_filter(self) -> None:
        """Open the filter editor popup and focus the smart quick-add input."""
        if not self._popup.isVisible():
            self.open_editor(None, add_if_empty=False)
        else:
            self._popup.raise_()
        self._popup.activateWindow()
        self.quick_filter_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.quick_filter_edit.selectAll()

    def _submit_quick_filter(self) -> None:
        """Parse and append a quick-add condition, select matches, and close the popup."""
        text = self.quick_filter_edit.text().strip()
        if not text or not self._prepare_filter_action():
            return
        condition = parse_quick_filter_input(text)
        kept = tuple(existing for existing in self._spec.conditions if _condition_has_value(existing))
        spec = StructureFilterSpec(conditions=kept + (condition,), logic=self._spec.logic)
        self.quick_filter_edit.blockSignals(True)
        self.quick_filter_edit.clear()
        self.quick_filter_edit.blockSignals(False)
        self._apply_spec(spec, sync_popup=True, auto_preview=False)
        self.quickFilterSubmitted.emit(text)
        self.applyRequested.emit("replace")
        self._popup.close()

    def set_running(self, running: bool) -> None:
        self.preview_button.setEnabled(not running and not self._spec.is_empty())
        if running:
            self._result_current = False
            self._refresh_actions()
            self.preview_button.setToolTip(self.tr("Calculating…"))
            self.match_button.setVisible(True)
            self.match_button.setToolTip("")
            self.match_button.setText("…")
            self._refresh_match_style("running")
            self.match_button.adjustSize()
            self._popup.set_estimate(None, None, self.tr("Calculating…"))
        else:
            self._refresh_preview_tooltip()

    def set_result(self, matched: int, active: int, elapsed_ms: float) -> None:
        self._bar_debounce.stop()
        self._match_count = int(matched)
        self._active_count = int(active)
        self._elapsed_ms = float(elapsed_ms)
        self._result_current = True
        self.match_button.setToolTip("")
        self._popup.clear_error()
        self._popup.set_estimate(self._match_count, self._active_count)
        self._refresh()

    def set_stale(self) -> None:
        self._result_current = False
        if self._match_count is None:
            self._refresh()
            return
        self.match_button.setVisible(True)
        self.match_button.setToolTip(self.tr("Refresh preview"))
        self.match_button.setText(self.tr("Expired"))
        self._refresh_match_style("stale")
        self.match_button.adjustSize()
        self._refresh_actions()

    def set_error(self, error: StructureFilterValidationError) -> None:
        self._bar_debounce.stop()
        self._error_condition_id = error.condition_id
        self._result_current = False
        self.match_button.setVisible(True)
        self.match_button.setText(self.tr("Error"))
        self.match_button.setToolTip(translate_runtime_error(error.message))
        self._popup.set_error(error)
        self._refresh_match_style("error")
        self.match_button.adjustSize()
        self._refresh_actions()

    def clear_state(self) -> None:
        self._bar_debounce.stop()
        self._popup._debounce.stop()
        self._spec = StructureFilterSpec()
        self._match_count = None
        self._active_count = None
        self._elapsed_ms = None
        self._result_current = False
        self.match_button.setToolTip("")
        self.quick_filter_edit.blockSignals(True)
        self.quick_filter_edit.clear()
        self.quick_filter_edit.blockSignals(False)
        self._popup.set_spec(self._spec)
        self._rebuild_chips()
        self._refresh()

    def open_editor(self, condition_id: str | None = None, *, add_if_empty: bool = False) -> None:
        if self._popup.spec() != self._spec:
            self._popup.set_spec(self._spec)
        self._popup.refresh_presets()
        if add_if_empty and not self._spec.conditions:
            self._popup.add_condition()
        width = max(self._popup.minimumWidth(), min(self._popup.maximumWidth(), self.width()))
        self._popup.resize(width, self._popup.sizeHint().height())
        global_pos = self.mapToGlobal(QPoint(0, self.height()))
        screen = self.screen().availableGeometry() if self.screen() is not None else None
        if screen is not None:
            global_pos.setX(max(screen.left(), min(global_pos.x(), screen.right() - width)))
            if global_pos.y() + self._popup.height() > screen.bottom():
                global_pos.setY(max(screen.top(), self.mapToGlobal(QPoint(0, 0)).y() - self._popup.height()))
        self._popup.move(global_pos)
        self._popup.show()
        self._popup.raise_()
        self._popup.focus_condition(condition_id)

    def _condition_summary(self, condition: StructureFilterCondition) -> tuple[str, str]:
        """Return the chip label and value, using the editor's wording."""
        if condition.field in _TEXT_FIELDS:
            values = "; ".join(condition.text_values)
            modes = {
                TextMatchMode.CONTAINS: self.tr("contains"),
                TextMatchMode.EXACT: self.tr("equals"),
                TextMatchMode.PREFIX: self.tr("starts with"),
                TextMatchMode.SUFFIX: self.tr("ends with"),
                TextMatchMode.REGEX: self.tr("regex"),
            }
            default = TextMatchMode.CONTAINS if condition.field == FilterField.CONFIG_TYPE else TextMatchMode.EXACT
            name = self.tr("Config type") if condition.field == FilterField.CONFIG_TYPE else self.tr("Formula")
            label = self.tr("{field} {mode}").format(
                field=name, mode=modes.get(condition.match_mode or default, "")
            )
            if condition.case_sensitive:
                label = self.tr("{label} (Aa)").format(label=label)
        elif condition.field in _ELEMENT_FIELDS:
            values = ", ".join(condition.text_values)
            label = {
                FilterField.ELEMENT_REQUIRED: self.tr("Must contain"),
                FilterField.ELEMENT_EXCLUDED: self.tr("Must not contain"),
                FilterField.ELEMENT_ALLOWED: self.tr("Allow only"),
            }[condition.field]
        else:
            values = condition.text_values[0] if condition.text_values else ""
            label = self.tr("Expression")
            parsed_atomic = parse_atomic_condition(values)
            if parsed_atomic:
                label, values = self.tr("Atomic condition"), atomic_condition_summary(parsed_atomic)
            else:
                parsed_numeric = parse_numeric_condition(values)
                if parsed_numeric:
                    summary = numeric_condition_summary(parsed_numeric)
                    if ": " in summary:
                        label, values = summary.split(": ", 1)
                    else:
                        label, values = numeric_field_label(parsed_numeric["field"]), summary
        if condition.negated:
            label = self.tr("NOT {label}").format(label=label)
        return label, values or self.tr("Incomplete")

    def _toggle_logic(self) -> None:
        """Toggle FilterLogic.ALL <-> FilterLogic.ANY inline without opening the popup."""
        if not self._prepare_filter_action():
            return
        next_logic = FilterLogic.ANY if self._spec.logic == FilterLogic.ALL else FilterLogic.ALL
        self.set_spec(StructureFilterSpec(conditions=self._spec.conditions, logic=next_logic))

    def _clear_all_conditions(self) -> None:
        """Clear every condition from the inline pill stream in one click."""
        self.set_spec(StructureFilterSpec())

    def _style_empty_entry(self, button: PushButton) -> None:
        light = (
            "PushButton#structureFilterEmptyEntry {"
            " background: transparent; border: 1px dashed #CBD5E1; border-radius: 6px;"
            " color: #64748B; padding: 0 10px 0 28px; font-size: 12px; }"
            f"PushButton#structureFilterEmptyEntry:hover {{ border-color: {themeColor().name()};"
            " color: #1E293B; background: rgba(15, 23, 42, 0.03); }"
        )
        dark = (
            "PushButton#structureFilterEmptyEntry {"
            " background: transparent; border: 1px dashed #52565E; border-radius: 6px;"
            " color: #A0A6B1; padding: 0 10px 0 28px; font-size: 12px; }"
            f"PushButton#structureFilterEmptyEntry:hover {{ border-color: {themeColor().name()};"
            " color: #F2F2F2; background: rgba(255, 255, 255, 0.05); }"
        )
        setCustomStyleSheet(button, light, dark)

    def _style_logic_button(self, button: PushButton, logic: FilterLogic) -> None:
        if logic == FilterLogic.ALL:
            light = (
                "PushButton#structureFilterLogicPill {"
                " background: #E0F2FE; border: 1px solid #7DD3FC; border-radius: 6px;"
                " color: #0369A1; padding: 0 8px; font-size: 12px; font-weight: 700; }"
                "PushButton#structureFilterLogicPill:hover { background: #BAE6FD; border-color: #38BDF8; }"
            )
            dark = (
                "PushButton#structureFilterLogicPill {"
                " background: #173448; border: 1px solid #2B5E80; border-radius: 6px;"
                " color: #7DD3FC; padding: 0 8px; font-size: 12px; font-weight: 700; }"
                "PushButton#structureFilterLogicPill:hover { background: #1E445E; border-color: #38BDF8; }"
            )
        else:
            light = (
                "PushButton#structureFilterLogicPill {"
                " background: #FEF3C7; border: 1px solid #FCD34D; border-radius: 6px;"
                " color: #B45309; padding: 0 8px; font-size: 12px; font-weight: 700; }"
                "PushButton#structureFilterLogicPill:hover { background: #FDE68A; border-color: #F59E0B; }"
            )
            dark = (
                "PushButton#structureFilterLogicPill {"
                " background: #423215; border: 1px solid #7C5C24; border-radius: 6px;"
                " color: #FCD34D; padding: 0 8px; font-size: 12px; font-weight: 700; }"
                "PushButton#structureFilterLogicPill:hover { background: #54401B; border-color: #F59E0B; }"
            )
        setCustomStyleSheet(button, light, dark)

    def _style_inline_add_button(self, button: ToolButton) -> None:
        accent = themeColor().name()
        light = (
            "ToolButton#structureFilterInlineAdd {"
            " background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; padding: 0px; }"
            f"ToolButton#structureFilterInlineAdd:hover {{ border-color: {accent}; background: #F1F5F9; }}"
            f"ToolButton#structureFilterInlineAdd:pressed {{ border-color: {accent}; background: #E2E8F0; }}"
        )
        dark = (
            "ToolButton#structureFilterInlineAdd {"
            " background: #2F3237; border: 1px solid #4B5563; border-radius: 6px; padding: 0px; }"
            f"ToolButton#structureFilterInlineAdd:hover {{ border-color: {accent}; background: #3A3D42; }}"
            f"ToolButton#structureFilterInlineAdd:pressed {{ border-color: {accent}; background: #25282C; }}"
        )
        setCustomStyleSheet(button, light, dark)

    def _style_overflow_button(self, button: PushButton) -> None:
        accent = themeColor().name()
        light = (
            "PushButton#structureFilterOverflowButton {"
            " background: #E2E8F0; border: 1px solid #CBD5E1; border-radius: 6px;"
            " color: #334155; padding: 0 7px; font-size: 12px; font-weight: 600; }"
            f"PushButton#structureFilterOverflowButton:hover {{ border-color: {accent}; background: #CBD5E1; }}"
        )
        dark = (
            "PushButton#structureFilterOverflowButton {"
            " background: #363940; border: 1px solid #4E525A; border-radius: 6px;"
            " color: #E2E8F0; padding: 0 7px; font-size: 12px; font-weight: 600; }"
            f"PushButton#structureFilterOverflowButton:hover {{ border-color: {accent}; background: #434750; }}"
        )
        setCustomStyleSheet(button, light, dark)

    def _rebuild_chips(self) -> None:
        self._chip_revision += 1
        revision = self._chip_revision
        # Drop Python references to child widgets before deleteLater() so
        # queued resize callbacks never access destroyed C++ objects.
        self._overflow_button = None
        self._empty_entry = None
        self.logic_button = None
        self.logic_label = None
        self.inline_add_button = None
        self.inline_clear_button = None
        while self.chip_layout.count():
            item = self.chip_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._chips.clear()
        self._empty_hint = None

        visible_conditions = [
            condition for condition in self._spec.conditions if _condition_has_value(condition)
        ]

        if not visible_conditions:
            filter_entry = PushButton(FluentIcon.SEARCH, self.tr("+ Add filter (Ctrl+F)"), self.chip_view)
            filter_entry.setObjectName("structureFilterEmptyEntry")
            filter_entry.setFixedHeight(28)
            filter_entry.setIconSize(QSize(12, 12))
            filter_entry.setCursor(Qt.CursorShape.PointingHandCursor)
            filter_entry.clicked.connect(lambda: self.open_editor(None, add_if_empty=True))
            self._style_empty_entry(filter_entry)
            self._empty_entry = filter_entry
            self.chip_layout.addWidget(filter_entry)
            self.chip_layout.addStretch(1)
            return

        if len(visible_conditions) >= 2:
            is_all = self._spec.logic == FilterLogic.ALL
            text = self.tr("AND") if is_all else self.tr("OR")
            logic_btn = PushButton(text, self.chip_view)
            logic_btn.setObjectName("structureFilterLogicPill")
            logic_btn.setFixedHeight(28)
            logic_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            logic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            logic_btn.setToolTip(
                self.tr("Match all conditions (AND) — click to switch to Any (OR)")
                if is_all
                else self.tr("Match any condition (OR) — click to switch to All (AND)")
            )
            install_fluent_tooltip(logic_btn)
            logic_btn.clicked.connect(self._toggle_logic)
            self._style_logic_button(logic_btn, self._spec.logic)
            logic_font = logic_btn.font()
            logic_font.setPixelSize(12)
            logic_btn.setFont(logic_font)
            logic_btn.setFixedWidth(max(36, logic_btn.fontMetrics().horizontalAdvance(text) + 14))
            self.logic_button = logic_btn
            self.logic_label = logic_btn
            self.chip_layout.addWidget(logic_btn)

        for condition in visible_conditions:
            kind, value = self._condition_summary(condition)
            chip = FilterChip(
                condition.condition_id,
                kind,
                value,
                condition.enabled,
                self.chip_view,
            )
            chip.editRequested.connect(lambda condition_id: self.open_editor(condition_id))
            chip.removeRequested.connect(self._remove_condition)
            self.chip_layout.addWidget(chip)
            self._chips.append(chip)

        add_btn = ToolButton(FluentIcon.ADD, self.chip_view)
        add_btn.setObjectName("structureFilterInlineAdd")
        add_btn.setFixedSize(28, 28)
        add_btn.setIconSize(QSize(11, 11))
        add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        add_btn.setToolTip(self.tr("Add filter condition (Ctrl+F)"))
        add_btn.setAccessibleName(self.tr("Add filter condition"))
        install_fluent_tooltip(add_btn)
        add_btn.clicked.connect(self.focus_quick_filter)
        self._style_inline_add_button(add_btn)
        self.inline_add_button = add_btn
        self.chip_layout.addWidget(add_btn)

        clear_btn = TransparentToolButton(FluentIcon.DELETE, self.chip_view)
        clear_btn.setObjectName("structureFilterInlineClear")
        clear_btn.setFixedSize(24, 28)
        clear_btn.setIconSize(QSize(12, 12))
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.setToolTip(self.tr("Clear all filter conditions"))
        clear_btn.setAccessibleName(self.tr("Clear all filter conditions"))
        install_fluent_tooltip(clear_btn)
        clear_btn.clicked.connect(self._clear_all_conditions)
        self.inline_clear_button = clear_btn
        self.chip_layout.addWidget(clear_btn)

        self.chip_layout.addStretch(1)
        QTimer.singleShot(0, lambda: self._update_chip_overflow(revision))

    def _remove_condition(self, condition_id: str) -> None:
        if not self._prepare_filter_action():
            return
        self.set_spec(
            StructureFilterSpec(
                conditions=tuple(
                    condition for condition in self._spec.conditions if condition.condition_id != condition_id
                ),
                logic=self._spec.logic,
            )
        )

    def _update_chip_overflow(self, revision: int | None = None) -> None:
        if revision is not None and revision != self._chip_revision:
            return
        if not self._chips:
            return
        spacing = self.chip_layout.spacing()
        available = max(0, self.chip_view.width())
        if self.logic_label is not None:
            available = max(0, available - self.logic_label.width() - spacing)
        if self.inline_add_button is not None:
            available = max(0, available - self.inline_add_button.width() - spacing)
        if self.inline_clear_button is not None:
            available = max(0, available - self.inline_clear_button.width() - spacing)

        for chip in self._chips:
            chip.set_max_chip_width(None)

        raw_widths = [chip.sizeHint().width() for chip in self._chips]
        total_width = sum(raw_widths) + spacing * max(0, len(raw_widths) - 1)
        overflow_reserve = 38 + spacing

        min_shared_chip_width = 96
        if (
            total_width > available
            and len(self._chips) >= 2
            and available >= len(self._chips) * min_shared_chip_width + spacing * (len(self._chips) - 1)
        ):
            target_sum = available - spacing * (len(self._chips) - 1)
            widths = list(raw_widths)
            deficit = sum(widths) - target_sum
            while deficit > 0:
                widest_idx = max(range(len(widths)), key=lambda idx: widths[idx])
                if widths[widest_idx] <= min_shared_chip_width:
                    break
                take = min(deficit, widths[widest_idx] - min_shared_chip_width)
                widths[widest_idx] -= take
                deficit -= take
            if deficit == 0:
                for chip, orig, clamped in zip(self._chips, raw_widths, widths):
                    if clamped < orig:
                        chip.set_max_chip_width(clamped)
                    chip.setVisible(True)
                overflow = self._overflow_button
                if overflow is not None:
                    self.chip_layout.removeWidget(overflow)
                    overflow.hide()
                    overflow.deleteLater()
                    self._overflow_button = None
                return

        budget = available if total_width <= available else max(0, available - overflow_reserve)

        used = 0
        hidden = 0
        visible_count = 0
        for index, (chip, width) in enumerate(zip(self._chips, raw_widths)):
            # Reserve space for a second readable condition before eliding the rest.
            if index == 0 and len(raw_widths) > 1 and total_width > available and budget >= 2 * min_shared_chip_width + spacing:
                width = min(width, budget - spacing - min_shared_chip_width)
                chip.set_max_chip_width(width)
            needed = width if visible_count == 0 else width + spacing
            if used + needed <= budget:
                chip.setVisible(True)
                used += needed
                visible_count += 1
            elif visible_count > 0 and (budget - used - spacing) >= min_shared_chip_width:
                clamped = budget - used - spacing
                chip.set_max_chip_width(clamped)
                chip.setVisible(True)
                used += spacing + clamped
                visible_count += 1
            elif index == 0 and available >= 72:
                max_first = max(72, available - (overflow_reserve if len(self._chips) > 1 else 0))
                chip.set_max_chip_width(max_first)
                chip.setVisible(True)
                used += min(width, max_first)
                visible_count += 1
            else:
                chip.setVisible(False)
                hidden += 1

        overflow = self._overflow_button
        if overflow is not None:
            self.chip_layout.removeWidget(overflow)
            overflow.hide()
            overflow.deleteLater()
            self._overflow_button = None

        if hidden:
            label = f"+{hidden}"
            overflow = PushButton(label, self.chip_view)
            overflow.setObjectName("structureFilterOverflowButton")
            overflow.setFixedHeight(28)
            overflow.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            overflow.setCursor(Qt.CursorShape.PointingHandCursor)
            overflow.setToolTip(
                self.tr("+{count} more conditions — click to edit").format(count=hidden)
            )
            install_fluent_tooltip(overflow)
            overflow.clicked.connect(lambda: self.open_editor(None))
            self._style_overflow_button(overflow)
            overflow.setFixedWidth(max(36, overflow.fontMetrics().horizontalAdvance(label) + 18))
            offset = 1 if self.logic_label is not None else 0
            self.chip_layout.insertWidget(offset + visible_count, overflow)
            self._overflow_button = overflow

    def _show_result_details(self) -> None:
        if not self._result_current:
            if self._match_state == "error":
                self.open_editor(self._error_condition_id)
            elif self._match_state == "stale":
                self._request_preview()
            return
        if self._match_count is None or self._active_count is None:
            return
        ratio = 0.0 if self._active_count == 0 else 100.0 * self._match_count / self._active_count
        text = self.tr(
            "Matched structures: {matched:,}\nActive structures: {active:,}\nMatch ratio: {ratio:.2f}%\nElapsed: {elapsed:.1f} ms"
        ).format(
            matched=self._match_count,
            active=self._active_count,
            ratio=ratio,
            elapsed=self._elapsed_ms or 0.0,
        )
        tip = self._result_tip
        if tip is None:
            tip = self._result_tip = create_fluent_tooltip("", self.window())
            tip.setDuration(4000)
        tip.setText(text)
        tip.adjustPos(self.match_button, ToolTipPosition.TOP)
        tip.show()

    def _show_apply_menu(self) -> None:
        menu = RoundMenu(parent=self)
        count = self._match_count or 0
        if self._result_current:
            actions = (
                (FluentIcon.SYNC, self.tr("Replace current selection ({count:,})").format(count=count), "replace"),
                (FluentIcon.ADD, self.tr("Add to current selection ({count:,})").format(count=count), "add"),
                (FluentIcon.REMOVE, self.tr("Remove from current selection ({count:,})").format(count=count), "remove"),
            )
        else:
            # A stale or missing preview is recomputed first, then applied once.
            actions = (
                (FluentIcon.SYNC, self.tr("Preview, then replace current selection"), "replace"),
                (FluentIcon.ADD, self.tr("Preview, then add to current selection"), "add"),
                (FluentIcon.REMOVE, self.tr("Preview, then remove from current selection"), "remove"),
            )
        can_apply = self._result_current or not self._spec.is_empty()
        for icon, text, mode in actions:
            action = Action(icon, text, triggered=lambda checked=False, mode=mode: self._emit_apply_mode(mode))
            action.setEnabled(can_apply)
            menu.addAction(action)
        menu.addSeparator()
        clear = Action(
            FluentIcon.DELETE,
            self.tr("Clear current selection ({count:,})").format(count=self._selection_count),
            triggered=lambda: self._emit_apply_mode("clear"),
        )
        clear.setEnabled(self._selection_count > 0)
        menu.addAction(clear)
        menu.exec(self.apply_button.mapToGlobal(QPoint(0, self.apply_button.height())))

    def _refresh_preview_tooltip(self) -> None:
        empty = self._spec.is_empty()
        if not empty:
            preview_tip = self.tr("Refresh preview")
        elif self._spec.enabled_conditions():
            preview_tip = self.tr("Fill in the filter conditions to preview matches")
        else:
            preview_tip = self.tr("Add a filter condition to preview matches")
        self.preview_button.setToolTip(preview_tip)

    def _update_match_label(self) -> None:
        if self._result_current and self._match_count:
            label = self.tr("● {matched:,} matches").format(matched=self._match_count)
            self.match_button.setText(f"● {self._match_count:,}" if self.width() < 540 else label)

    def _refresh(self) -> None:
        empty = self._spec.is_empty()
        self.preview_button.setEnabled(not empty)
        self._refresh_preview_tooltip()
        if self._match_count is None:
            self.match_button.setText(self.tr("Matches —"))
            self.match_button.setToolTip(
                self.tr("Live match count updates automatically as you edit conditions")
            )
            self._refresh_match_style("idle")
            self.match_button.setVisible(False)
            self.match_button.adjustSize()
        elif self._result_current:
            self.match_button.setVisible(True)
            if self._match_count > 0:
                self._update_match_label()
                self._refresh_match_style("current")
            else:
                self.match_button.setText(self.tr("0 matches"))
                self._refresh_match_style("zero")
            self.match_button.adjustSize()
        self._refresh_actions()

    def _refresh_split_apply_style(self, primary_enabled: bool, menu_enabled: bool) -> None:
        """Keep the split apply button visually unified across all enable-state pairs."""
        apply_radii = (
            "border-top-left-radius: 6px; border-bottom-left-radius: 6px;"
            " border-top-right-radius: 0px; border-bottom-right-radius: 0px;"
            " border-right: none; padding: 0 9px; font-size: 12px; font-weight: 600;"
        )
        apply_light = (
            f"PrimaryPushButton#structureFilterApplyButton {{ {apply_radii}"
            " color: #FFFFFF; background-color: --ThemeColorPrimary;"
            " border: 1px solid --ThemeColorLight1; border-bottom: 1px solid --ThemeColorDark1;"
            " border-right: none; }"
            f"PrimaryPushButton#structureFilterApplyButton:hover {{ {apply_radii}"
            " color: #FFFFFF; background-color: --ThemeColorLight1;"
            " border: 1px solid --ThemeColorLight2; border-bottom: 1px solid --ThemeColorDark1;"
            " border-right: none; }"
            f"PrimaryPushButton#structureFilterApplyButton:pressed {{ {apply_radii}"
            " color: rgba(255, 255, 255, 0.78); background-color: --ThemeColorDark1;"
            " border: 1px solid --ThemeColorDark1; border-right: none; }"
            f"PrimaryPushButton#structureFilterApplyButton:disabled {{ {apply_radii}"
            " color: #94A3B8; background-color: #E2E8F0;"
            " border: 1px solid #CBD5E1; border-right: none; }"
        )
        apply_dark = (
            f"PrimaryPushButton#structureFilterApplyButton {{ {apply_radii}"
            " color: #000000; background-color: --ThemeColorPrimary;"
            " border: 1px solid --ThemeColorLight1; border-bottom: 1px solid --ThemeColorLight2;"
            " border-right: none; }"
            f"PrimaryPushButton#structureFilterApplyButton:hover {{ {apply_radii}"
            " color: #000000; background-color: --ThemeColorDark1;"
            " border: 1px solid --ThemeColorLight1; border-bottom: 1px solid --ThemeColorLight2;"
            " border-right: none; }"
            f"PrimaryPushButton#structureFilterApplyButton:pressed {{ {apply_radii}"
            " color: rgba(0, 0, 0, 0.65); background-color: --ThemeColorDark2;"
            " border: 1px solid --ThemeColorDark2; border-right: none; }"
            f"PrimaryPushButton#structureFilterApplyButton:disabled {{ {apply_radii}"
            " color: #7C8492; background-color: #34373C;"
            " border: 1px solid #4A4E57; border-right: none; }"
        )
        setCustomStyleSheet(self.apply_button, apply_light, apply_dark)

        mode_radii = (
            "border-top-left-radius: 0px; border-bottom-left-radius: 0px;"
            " border-top-right-radius: 6px; border-bottom-right-radius: 6px;"
            " padding: 0px;"
        )
        if primary_enabled:
            mode_light = (
                f"PrimaryToolButton#structureFilterApplyModeButton {{ {mode_radii}"
                " background-color: --ThemeColorPrimary;"
                " border: 1px solid --ThemeColorLight1; border-bottom: 1px solid --ThemeColorDark1;"
                " border-left: 1px solid rgba(255, 255, 255, 0.3); }"
                f"PrimaryToolButton#structureFilterApplyModeButton:hover {{ {mode_radii}"
                " background-color: --ThemeColorLight1;"
                " border: 1px solid --ThemeColorLight2; border-bottom: 1px solid --ThemeColorDark1;"
                " border-left: 1px solid rgba(255, 255, 255, 0.3); }"
                f"PrimaryToolButton#structureFilterApplyModeButton:pressed {{ {mode_radii}"
                " background-color: --ThemeColorDark1;"
                " border: 1px solid --ThemeColorDark1;"
                " border-left: 1px solid rgba(255, 255, 255, 0.3); }"
                f"PrimaryToolButton#structureFilterApplyModeButton:disabled {{ {mode_radii}"
                " background-color: #E2E8F0; border: 1px solid #CBD5E1;"
                " border-left: 1px solid #CBD5E1; }"
            )
            mode_dark = (
                f"PrimaryToolButton#structureFilterApplyModeButton {{ {mode_radii}"
                " background-color: --ThemeColorPrimary;"
                " border: 1px solid --ThemeColorLight1; border-bottom: 1px solid --ThemeColorLight2;"
                " border-left: 1px solid rgba(255, 255, 255, 0.3); }"
                f"PrimaryToolButton#structureFilterApplyModeButton:hover {{ {mode_radii}"
                " background-color: --ThemeColorDark1;"
                " border: 1px solid --ThemeColorLight1; border-bottom: 1px solid --ThemeColorLight2;"
                " border-left: 1px solid rgba(255, 255, 255, 0.3); }"
                f"PrimaryToolButton#structureFilterApplyModeButton:pressed {{ {mode_radii}"
                " background-color: --ThemeColorDark2;"
                " border: 1px solid --ThemeColorDark2;"
                " border-left: 1px solid rgba(255, 255, 255, 0.3); }"
                f"PrimaryToolButton#structureFilterApplyModeButton:disabled {{ {mode_radii}"
                " background-color: #34373C; border: 1px solid #4A4E57;"
                " border-left: 1px solid #4A4E57; }"
            )
            self.apply_mode_button.setProperty("splitTone", "primary")
            self.apply_mode_button.setIcon(FluentIcon.CHEVRON_DOWN_MED)
        else:
            mode_light = (
                f"PrimaryToolButton#structureFilterApplyModeButton {{ {mode_radii}"
                " background-color: #E2E8F0; color: #475569;"
                " border: 1px solid #CBD5E1; border-left: 1px solid #CBD5E1; }"
                f"PrimaryToolButton#structureFilterApplyModeButton:hover {{ {mode_radii}"
                " background-color: #CBD5E1; color: #1E293B;"
                " border: 1px solid #94A3B8; border-left: 1px solid #94A3B8; }"
                f"PrimaryToolButton#structureFilterApplyModeButton:pressed {{ {mode_radii}"
                " background-color: #BCC8D8; color: #1E293B;"
                " border: 1px solid #94A3B8; border-left: 1px solid #94A3B8; }"
                f"PrimaryToolButton#structureFilterApplyModeButton:disabled {{ {mode_radii}"
                " background-color: #E2E8F0; color: #94A3B8;"
                " border: 1px solid #CBD5E1; border-left: 1px solid #CBD5E1; }"
            )
            mode_dark = (
                f"PrimaryToolButton#structureFilterApplyModeButton {{ {mode_radii}"
                " background-color: #3A3D42; color: #CBD5E1;"
                " border: 1px solid #4A4E57; border-left: 1px solid #4A4E57; }"
                f"PrimaryToolButton#structureFilterApplyModeButton:hover {{ {mode_radii}"
                " background-color: #464A52; color: #F1F5F9;"
                " border: 1px solid #5D6370; border-left: 1px solid #5D6370; }"
                f"PrimaryToolButton#structureFilterApplyModeButton:pressed {{ {mode_radii}"
                " background-color: #2F3237; color: #CBD5E1;"
                " border: 1px solid #4A4E57; border-left: 1px solid #4A4E57; }"
                f"PrimaryToolButton#structureFilterApplyModeButton:disabled {{ {mode_radii}"
                " background-color: #34373C; color: #7C8492;"
                " border: 1px solid #4A4E57; border-left: 1px solid #4A4E57; }"
            )
            dark = isDarkTheme()
            if menu_enabled:
                icon_color = QColor("#CBD5E1") if dark else QColor("#475569")
                self.apply_mode_button.setProperty("splitTone", "neutral")
            else:
                icon_color = QColor("#7C8492") if dark else QColor("#94A3B8")
                self.apply_mode_button.setProperty("splitTone", "disabled")
            self.apply_mode_button.setIcon(FluentIcon.CHEVRON_DOWN_MED.icon(color=icon_color))
        setCustomStyleSheet(self.apply_mode_button, mode_light, mode_dark)

    def _refresh_actions(self) -> None:
        has_query = not self._spec.is_empty()
        if self._result_current and self._match_count is not None:
            self.apply_button.setText(self.tr("Select ({count:,})").format(count=self._match_count))
            primary_enabled = self._match_count > 0
        else:
            self.apply_button.setText(self.tr("Select matches"))
            primary_enabled = has_query
        menu_enabled = self._result_current or has_query or self._selection_count > 0
        self.apply_button.setEnabled(primary_enabled)
        self.apply_mode_button.setEnabled(menu_enabled)
        self._refresh_split_apply_style(primary_enabled, menu_enabled)
        if primary_enabled:
            self.apply_button.setToolTip(self.tr("Replace current selection with matching structures"))
        elif self._result_current and self._match_count == 0:
            self.apply_button.setToolTip(self.tr("No structures match the current filter"))
        else:
            self.apply_button.setToolTip(
                self.tr("Add a filter condition or select structures to apply a result")
            )
        self.apply_button.adjustSize()
        self.apply_group.adjustSize()

    def _refresh_match_style(self, state: str) -> None:
        self._match_state = state
        light_styles = {
            "current": ("#ECFDF5", "#A7F3D0", "#047857", "#D1FAE5"),
            "zero": ("#F1F5F9", "#CBD5E1", "#64748B", "#E2E8F0"),
            "stale": ("#FFFBEB", "#FDE68A", "#B45309", "#FEF3C7"),
            "error": ("#FEF2F2", "#FECACA", "#B91C1C", "#FEE2E2"),
            "running": ("#EFF6FF", "#BFDBFE", "#1D4ED8", "#DBEAFE"),
            "idle": ("#F1F5F9", "#CBD5E1", "#64748B", "#E2E8F0"),
        }
        dark_styles = {
            "current": ("#133529", "#256B50", "#56D4A1", "#184233"),
            "zero": ("#2D2F34", "#4B4F58", "#9AA0AA", "#373A40"),
            "stale": ("#423215", "#7C5C24", "#FCD34D", "#54401B"),
            "error": ("#452226", "#8A3D44", "#FCA5A5", "#562B30"),
            "running": ("#1E324B", "#3B6290", "#93C5FD", "#263F5E"),
            "idle": ("#2D2F34", "#4B4F58", "#9AA0AA", "#373A40"),
        }
        l_bg, l_border, l_fg, l_hover = light_styles.get(state, light_styles["idle"])
        d_bg, d_border, d_fg, d_hover = dark_styles.get(state, dark_styles["idle"])
        light_qss = (
            "PushButton#structureFilterMatchBadge {"
            f" background: {l_bg}; border: 1px solid {l_border}; border-radius: 14px;"
            f" color: {l_fg}; padding: 0 9px; font-size: 12px; font-weight: 600; }}"
            f"PushButton#structureFilterMatchBadge:hover {{ background: {l_hover}; }}"
        )
        dark_qss = (
            "PushButton#structureFilterMatchBadge {"
            f" background: {d_bg}; border: 1px solid {d_border}; border-radius: 14px;"
            f" color: {d_fg}; padding: 0 9px; font-size: 12px; font-weight: 600; }}"
            f"PushButton#structureFilterMatchBadge:hover {{ background: {d_hover}; }}"
        )
        setCustomStyleSheet(self.match_button, light_qss, dark_qss)

    def _refresh_theme(self) -> None:
        """Refresh custom capsule, pill, and popup surfaces on theme changes."""
        dark = isDarkTheme()
        capsule_bg = "#252526" if dark else "#F8FAFC"
        capsule_border = "#454545" if dark else "#CBD5E1"
        self.setStyleSheet(
            "QFrame#structureFilterBar {"
            f" background: {capsule_bg}; border: 1px solid {capsule_border}; border-radius: 8px; }}"
        )
        if self._empty_entry is not None:
            self._style_empty_entry(self._empty_entry)
        if self.logic_button is not None:
            self._style_logic_button(self.logic_button, self._spec.logic)
        if self.inline_add_button is not None:
            self._style_inline_add_button(self.inline_add_button)
        if self._overflow_button is not None:
            self._style_overflow_button(self._overflow_button)
        self._refresh_match_style(self._match_state)
        self._refresh_split_apply_style(
            self.apply_button.isEnabled(),
            self.apply_mode_button.isEnabled(),
        )
        for chip in self._chips:
            chip._refresh_style()
        self._popup._refresh_style()

    def eventFilter(self, watched, event):
        if watched is getattr(self, "chip_view", None) and event.type() == QEvent.Type.Resize:
            revision = self._chip_revision
            QTimer.singleShot(0, lambda: self._update_chip_overflow(revision))
        return super().eventFilter(watched, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_match_label()
        revision = self._chip_revision
        QTimer.singleShot(0, lambda: self._update_chip_overflow(revision))

    def closeEvent(self, event):
        self._bar_debounce.stop()
        self._popup._debounce.stop()
        super().closeEvent(event)

    def changeEvent(self, event):
        if event.type() in (QEvent.Type.LanguageChange, QEvent.Type.PaletteChange):
            self._refresh()
        super().changeEvent(event)
