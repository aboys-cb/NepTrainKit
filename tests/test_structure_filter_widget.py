import sys

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRectF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QStyle, QStyleOptionButton, QWidget

from NepTrainKit.core.search import StructureFilterValidationError
from NepTrainKit.core.types import (
    FilterField,
    SearchType,
    StructureFilterCondition,
    StructureFilterSpec,
    TextMatchMode,
)
from NepTrainKit.ui.widgets import fluent_overlays
from NepTrainKit.ui.widgets import structure_filter_bar as filter_bar_module
from NepTrainKit.ui.widgets.structure_filter_bar import StructureFilterBar


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def bar(qapp):
    widget = StructureFilterBar()
    widget.resize(700, 38)
    widget.show()
    widget.raise_()
    widget.activateWindow()
    qapp.processEvents()
    yield widget
    widget._bar_debounce.stop()
    widget._popup._debounce.stop()
    widget._popup.close()
    widget.close()
    qapp.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _spec(*conditions):
    return StructureFilterSpec(conditions=tuple(conditions))


def _condition(condition_id, field, *values, mode=None, enabled=True):
    return StructureFilterCondition(
        condition_id=condition_id,
        field=field,
        enabled=enabled,
        text_values=tuple(values),
        match_mode=mode,
        case_sensitive=field == FilterField.FORMULA,
    )


def test_expression_unit_uses_magnetic_force_unit():
    assert filter_bar_module._detect_expression_unit("atomic.force_mag.norm > 0") == "eV/μB"
    assert filter_bar_module._detect_expression_unit("atomic.mforce.x < 1") == "eV/μB"
    assert filter_bar_module._detect_expression_unit("any(atomic.spin.norm < 1)") == "μB"
    assert filter_bar_module._detect_expression_unit("all(force.err.norm < 0.2)") == "eV/Å"
    assert filter_bar_module._detect_expression_unit("not any(atomic.charge < 0)") == "e"


def test_empty_state_disables_preview_and_apply_without_redundant_clear_action(bar):
    assert not bar.preview_button.isEnabled()
    assert not bar.apply_button.isEnabled()
    assert not bar.apply_mode_button.isEnabled()
    assert not hasattr(bar, "clear_button")
    assert not hasattr(bar, "add_button")
    entry = bar.chip_layout.itemAt(0).widget()
    assert isinstance(entry, QPushButton)
    assert entry.text() == bar.tr("+ Add filter (Ctrl+F)")
    assert bar.match_button.isHidden()


def test_spec_builds_chips_and_result_enables_cached_actions(bar):
    empty_entry = bar.chip_layout.itemAt(0).widget()
    spec = _spec(
        _condition("tag", FilterField.CONFIG_TYPE, "surface", mode=TextMatchMode.CONTAINS),
        _condition("elements", FilterField.ELEMENT_REQUIRED, "Fe", "O"),
    )
    emitted = []
    bar.specChanged.connect(emitted.append)
    bar.set_spec(spec)
    assert emitted == [spec]
    assert empty_entry.isHidden()
    assert len(bar._chips) == 2
    assert bar.preview_button.isEnabled()
    # A stale or missing preview can still be applied: it is recomputed first.
    assert bar.apply_button.isEnabled()

    bar.set_result(12, 100, 4.5)
    assert bar.apply_button.isEnabled()
    assert "12" in bar.match_button.text()


def test_changing_or_removing_condition_marks_result_stale(bar):
    spec = _spec(_condition("tag", FilterField.CONFIG_TYPE, "surface"))
    bar.set_spec(spec)
    bar.set_result(3, 10, 1.0)
    bar._remove_condition("tag")
    assert bar.spec.is_empty()
    assert not bar._result_current


def test_element_editor_preserves_all_three_set_relations(bar):
    spec = _spec(
        _condition("required", FilterField.ELEMENT_REQUIRED, "Fe", "O"),
        _condition("excluded", FilterField.ELEMENT_EXCLUDED, "H"),
        _condition("allowed", FilterField.ELEMENT_ALLOWED, "Fe", "O", "C"),
    )
    bar.set_spec(spec)
    edited = bar._popup.spec()
    assert [condition.field for condition in edited.conditions] == [
        FilterField.ELEMENT_REQUIRED,
        FilterField.ELEMENT_EXCLUDED,
        FilterField.ELEMENT_ALLOWED,
    ]
    assert edited.conditions[0].text_values == ("Fe", "O")


def test_error_is_attached_to_matching_condition_row(bar):
    bar.set_spec(_spec(_condition("bad", FilterField.CONFIG_TYPE, "[", mode=TextMatchMode.REGEX)))
    error = StructureFilterValidationError("invalid_regex", "Invalid regex", "bad")
    bar.set_error(error)
    assert not bar._popup.error_label.isHidden()
    assert bar._popup._rows[0]._error


def test_editor_input_and_controls_emit_without_signal_arity_errors(bar, qapp):
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    emitted = []
    previews = []
    bar.specChanged.connect(emitted.append)
    bar.previewRequested.connect(lambda: previews.append(True))

    row = bar._popup._rows[0]
    row.value_edit.setText("bulk")
    row.mode_combo.setCurrentIndex(1)
    row.case_button.setChecked(True)
    row.enabled_switch.setChecked(False)
    row.enabled_switch.setChecked(True)
    bar._popup.logic_combo.setCurrentIndex(1)
    bar.preview_button.click()
    qapp.processEvents()

    assert emitted
    assert previews == [True]


def test_match_case_button_is_explicit_and_preserved_in_spec(bar, qapp):
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "Surface")))
    row = bar._popup._rows[0]

    assert not row.case_button.isHidden()
    assert not row.case_button.isChecked()
    row.case_button.click()
    qapp.processEvents()
    assert row.to_condition().case_sensitive

    row.field_combo.setCurrentIndex(1)
    qapp.processEvents()
    assert not row.case_button.isHidden()
    assert row.case_button.isChecked()

    row.field_combo.setCurrentIndex(2)
    qapp.processEvents()
    assert row.case_button.isHidden()
    assert not row.to_condition().case_sensitive


def test_narrow_width_collapses_extra_chips(bar, qapp):
    bar.set_spec(
        _spec(
            *(
                _condition(str(index), FilterField.CONFIG_TYPE, f"condition-{index}")
                for index in range(5)
            )
        )
    )
    bar.resize(430, 38)
    qapp.processEvents()
    bar._update_chip_overflow()
    assert bar._overflow_button is not None


def test_continuous_add_remove_and_resize_keeps_overflow_widgets_alive(bar, qapp):
    bar.resize(430, 38)
    bar.set_spec(
        _spec(
            *(
                _condition(str(index), FilterField.CONFIG_TYPE, f"condition-{index}")
                for index in range(5)
            )
        )
    )
    qapp.processEvents()
    old_overflow = bar._overflow_button
    assert old_overflow is not None
    assert shiboken6.isValid(old_overflow)

    for _ in range(8):
        bar._popup.add_condition()
        bar.resize(431, 38)
        bar.resize(430, 38)
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        if bar._overflow_button is not None:
            assert shiboken6.isValid(bar._overflow_button)

    assert len(bar.spec.conditions) == 13
    assert bar._overflow_button is not old_overflow

    for row in list(bar._popup._rows[-6:]):
        bar._popup._remove_row(row)
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        if bar._overflow_button is not None:
            assert shiboken6.isValid(bar._overflow_button)
    bar._popup._debounce.stop()


def test_real_click_typing_add_remove_clear_flow_has_no_qt_slot_errors(bar, qapp, monkeypatch):
    monkeypatch.setattr(bar._popup, "_confirm", lambda *args: True)
    monkeypatch.setattr(bar._popup, "_restore_after_dialog", lambda: None)
    slot_errors = []
    previous_hook = sys.excepthook
    sys.excepthook = lambda exc_type, value, traceback: slot_errors.append(value)
    try:
        entry = bar.chip_layout.itemAt(0).widget()
        entry.click()
        qapp.processEvents()
        assert bar.editor_is_open
        assert len(bar._popup._rows) == 1

        first = bar._popup._rows[0]
        first.value_edit.setText("surface")
        first.mode_combo.setCurrentIndex(1)
        first.enabled_switch.setChecked(False)
        first.enabled_switch.setChecked(True)

        for index in range(10):
            bar._popup.add_button.click()
            row = bar._popup._rows[-1]
            row.field_combo.setCurrentIndex(2 if index % 2 else 1)
            row.mode_combo.setCurrentIndex(index % max(1, row.mode_combo.count()))
            row.value_edit.setText("Fe, O" if index % 2 else f"Fe{index + 1}O")
            bar.resize(430 + index % 3, 38)
            qapp.processEvents()

        for row in list(bar._popup._rows[-4:]):
            row.remove_button.click()
            qapp.processEvents()

        QTest.qWait(320)
        bar._popup.clear_button.click()
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert bar.spec.conditions == ()
        assert slot_errors == []
    finally:
        sys.excepthook = previous_hook
        bar._popup._debounce.stop()
        bar._popup.close()


def test_popup_grows_to_five_rows_then_scrolls_and_inputs_have_field_hints(bar, qapp):
    entry = bar.chip_layout.itemAt(0).widget()
    entry.click()
    qapp.processEvents()
    popup = bar._popup
    one_row_height = popup.height()
    row = popup._rows[0]
    assert "surface; bulk" in row.value_edit.placeholderText()
    assert "separate multiple values" in row.value_edit.toolTip().lower()

    row.field_combo.setCurrentIndex(1)
    assert "Fe2O3" in row.value_edit.placeholderText()
    row.field_combo.setCurrentIndex(2)
    assert "Fe, O" in row.value_edit.placeholderText()
    row.field_combo.setCurrentIndex(3)
    assert "natoms > 100" in row.value_edit.placeholderText()
    assert "must be conditions" in row.value_edit.toolTip().lower()

    for _ in range(4):
        popup.add_button.click()
        qapp.processEvents()
    five_row_height = popup.height()
    assert five_row_height > one_row_height
    assert all(current.height() == popup._rows[0].height() for current in popup._rows)

    popup.add_button.click()
    qapp.processEvents()
    assert popup.height() == five_row_height
    assert popup.scroll.verticalScrollBar().maximum() > 0
    assert popup.scroll.verticalScrollBar().value() > 0

    for current in list(popup._rows[-2:]):
        current.remove_button.click()
        qapp.processEvents()
    assert popup.height() < five_row_height
    popup._debounce.stop()
    popup.close()


def test_dataset_suggestions_follow_field_and_replace_only_the_active_token(bar, qapp):
    bar.set_suggestions(
        {
            SearchType.TAG: {"surface_relax": 12, "bulk": 7},
            SearchType.FORMULA: {"Fe2O3": 5},
            SearchType.ELEMENTS: {"Fe": 20, "O": 18},
            SearchType.EXPRESSION: {"energy_per_atom": 10, "natoms": 20},
        }
    )
    entry = bar.chip_layout.itemAt(0).widget()
    entry.click()
    qapp.processEvents()
    row = bar._popup._rows[0]
    edit = row.value_edit
    if sys.platform == "win32":
        # The Windows completion popup must stay out of the layered-window path.
        assert edit._completerMenu.view.graphicsEffect() is None

    edit.setText("bulk; sur")
    edit.setCursorPosition(len(edit.text()))
    edit.completer().setCompletionPrefix("SUR")
    assert edit.completer().completionModel().rowCount() == 1
    edit._accept_completion("surface_relax")
    assert edit.text() == "bulk; surface_relax"

    row.field_combo.setCurrentIndex(2)
    edit.setText("Fe, o")
    edit.setCursorPosition(len(edit.text()))
    edit._accept_completion("O")
    assert edit.text() == "Fe, O"

    row.field_combo.setCurrentIndex(3)
    edit.setText("natoms > ene")
    edit.setCursorPosition(len(edit.text()))
    edit._accept_completion("energy_per_atom")
    assert edit.text() == "natoms > energy_per_atom"
    bar._popup._debounce.stop()
    bar._popup.close()


def test_saved_filters_menu_is_in_the_editor_header_and_tracks_current_spec(bar, monkeypatch):
    monkeypatch.setattr(
        filter_bar_module,
        "list_structure_filter_preset_names",
        lambda: ["Fe-O cleanup", "Surface structures"],
    )
    popup = bar._popup
    popup.refresh_presets()

    assert popup.preset_button.text() == popup.tr("Saved filters")
    assert popup.preset_button.height() == popup.logic_combo.height()
    assert [action.text() for action in popup.preset_menu.actions()[:2]] == [
        "Fe-O cleanup",
        "Surface structures",
    ]
    assert not popup._save_preset_action.isEnabled()

    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    assert popup._save_preset_action.isEnabled()


def test_loading_saved_filter_replaces_conditions_and_never_applies_selection(bar, monkeypatch, qapp):
    saved = _spec(
        _condition("saved", FilterField.CONFIG_TYPE, "bulk", mode=TextMatchMode.EXACT),
        _condition("oxygen", FilterField.ELEMENT_REQUIRED, "O"),
    )
    monkeypatch.setattr(filter_bar_module, "load_structure_filter_preset", lambda name: saved)
    applied = []
    bar.applyRequested.connect(applied.append)

    bar._popup._load_preset("Fe-O cleanup")
    qapp.processEvents()

    assert bar.spec == saved
    assert len(bar._popup._rows) == 2
    assert applied == []
    bar._popup._debounce.stop()


def test_save_menu_action_consumes_qaction_signal_and_persists_only_the_spec(
    bar,
    monkeypatch,
    qapp,
):
    bar.set_spec(
        _spec(
            _condition(
                "tag",
                FilterField.CONFIG_TYPE,
                "surface",
                mode=TextMatchMode.CONTAINS,
            )
        )
    )
    saved = []
    monkeypatch.setattr(bar._popup, "_prompt_preset_name", lambda *args: "My filter")
    monkeypatch.setattr(bar._popup, "_restore_after_dialog", lambda: None)
    monkeypatch.setattr(filter_bar_module, "structure_filter_preset_exists", lambda name: False)
    monkeypatch.setattr(
        filter_bar_module,
        "save_structure_filter_preset",
        lambda name, spec: saved.append((name, spec)),
    )
    monkeypatch.setattr(filter_bar_module, "list_structure_filter_preset_names", lambda: [])
    bar._popup.refresh_presets()

    bar._popup._save_preset_action.trigger()
    qapp.processEvents()

    assert saved == [("My filter", bar.spec)]


def test_refusing_overwrite_keeps_the_existing_saved_filter(bar, monkeypatch):
    bar.set_spec(
        _spec(_condition("tag", FilterField.CONFIG_TYPE, "surface", mode=TextMatchMode.CONTAINS))
    )
    saved = []
    monkeypatch.setattr(bar._popup, "_prompt_preset_name", lambda *args: "Existing")
    monkeypatch.setattr(bar._popup, "_confirm", lambda *args: False)
    monkeypatch.setattr(bar._popup, "_restore_after_dialog", lambda: None)
    monkeypatch.setattr(filter_bar_module, "structure_filter_preset_exists", lambda name: True)
    monkeypatch.setattr(
        filter_bar_module,
        "save_structure_filter_preset",
        lambda name, spec: saved.append((name, spec)),
    )

    bar._popup._save_current_preset()

    assert saved == []


def test_saved_filter_can_be_renamed_and_deleted_from_the_menu(bar, monkeypatch):
    names = ["Old name"]
    monkeypatch.setattr(filter_bar_module, "list_structure_filter_preset_names", lambda: list(names))
    monkeypatch.setattr(bar._popup, "_restore_after_dialog", lambda: None)
    monkeypatch.setattr(bar._popup, "_prompt_preset_name", lambda *args: "New name")
    monkeypatch.setattr(bar._popup, "_confirm", lambda *args: True)
    monkeypatch.setattr(filter_bar_module, "structure_filter_preset_exists", lambda name: False)

    renamed = []

    def rename(old_name, new_name):
        renamed.append((old_name, new_name))
        names[:] = [new_name]
        return True

    deleted = []

    def delete(name):
        deleted.append(name)
        names.clear()
        return True

    monkeypatch.setattr(filter_bar_module, "rename_structure_filter_preset", rename)
    monkeypatch.setattr(filter_bar_module, "delete_structure_filter_preset", delete)
    bar._popup.refresh_presets()

    bar._popup._rename_preset_menu.actions()[0].trigger()
    assert renamed == [("Old name", "New name")]
    assert bar._popup.preset_menu.actions()[0].text() == "New name"

    bar._popup._delete_preset_menu.actions()[0].trigger()
    assert deleted == ["New name"]
    assert bar._popup.preset_menu.actions()[0].text() == bar._popup.tr("No saved filters")


def test_damaged_saved_filter_does_not_change_current_conditions(bar, monkeypatch):
    current = _spec(
        _condition("tag", FilterField.CONFIG_TYPE, "surface", mode=TextMatchMode.CONTAINS)
    )
    bar.set_spec(current)
    warnings = []
    applied = []
    bar.applyRequested.connect(applied.append)
    monkeypatch.setattr(filter_bar_module, "load_structure_filter_preset", lambda name: None)
    monkeypatch.setattr(filter_bar_module, "list_structure_filter_preset_names", lambda: [])
    monkeypatch.setattr(
        filter_bar_module.MessageManager,
        "send_warning_message",
        lambda message: warnings.append(message),
    )

    bar._popup._load_preset("Broken")

    assert bar.spec == current
    assert applied == []
    assert warnings


def test_rebuilding_saved_filter_menu_does_not_reuse_deleted_qt_actions(bar, monkeypatch, qapp):
    monkeypatch.setattr(filter_bar_module, "list_structure_filter_preset_names", lambda: ["Common"])
    loaded = []
    saved = _spec(
        _condition("saved", FilterField.CONFIG_TYPE, "bulk", mode=TextMatchMode.CONTAINS)
    )
    monkeypatch.setattr(filter_bar_module, "load_structure_filter_preset", lambda name: saved)
    monkeypatch.setattr(filter_bar_module.MessageManager, "send_success_message", lambda message: None)
    bar.specChanged.connect(lambda spec: loaded.append(spec))

    for _ in range(20):
        bar._popup.refresh_presets()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qapp.processEvents()
        # Preset, separator, save, add-to-current, manage.
        assert bar._popup.preset_menu.view.count() == 5

    action = bar._popup.preset_menu.actions()[0]
    assert shiboken6.isValid(action)
    action.trigger()
    qapp.processEvents()
    assert loaded


def test_narrow_english_layout_does_not_clip_header_rows_footer_or_bar_actions(bar, qapp):
    bar.resize(560, 38)
    entry = bar.chip_layout.itemAt(0).widget()
    entry.click()
    popup = bar._popup
    for _ in range(4):
        popup.add_button.click()
    popup.set_estimate(128, 2460)
    qapp.processEvents()

    assert popup.width() == popup.minimumWidth() == 620
    assert popup.graphicsEffect() is None
    assert popup.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    if sys.platform == "win32":
        # Windows keeps the rounded surface but drops the overflowing shadow.
        assert popup.card.graphicsEffect() is None
    else:
        assert popup.card.graphicsEffect() is not None
    assert not popup.preset_button.geometry().intersects(popup.logic_combo.geometry())
    button = popup.preset_button
    option = QStyleOptionButton()
    button.initStyleOption(option)
    text_rect = button.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, button)
    assert text_rect.width() >= button.fontMetrics().horizontalAdvance(button.text())
    logic_text_width = max(
        popup.logic_combo.fontMetrics().horizontalAdvance(
            popup.logic_combo.itemText(index)
        )
        for index in range(popup.logic_combo.count())
    )
    assert popup.logic_combo.width() >= logic_text_width + 48
    assert popup.done_button.width() >= popup.done_button.sizeHint().width()
    for widget in (popup.add_button, popup.estimate_label, popup.clear_button, popup.done_button):
        assert widget.geometry().right() <= popup.width() - 10

    row = popup._rows[0]
    assert row.enabled_switch.width() >= row.enabled_switch.minimumSizeHint().width()
    assert row.case_button.width() >= row.case_button.minimumSizeHint().width()
    for index in range(row.field_combo.count()):
        row.field_combo.setCurrentIndex(index)
        qapp.processEvents()
        field_text_width = row.field_combo.fontMetrics().horizontalAdvance(
            row.field_combo.currentText()
        )
        mode_text_width = max(
            row.mode_combo.fontMetrics().horizontalAdvance(row.mode_combo.itemText(mode_index))
            for mode_index in range(row.mode_combo.count())
        )
        assert row.field_combo.width() >= field_text_width + 30
        assert row.mode_combo.width() >= mode_text_width + 30
        assert row.remove_button.geometry().right() <= row.width()
    assert bar.preview_button.width() == 28
    assert bar.preview_button.height() == 28
    assert bar.apply_button.width() >= bar.apply_button.sizeHint().width()
    assert bar.apply_mode_button.width() == 24
    popup._debounce.stop()
    popup.close()


def test_windows_popup_keeps_every_effect_inside_its_window(qapp, monkeypatch):
    """Windows drops layered updates whose dirty region leaves the popup window."""
    monkeypatch.setattr(fluent_overlays, "_IS_WINDOWS", True)
    popup = filter_bar_module.StructureFilterEditorPopup()
    try:
        popup.set_spec(
            _spec(
                _condition(
                    "tag",
                    FilterField.CONFIG_TYPE,
                    "surface",
                    "bulk",
                    mode=TextMatchMode.CONTAINS,
                )
            )
        )
        popup.resize(687, popup.sizeHint().height())
        popup.show()
        qapp.processEvents()
        assert popup.mask().boundingRect() == popup.rect()
        window = popup.rect()
        for widget in [popup, *popup.findChildren(QWidget)]:
            effect = widget.graphicsEffect()
            # Menus and tooltips are top-level windows of their own; qfluentwidgets
            # clips their shadows with a mask, so only the popup window matters here.
            if effect is None or widget.window() is not popup:
                continue
            offset = widget.mapTo(popup, QPoint(0, 0))
            bounds = effect.boundingRectFor(QRectF(widget.rect())).translated(
                float(offset.x()), float(offset.y())
            )
            assert window.contains(bounds.toAlignedRect()), widget.objectName()
    finally:
        popup._debounce.stop()
        popup.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_match_result_details_use_the_fluent_tooltip(bar, qapp):
    bar.set_result(12, 100, 4.5)
    bar.match_button.click()
    qapp.processEvents()
    tooltip = bar._result_tip
    assert isinstance(tooltip, filter_bar_module.ToolTip)
    assert "Matched structures: 12" in tooltip.text()


def _atomic_suggestions():
    return {
        SearchType.ELEMENTS: {'Fe': 5, 'O': 5},
        SearchType.EXPRESSION: {
            'atomic.element': 6, 'atomic.spin': 6, 'atomic.spin.norm': 6, 'atomic.spin.z': 6,
            'atomic.charge': 6, 'force.norm': 6, 'force.ref.norm': 6, 'force.err.norm': 6,
            'natoms': 6, 'energy': 6, 'stress.norm': 6,
        },
    }


def _choose(combo, data):
    for index in range(combo.count()):
        if combo.itemData(index) == data:
            combo.setCurrentIndex(index)
            return
    raise AssertionError(f'Missing choice {data}')


def test_atomic_controls_generate_element_scoped_any_all_and_round_trip(bar, qapp):
    bar.set_suggestions(_atomic_suggestions())
    bar._popup.add_condition()
    row = bar._popup._rows[0]
    _choose(row.field_combo, 'atomic')
    editor = row.atomic_editor
    _choose(editor.element_combo, 'Fe')
    _choose(editor.field_combo, 'atomic.spin.norm')
    editor.value_edit.setText('1')
    assert row.to_condition().text_values == ('any(atomic.element == "Fe" && atomic.spin.norm < 1)',)
    assert row.value_edit.isHidden()
    assert row.mode_combo.isHidden()
    assert not editor.isHidden()
    assert editor.unit_label.text() == 'μB'
    assert 'Only Fe' in editor.hint_label.text()
    _choose(editor.quantifier_combo, 'all')
    expected = 'has.Fe && all(atomic.element != "Fe" || atomic.spin.norm < 1)'
    assert row.to_condition().text_values == (expected,)
    saved = StructureFilterSpec.from_dict(bar._popup.spec().to_dict())
    bar.set_spec(saved)
    restored = bar._popup._rows[0]
    assert restored.field_combo.currentData() == 'atomic'
    assert restored.atomic_editor.quantifier_combo.currentData() == 'all'
    assert restored.to_condition() == saved.conditions[0]
    assert 'All Fe' in bar._condition_summary(saved.conditions[0])[1]
    # Switching to the advanced entry preserves the exact generated condition.
    _choose(restored.field_combo, FilterField.EXPRESSION)
    assert restored.value_edit.text() == expected
    assert restored.atomic_editor.isHidden()
    _choose(restored.field_combo, 'atomic')
    assert restored.to_condition().text_values == (expected,)


def test_atomic_controls_limit_available_fields_and_keep_custom_expressions(bar):
    bar.set_suggestions(_atomic_suggestions())
    expression = 'any(atomic.spin.norm < 1 && force.norm > 10)'
    bar.set_spec(_spec(_condition('complex', FilterField.EXPRESSION, expression)))
    row = bar._popup._rows[0]
    assert row.field_combo.currentData() == FilterField.EXPRESSION
    assert row.to_condition().text_values == (expression,)
    fields = [row.atomic_editor.field_combo.itemData(i) for i in range(row.atomic_editor.field_combo.count())]
    assert 'atomic.spin.norm' in fields and 'force.err.norm' in fields
    assert 'atomic.spin' not in fields and 'atomic.element' not in fields
    assert 'natoms' not in fields and 'stress.norm' not in fields
    assert 'force.ref.norm' not in fields  # No duplicate of the default reference view.


def test_atomic_controls_keep_negative_scientific_thresholds_and_reject_incomplete_input(bar):
    bar.set_suggestions(_atomic_suggestions())
    expression = 'any(atomic.element == "Fe" && atomic.spin.z < -1e-3)'
    bar.set_spec(_spec(_condition('signed', FilterField.EXPRESSION, expression)))
    row = bar._popup._rows[0]
    assert row.to_condition().text_values == (expression,)
    for text in ('', '-', '1e', 'nan', 'inf', '1e999'):
        row.atomic_editor.value_edit.setText(text)
        assert row.to_condition().text_values == ()
    row.atomic_editor.value_edit.setText('0.25')
    _choose(row.atomic_editor.element_combo, '')
    assert row.to_condition().text_values == ('any(atomic.spin.z < 0.25)',)
    row.enabled_switch.setChecked(False)
    assert not row.to_condition().enabled


@pytest.mark.parametrize('long_field', [False, True])
def test_atomic_popup_grows_on_mode_switch_and_remains_within_width(bar, qapp, long_field):
    bar.set_suggestions(_atomic_suggestions())
    bar.open_editor(add_if_empty=True)
    row = bar._popup._rows[0]
    original_height = row.height()
    _choose(row.field_combo, 'atomic')
    if long_field:
        # Custom property names and wider platform fonts must not force a
        # hidden horizontal scrollbar or clip the threshold input.
        field = 'atomic.custom_long_property_name_for_local_environment.norm'
        row.atomic_editor.field_combo.addItem(field, userData=field)
        _choose(row.atomic_editor.field_combo, field)
    qapp.processEvents()
    assert row.height() > original_height
    assert bar._popup.scroll.height() >= row.height()
    editor = row.atomic_editor
    for control in (editor.element_combo, editor.quantifier_combo, editor.field_combo,
                    editor.operator_combo, editor.value_edit, editor.unit_label):
        assert control.geometry().right() < editor.width()
        assert control.geometry().bottom() < editor.height()
    assert editor.value_edit.width() >= 70
    assert bar._popup.scroll.horizontalScrollBar().maximum() == 0
    _choose(row.field_combo, FilterField.EXPRESSION)
    qapp.processEvents()
    assert row.height() == original_height


def test_atomic_visual_condition_uses_existing_backend_for_mixed_elements(bar):
    from test_base import _build_element_quantifier_result

    data = _build_element_quantifier_result()
    bar.set_suggestions({kind: data.get_completer_cache(kind) for kind in (
        SearchType.ELEMENTS, SearchType.EXPRESSION,
    )})
    bar._popup.add_condition()
    row = bar._popup._rows[0]
    _choose(row.field_combo, 'atomic')
    _choose(row.atomic_editor.element_combo, 'Fe')
    _choose(row.atomic_editor.field_combo, 'atomic.spin.norm')
    assert data.search_structures(bar._popup.spec()).indices == (1, 2, 3, 5)
    _choose(row.atomic_editor.quantifier_combo, 'all')
    assert data.search_structures(bar._popup.spec()).indices == (1, 3, 5)
    assert not data.select_index


def test_atomic_editor_handles_no_data_and_structure_norm_force_suggestions(bar):
    bar._popup.add_condition()
    row = bar._popup._rows[0]
    _choose(row.field_combo, 'atomic')
    assert row.to_condition().text_values == ()
    assert 'Load a dataset' in row.atomic_editor.hint_label.text()
    bar.set_suggestions({SearchType.EXPRESSION: {'force': 3, 'force.ref': 3, 'force.err': 3}})
    fields = [row.atomic_editor.field_combo.itemData(i) for i in range(row.atomic_editor.field_combo.count())]
    assert fields == ['force.norm', 'force.err.norm']
    assert row.to_condition().text_values == ('any(force.norm < 1)',)
    assert bar.spec.conditions[0].text_values == ('any(force.norm < 1)',)


def test_atomic_editor_distinguishes_properties_with_the_same_friendly_label(bar):
    bar.set_suggestions({SearchType.EXPRESSION: {'atomic.spin.norm': 2, 'atomic.spin_vec.norm': 2}})
    bar._popup.add_condition()
    combo = bar._popup._rows[0].atomic_editor.field_combo
    assert combo.itemText(0) != combo.itemText(1)
    assert '(spin)' in combo.itemText(0)
    assert '(spin_vec)' in combo.itemText(1)


def test_switching_fields_keeps_each_draft_without_leaking_values(bar):
    bar.set_suggestions(_atomic_suggestions())
    custom = 'natoms > 100 && energy < 0'
    bar.set_spec(_spec(_condition('expr', FilterField.EXPRESSION, custom)))
    row = bar._popup._rows[0]

    # An untouched detour through the visual editor restores the custom expression.
    _choose(row.field_combo, 'atomic')
    assert row.to_condition().text_values == ('any(atomic.spin.norm < 1)',)
    _choose(row.field_combo, FilterField.EXPRESSION)
    assert row.value_edit.text() == custom
    assert row.to_condition().text_values == (custom,)

    # Generated atomic expressions never become text values of other fields.
    _choose(row.field_combo, 'atomic')
    row.atomic_editor.value_edit.setText('3')
    _choose(row.field_combo, FilterField.CONFIG_TYPE)
    assert row.value_edit.text() == ''
    row.value_edit.setText('surface')
    _choose(row.field_combo, FilterField.FORMULA)
    assert row.value_edit.text() == ''
    _choose(row.field_combo, FilterField.CONFIG_TYPE)
    assert row.to_condition().text_values == ('surface',)

    # Edited visual conditions continue as raw expressions.
    _choose(row.field_combo, 'atomic')
    row.atomic_editor.value_edit.setText('2')
    _choose(row.field_combo, FilterField.EXPRESSION)
    assert row.to_condition().text_values == ('any(atomic.spin.norm < 2)',)


@pytest.mark.parametrize('threshold', ['2', ''])
def test_atomic_draft_survives_field_detours_until_expression_is_edited(bar, threshold):
    bar.set_suggestions(_atomic_suggestions())
    original = 'any(atomic.spin.norm < 1)'
    bar.set_spec(_spec(_condition('expr', FilterField.EXPRESSION, original)))
    row = bar._popup._rows[0]
    row.atomic_editor.value_edit.setText(threshold)

    _choose(row.field_combo, FilterField.CONFIG_TYPE)
    row.value_edit.setText('surface')
    _choose(row.field_combo, 'atomic')
    assert row.atomic_editor.value_edit.text() == threshold

    # Visiting the unchanged raw-expression draft must not overwrite atomic edits.
    _choose(row.field_combo, FilterField.CONFIG_TYPE)
    _choose(row.field_combo, FilterField.EXPRESSION)
    assert row.value_edit.text() == original
    _choose(row.field_combo, 'atomic')
    assert row.atomic_editor.value_edit.text() == threshold

    # An explicit raw-expression edit should still update the visual controls.
    _choose(row.field_combo, FilterField.EXPRESSION)
    row.value_edit.setText('any(atomic.spin.norm < 4)')
    _choose(row.field_combo, 'atomic')
    assert row.to_condition().text_values == ('any(atomic.spin.norm < 4)',)


def test_incomplete_atomic_threshold_is_flagged_instead_of_silently_ignored(bar):
    bar.set_suggestions(_atomic_suggestions())
    bar._popup.add_condition()
    row = bar._popup._rows[0]
    _choose(row.field_combo, 'atomic')
    assert not row._local_error

    row.atomic_editor.value_edit.setText('')
    assert row.to_condition().text_values == ()
    message = row.atomic_editor.tr('Enter a finite numeric threshold.')
    assert row._local_error == message
    assert row.atomic_editor.hint_label.text() == message
    assert row.atomic_editor.toolTip() == message
    assert 'border: 1px solid transparent' not in row.styleSheet()
    # Re-emitting the spec clears engine errors but keeps the local hint.
    bar._popup._emit_spec()
    assert row._local_error == message
    assert bar._condition_summary(bar.spec.conditions[0])[1] == bar.tr('Incomplete')
    assert not bar.preview_button.isEnabled()
    assert bar.preview_button.toolTip() == bar.tr('Fill in the filter conditions to preview matches')

    row.atomic_editor.value_edit.setText('0.5')
    assert not row._local_error
    assert 'border: 1px solid transparent' in row.styleSheet()


def test_popup_validation_errors_are_translated(bar, qapp):
    from NepTrainKit import i18n

    bar.set_spec(_spec(_condition('tag', FilterField.CONFIG_TYPE, '(')))
    row = bar._popup._rows[0]
    i18n.install_translator(qapp, 'zh_CN')
    try:
        bar.set_error(
            StructureFilterValidationError(
                'invalid_regex',
                'Invalid regular expression: missing ), unterminated subpattern at position 0',
                'tag',
            )
        )
        expected = '正则表达式无效：missing ), unterminated subpattern at position 0'
        assert bar._popup.error_label.text() == expected
        assert row.value_edit.toolTip() == expected
        assert bar.match_button.toolTip() == expected

        bar.set_error(StructureFilterValidationError('empty_condition', 'The filter condition has no value.', 'tag'))
        assert bar._popup.error_label.text() == '该筛选条件尚未填写值。'
    finally:
        i18n.install_translator(qapp, 'en_US')


def test_not_toggle_round_trips_and_chips_use_editor_wording(bar, qapp):
    bar.set_spec(
        _spec(
            _condition("tag", FilterField.CONFIG_TYPE, "surface", "bulk", mode=TextMatchMode.PREFIX),
            _condition("h", FilterField.ELEMENT_EXCLUDED, "H"),
            _condition("formula", FilterField.FORMULA, "Fe2O3", enabled=False),
        )
    )
    row = bar._popup._rows[0]
    assert not row.to_condition().negated
    row.not_button.click()
    qapp.processEvents()
    assert row.to_condition().negated
    assert bar.spec.conditions[0].negated

    tag, excluded, formula = bar.spec.conditions
    assert bar._condition_summary(tag) == (
        bar.tr("NOT {label}").format(label="Config type starts with"),
        "surface; bulk",
    )
    assert bar._condition_summary(excluded) == ("Must not contain", "H")
    assert bar._condition_summary(formula) == ("Formula equals (Aa)", "Fe2O3")
    assert bar.logic_label is not None and bar.logic_label.text() == "AND"

    bar._popup.logic_combo.setCurrentIndex(1)
    assert bar.logic_label.text() == "OR"
    disabled_chip = next(chip for chip in bar._chips if chip.condition_id == "formula")
    assert disabled_chip.value_label.font().strikeOut()


def test_long_chip_values_are_elided_with_full_text_in_tooltip(bar):
    value = "surface_" + "x" * 80
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, value)))
    chip = bar._chips[0]
    assert chip.value_label.text().endswith("…")
    assert chip.value_label.fontMetrics().horizontalAdvance(chip.value_label.text()) <= chip._MAX_VALUE_WIDTH
    assert value in chip.toolTip()
    assert bar.logic_label is None


def test_enter_submits_and_explicit_preview_flags_errors_but_auto_preview_stays_quiet(bar, qapp):
    bar.set_spec(_spec(_condition("bad", FilterField.CONFIG_TYPE, "surface")))
    bar.open_editor()
    popup = bar._popup
    row = popup._rows[0]
    previews = []
    bar.previewRequested.connect(lambda: previews.append(True))

    row.value_edit.setText("[")
    assert popup.estimate_label.text() == popup.tr("Updating estimate…")
    popup._debounce.stop()
    popup._auto_preview_requested()
    error = StructureFilterValidationError("invalid_regex", "Invalid regular expression: bad", "bad")
    bar.set_error(error)
    assert not row._error
    assert popup.error_label.isHidden()
    assert "Invalid regular expression" in popup.estimate_label.text()

    QTest.keyClick(row.value_edit, Qt.Key.Key_Return)
    qapp.processEvents()
    assert previews == [True, True]
    assert not popup.isVisible()
    bar.open_editor()
    bar.set_error(error)
    assert popup._rows[0]._error
    assert not popup.error_label.isHidden()
    popup._debounce.stop()
    popup.close()


def test_quick_filter_inline_enter_submits_expression_and_requests_replace(bar, qapp):
    # Quick-add input lives inside the popup (not permanently occupying the top bar),
    # while chip_layout item 0 remains the clickable entry QPushButton.
    assert bar.quick_filter_edit is bar._popup.quick_filter_edit
    assert "Quick add" in bar.quick_filter_edit.placeholderText()
    assert isinstance(bar.chip_layout.itemAt(0).widget(), QPushButton)

    bar.set_suggestions(
        {
            SearchType.EXPRESSION: {
                "force.norm": 10,
                "natoms": 10,
                "index": 10,
                "x": 10,
                "y": 10,
            }
        }
    )
    submitted = []
    applied = []
    bar.quickFilterSubmitted.connect(submitted.append)
    bar.applyRequested.connect(applied.append)

    bar.focus_quick_filter()
    qapp.processEvents()
    assert bar.editor_is_open
    bar.quick_filter_edit.setText("natoms > 100 || x > 5")
    QTest.keyClick(bar.quick_filter_edit, Qt.Key.Key_Return)
    qapp.processEvents()

    assert submitted == ["natoms > 100 || x > 5"]
    assert applied == ["replace"]
    assert not bar.editor_is_open
    assert bar.quick_filter_edit.text() == ""
    assert len(bar.spec.conditions) == 1
    assert bar.spec.conditions[0].field == FilterField.EXPRESSION
    assert bar.spec.conditions[0].text_values == ("natoms > 100 || x > 5",)


def test_structure_filter_controller_evaluates_plot_coords_and_tracks_plot_staleness(qapp):
    import numpy as np
    from types import SimpleNamespace
    from ase import Atoms
    from NepTrainKit.core.io.importers import ase_atoms_to_structure
    from NepTrainKit.core.query_expr import PlotQueryContext, evaluate_dataset_expression
    from NepTrainKit.ui.controllers.structure_filter_controller import StructureFilterController

    structs = [
        ase_atoms_to_structure(Atoms("Fe", positions=[[0, 0, 0]])),
        ase_atoms_to_structure(Atoms("Fe2", positions=[[0, 0, 0], [1, 0, 0]])),
        ase_atoms_to_structure(Atoms("Fe3", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])),
    ]
    dataset = SimpleNamespace(
        structure=SimpleNamespace(
            all_data=structs,
            now_indices=np.array([0, 1, 2], dtype=np.int64),
            data=SimpleNamespace(version=1),
        ),
        datasets=[],
    )
    dataset.search_config = lambda expr, _stype: evaluate_dataset_expression(dataset, expr)

    current_ctx = [
        PlotQueryContext(
            x=np.array([0.0, 5.0, 10.0], dtype=np.float64),
            y=np.array([0.0, 6.0, 2.0], dtype=np.float64),
            structure_index=np.array([0, 1, 2], dtype=np.int64),
            plot_key=("energy", 1),
        )
    ]

    controller = StructureFilterController()
    controller.set_dataset(dataset)
    controller.set_plot_context_provider(lambda: current_ctx[0])
    results = []
    errors = []
    controller.previewReady.connect(results.append)
    controller.previewFailed.connect(errors.append)

    controller.set_spec(_spec(_condition("plot-xy", FilterField.EXPRESSION, "x >= 5 && y >= 5")))
    controller.preview()
    for _ in range(100):
        qapp.processEvents()
        if results or errors:
            break
        QTest.qWait(10)

    assert errors == []
    assert len(results) == 1
    assert results[0].indices == (1,)
    assert controller.result_is_current() is True

    # Switching to another plot invalidates result_is_current() for plot-coord queries.
    current_ctx[0] = PlotQueryContext(
        x=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        y=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        structure_index=np.array([0, 1, 2], dtype=np.int64),
        plot_key=("force", 1),
    )
    assert controller.result_is_current() is False


def test_clear_button_confirms_before_discarding_filled_conditions(bar, monkeypatch):
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    popup = bar._popup
    answers = []
    monkeypatch.setattr(popup, "_confirm", lambda *args: answers.pop(0))
    monkeypatch.setattr(popup, "_restore_after_dialog", lambda: None)

    answers.append(False)
    popup.clear_button.click()
    assert bar.spec.conditions and not answers

    answers.append(True)
    popup.clear_button.click()
    assert bar.spec.conditions == ()

    popup.add_condition()
    popup.clear_button.click()  # A blank draft needs no confirmation.
    assert bar.spec.conditions == ()
    popup._debounce.stop()


def test_saved_filter_can_be_appended_to_current_conditions(bar, monkeypatch, qapp):
    saved = StructureFilterSpec(
        conditions=(_condition("saved", FilterField.ELEMENT_REQUIRED, "O"),),
        logic=filter_bar_module.FilterLogic.ANY,
    )
    monkeypatch.setattr(filter_bar_module, "list_structure_filter_preset_names", lambda: ["Oxygen"])
    monkeypatch.setattr(filter_bar_module, "load_structure_filter_preset", lambda name: saved)
    monkeypatch.setattr(filter_bar_module.MessageManager, "send_success_message", lambda message: None)
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    bar._popup.add_condition()  # Blank drafts are dropped when appending.
    bar._popup.refresh_presets()

    bar._popup._append_preset_menu.actions()[0].trigger()
    qapp.processEvents()

    assert [condition.condition_id for condition in bar.spec.conditions] == ["tag", "saved"]
    assert bar.spec.logic == filter_bar_module.FilterLogic.ALL
    bar._popup._debounce.stop()


def test_expression_field_picker_inserts_dataset_fields_at_the_cursor(bar, monkeypatch):
    bar.set_suggestions({SearchType.EXPRESSION: {"natoms": 5, "force.norm": 9}})
    bar.set_spec(_spec(_condition("expr", FilterField.EXPRESSION, " > 3")))
    row = bar._popup._rows[0]
    assert not row.field_picker.isHidden()
    assert row.mode_combo.isHidden()
    assert row._expression_fields() == ["force.norm", "natoms"]

    menus = []
    monkeypatch.setattr(filter_bar_module.RoundMenu, "exec", lambda self, *args, **kwargs: menus.append(self))
    row.field_picker.click()
    texts = [action.text() for action in menus[0].actions()]
    assert texts == ["force.norm  (eV/Å)", "natoms  (count)"]

    row.value_edit.setCursorPosition(0)
    menus[0].actions()[1].trigger()
    assert row.to_condition().text_values == ("natoms > 3",)

    _choose(row.field_combo, FilterField.CONFIG_TYPE)
    assert row.field_picker.isHidden()
    assert not row.mode_combo.isHidden()


def test_stale_or_missing_preview_offers_preview_then_apply(bar, monkeypatch):
    menus = []
    monkeypatch.setattr(filter_bar_module.RoundMenu, "exec", lambda self, *args, **kwargs: menus.append(self))
    applied = []
    bar.applyRequested.connect(applied.append)
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))

    # Primary button selects in 1 click without requiring a dropdown menu.
    bar.apply_button.click()
    assert applied == ["replace"]
    assert menus == []

    # Companion chevron button exposes Replace / Add / Remove / Clear modes.
    bar.apply_mode_button.click()
    actions = menus[-1].actions()
    assert actions[0].text() == bar.tr("Preview, then replace current selection")
    assert actions[0].isEnabled()
    actions[1].trigger()
    assert applied == ["replace", "add"]

    bar.set_result(4, 10, 1.0)
    assert bar.apply_button.text() == bar.tr("Select (4)")
    bar.apply_mode_button.click()
    assert "(4)" in menus[-1].actions()[0].text()


def test_multiple_conditions_stay_visible_side_by_side_at_normal_width(bar, qapp):
    c1 = _condition("tag", FilterField.CONFIG_TYPE, "surface", mode=TextMatchMode.CONTAINS)
    c2 = _condition("elem", FilterField.ELEMENT_REQUIRED, "Fe", "O")
    c3 = _condition("num", FilterField.EXPRESSION, "natoms >= 60 && natoms <= 120")

    # 2 conditions fit side-by-side at 650px (idle) and 700px (with live match pill).
    bar.resize(650, 38)
    bar.set_spec(_spec(c1, c2))
    qapp.processEvents()
    bar._update_chip_overflow()
    assert [chip.isVisible() for chip in bar._chips] == [True, True]
    assert bar._overflow_button is None

    bar.resize(700, 38)
    bar.set_result(42, 200, 2.0)
    qapp.processEvents()
    bar._update_chip_overflow()
    assert [chip.isVisible() for chip in bar._chips] == [True, True]
    assert bar._overflow_button is None

    # 3 conditions at 700px keep multiple chips visible (never collapsing all into +3).
    bar.set_spec(_spec(c2, c3, _condition("formula", FilterField.FORMULA, "Fe2O3", mode=TextMatchMode.EXACT)))
    bar.set_result(12, 200, 1.5)
    qapp.processEvents()
    bar._update_chip_overflow()
    assert sum(1 for chip in bar._chips if chip.isVisible()) >= 2
    assert bar._overflow_button is None or bar._overflow_button.text() == "+1"

    # At narrower widths (480px), the first chip stays visible alongside a compact +N pill.
    bar.resize(480, 38)
    bar.set_spec(_spec(c1, c2))
    bar.set_result(42, 200, 2.0)
    qapp.processEvents()
    bar._update_chip_overflow()
    assert bar._chips[0].isVisible()
    assert bar._overflow_button is not None
    assert bar._overflow_button.text() == "+1"


def test_inline_logic_pill_toggles_and_or_in_place_and_inline_controls_work(bar, qapp):
    spec = _spec(
        _condition("tag", FilterField.CONFIG_TYPE, "surface", mode=TextMatchMode.CONTAINS),
        _condition("elem", FilterField.ELEMENT_REQUIRED, "Fe", "O"),
    )
    bar.set_spec(spec)
    qapp.processEvents()
    assert bar.logic_button is bar.logic_label
    assert bar.logic_label is not None
    assert bar.logic_label.text() == "AND"
    assert bar.spec.logic == filter_bar_module.FilterLogic.ALL
    assert not bar.editor_is_open

    bar.logic_label.click()
    qapp.processEvents()
    assert bar.spec.logic == filter_bar_module.FilterLogic.ANY
    assert bar.logic_label.text() == "OR"
    assert bar._popup.logic_combo.currentData() == filter_bar_module.FilterLogic.ANY
    assert not bar.editor_is_open

    bar.logic_label.click()
    qapp.processEvents()
    assert bar.spec.logic == filter_bar_module.FilterLogic.ALL
    assert bar.logic_label.text() == "AND"

    # Inline + button opens popup and focuses quick-add input in 1 click.
    assert bar.inline_add_button is not None
    bar.inline_add_button.click()
    qapp.processEvents()
    assert bar.editor_is_open
    bar._popup.close()

    # Inline clear button clears all conditions immediately.
    assert bar.inline_clear_button is not None
    bar.inline_clear_button.click()
    qapp.processEvents()
    assert bar.spec.conditions == ()
    assert bar.logic_label is None
    assert bar.inline_add_button is None
    assert bar.inline_clear_button is None


def test_bar_condition_changes_trigger_debounced_live_auto_preview(bar, qapp):
    previews = []
    bar.previewRequested.connect(lambda: previews.append(bar._popup._auto_preview))

    spec = _spec(
        _condition("tag", FilterField.CONFIG_TYPE, "surface", mode=TextMatchMode.CONTAINS),
        _condition("elem", FilterField.ELEMENT_REQUIRED, "Fe", "O"),
    )
    bar.set_spec(spec)
    assert bar._bar_debounce.isActive()
    assert bar._bar_debounce.interval() == 180
    QTest.qWait(240)
    qapp.processEvents()
    assert previews == [True]

    # Inline AND/OR toggle schedules another live auto-preview.
    bar.logic_label.click()
    assert bar._bar_debounce.isActive()
    QTest.qWait(240)
    qapp.processEvents()
    assert previews == [True, True]

    # Removing one chip while another remains triggers live auto-preview.
    bar._remove_condition("elem")
    assert bar._bar_debounce.isActive()
    QTest.qWait(240)
    qapp.processEvents()
    assert previews == [True, True, True]

    # Clearing to empty cancels debounce and does not emit previewRequested.
    bar.inline_clear_button.click()
    assert not bar._bar_debounce.isActive()
    QTest.qWait(220)
    qapp.processEvents()
    assert previews == [True, True, True]


def test_split_apply_primary_one_click_and_mode_menu_options(bar, monkeypatch):
    menus = []
    monkeypatch.setattr(filter_bar_module.RoundMenu, "exec", lambda self, *args, **kwargs: menus.append(self))
    applied = []
    bar.applyRequested.connect(applied.append)

    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    assert bar.apply_button.text() == bar.tr("Select matches")
    assert bar.apply_button.isEnabled()

    # Zero current matches disables primary Select (0) but keeps zero badge neutral.
    bar.set_result(0, 100, 1.2)
    assert bar.match_button.text() == bar.tr("0 matches")
    assert bar.apply_button.text() == bar.tr("Select (0)")
    assert not bar.apply_button.isEnabled()

    # Non-zero matches show emerald badge and enable 1-click primary replace.
    bar.set_result(7, 100, 1.8)
    assert bar.match_button.text() == bar.tr("● 7 matches")
    assert bar.apply_button.text() == bar.tr("Select (7)")
    assert bar.apply_button.isEnabled()
    bar.apply_button.click()
    assert applied == ["replace"]

    # Chevron menu exposes replace, add, remove, and clear (enabled when selection > 0).
    bar.set_selection_count(3)
    bar.apply_mode_button.click()
    actions = [action for action in menus[-1].actions() if not action.isSeparator()]
    assert len(actions) == 4
    assert all(action.isEnabled() for action in actions)
    actions[0].trigger()
    actions[1].trigger()
    actions[2].trigger()
    actions[3].trigger()
    assert applied == ["replace", "replace", "add", "remove", "clear"]

    # Even with empty spec, selection_count > 0 keeps apply_mode_button enabled for Clear.
    bar.clear_state()
    bar.set_selection_count(5)
    assert not bar.apply_button.isEnabled()
    assert bar.apply_mode_button.isEnabled()


@pytest.mark.parametrize("text", [
    "has_energy", "has_forces", "has_virial", "has_bec", "has_energy and has_forces",
])
def test_quick_add_recognizes_boolean_predicates(text):
    parse = filter_bar_module.parse_quick_filter_input
    assert parse(text).field == FilterField.EXPRESSION
    assert parse("has_energy_scan").field == FilterField.CONFIG_TYPE


def test_smart_quick_add_parser_and_append_never_overwrites(bar, qapp):
    parse = filter_bar_module.parse_quick_filter_input

    c_tag = parse("slab")
    assert c_tag.field == FilterField.CONFIG_TYPE
    assert c_tag.match_mode == TextMatchMode.CONTAINS
    assert c_tag.text_values == ("slab",)

    # Lowercase or all-caps ambiguous tokens stay config types rather than elements.
    assert parse("in").field == FilterField.CONFIG_TYPE
    assert parse("MD").field == FilterField.CONFIG_TYPE

    # Exact 1-2 letter element symbols and multi-element lists map to ELEMENT_REQUIRED.
    c_single_elem = parse("Fe")
    assert c_single_elem.field == FilterField.ELEMENT_REQUIRED
    assert c_single_elem.text_values == ("Fe",)

    c_elems = parse("Fe, O")
    assert c_elems.field == FilterField.ELEMENT_REQUIRED
    assert c_elems.text_values == ("Fe", "O")

    c_elems_ws = parse("fe c")
    assert c_elems_ws.field == FilterField.ELEMENT_REQUIRED
    assert c_elems_ws.text_values == ("Fe", "C")

    # Expressions with operators or boolean/element prefixes map to EXPRESSION.
    for expr in ("natoms > 100", "has.Fe", "not has.O", "count.Fe >= 4", "frac.O < 0.5"):
        parsed = parse(expr)
        assert parsed.field == FilterField.EXPRESSION
        assert parsed.text_values == (expr,)

    # Submitting via quick_filter_edit appends without overwriting existing conditions or logic.
    existing = StructureFilterSpec(
        conditions=(_condition("seed", FilterField.CONFIG_TYPE, "slab", mode=TextMatchMode.CONTAINS),),
        logic=filter_bar_module.FilterLogic.ANY,
    )
    bar.set_spec(existing)
    submitted = []
    applied = []
    bar.quickFilterSubmitted.connect(submitted.append)
    bar.applyRequested.connect(applied.append)

    bar.focus_quick_filter()
    bar.quick_filter_edit.setText("Fe, O")
    QTest.keyClick(bar.quick_filter_edit, Qt.Key.Key_Return)
    qapp.processEvents()

    bar.focus_quick_filter()
    bar.quick_filter_edit.setText("natoms > 100")
    QTest.keyClick(bar.quick_filter_edit, Qt.Key.Key_Return)
    qapp.processEvents()

    assert submitted == ["Fe, O", "natoms > 100"]
    assert applied == ["replace", "replace"]
    assert bar.spec.logic == filter_bar_module.FilterLogic.ANY
    assert [(c.field, c.text_values) for c in bar.spec.conditions] == [
        (FilterField.CONFIG_TYPE, ("slab",)),
        (FilterField.ELEMENT_REQUIRED, ("Fe", "O")),
        (FilterField.EXPRESSION, ("natoms > 100",)),
    ]


def test_numeric_filter_editor_single_and_between_round_trip_and_chip_summary(bar, qapp):
    from NepTrainKit.ui.widgets.numeric_filter_editor import (
        numeric_condition_expression,
        numeric_condition_summary,
        parse_numeric_condition,
    )

    # Lossless parsing & serialization for single comparison and inclusive range.
    parsed_single = parse_numeric_condition("natoms > 100")
    assert parsed_single == {"field": "natoms", "op": ">", "value": "100", "max_value": ""}
    assert numeric_condition_expression(parsed_single) == "natoms > 100"
    assert numeric_condition_summary(parsed_single) == "Atom count: > 100"

    parsed_range = parse_numeric_condition("natoms >= 60 && natoms <= 120")
    assert parsed_range == {"field": "natoms", "op": "between", "value": "60", "max_value": "120"}
    assert numeric_condition_expression(parsed_range) == "natoms >= 60 && natoms <= 120"
    assert numeric_condition_summary(parsed_range) == "Atom count: 60 ~ 120"

    parsed_and = parse_numeric_condition("energy_per_atom >= -5.5 and energy_per_atom <= -3.2")
    assert parsed_and == {"field": "energy_per_atom", "op": "between", "value": "-5.5", "max_value": "-3.2"}

    # Invalid / compound / non-curated forms are rejected cleanly.
    assert parse_numeric_condition("natoms > 100 && energy < 0") is None
    assert parse_numeric_condition("natoms >= 120 && natoms <= 60") is None
    assert parse_numeric_condition("force.norm > 5") is None
    assert numeric_condition_expression({"field": "natoms", "op": "between", "value": "120", "max_value": "60"}) == ""
    assert numeric_condition_expression({"field": "natoms", "op": ">", "value": "nan"}) == ""

    # End-to-end UI flow inside _ConditionRow + chip summary + serialization round-trip.
    bar.open_editor(add_if_empty=True)
    row = bar._popup._rows[0]
    _choose(row.field_combo, "numeric")
    qapp.processEvents()
    editor = row.numeric_editor
    assert not editor.isHidden()
    assert row.value_edit.isHidden()
    assert row.mode_combo.isHidden()
    assert bar._popup.scroll.horizontalScrollBar().maximum() == 0

    _choose(editor.field_combo, "natoms")
    _choose(editor.operator_combo, "between")
    editor.value_edit.setText("60")
    editor.max_value_edit.setText("120")
    qapp.processEvents()

    assert row.to_condition().field == FilterField.EXPRESSION
    assert row.to_condition().text_values == ("natoms >= 60 && natoms <= 120",)
    assert bar._condition_summary(bar.spec.conditions[0]) == ("Atom count", "60 ~ 120")
    assert bar._chips[0].full_text == "Atom count: 60 ~ 120"

    # Reversed bounds flag a validation message and produce an empty expression.
    editor.value_edit.setText("200")
    assert row.to_condition().text_values == ()
    assert row._local_error != ""
    editor.value_edit.setText("60")
    assert row._local_error == ""

    # Serialization round-trip restores numeric mode losslessly.
    saved = StructureFilterSpec.from_dict(bar._popup.spec().to_dict())
    bar.set_spec(saved)
    restored = bar._popup._rows[0]
    assert restored.field_combo.currentData() == "numeric"
    assert restored.numeric_editor.operator_combo.currentData() == "between"
    assert restored.numeric_editor.values() == {
        "field": "natoms",
        "op": "between",
        "value": "60",
        "max_value": "120",
    }

    # Switching from numeric to Custom expression carries the generated expression.
    _choose(restored.field_combo, FilterField.EXPRESSION)
    assert restored.value_edit.text() == "natoms >= 60 && natoms <= 120"
    assert restored.numeric_editor.isHidden()

    # Switching to Config type never leaks the numeric expression.
    _choose(restored.field_combo, "numeric")
    _choose(restored.field_combo, FilterField.CONFIG_TYPE)
    assert restored.value_edit.text() == ""
    bar._popup._debounce.stop()
    bar._popup.close()


def test_filter_bar_rhythm_and_inline_add_button_polish(bar, qapp):
    assert bar.height() == 40
    assert bar.minimumHeight() == 40
    assert bar.maximumHeight() == 40
    margins = bar.layout().contentsMargins()
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (10, 4, 8, 4)
    assert bar.layout().spacing() == 8
    assert bar.chip_layout.spacing() == 6

    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    qapp.processEvents()
    assert bar.inline_add_button is not None
    assert (bar.inline_add_button.width(), bar.inline_add_button.height()) == (28, 28)
    light_qss = bar.inline_add_button.property("lightCustomQss") or ""
    dark_qss = bar.inline_add_button.property("darkCustomQss") or ""
    assert "border: 1px solid #CBD5E1" in light_qss
    assert "background: #FFFFFF" in light_qss
    assert "dashed" not in light_qss
    assert "border: 1px solid #4B5563" in dark_qss
    assert "background: #2F3237" in dark_qss


@pytest.mark.parametrize("upper", ["120", ""])
def test_invalid_numeric_draft_blocks_partial_filter_until_fixed(bar, qapp, upper):
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    bar.open_editor()
    popup = bar._popup
    popup.add_condition()
    row = popup._rows[-1]
    _choose(row.field_combo, "numeric")
    editor = row.numeric_editor
    _choose(editor.operator_combo, "between")
    editor.value_edit.setText("200")
    editor.max_value_edit.setText(upper)
    applied, previews = [], []
    bar.applyRequested.connect(applied.append)
    bar.previewRequested.connect(lambda: previews.append(bar.spec))
    bar.quick_filter_edit.setText("Fe")
    bar.quick_filter_edit.returnPressed.emit()
    popup.done_button.click()
    assert popup.isVisible() and popup.error_label.text() == row._local_error
    assert bar.quick_filter_edit.text() == "Fe"
    popup.close()
    qapp.processEvents()
    bar.apply_button.click()
    assert popup.isVisible() and popup._rows[-1] is row
    assert editor.value_edit.text() == "200"
    assert not applied and not previews
    editor.max_value_edit.setText("300")
    bar.quick_filter_edit.returnPressed.emit()
    assert applied == ["replace"]
    assert [c.text_values for c in bar.spec.conditions] == [
        ("surface",), ("natoms >= 200 && natoms <= 300",), ("Fe",)
    ]


def test_closing_popup_prunes_blank_draft_rows_without_leaving_incomplete_chip(bar, qapp):
    # Case 1: Opening from empty bar and switching to Elements without typing leaves no ghost chip.
    entry = bar.chip_layout.itemAt(0).widget()
    entry.click()
    qapp.processEvents()
    assert bar.editor_is_open
    assert len(bar._popup._rows) == 1
    _choose(bar._popup._rows[0].field_combo, FilterField.ELEMENT_REQUIRED)
    qapp.processEvents()

    # While editing, the draft row stays alive in the popup, but the bar shows the clean entry button.
    assert len(bar._popup._rows) == 1
    assert bar._chips == []
    assert bar._empty_entry is not None
    assert bar.chip_layout.itemAt(0).widget() is bar._empty_entry

    # Closing the popup prunes the untouched blank draft row completely.
    bar._popup.close()
    qapp.processEvents()
    assert not bar.editor_is_open
    assert bar._popup._rows == []
    assert bar.spec.conditions == ()
    assert bar._chips == []
    assert bar._empty_entry is not None

    # Case 2: Filled condition + blank draft row -> blank row pruned on hideEvent, filled row preserved.
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    bar.open_editor()
    qapp.processEvents()
    bar._popup.add_button.click()
    qapp.processEvents()
    _choose(bar._popup._rows[-1].field_combo, FilterField.ELEMENT_REQUIRED)
    qapp.processEvents()
    assert len(bar._popup._rows) == 2
    assert len(bar._chips) == 1
    assert bar.logic_label is None
    assert all(bar.tr("Incomplete") not in chip.full_text for chip in bar._chips)

    bar._popup._debounce.stop()
    bar._popup.close()
    qapp.processEvents()
    assert len(bar._popup._rows) == 1
    assert len(bar.spec.conditions) == 1
    assert bar.spec.conditions[0].text_values == ("surface",)
    assert len(bar._chips) == 1

    # Case 3: Clicking Done on an untouched blank draft prunes it cleanly without emitting preview.
    bar.clear_state()
    previews = []
    bar.previewRequested.connect(lambda: previews.append(True))
    bar.open_editor(add_if_empty=True)
    qapp.processEvents()
    bar._popup.done_button.click()
    qapp.processEvents()
    assert not bar.editor_is_open
    assert bar._popup._rows == []
    assert bar.spec.conditions == ()
    assert bar._chips == []
    assert previews == []


def test_split_apply_button_uses_unified_neutral_style_when_only_menu_enabled(bar, qapp):
    # Both halves disabled when empty and no selection.
    assert not bar.apply_button.isEnabled()
    assert not bar.apply_mode_button.isEnabled()
    assert bar.apply_mode_button.property("splitTone") == "disabled"
    apply_light = bar.apply_button.property("lightCustomQss") or ""
    assert "PrimaryPushButton#structureFilterApplyButton:disabled" in apply_light
    assert "border-top-right-radius: 0px; border-bottom-right-radius: 0px;" in apply_light

    # Lasso selection with no filter query -> primary disabled, chevron enabled in neutral surface.
    bar.set_selection_count(6)
    qapp.processEvents()
    assert not bar.apply_button.isEnabled()
    assert bar.apply_mode_button.isEnabled()
    assert bar.apply_mode_button.property("splitTone") == "neutral"
    mode_light = bar.apply_mode_button.property("lightCustomQss") or ""
    mode_dark = bar.apply_mode_button.property("darkCustomQss") or ""
    assert "#E2E8F0" in mode_light
    assert "--ThemeColorPrimary" not in mode_light
    assert "border-top-left-radius: 0px; border-bottom-left-radius: 0px;" in mode_light
    assert "PrimaryToolButton#structureFilterApplyModeButton:hover" in mode_light
    assert "PrimaryToolButton#structureFilterApplyModeButton:pressed" in mode_light
    assert "PrimaryToolButton#structureFilterApplyModeButton:disabled" in mode_light
    assert "#3A3D42" in mode_dark
    assert "#CBD5E1" in mode_dark

    # Active filter query enables both halves in cohesive primary accent with translucent divider.
    bar.set_spec(_spec(_condition("tag", FilterField.CONFIG_TYPE, "surface")))
    qapp.processEvents()
    assert bar.apply_button.isEnabled()
    assert bar.apply_mode_button.isEnabled()
    assert bar.apply_mode_button.property("splitTone") == "primary"
    primary_light = bar.apply_mode_button.property("lightCustomQss") or ""
    assert "--ThemeColorPrimary" in primary_light
    assert "rgba(255, 255, 255, 0.3)" in primary_light

    # Zero-match result disables primary Select (0) and switches chevron back to neutral surface.
    bar.set_result(0, 100, 1.0)
    qapp.processEvents()
    assert not bar.apply_button.isEnabled()
    assert bar.apply_mode_button.isEnabled()
    assert bar.apply_mode_button.property("splitTone") == "neutral"
    assert "#E2E8F0" in (bar.apply_mode_button.property("lightCustomQss") or "")
