"""Model library: scorecard of captured models against benchmark suites."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    CaptionLabel,
    ComboBox,
    FluentIcon,
    PushButton,
    TransparentPushButton,
    TransparentToolButton,
)

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.validation import ValidationService
from NepTrainKit.core.validation.service import ModelDraft
from NepTrainKit.ui.views.validation_controller import CONFIG_SUITE, ValidationController
from NepTrainKit.ui.views.validation_detail_panel import (
    SERIES_COLORS,
    VERDICT_COLORS,
    GroupMetricsTableModel,
    RunDetailPanel,
    ScorecardTableModel,
    format_metric,
    summarize_model_status,
)
from NepTrainKit.ui.views.validation_state import ValidationWorkspaceState


class ModelLibraryWidget(QWidget):
    """Suite selector, scorecard table and per-set details for captured models."""

    scorecardChanged = Signal()
    toolbarContextChanged = Signal()
    samplingWorkflowRequested = Signal(object)

    def __init__(self, parent=None, service: ValidationService | None = None):
        super().__init__(parent)
        self._state = ValidationWorkspaceState()
        self._controller = ValidationController(self, self._state, service=service)
        self._controller.init_shared_actions()

        self.controls_panel = QFrame(self)
        self.controls_panel.setObjectName("validationControls")
        self.controls_panel.setStyleSheet(
            f"#validationControls {{ background: {palette.SURFACE}; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
        )
        controls = QVBoxLayout(self.controls_panel)
        controls.setContentsMargins(12, 10, 12, 10)
        controls.setSpacing(8)

        self._init_selector_controls()
        self._layout_model_controls(controls)
        self.all_groups_button = TransparentPushButton(self.tr("Show all groups"), self)
        self.all_groups_button.clicked.connect(self._select_all_groups)
        self.all_groups_button.setToolTip(
            self.tr("Each group has independent axes. Focus a chart or select rows in the error details."),
        )

        self._controller.init_shared_models_and_result_widgets()
        self.detail.header_layout.insertWidget(2, self.all_groups_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.controls_row = QHBoxLayout()
        self.controls_row.setContentsMargins(12, 10, 12, 4)
        self.controls_row.addWidget(self.controls_panel)
        layout.addLayout(self.controls_row)
        status_row = QHBoxLayout()
        status_row.setContentsMargins(16, 2, 16, 4)
        status_row.addWidget(self.run_summary, 1)
        status_row.addWidget(self.retry_button)
        layout.addLayout(status_row)
        layout.addWidget(self.result_panel, 1)
        self._sync_curve_visibility()

    @property
    def state(self) -> ValidationWorkspaceState:
        """Pure-Python state object backing this validation workbench."""
        return self._state

    @property
    def controller(self) -> ValidationController:
        """Shared orchestration controller backing this validation workbench."""
        return self._controller

    @property
    def _displayed_suite_id(self) -> int | None:
        return self._state.displayed_suite_id

    @_displayed_suite_id.setter
    def _displayed_suite_id(self, value: int | None) -> None:
        self._state.displayed_suite_id = value

    @property
    def _comparison_ids(self) -> list[int]:
        return self._state.comparison_model_ids

    @_comparison_ids.setter
    def _comparison_ids(self, value: list[int]) -> None:
        self._state.comparison_model_ids = list(value)

    def _init_selector_controls(self) -> None:
        self.baseline_button = TransparentToolButton(
            FluentIcon.PIN.colored(palette.PLOT_CURRENT, palette.PLOT_CURRENT), self
        )
        self.baseline_button.setToolTip(
            self.tr("Set baseline model")
            + "\n"
            + self.tr("Set a saved version to compare model improvements and regressions.")
        )
        self.baseline_button.setAccessibleName(self.tr("Set baseline model"))
        self.baseline_button.clicked.connect(self.set_baseline)
        self.scope_combo = ComboBox(self)
        for label, scope in self._controller.scope_selector_items():
            self.scope_combo.addItem(label, userData=scope)
        self.scope_combo.setAccessibleName(self.tr("Validation scope"))
        self.scope_combo.setToolTip(
            self.tr(
                "This scope applies to the selected, current, and library-wide runs alike. Focus a group by enlarging its chart or by selecting rows in the detail table."
            )
        )
        self.scope_combo.currentIndexChanged.connect(self._on_scope_combo_changed)
        self.scope_hint = CaptionLabel(self)
        self.scope_hint.setStyleSheet(f"color:{palette.TEXT_SECONDARY};")
        self.model_combo = ComboBox(self)
        self.model_combo.setMinimumWidth(130)
        self.model_combo.currentIndexChanged.connect(self._on_model_combo_changed)
        self.baseline_label = CaptionLabel(self)
        self.baseline_label.setWordWrap(True)
        self.baseline_label.setStyleSheet(f"color:{palette.TEXT_SECONDARY};")
        self.tolerance_label = CaptionLabel(self)
        self.tolerance_label.setWordWrap(True)
        self.tolerance_label.setStyleSheet(f"color:{palette.TEXT_SECONDARY};")
        self.tolerance_label.hide()
        self.curves_button = PushButton(FluentIcon.VIEW, self.tr("Show curves"), self)
        self.curves_button.setCheckable(True)
        self.curves_button.toggled.connect(self._toggle_curves)
        self.property_combo = ComboBox(self)
        self.property_combo.currentIndexChanged.connect(self._on_property_combo_changed)
        self.property_combo.setAccessibleName(self.tr("Validation property"))

    def _layout_model_controls(self, controls) -> None:
        fields = QHBoxLayout()
        fields.setSpacing(14)
        controls.addLayout(fields)
        for title, combo, button, stretch in (
            (self.tr("Validation plan"), self.suite_combo, self.refresh_button, 4),
            (self.tr("Current model"), self.model_combo, self.baseline_button, 5),
        ):
            field = QHBoxLayout()
            field.setSpacing(6)
            fields.addLayout(field, stretch)
            caption = CaptionLabel(title, self)
            caption.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
            field.addWidget(caption)
            field.addWidget(combo, 1)
            button.setFixedSize(28, 28)
            field.addWidget(button)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        controls.addLayout(actions)
        for widget, stretch in (
            (self.baseline_label, 1),
            (self.property_combo, 0),
            (self.tolerance_label, 1),
            (self.scope_combo, 0),
            (self.scope_hint, 0),
            (self.curves_button, 0),
            (self.run_selected_button, 0),
        ):
            actions.addWidget(widget, stretch)

    def _on_scope_combo_changed(self, *_args) -> None:
        self._state.set_run_scope(self.scope_combo.currentData())
        self._update_run_scope()

    def _on_property_combo_changed(self, *_args) -> None:
        self._state.set_property_kind(self.property_combo.currentData())
        self._load_groups()

    def _set_property_kind(self, kind: str | None, *, load_groups: bool = True) -> None:
        self._state.set_property_kind(kind)
        self.property_combo.blockSignals(True)
        index = self.property_combo.findData(self._state.property_kind)
        if index >= 0:
            self.property_combo.setCurrentIndex(index)
        self.property_combo.blockSignals(False)
        if load_groups:
            self._load_groups()

    def _on_model_combo_changed(self, *_args) -> None:
        self._state.set_current_model(self.model_combo.currentData())
        self._controller.on_model_changed()

    def _sync_property_selector(self) -> None:
        self.property_combo.blockSignals(True)
        self.property_combo.clear()
        for kind in self._state.available_properties:
            self.property_combo.addItem(self._controller.property_label(kind), userData=kind)
        index = self.property_combo.findData(self._state.property_kind)
        if index >= 0:
            self.property_combo.setCurrentIndex(index)
        self.property_combo.blockSignals(False)

    def _sync_model_selector(self) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for index, row in enumerate(self.model._rows):
            self.model_combo.addItem(self._controller.model_label(index), userData=row["model_id"])
        if not self.model._rows:
            self.model_combo.addItem(self._controller.empty_model_placeholder(), userData=None)
        self.model_combo.setEnabled(bool(self.model._rows))
        self.model_combo.setToolTip(self._controller.model_combo_hint())
        self.model_combo.setCurrentIndex(self.model_combo.findData(self._state.current_model_id))
        self.model_combo.blockSignals(False)

    def _sync_baseline_labels(
        self,
        suite_id: int | None,
        baseline: dict | None,
        baseline_note: str,
        tolerance: float | None,
    ) -> None:
        if suite_id is None:
            self.baseline_label.setText(
                self.tr("Open the menu above to start a reference-free diagnostic, or to import reference data.")
            )
        elif baseline is None:
            self.baseline_label.setText(self.tr("Baseline model: not selected"))
        else:
            text = self.tr("Baseline model: {name}").format(name=baseline["name"])
            if baseline_note:
                text += f" — {baseline_note}"
            self.baseline_label.setText(text)
        self.tolerance_label.setText(
            self.tr("Worse = beyond {percent}% of the baseline, or beyond a metric's own tolerance").format(
                percent=f"{tolerance * 100:.0f}"
            )
            if isinstance(tolerance, (int, float))
            else ""
        )
        self.tolerance_label.setVisible(bool(self.tolerance_label.text()) and baseline is not None)

    def _on_groups_loaded(self, multi_group: bool) -> None:
        self.property_combo.setVisible(self.property_combo.count() > 1)
        self.all_groups_button.setVisible(multi_group)

    def _sync_selector_controls_enabled(self, saved: bool, has_suite: bool) -> None:
        self.curves_button.setEnabled(bool(self._benchmarks))
        self.baseline_button.setEnabled(saved and has_suite and self._run_task is None)

    def _sync_all_groups_button(self, focused: bool) -> None:
        self.all_groups_button.setEnabled(focused)
        self.all_groups_button.setVisible(focused or self.metrics_model.kind == "eos")
        self.all_groups_button.setText(
            self.tr("Back to all groups") if focused else self.tr("Show all groups")
        )
        self.all_groups_button.setIcon(
            FluentIcon.RETURN.colored(palette.PLOT_LOADED_OVERLAY, palette.PLOT_LOADED_OVERLAY)
            if focused
            else None
        )

    def _set_curves_expanded(self, expanded: bool, *, update_detail: bool = False) -> None:
        self._state.set_curves_expanded(expanded)
        self.curves_button.blockSignals(True)
        self.curves_button.setChecked(self._state.curves_expanded)
        self.curves_button.blockSignals(False)
        self._sync_curve_visibility()
        if update_detail and self._state.curves_expanded:
            self._update_detail()

    def _sync_curve_visibility(self) -> None:
        self.curves_button.setText(
            self.tr("Hide curves") if self._state.curves_expanded else self.tr("Show curves")
        )
        self._controller.sync_curve_visibility()

    def _toggle_curves(self, expanded: bool) -> None:
        self._set_curves_expanded(bool(expanded), update_detail=True)

    def _expand_curves(self) -> None:
        self._set_curves_expanded(True, update_detail=False)

    # -- data & orchestration delegates ---------------------------------------

    def service(self) -> ValidationService:
        return self._controller.service()

    def current_suite_id(self) -> int | None:
        return self._state.suite_id

    def showEvent(self, event):
        super().showEvent(event)
        self._controller.on_show()

    def refresh(
        self,
        suite_id: int | None = None,
        model_id: int | None = None,
        *,
        expected_hash: str | None = None,
    ) -> None:
        self._controller.refresh(suite_id, model_id, expected_hash=expected_hash)

    def _load_scorecard(
        self,
        model_id: int | None = None,
        *,
        comparison_ids=None,
        update_detail: bool = True,
        expected_hash: str | None = None,
    ) -> None:
        self._controller.load_scorecard(
            model_id,
            comparison_ids=comparison_ids,
            update_detail=update_detail,
            expected_hash=expected_hash,
        )

    def _scorecard_current_id(self, requested, comparison_ids):
        if self.model.row_of_model(requested) >= 0:
            return requested
        return self.model._rows[0]["model_id"] if self.model._rows else None

    def open_scorecard(
        self,
        suite_id: int | None,
        model_id: int | None = None,
        *,
        draft: ModelDraft | None = None,
        expected_hash: str | None = None,
        show_curves: bool = True,
    ) -> None:
        """Show ``suite_id`` (``None``: the last used suite) with ``model_id`` selected."""
        self._controller.open_scorecard(
            suite_id,
            model_id,
            draft=draft,
            expected_hash=expected_hash,
            show_curves=show_curves,
        )

    def current_model_row(self) -> dict | None:
        return self._controller.current_model_row()

    def comparison_ids(self) -> list[int]:
        return self._controller.comparison_ids()

    def set_comparison_ids(self, ids) -> None:
        self._controller.set_comparison_ids(ids)

    def remove_comparison(self, model_id: int) -> None:
        self._controller.remove_comparison(model_id)

    def selected_model_ids(self) -> list[int]:
        return self._controller.selected_model_ids()

    def comparison_curve_ids(self) -> list[int]:
        return self.selected_model_ids()

    def _load_groups(self, *, update_detail: bool = True) -> None:
        self._controller.load_groups(update_detail=update_detail)

    def _select_all_groups(self) -> None:
        self._controller.select_all_groups()

    def _on_selection_changed(self, *, update_detail: bool = True) -> None:
        self._controller.sync_common_actions(update_detail=update_detail)

    def _focus_plot_group(self, tag: str) -> None:
        self._controller.focus_plot_group(tag)

    def _update_detail(self, *, group_rows=None, group_total=None) -> None:
        self._controller.render_detail(group_rows=group_rows, group_total=group_total)

    def _curve_entries(self, benchmark, rows):
        return self._controller.curve_entries(benchmark, rows)

    def eventFilter(self, watched, event):
        self._controller.handle_event_filter(watched, event)
        return super().eventFilter(watched, event)

    def show_diagnostic_editor(self) -> None:
        self._controller.show_diagnostic_editor()

    def edit_diagnostic_plan(self) -> None:
        self._controller.edit_diagnostic_plan()

    def set_diagnostic_seeds(self, seeds) -> None:
        self._controller.set_diagnostic_seeds(seeds)

    def _prepare_diagnostic_plan(self, name: str, experiments, temporary: bool = False) -> None:
        self._controller.prepare_diagnostic_plan(name, experiments, temporary=temporary)

    def save_diagnostic_plan(self) -> None:
        self._controller.save_diagnostic_plan()

    def open_sampling(self, set_id: str):
        return self._controller.open_sampling(set_id)

    def save_current(self) -> None:
        self._controller.save_current()

    def toggle_star(self) -> None:
        self._controller.toggle_star()

    def set_baseline(self) -> None:
        self._controller.set_baseline()

    def set_baseline_for_model(self, model_id: int) -> None:
        self._controller.set_baseline_for_model(model_id)

    def export_validation_package(self) -> None:
        self._controller.export_validation_package()

    def import_validation_package(self) -> None:
        self._controller.import_validation_package()

    def import_reference_batch(self, *, folder: bool = False):
        return self._controller.import_reference_batch(folder=folder)

    def import_benchmark(self, *, accuracy: bool = False) -> list[dict] | None:
        """Import one or more reference datasets and return their records."""
        return self._controller.import_benchmark(accuracy=accuracy)

    def selected_benchmarks(self):
        return self._controller.selected_benchmarks()

    def _update_run_scope(self, *_args) -> None:
        if not hasattr(self, "metrics_model") or not hasattr(self, "overview_label"):
            return
        idle = self._controller.update_run_scope()
        self.scope_hint.setText(self._scope_hint_text)
        self.scope_hint.setToolTip(self._scope_hint_tooltip)
        self.scope_combo.setEnabled(idle)
        self.model_combo.setEnabled(idle and bool(self.model._rows))
        self.property_combo.setEnabled(idle)

    def run_jobs(self, model_id=None, *, model_ids=None, benchmarks=None):
        """One explicit experiment scope, shared by every model-selection action."""
        return self._controller.run_jobs(model_id, model_ids=model_ids, benchmarks=benchmarks)

    def _on_run_clicked(self) -> None:
        self._controller.on_run_clicked()

    def run_all(self):
        return self._controller.run_all()

    def run_current(self):
        return self._controller.run_current()

    def run_selected(self):
        return self._controller.run_selected()

    def retry_failed(self):
        return self._controller.retry_failed()

    def running_model_ids(self, library_root):
        """Versions used by the current batch, scoped to its library."""
        return self._controller.running_model_ids(library_root)

    def import_output_cache(self):
        """Import verified outputs for the selected models and accuracy datasets."""
        return self._controller.import_output_cache()

    def _run_validation(
        self,
        model_ids=None,
        *,
        jobs=None,
        force: bool = False,
        cache_directory=None,
        expected_hashes=None,
    ):
        return self._controller.run_validation(
            model_ids,
            jobs=jobs,
            force=force,
            cache_directory=cache_directory,
            expected_hashes=expected_hashes,
        )

    def _on_run_finished(self) -> None:
        self._controller.on_run_finished()


__all__ = [
    "CONFIG_SUITE",
    "Config",
    "GroupMetricsTableModel",
    "MessageManager",
    "ModelLibraryWidget",
    "QFileDialog",
    "RunDetailPanel",
    "SERIES_COLORS",
    "ScorecardTableModel",
    "VERDICT_COLORS",
    "format_metric",
    "summarize_model_status",
]
