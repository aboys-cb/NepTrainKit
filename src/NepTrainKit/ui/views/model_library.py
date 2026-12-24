"""Model library: scorecard of captured models against benchmark suites."""

from __future__ import annotations

from PySide6.QtCore import (
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QSignalBlocker,
    Qt,
    Signal,
)
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMenu,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    ComboBox,
    FluentIcon,
    MessageBox,
    PrimarySplitPushButton,
    PushButton,
    TransparentPushButton,
    TransparentToolButton,
)

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.validation import SetRejectedError, SetTooLargeError, ValidationService
from NepTrainKit.core.validation.protocols import protocol_for_set
from NepTrainKit.core.validation.service import (
    ModelDraft,
    ModelRemovedDuringValidation,
    parse_model_header,
)
from NepTrainKit.ui.messages import translate_runtime_message
from NepTrainKit.ui.threads import BackgroundTask
from NepTrainKit.ui.views.validation_detail_panel import (
    SERIES_COLORS,
    VERDICT_COLORS,
    GroupMetricsTableModel,
    RunDetailPanel,
    ScorecardTableModel,
    format_metric,
    summarize_model_status,
)
from NepTrainKit.ui.views.validation_state import (
    ACCURACY_PROPERTIES,
    StateSelectorProxy,
    StateToggleProxy,
    ValidationWorkspaceState,
)
from NepTrainKit.ui.widgets import GetStrMessageBox
from NepTrainKit.ui.widgets.validation_dialogs import BenchmarkImportDialog, save_model_to_project
from NepTrainKit.ui.widgets.validation_presentation import presentation_for, uses_accuracy_cards

CONFIG_SUITE = "suite"


class ModelLibraryWidget(QWidget):
    """Suite selector, scorecard table and per-set details for captured models."""

    _has_selector_controls = True

    scorecardChanged = Signal()
    toolbarContextChanged = Signal()
    samplingWorkflowRequested = Signal(object)

    def __init__(self, parent=None, service: ValidationService | None = None):
        super().__init__(parent)
        self._service = service
        self._state = ValidationWorkspaceState()
        self._run_task: BackgroundTask | None = None
        self._run_total = 0
        self._run_records = []
        self._failed_jobs = []
        self._failed_context = None
        self._library_root = None
        self._loaded = False
        self._draft: ModelDraft | None = None
        self._scope_hint_text = ""
        self._scope_hint_tooltip = ""

        self.controls_panel = QFrame(self)
        self.controls_panel.setObjectName("validationControls")
        self.controls_panel.setStyleSheet(
            f"#validationControls {{ background: {palette.SURFACE}; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
        )
        controls = QVBoxLayout(self.controls_panel)
        controls.setContentsMargins(12, 10, 12, 10)
        controls.setSpacing(8)
        self.suite_combo = ComboBox(self)
        self.suite_combo.setMinimumWidth(150)
        self.suite_combo.currentIndexChanged.connect(self._on_suite_changed)
        self.refresh_button = TransparentToolButton(
            FluentIcon.SYNC.colored(palette.ACCENT, palette.ACCENT), self
        )
        self.refresh_button.setToolTip(self.tr("Refresh"))
        self.refresh_button.setAccessibleName(self.tr("Refresh"))
        self.refresh_button.clicked.connect(lambda: self.refresh())
        self.diagnostic_action = Action(
            FluentIcon.ADD.icon(color=palette.ACCENT), self.tr("New reference-free diagnostic…"), self
        )
        self.edit_diagnostic_action = Action(
            FluentIcon.EDIT.icon(color=palette.ACCENT), self.tr("Edit copy of selected diagnostic…"), self
        )
        self.edit_diagnostic_action.triggered.connect(self.edit_diagnostic_plan)
        self.save_plan_action = Action(
            FluentIcon.SAVE.icon(color=palette.ACCENT), self.tr("Save diagnostic plan…"), self
        )
        self.diagnostic_action.triggered.connect(self.show_diagnostic_editor)
        self.save_plan_action.triggered.connect(self.save_diagnostic_plan)
        self.import_action = Action(
            QIcon(":/images/src/images/open.svg"), self.tr("Import reference dataset"), self
        )
        self.import_action.setToolTip(self.tr("Import reference dataset"))
        self.accuracy_action = Action(FluentIcon.ADD, self.tr("Compare labelled E/F/V/MF errors"), self)
        self.accuracy_action.triggered.connect(lambda: self.import_benchmark(accuracy=True))
        self.import_files_action = Action(
            FluentIcon.FOLDER, self.tr("Import multiple reference files…"), self
        )
        self.import_folder_action = Action(FluentIcon.FOLDER, self.tr("Import reference folder…"), self)
        self.import_files_action.triggered.connect(lambda: self.import_reference_batch())
        self.import_folder_action.triggered.connect(lambda: self.import_reference_batch(folder=True))
        self.import_package_action = Action(
            FluentIcon.DOWNLOAD.icon(color=palette.ACCENT),
            self.tr("Import validation sharing package…"),
            self,
        )
        self.export_package_action = Action(
            FluentIcon.SHARE.icon(color=palette.ACCENT),
            self.tr("Export validation sharing package…"),
            self,
        )
        self.import_package_action.triggered.connect(lambda: self.import_validation_package())
        self.export_package_action.triggered.connect(lambda: self.export_validation_package())
        self.star_action = Action(FluentIcon.HEART.icon(color=palette.PLOT_SELECTED), self.tr("Star"), self)
        self.star_action.setCheckable(True)
        self.save_action = Action(
            QIcon(":/images/src/images/save.svg"), self.tr("Save model version to project…"), self
        )
        self.save_action.setToolTip(
            self.tr("Saves the model version to the project; the diagnostic plan is not saved")
        )
        self.run_selected_button = PrimarySplitPushButton(
            FluentIcon.PLAY, self.tr("Validate selected models"), self
        )
        self.run_selected_button.setToolTip(
            self.tr("Runs the current model and the ticked comparison models; hiding a curve does not untick it.")
        )
        self.run_selected_button.clicked.connect(self._on_run_clicked)
        self.run_menu = QMenu(self)
        self.run_current_action = Action(FluentIcon.PLAY, self.tr("Validate current model only"), self)
        self.run_all_action = Action(
            FluentIcon.PLAY, self.tr("Validate all compatible models in library (all projects)"), self
        )
        self.run_current_action.triggered.connect(self.run_current)
        self.run_all_action.triggered.connect(self.run_all)
        self.run_menu.addAction(self.run_current_action)
        self.run_menu.addSeparator()
        self.run_menu.addAction(self.run_all_action)
        self.recalculate_action = Action(FluentIcon.SYNC, self.tr("Recalculate selected models"), self)
        self.recalculate_action.triggered.connect(
            lambda: self._run_validation(self.selected_model_ids(), force=True)
        )
        self.output_cache_action = Action(
            FluentIcon.FOLDER, self.tr("Import .out cache for accuracy datasets…"), self
        )
        self.output_cache_action.setToolTip(
            self.tr(
                "Only verified outputs are reused. Missing or mismatched provenance triggers a fresh evaluation; "
                "source files are kept."
            )
        )
        self.output_cache_action.triggered.connect(self.import_output_cache)
        self.run_menu.addSeparator()
        self.run_menu.addAction(self.recalculate_action)
        self.run_menu.addAction(self.output_cache_action)
        self.run_selected_button.setFlyout(self.run_menu)
        self.import_action.triggered.connect(lambda: self.import_benchmark())
        self.star_action.triggered.connect(lambda: self.toggle_star())
        self.save_action.triggered.connect(lambda: self.save_current())

        if self._has_selector_controls:
            self._init_selector_controls()
        else:
            self._init_state_proxies()
        self._layout_model_controls(controls)
        self.all_groups_button = TransparentPushButton(self.tr("Show all groups"), self)
        self.all_groups_button.clicked.connect(self._select_all_groups)
        self.all_groups_button.setToolTip(
            self.tr("Each group has independent axes. Focus a chart or select rows in the error details."),
        )
        self._benchmarks = []

        self.model = ScorecardTableModel(self)
        self.metrics_model = GroupMetricsTableModel(self.model, self)
        self._group_selection = QItemSelectionModel(self.metrics_model, self)
        self._group_selection.selectionChanged.connect(self._on_group_selection_changed)

        self.detail = RunDetailPanel(self)
        self.detail.load_scan_energies = lambda item, run: self.service().absolute_scan_energies(item, run)
        self.detail.header_layout.insertWidget(2, self.all_groups_button)
        self.detail.comparisonRemoved.connect(self.remove_comparison)
        self.detail.baselineRequested.connect(self.set_baseline_for_model)
        self.detail.allGroupsRequested.connect(self._select_all_groups)
        self.detail.groupFocused.connect(self._focus_plot_group)
        self.detail.samplingRequested.connect(self.open_sampling)
        self.detail.seriesVisibilityChanged.connect(self._on_detail_series_visibility_changed)
        if hasattr(self.detail, "accuracy_picker"):
            self.detail.accuracy_picker.currentItemChanged.connect(self._on_accuracy_property_changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.controls_row = QHBoxLayout()
        self.controls_row.setContentsMargins(12, 10, 12, 4)
        self.controls_row.addWidget(self.controls_panel)
        layout.addLayout(self.controls_row)
        status_row = QHBoxLayout()
        status_row.setContentsMargins(16, 2, 16, 4)
        self.run_summary = CaptionLabel(self)
        self.run_summary.setWordWrap(True)
        self.run_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.retry_button = TransparentPushButton(FluentIcon.SYNC, self.tr("Retry failed"), self)
        self.retry_button.clicked.connect(self.retry_failed)
        self.retry_button.hide()
        status_row.addWidget(self.run_summary, 1)
        status_row.addWidget(self.retry_button)
        layout.addLayout(status_row)
        self.result_panel = QFrame(self)
        result_layout = QVBoxLayout(self.result_panel)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(0)
        from NepTrainKit.ui.widgets.diagnostic_editor import DiagnosticEditor

        self.diagnostic_editor = DiagnosticEditor(self)
        self.diagnostic_editor.prepared.connect(self._prepare_diagnostic_plan)
        self.diagnostic_editor.readinessChanged.connect(self._sync_save_context)
        self.editor_scroll = QScrollArea(self)
        self.editor_scroll.setWidgetResizable(True)
        self.editor_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.editor_scroll.setWidget(self.diagnostic_editor)
        self.editor_scroll.hide()
        self.diagnostic_editor.hide()
        self.diagnostic_editor.installEventFilter(self)
        result_layout.addWidget(self.editor_scroll, 1)
        result_layout.addWidget(self.detail, 1)
        self.curves_placeholder = QWidget(self)
        placeholder = QVBoxLayout(self.curves_placeholder)
        placeholder.addStretch()
        self.overview_label = BodyLabel(self.tr("Select a plan and model version"), self.curves_placeholder)
        self.overview_label.setWordWrap(True)
        self.overview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder.addWidget(self.overview_label)
        hint = CaptionLabel(
            self.tr(
                'Select a plan and model version, then click "Show curves" to load existing results; validation runs must be started manually.'
            ),
            self.curves_placeholder,
        )
        hint.setWordWrap(True)
        self.curves_hint = hint
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder.addWidget(hint)
        placeholder.addStretch()
        result_layout.addWidget(self.curves_placeholder, 1)
        layout.addWidget(self.result_panel, 1)
        self._sync_curve_visibility()

    @property
    def state(self) -> ValidationWorkspaceState:
        """Pure-Python state object backing this validation workbench."""
        return self._state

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

    def _scope_selector_items(self) -> list[tuple[str, str]]:
        return [
            (self.tr("Current property · All groups"), "property"),
            (self.tr("Current property · Selected groups"), "selection"),
            (self.tr("Entire plan · All properties"), "suite"),
        ]

    def _property_label(self, kind: str) -> str:
        return {
            "eos": "EOS",
            "diagnostic": self.tr("Reference-free diagnostic"),
            "response": self.tr("Reference response analysis"),
        }.get(kind, self.tr("Energy / force / virial"))

    def _property_selector_items(self) -> list[tuple[str, str]]:
        return [(self._property_label(kind), kind) for kind in self._state.available_properties]

    def _model_selector_items(self) -> list[tuple[str, int | None]]:
        if not self.model._rows:
            return [(self._empty_model_placeholder(), None)]
        return [(self._model_label(index), row["model_id"]) for index, row in enumerate(self.model._rows)]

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
        for label, scope in self._scope_selector_items():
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

    def _init_state_proxies(self) -> None:
        self.model_combo = StateSelectorProxy(
            self._model_selector_items,
            lambda: self._state.current_model_id,
            self._select_model_from_proxy,
            is_enabled=lambda: bool(self.model._rows),
            tooltip=self._model_combo_hint,
            on_clear=self._clear_model_from_proxy,
        )
        self.scope_combo = StateSelectorProxy(
            self._scope_selector_items,
            lambda: self._state.run_scope,
            self._set_run_scope,
            is_enabled=lambda: self._run_task is None,
        )
        self.property_combo = StateSelectorProxy(
            self._property_selector_items,
            lambda: self._state.property_kind,
            self._set_property_kind,
            is_enabled=lambda: self._run_task is None,
        )
        self.curves_button = StateToggleProxy(
            lambda: self._state.curves_expanded,
            lambda checked, trigger: self._set_curves_expanded(checked, update_detail=trigger),
            text=lambda: self.tr("Hide curves") if self._state.curves_expanded else self.tr("Show curves"),
            is_enabled=lambda: bool(self._benchmarks),
        )

    def _layout_model_controls(self, controls):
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

    def _on_detail_series_visibility_changed(self, key, visible: bool) -> None:
        self._state.set_curve_visible(key, bool(visible))

    def _on_accuracy_property_changed(self, key: str) -> None:
        if key in ACCURACY_PROPERTIES:
            self._state.set_accuracy_property(key)

    def _on_scope_combo_changed(self, *_args) -> None:
        self._state.set_run_scope(self.scope_combo.currentData())
        self._update_run_scope()

    def _set_run_scope(self, scope: str | None) -> None:
        self._state.set_run_scope(scope)
        if self._has_selector_controls:
            self.scope_combo.blockSignals(True)
            index = self.scope_combo.findData(self._state.run_scope)
            if index >= 0:
                self.scope_combo.setCurrentIndex(index)
            self.scope_combo.blockSignals(False)
        self._update_run_scope()

    def _on_property_combo_changed(self, *_args) -> None:
        self._state.set_property_kind(self.property_combo.currentData())
        self._load_groups()

    def _set_property_kind(self, kind: str | None, *, load_groups: bool = True) -> None:
        self._state.set_property_kind(kind)
        if self._has_selector_controls:
            self.property_combo.blockSignals(True)
            index = self.property_combo.findData(self._state.property_kind)
            if index >= 0:
                self.property_combo.setCurrentIndex(index)
            self.property_combo.blockSignals(False)
        if load_groups:
            self._load_groups()

    def _on_model_combo_changed(self, *_args) -> None:
        self._state.set_current_model(self.model_combo.currentData())
        self._on_model_changed()

    def _select_model_from_proxy(self, model_id: int | None) -> None:
        self._state.set_current_model(model_id)
        self._on_model_changed()

    def _clear_model_from_proxy(self) -> None:
        self._state.set_current_model(None)

    def _set_current_model(self, model_id: int | None) -> None:
        self._state.set_current_model(model_id)
        if self._has_selector_controls:
            self.model_combo.blockSignals(True)
            self.model_combo.setCurrentIndex(self.model_combo.findData(model_id))
            self.model_combo.blockSignals(False)

    def _sync_property_selector(self) -> None:
        if not self._has_selector_controls:
            return
        self.property_combo.blockSignals(True)
        self.property_combo.clear()
        for kind in self._state.available_properties:
            self.property_combo.addItem(self._property_label(kind), userData=kind)
        index = self.property_combo.findData(self._state.property_kind)
        if index >= 0:
            self.property_combo.setCurrentIndex(index)
        self.property_combo.blockSignals(False)

    def _sync_model_selector(self) -> None:
        if not self._has_selector_controls:
            self.model_combo.reset_cleared()
            return
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for index, row in enumerate(self.model._rows):
            label = self._model_label(index)
            self.model_combo.addItem(label, userData=row["model_id"])
        if not self.model._rows:
            self.model_combo.addItem(self._empty_model_placeholder(), userData=None)
        self.model_combo.setEnabled(bool(self.model._rows))
        self.model_combo.setToolTip(self._model_combo_hint())
        self.model_combo.setCurrentIndex(self.model_combo.findData(self._state.current_model_id))
        self.model_combo.blockSignals(False)

    def _sync_baseline_labels(
        self,
        suite_id: int | None,
        baseline: dict | None,
        baseline_note: str,
        tolerance: float | None,
    ) -> None:
        if not self._has_selector_controls:
            return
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
        # Say what "worse" means; otherwise the red cells state a verdict whose
        # threshold the user has to guess.
        self.tolerance_label.setText(
            self.tr("Worse = beyond {percent}% of the baseline, or beyond a metric's own tolerance").format(
                percent=f"{tolerance * 100:.0f}"
            )
            if isinstance(tolerance, (int, float))
            else ""
        )
        self.tolerance_label.setVisible(bool(self.tolerance_label.text()) and baseline is not None)

    def _set_curves_expanded(self, expanded: bool, *, update_detail: bool = False) -> None:
        self._state.set_curves_expanded(expanded)
        if self._has_selector_controls:
            self.curves_button.blockSignals(True)
            self.curves_button.setChecked(self._state.curves_expanded)
            self.curves_button.blockSignals(False)
        self._sync_curve_visibility()
        if update_detail and self._state.curves_expanded:
            self._update_detail()

    def _sync_curve_visibility(self):
        expanded = self._state.curves_expanded
        editing = not self.editor_scroll.isHidden()
        if self._has_selector_controls:
            self.curves_button.setText(self.tr("Hide curves") if expanded else self.tr("Show curves"))
        self.detail.setVisible(expanded and not editing)
        self.curves_placeholder.setVisible(not expanded and not editing)

    def _toggle_curves(self, expanded):
        self._set_curves_expanded(bool(expanded), update_detail=True)

    def _expand_curves(self):
        self._set_curves_expanded(True, update_detail=False)

    # -- data -----------------------------------------------------------------
    def service(self) -> ValidationService:
        if self._service is not None:
            return self._service
        from NepTrainKit.core.validation.library import get_library

        library = get_library()
        cached = getattr(self, "_session_service", None)
        if cached is None or cached.library.root != library.root:
            self._session_service = ValidationService(library=library)
        return self._session_service

    def current_suite_id(self) -> int | None:
        return self._state.suite_id

    def showEvent(self, event):
        super().showEvent(event)
        if self._run_task is None:
            # Navigation reuses the existing view; it is not a data-change event.
            try:
                needs_load = not self._loaded or self._library_root != self.service().library.root
            except Exception:
                needs_load = True  # Let refresh report an unavailable library.
            if needs_load:
                self.refresh()

    def refresh(self, suite_id: int | None = None, model_id: int | None = None, *, expected_hash=None) -> None:
        if self._run_task is not None:
            return
        self._loaded = False
        try:
            service = self.service()
            if self._library_root is not None and self._library_root != service.library.root:
                suite_id, model_id = None, None
                self._draft = None
                self._state.reset_for_library_switch()
                self.detail.reset_series()
                self.suite_combo.blockSignals(True)
                self.suite_combo.clear()
                self.suite_combo.blockSignals(False)
                self.model.set_scorecard(None)
            elif model_id is None:
                current = self.current_model_row()
                model_id = current["model_id"] if current else None
            self._library_root = service.library.root
            if suite_id is None:
                suite_id = self.current_suite_id()
                if suite_id is None:
                    suite_id = Config.getint("validation", CONFIG_SUITE, 0) or None
            suites = service.suites()
            self._unavailable_models = service.snapshot_registered_models()
        except Exception as error:  # noqa: BLE001 - a broken library must not break the page
            MessageManager.send_error_message(
                self.tr("Cannot open the model library: {error}").format(error=error)
            )
            self.suite_combo.blockSignals(True)
            self.suite_combo.clear()
            self.suite_combo.blockSignals(False)
            self._benchmarks = []
            self._state.reset_for_library_switch()
            self._sync_property_selector()
            self._sync_model_selector()
            self.detail.reset_series()
            self.metrics_model.set_groups([], -1, "eos")
            self.model.set_scorecard(None)
            self._on_selection_changed()
            return
        self.suite_combo.blockSignals(True)
        self.suite_combo.clear()
        for suite in suites:
            label = (
                self.tr("{name} · Temporary").format(name=suite["name"].removesuffix(" · Temporary"))
                if suite.get("temporary")
                else suite["name"]
            )
            self.suite_combo.addItem(label, userData=suite["id"])
        ids = [suite["id"] for suite in suites]
        if ids:
            self.suite_combo.setCurrentIndex(ids.index(suite_id) if suite_id in ids else 0)
        self.suite_combo.blockSignals(False)
        self._state.set_suite(self.suite_combo.currentData())
        self._load_scorecard(model_id, expected_hash=expected_hash)
        self._loaded = True

    def _on_suite_changed(self, _index: int) -> None:
        suite_id = self.suite_combo.currentData()
        self._state.set_suite(suite_id)
        if suite_id is not None and suite_id > 0:
            Config.set("validation", CONFIG_SUITE, suite_id)
        self._load_scorecard()

    def _load_scorecard(
        self,
        model_id: int | None = None,
        *,
        comparison_ids=None,
        update_detail=True,
        expected_hash=None,
    ) -> None:
        suite_id = self.current_suite_id()
        service = self.service()
        self._benchmarks = service.suite_sets(suite_id) if suite_id is not None else []
        kinds = list(dict.fromkeys(item["protocol"] for item in self._benchmarks))
        kinds.sort(key=lambda kind: kind != "eos")
        self._state.set_available_properties(kinds)
        self._sync_property_selector()
        requested_id = model_id
        digest = expected_hash or (self._draft.content_hash if self._draft is not None else None)
        card = service.scorecard(suite_id, draft=self._draft, include_model=digest or model_id)
        if digest:
            # Resolve against exactly the rows we will display, after library reads have finished.
            matches = [row for row in card["rows"] if row["content_hash"] == digest and row["model_id"]]
            matched = min(
                matches,
                key=lambda row: (row["model_id"] != model_id, row["temporary"], row["model_id"]),
                default=None,
            )
            if matched:
                if self._draft is not None:
                    self._draft = None
                    card["rows"] = [row for row in card["rows"] if row["model_id"] != 0]
                if expected_hash or model_id in (None, 0):
                    model_id = matched["model_id"]
            elif expected_hash:
                model_id = 0 if self._draft is not None else None
                if model_id is None:
                    MessageManager.send_info_message(self.tr("The opened model is no longer in the library."))
        self.model.set_scorecard(card)
        suite = (card or {}).get("suite") or {}
        baseline = next((row for row in (card or {}).get("rows", []) if row["is_baseline"]), None)
        baseline_id = baseline["model_id"] if baseline is not None else None
        baseline_note = suite.get("baseline_note") or ""
        tolerance = (card or {}).get("tolerance")
        self._sync_baseline_labels(suite_id, baseline, baseline_note, tolerance)
        missing_requested_model = expected_hash is not None and model_id is None
        current_id = None if missing_requested_model else self._scorecard_current_id(model_id, comparison_ids)
        if comparison_ids is None:
            comparison_ids = (
                list(self._state.comparison_model_ids)
                if self._state.displayed_suite_id == suite_id
                else [suite.get("baseline_model_id")]
            )
        if expected_hash and requested_id != model_id:
            comparison_ids = [key for key in comparison_ids if key != requested_id]
        if model_id is not None and current_id is None and baseline and model_id == baseline["model_id"]:
            comparison_ids = [*comparison_ids, model_id]
        available_model_ids = [row["model_id"] for row in self.model._rows]
        model_labels = {
            row["model_id"]: self._model_label(index) for index, row in enumerate(self.model._rows)
        }
        self._state.sync_scorecard_metadata(
            suite_id=suite_id,
            available_model_ids=available_model_ids,
            model_labels=model_labels,
            baseline_model_id=baseline_id,
            baseline_note=baseline_note,
            tolerance=tolerance,
            current_model_id=current_id,
            comparison_model_ids=comparison_ids,
        )
        self._sync_model_selector()
        self._load_groups(update_detail=False)
        self._on_selection_changed(update_detail=update_detail)
        self.scorecardChanged.emit()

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
        if self._run_task is not None:
            MessageManager.send_info_message(
                self.tr("Validation is running; finish or stop it before switching plans or model versions.")
            )
            return
        if self._library_root is not None and self._library_root != self.service().library.root:
            self.refresh()
        if draft is not None:
            digest = draft.content_hash
            if expected_hash and expected_hash != digest:
                raise ValueError("Model draft does not match the opened model hash.")
            expected_hash = digest
            if model_id is None:
                model_id = 0
            if suite_id is None:
                elements = set(parse_model_header(draft.data)[1])
                service = self.service()
                suite_id = next(
                    (
                        suite["id"]
                        for suite in service.suites()
                        if any(set(item["elements"]) <= elements for item in service.suite_sets(suite["id"]))
                    ),
                    None,
                )
        self._draft = draft
        # Explicit viewer/history handoffs request a preview; plain navigation does not.
        self._set_curves_expanded(bool(show_curves), update_detail=False)
        self.refresh(suite_id, model_id, expected_hash=expected_hash)

    # -- selection and details --------------------------------------------------
    def current_model_row(self) -> dict | None:
        index = self.model.row_of_model(self._state.current_model_id)
        return self.model.row(index)

    def _model_label(self, index, *, include_baseline=True):
        row = self.model.row(index)
        label = self.model.model_name(row, include_baseline=include_baseline)
        if (
            sum(
                item["name"] == row["name"] and item.get("project_name") == row.get("project_name")
                for item in self.model._rows
            )
            > 1
        ):
            label += f" · #{row['model_id']}"
        return label

    def _empty_model_placeholder(self) -> str:
        hidden = self._hidden_model_count()
        if hidden:
            return self.tr("No compatible model · {count} hidden").format(count=hidden)
        return (
            self.tr("Select a model version to run")
            if any(b["protocol"] == "diagnostic" for b in self._benchmarks)
            else self.tr("Reference preview only")
        )

    def _model_combo_hint(self) -> str:
        hidden = self._hidden_model_count()
        if hidden:
            elements = self.tr(", ").join("/".join(item["elements"]) for item in self._benchmarks if item["elements"])
            return self.tr(
                "{count} model(s) were left out because their elements do not cover this plan ({elements}). "
                "Switch plan, or validate them against a plan covering their elements."
            ).format(count=hidden, elements=elements)
        if not self.model._rows:
            return self.tr("No model has been captured yet. Open a NEP model to associate it.")
        return self.tr("The model whose metrics this page shows.")

    def _hidden_model_count(self) -> int:
        try:
            service = self.service()
            rows = {row["model_id"] for row in self.model._rows}
            wanted = [set(item["elements"]) for item in self._benchmarks]
            return sum(
                1
                for model in service.models()
                if model["id"] not in rows
                and wanted
                and not any(need <= set(model["elements"] or ()) for need in wanted)
            )
        except Exception:
            return 0  # A count is decoration; never break the page over it.

    def comparison_ids(self) -> list[int]:
        return list(self._state.comparison_model_ids)

    def _update_comparison_ids(self, ids=None):
        ids = self._state.comparison_model_ids if ids is None else ids
        eligible = {row["model_id"] for row in self.model._rows}
        self._state.set_comparison_models(ids, eligible_ids=eligible)

    def set_comparison_ids(self, ids):
        previous = list(self._state.comparison_model_ids)
        self._update_comparison_ids(ids)
        if self._state.comparison_model_ids != previous:
            self._on_selection_changed()

    def remove_comparison(self, model_id):
        self.set_comparison_ids(key for key in self._state.comparison_model_ids if key != model_id)

    def selected_model_ids(self):
        current = self.current_model_row()
        return ([current["model_id"]] if current else []) + list(self._state.comparison_model_ids)

    def comparison_curve_ids(self):
        return self.selected_model_ids()

    def _on_model_changed(self, *_args):
        self._update_comparison_ids()
        self._load_groups(update_detail=False)
        self._on_selection_changed()

    def _sync_selected_groups_state(self) -> None:
        self._state.set_selected_groups(
            self.metrics_model.benchmarks[index.row()]["id"]
            for index in self._group_selection.selectedRows()
            if 0 <= index.row() < len(self.metrics_model.benchmarks)
        )

    def _load_groups(self, *, update_detail=True):
        kind = self._state.property_kind or "eos"
        if self._has_selector_controls:
            self.property_combo.setVisible(self.property_combo.count() > 1)
        selection = self._group_selection
        selected = {self.metrics_model.benchmarks[i.row()]["id"] for i in selection.selectedRows()}
        benchmarks = [item for item in self._benchmarks if item["protocol"] == kind]
        multi_group = kind in ("eos", "diagnostic", "response")
        with QSignalBlocker(selection):
            self.metrics_model.set_groups(
                benchmarks, self.model.row_of_model(self._state.current_model_id), kind
            )
            if multi_group:
                if selected and selected < {b["id"] for b in benchmarks}:
                    for i, benchmark in enumerate(benchmarks):
                        if benchmark["id"] in selected:
                            selection.select(
                                self.metrics_model.index(i, 0),
                                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
                            )
                else:
                    self._select_all_group_rows()
            elif benchmarks:
                self._select_group_row(next((i for i, b in enumerate(benchmarks) if b["id"] in selected), 0))
        self._sync_selected_groups_state()
        self.all_groups_button.setVisible(multi_group)
        self._update_run_scope()
        if update_detail:
            self._update_detail()

    def _on_group_selection_changed(self, *_args):
        self._sync_selected_groups_state()
        self._update_run_scope()
        self._update_detail()

    def _select_group_row(self, row):
        index = self.metrics_model.index(row, 0)
        if index.isValid():
            self._group_selection.select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )

    def _select_all_group_rows(self):
        last_row = self.metrics_model.rowCount() - 1
        if last_row >= 0:
            self._group_selection.select(
                QItemSelection(self.metrics_model.index(0, 0), self.metrics_model.index(last_row, 0)),
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )

    def _select_all_groups(self):
        if self.metrics_model.kind in ("eos", "diagnostic", "response"):
            self._select_all_group_rows()
        self._update_detail()

    def _on_selection_changed(self, *, update_detail=True) -> None:
        row = self.current_model_row()
        has_suite = self.current_suite_id() is not None
        saved = row is not None and not row.get("temporary")
        diagnostic = any(b["protocol"] == "diagnostic" for b in self._benchmarks)
        editing = not self.editor_scroll.isHidden()
        self.edit_diagnostic_action.setEnabled(diagnostic and self._run_task is None and not editing)
        self._sync_save_context()
        self.diagnostic_action.setEnabled(self._run_task is None and not editing)
        self.import_action.setEnabled(self._run_task is None and not editing)
        self.accuracy_action.setEnabled(self.import_action.isEnabled())
        self.import_files_action.setEnabled(self._run_task is None and not editing)
        self.import_folder_action.setEnabled(self._run_task is None and not editing)
        self.import_package_action.setEnabled(self._run_task is None and not editing)
        self.export_package_action.setEnabled(
            has_suite and not diagnostic and bool(self.metrics_model.benchmarks) and self._run_task is None
        )
        self.export_package_action.setToolTip(
            self.tr("Sharing reference-free diagnostics will be supported in a future release; save the plan locally for now.")
            if diagnostic
            else self.export_package_action.text()
        )
        self.save_action.setEnabled(row is not None and self._run_task is None and not editing)
        self.star_action.setEnabled(saved and self._run_task is None and not editing)
        self.star_action.setText(self.tr("Unstar") if row and row["starred"] else self.tr("Star"))
        self.star_action.setToolTip(self.star_action.text())
        self.star_action.setChecked(bool(row and row["starred"]))
        if self._has_selector_controls:
            self.curves_button.setEnabled(bool(self._benchmarks))
            self.baseline_button.setEnabled(saved and has_suite and self._run_task is None)
        self._update_run_scope()
        if update_detail:
            self._update_detail()

    def _focus_plot_group(self, tag):
        self._select_group_row(int(tag[1:]) - 1)

    def _update_detail(self, *, group_rows=None, group_total=None) -> None:
        if not self._state.curves_expanded:
            return  # Do not read result files or instantiate charts for an overview.
        self.detail.baseline_id = self._state.baseline_model_id
        benchmarks = self.metrics_model.benchmarks
        if not benchmarks:
            self.detail.show_runs(None, [])
            return
        selected = (
            group_rows
            if group_rows is not None
            else sorted(index.row() for index in self._group_selection.selectedRows())
        )
        focused = len(selected) < len(benchmarks)
        self.all_groups_button.setEnabled(focused)
        self.all_groups_button.setVisible(focused or self.metrics_model.kind == "eos")
        self.all_groups_button.setText(self.tr("Back to all groups") if focused else self.tr("Show all groups"))
        self.all_groups_button.setIcon(
            FluentIcon.RETURN.colored(palette.PLOT_LOADED_OVERLAY, palette.PLOT_LOADED_OVERLAY)
            if focused
            else None
        )
        rows = []
        for model_id in self.comparison_curve_ids():
            row = self.model.row(self.model.row_of_model(model_id))
            if row and row not in rows:
                rows.append(row)
        groups = [
            (f"G{index + 1}", benchmarks[index], self._curve_entries(benchmarks[index], rows))
            for index in selected
        ]
        if not groups:
            self.detail.show_runs(None, [])
        elif presentation_for(self.metrics_model.kind).draw_groups:
            self.detail.show_groups(groups, total_groups=len(benchmarks) if group_total is None else group_total)
        elif groups:
            self.detail.show_runs(groups[0][1], groups[0][2])
        else:
            self.detail.show_runs(None, [])
        self._state.set_hidden_curves(self.detail._hidden_series)
        accuracy_quantity = getattr(self.detail, "accuracy_quantity", None)
        if accuracy_quantity in ACCURACY_PROPERTIES:
            self._state.set_accuracy_property(accuracy_quantity)

    def _curve_entries(self, benchmark, rows):
        service = self.service()
        entries = []
        for row in rows:
            column = self.model.first_column_of_set(benchmark["id"])
            cell = row["cells"][column - 1] if column > 0 else None
            run = (
                service.latest_run(
                    row["model_id"], benchmark["id"], protocol_version=protocol_for_set(benchmark).version
                )
                if row["model_id"]
                else None
            )
            if not cell or (run is not None and run["id"] != cell["run_id"]):
                run = None
            elif run is not None and cell and run["status"] != cell["status"]:
                run = dict(run, status=cell["status"], error=cell["error"])
            details = {}
            if cell and cell.get("previous_version"):
                details["previous_version"] = cell["previous_version"]
            if run is not None and run["status"] == "succeeded":
                try:
                    result = service.run_details(run)
                    details = dict(result.get("details", {}), warnings=result.get("warnings", []))
                    if uses_accuracy_cards(benchmark):
                        details = service.accuracy_view_data(benchmark, run, details)
                except OSError:
                    pass
            entries.append(
                (
                    row["model_id"],
                    self._model_label(
                        self.model.row_of_model(row["model_id"]),
                        include_baseline=not self.detail._adaptive_layout,
                    ),
                    run,
                    details,
                )
            )
        return entries

    def eventFilter(self, watched, event):
        if (
            watched is getattr(self, "diagnostic_editor", None)
            and event.type() == QEvent.Type.Hide
            and watched.isHidden()
        ):
            self.editor_scroll.hide()
            self._sync_curve_visibility()
            self.controls_panel.setEnabled(True)
            self.controls_panel.show()
            self.run_summary.show()
            self._on_selection_changed()
        return super().eventFilter(watched, event)

    def show_diagnostic_editor(self):
        if self._run_task is not None:
            return
        self.controls_panel.setEnabled(False)
        self.controls_panel.hide()
        self.save_plan_action.setEnabled(False)
        self.edit_diagnostic_action.setEnabled(False)
        self.export_package_action.setEnabled(False)
        self.detail.hide()
        self.curves_placeholder.hide()
        self.editor_scroll.show()
        self.diagnostic_editor.show()
        self._on_selection_changed()
        self.run_summary.hide()
        self.retry_button.hide()

    def _sync_save_context(self, *_args):
        if not hasattr(self, "editor_scroll"):
            return
        editing = not self.editor_scroll.isHidden()
        temporary = self.current_suite_id() is not None and self.current_suite_id() < 0
        ready = self.diagnostic_editor.use_button.isEnabled() if editing else temporary
        self.save_plan_action.setEnabled(ready and self._run_task is None)
        self.save_plan_action.setToolTip(
            self.tr("Save the diagnostic plan currently being edited (structure and parameters)")
            if editing
            else self.tr("Save the temporary diagnostic plan and existing results")
        )
        self.toolbarContextChanged.emit()

    def edit_diagnostic_plan(self):
        from NepTrainKit.core.validation.protocols.diagnostic import experiment

        if self._run_task is not None:
            return
        try:
            selected = [
                self.metrics_model.benchmarks[index.row()]
                for index in self._group_selection.selectedRows()
            ]
            experiments = [
                experiment(self.service().set_frames(item["id"]))
                for item in selected
                if item["protocol"] == "diagnostic"
            ]
            if not experiments:
                raise ValueError("Select or focus a reference-free diagnostic experiment first.")
            self.diagnostic_editor.load_experiments(self.suite_combo.currentText(), experiments)
            self.show_diagnostic_editor()
        except ValueError as exc:
            MessageManager.send_error_message(str(exc))

    def set_diagnostic_seeds(self, seeds):
        self.diagnostic_editor.set_seeds(seeds)

    def _prepare_diagnostic_plan(self, name, experiments, temporary=False):
        try:
            suite = self.service().create_diagnostic_plan(name, experiments, temporary=temporary)
            if not temporary:
                Config.set("validation", CONFIG_SUITE, suite["id"])
            self.diagnostic_editor.hide()
            self._expand_curves()
            self.refresh(suite["id"])
            if not temporary:
                MessageManager.send_success_message(
                    self.tr(
                        "Diagnostic plan saved. It will remain available after restart, and run results are saved automatically."
                    )
                )
        except Exception as exc:
            self.diagnostic_editor.preview.setText(translate_runtime_message(exc))
            MessageManager.send_error_message(str(exc))

    def save_diagnostic_plan(self):
        if not self.editor_scroll.isHidden():
            if self._run_task is None and self.diagnostic_editor.use_button.isEnabled():
                self.diagnostic_editor.prepare()
            return
        if self._run_task is not None or self.current_suite_id() is None or self.current_suite_id() >= 0:
            return
        box = GetStrMessageBox(
            self.window(),
            self.tr("Save as a new diagnostic plan; existing plans and baseline models will not be overwritten."),
        )
        base_name = (
            self.suite_combo.currentText()
            .removesuffix(self.tr("{name} · Temporary").format(name=""))
            .removesuffix(" · Temporary")
        )
        box.lineEdit.setText(base_name)
        if not box.exec():
            return
        try:
            suite = self.service().save_diagnostic_plan(self.current_suite_id(), box.lineEdit.text())
            Config.set("validation", CONFIG_SUITE, suite["id"])
            self.refresh(suite["id"])
            MessageManager.send_success_message(self.tr("Diagnostic plan and existing run results saved."))
        except Exception as exc:
            MessageManager.send_error_message(str(exc))

    # -- actions --------------------------------------------------------------
    def open_sampling(self, set_id):
        from NepTrainKit.core.validation.sampling import magnetic_sampling_payload, sampling_payload
        from NepTrainKit.ui.widgets.reference_response_plot import is_magnetic_eos, magnetic_branches

        service = self._view_service()
        if service is None:
            return None
        try:
            group_id = set_id
            set_id = group_id.partition("/")[0]
            benchmark = service.get_set(set_id)
            if benchmark["protocol"] != "eos" and not is_magnetic_eos(benchmark):
                return None
            row = self.current_model_row()
            model = service.get_model(row["model_id"]) if row and row["model_id"] else None
            run = (
                service.latest_run(model["id"], set_id, protocol_version=protocol_for_set(benchmark).version)
                if model
                else None
            )
            if not run or run["status"] != "succeeded":
                run = None
            frames = service.set_frames(set_id)
            if is_magnetic_eos(benchmark):
                branches = magnetic_branches(benchmark)
                if group_id == set_id:
                    group_id = self.detail.eos_current_id or branches[0][0]
                branch = next((b for b in branches if b[0] == group_id), None)
                if branch is None:
                    raise ValueError(f"Unknown scan branch: {group_id}")
                payload = magnetic_sampling_payload(frames, benchmark, branch, model, run)
            else:
                details = service.run_details(run).get("details", {}) if run else None
                payload = sampling_payload(frames, benchmark, details, model, run)
            self.samplingWorkflowRequested.emit(payload)
            return payload
        except Exception as error:
            MessageManager.send_error_message(str(error))
            return None

    def save_current(self) -> None:
        service = self._view_service()
        row = self.current_model_row()
        if service is None or row is None:
            return
        try:
            if row["model_id"] == 0:
                draft = self._draft
            else:
                model = service.get_model(row["model_id"])
                draft = ModelDraft(service.model_file(model["id"]).read_bytes(), model["source_path"])
            if draft is None:
                return
            saved = save_model_to_project(self.window(), service, draft, name=row["name"])
            if saved is not None:
                self._draft = None
                self.open_scorecard(None, saved["id"])
                MessageManager.send_success_message(self.tr("Saved to project"))
        except Exception as error:
            MessageManager.send_error_message(str(error))

    def _view_service(self):
        service = self.service()
        if self._library_root != service.library.root:
            self.refresh()
            return None
        return service

    def toggle_star(self) -> None:
        service = self._view_service()
        if service is None:
            return
        row = self.current_model_row()
        if row is None:
            return
        starred = not row["starred"]
        try:
            service.star_model(row["model_id"], starred, expected_hash=row["content_hash"])
        except ValueError as error:
            MessageManager.send_error_message(str(error))
            self.refresh()
            return
        row["starred"] = starred
        row_index = self.model.row_of_model(row["model_id"])
        index = self.model.index(row_index, 0)
        self._state.model_labels[row["model_id"]] = self._model_label(row_index)
        self.model.dataChanged.emit(index, index)
        self.star_action.setChecked(starred)
        self.star_action.setText(self.tr("Unstar") if starred else self.tr("Star"))
        self.star_action.setToolTip(self.star_action.text())
        self.scorecardChanged.emit()

    def set_baseline(self) -> None:
        row = self.current_model_row()
        if row is not None:
            self.set_baseline_for_model(row["model_id"])

    def set_baseline_for_model(self, model_id: int) -> None:
        service = self._view_service()
        if service is None:
            return
        suite_id = self.current_suite_id()
        if not model_id or suite_id is None:
            return
        box = GetStrMessageBox(
            self.window(),
            self.tr(
                "Note for the baseline model (optional). This changes the comparison version only; reference datasets and original model files stay unchanged."
            ),
        )
        box.yesButton.setText(self.tr("Set baseline model"))
        if not box.exec():
            return
        current = self.current_model_row()
        keep_id = current["model_id"] if current else model_id
        service.set_baseline(suite_id, model_id, box.lineEdit.text())
        self.refresh(suite_id, keep_id)

    def _confirm_large_copy(self, error: SetTooLargeError) -> bool:
        box = MessageBox(
            self.tr("Large benchmark file"),
            self.tr(
                "The file is {size:.1f} MB, above the {limit:.0f} MB limit. Copy it into the library anyway?"
            ).format(size=error.size / 1e6, limit=error.limit / 1e6),
            self.window(),
        )
        return bool(box.exec())

    def export_validation_package(self):
        from NepTrainKit.core.validation.package import export_package
        from NepTrainKit.ui.widgets.validation_package_dialogs import ExportValidationPackageDialog

        suite_id = self.current_suite_id()
        if suite_id is None:
            return
        try:
            dialog = ExportValidationPackageDialog(
                self.window(), self._view_service(), suite_id, self.selected_model_ids()
            )
            if not dialog.exec():
                return
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.tr("Export validation sharing package…"),
                "validation.ntkpack",
                "NepTrainKit (*.ntkpack)",
            )
            if path:
                if not path.lower().endswith(".ntkpack"):
                    path += ".ntkpack"
                export_package(dialog.preview, path)
                MessageManager.send_info_message(self.tr("Validation sharing package exported."))
        except (ValueError, OSError) as error:
            MessageManager.send_error_message(str(error))

    def import_validation_package(self):
        from NepTrainKit.core.validation.package import import_package
        from NepTrainKit.ui.widgets.validation_package_dialogs import ImportValidationPackageDialog

        try:
            service = self._view_service()
            dialog = ImportValidationPackageDialog(self.window(), service)
            if not dialog.exec():
                return
            suite = import_package(
                service,
                dialog.preview,
                name=dialog.name_edit.text(),
                project_name=dialog.project_combo.text(),
            )
            self.open_scorecard(suite["id"], suite["baseline_model_id"])
            self.scorecardChanged.emit()
            MessageManager.send_info_message(self.tr("Sharing package imported as a new validation suite."))
        except (ValueError, OSError) as error:
            MessageManager.send_error_message(str(error))

    def import_reference_batch(self, *, folder=False):
        from pathlib import Path
        from NepTrainKit.ui.widgets.reference_batch import ReferenceBatchDialog

        if folder:
            directory = QFileDialog.getExistingDirectory(self, self.tr("Select reference dataset folder"))
            paths = (
                sorted(
                    p
                    for p in Path(directory).rglob("*")
                    if p.suffix.lower() in (".xyz", ".extxyz") and p.is_file()
                )
                if directory
                else []
            )
        else:
            paths, _ = QFileDialog.getOpenFileNames(
                self, self.tr("Select reference datasets"), "", "EXTXYZ (*.xyz *.extxyz)"
            )
        if not paths:
            return None
        dialog = ReferenceBatchDialog(
            self, self.service(), paths, suite_name=self.suite_combo.currentText(), group_by_directory=folder
        )
        if not dialog.exec():
            return None
        try:
            try:
                records = dialog.import_into()
            except SetTooLargeError as error:
                if not self._confirm_large_copy(error):
                    return None
                records = dialog.import_into(allow_large=True)
        except (OSError, ValueError, SetRejectedError) as error:
            MessageManager.send_error_message(str(error))
            return None
        suite = next(s for s in self.service().suites() if s["name"] == dialog.suite.text().strip())
        self.refresh(suite["id"])
        return records

    def import_benchmark(self, *, accuracy=False) -> list[dict] | None:
        """Import one or more reference datasets and return their records."""
        service = self.service()
        dialog = BenchmarkImportDialog(
            self.window(),
            [s for s in service.suites() if s["id"] > 0],
            self.suite_combo.currentText() if (self.current_suite_id() or 0) > 0 else "",
        )
        if accuracy:
            dialog.protocol_combo.setCurrentIndex(dialog.protocol_combo.findData("accuracy"))
        if not dialog.exec():
            return None
        try:
            records = dialog.import_into(service, self._confirm_large_copy)
        except (SetRejectedError, ValueError, OSError) as error:
            MessageManager.send_error_message(self.tr("Import failed: {error}").format(error=error))
            return None
        if not records:
            return None
        MessageManager.send_success_message(
            self.tr("Imported {count} reference datasets").format(count=len(records))
        )
        suite_name = dialog.values()["suite"]
        suite = next((item for item in service.suites() if item["name"] == suite_name), None)
        self.refresh(suite["id"] if suite else None)
        self._set_property_kind(records[0]["protocol"])
        return records

    def selected_benchmarks(self):
        scope = self._state.normalized_run_scope
        if scope == "suite":
            return list(self._benchmarks)
        benchmarks = list(self.metrics_model.benchmarks)
        if scope == "selection":
            indexes = {index.row() for index in self._group_selection.selectedRows()}
            return [item for i, item in enumerate(benchmarks) if i in indexes]
        return benchmarks

    def _scope_hint_texts(self, ids, benchmarks, jobs) -> tuple[str, str]:
        text = self.tr("{models} models · {items} items · {runs} validations").format(
            models=len(ids), items=len(benchmarks), runs=len(jobs)
        )
        tooltip = self.tr(
            "Current model plus the ticked comparison models; only element-compatible jobs are created. The scope does not change when curves are hidden."
        )
        return text, tooltip

    def _update_run_scope(self, *_args):
        if not hasattr(self, "metrics_model") or not hasattr(self, "overview_label"):
            return
        benchmarks = self.selected_benchmarks()
        ids = self.selected_model_ids()
        all_jobs = self.run_jobs()
        jobs = [job for job in all_jobs if job[0] in ids]
        self._scope_hint_text, self._scope_hint_tooltip = self._scope_hint_texts(ids, benchmarks, jobs)
        if self._has_selector_controls:
            self.scope_hint.setText(self._scope_hint_text)
            self.scope_hint.setToolTip(self._scope_hint_tooltip)
        idle = self._run_task is None
        self.run_selected_button.setEnabled(bool(jobs) if idle else True)
        self.run_current_action.setEnabled(
            idle and any(job[0] == self._state.current_model_id for job in all_jobs)
        )
        self.run_all_action.setEnabled(idle and bool(all_jobs))
        self.recalculate_action.setEnabled(idle and bool(jobs))
        accuracy_ids = {item["id"] for item in benchmarks if item["protocol"] == "efv"}
        self.output_cache_action.setEnabled(idle and any(set_id in accuracy_ids for _, set_id in jobs))
        self.run_all_action.setText(
            self.tr("Validate every compatible model in the library ({runs} runs, other projects included)").format(
                runs=len(all_jobs)
            )
        )
        self.refresh_button.setEnabled(idle)
        if self._has_selector_controls:
            self.scope_combo.setEnabled(idle)
            self.model_combo.setEnabled(idle and bool(self.model._rows))
            self.property_combo.setEnabled(idle)
        self.retry_button.setVisible(
            idle
            and bool(self._failed_jobs)
            and self._failed_context == (self._library_root, self.current_suite_id())
            and self.editor_scroll.isHidden()
        )
        counts = dict(succeeded=0, failed=0, unsupported=0, missing=0)
        allowed = set(jobs)
        seen = set()
        for row in self.model._rows:
            for col, cell in zip(self.model._columns, row["cells"]):
                key = (row["model_id"], col["set_id"])
                if key in allowed and key not in seen:
                    seen.add(key)
                    status = cell["status"]
                    counts[status if status in counts else "missing"] += 1
        self.overview_label.setText(
            self.tr(
                "Selected scope · {jobs} validations\nDone {done}    Pending {pending}    Failed {failed}    Unsupported {unsupported}"
            ).format(
                jobs=len(jobs),
                done=counts["succeeded"],
                pending=counts["missing"],
                failed=counts["failed"],
                unsupported=counts["unsupported"],
            )
            if self._benchmarks
            else self.tr("Open the menu above to start a diagnostic plan, or to import reference data.")
        )

    def run_jobs(self, model_id=None, *, model_ids=None, benchmarks=None):
        """One explicit experiment scope, shared by every model-selection action."""
        if self.current_suite_id() is None:
            return []
        if model_ids is None and model_id is not None:
            model_ids = [model_id]
        rows = self.service().models()
        if self._draft is not None:
            rows.append({"id": 0, "elements": parse_model_header(self._draft.data)[1]})
        if benchmarks is None:
            benchmarks = self.selected_benchmarks()
        return [
            (model["id"], benchmark["id"])
            for model in rows
            if model_ids is None or model["id"] in model_ids
            for benchmark in benchmarks
            if set(benchmark["elements"]) <= set(model["elements"] or ())
        ]

    def _on_run_clicked(self):
        if self._run_task is not None:
            self._run_task.stop_work()
            self.run_selected_button.setText(self.tr("Stopping…"))
            self.run_selected_button.setEnabled(False)
            return
        self.run_selected()

    def run_all(self):
        return self._run_validation()

    def run_current(self):
        row = self.current_model_row()
        return self._run_validation([row["model_id"]]) if row else None

    def run_selected(self):
        return self._run_validation(self.selected_model_ids())

    def retry_failed(self):
        if self._failed_context == (self._library_root, self.current_suite_id()):
            return self._run_validation(jobs=list(self._failed_jobs), expected_hashes=self._run_hashes)

    def running_model_ids(self, library_root):
        """Versions used by the current batch, scoped to its library."""
        if self._run_task is None or self._library_root != library_root:
            return frozenset()
        return frozenset(model_id for model_id, _ in self._run_names)

    def import_output_cache(self):
        """Import verified outputs for the selected models and accuracy datasets."""
        accuracy_ids = {item["id"] for item in self.selected_benchmarks() if item["protocol"] == "efv"}
        jobs = [job for job in self.run_jobs(model_ids=self.selected_model_ids()) if job[1] in accuracy_ids]
        if not jobs:
            return None
        folder = QFileDialog.getExistingDirectory(self, self.tr("Select official .out cache folder"))
        if folder:
            return self._run_validation(jobs=jobs, cache_directory=folder)
        return None

    def _run_validation(self, model_ids=None, *, jobs=None, force=False, cache_directory=None, expected_hashes=None):
        if self._run_task is not None or self.current_suite_id() is None:
            return None
        service = self._view_service()
        if service is None:
            return None
        # Freeze the visible scope before capture/refresh can change selections.
        jobs = list(jobs if jobs is not None else self.run_jobs(model_ids=model_ids))
        if not jobs:
            MessageManager.send_info_message(
                self.tr("Nothing in this scope can run. Pick a model version and an experiment with compatible elements.")
            )
            return None
        if self._draft is not None and any(model_id == 0 for model_id, _ in jobs):
            try:
                record = service.capture_model(self._draft, temporary=True)
            except Exception as error:
                MessageManager.send_error_message(str(error))
                return None
            self._draft = None
            jobs = [(record["id"] if model_id == 0 else model_id, set_id) for model_id, set_id in jobs]
            primary = self._state.current_model_id
            comparisons = [record["id"] if key == 0 else key for key in self._state.comparison_model_ids]
            self._load_scorecard(record["id"] if primary == 0 else primary, comparison_ids=comparisons)
        models = {row["id"]: row for row in service.models()}
        if expected_hashes is None:
            expected_hashes = {row["model_id"]: row["content_hash"] for row in self.model._rows}
        self._run_hashes = {
            key: expected_hashes.get(key) or models.get(key, {}).get("content_hash")
            for key, _ in jobs
        }
        self._run_records = []
        self._run_names = {
            job: f"{models.get(job[0], {}).get('name', job[0])} · {service.get_set(job[1])['name']}" for job in jobs
        }
        self._failed_jobs = []
        self._failed_context = (self._library_root, self.current_suite_id())
        self._run_total = len(jobs)
        self._run_label = self.tr("{suite} · {models} models × {experiments} experiments").format(
            suite=self.suite_combo.currentText(),
            models=len({m for m, _ in jobs}),
            experiments=len({s for _, s in jobs}),
        )

        def evaluate_all():
            options = {}
            if force:
                options["force"] = True
            if cache_directory is not None:
                options["cache_directory"] = cache_directory
            for model_id, set_id in jobs:
                if task.isInterruptionRequested():
                    break
                try:
                    digest = self._run_hashes[model_id]
                    if not digest:
                        raise ModelRemovedDuringValidation()
                    run = service.evaluate(model_id, set_id, expected_model_hash=digest, **options)
                except ModelRemovedDuringValidation as error:
                    run = {"status": "failed", "error": str(error), "retryable": False}
                self._run_records.append(((model_id, set_id), run))
                yield run

        # Completion of a worker is not a successful scientific evaluation.
        task = BackgroundTask(self, show_tip=False, title=self.tr("Running validation"))
        task.progressSignal.connect(self._on_run_progress)
        task.finished.connect(self._on_run_finished)
        self._run_task = task
        self._on_selection_changed(update_detail=False)
        self.diagnostic_editor.setEnabled(False)
        self.suite_combo.setEnabled(False)
        self.run_selected_button.setText(self.tr("Stop validation"))
        self.run_selected_button.setIcon(FluentIcon.PAUSE)
        self.run_selected_button.dropButton.setEnabled(False)
        self.run_summary.setText(
            self.tr("Validating · {label} · 0 / {total}").format(label=self._run_label, total=len(jobs))
        )
        task.start_work(evaluate_all)
        return task

    def _on_run_progress(self, index):
        self.run_summary.setText(
            self.tr("Validating · {label} · {done} / {total}").format(
                label=self._run_label, done=index + 1, total=self._run_total
            )
        )

    def _on_run_finished(self):
        task, self._run_task = self._run_task, None
        if getattr(getattr(self.window(), "_thread_shutdown", None), "closing", False):
            if task is not None:
                task.deleteLater()
            return
        counts = {
            status: sum(run["status"] == status for _, run in self._run_records)
            for status in ("succeeded", "failed", "unsupported")
        }
        self._failed_jobs = [
            job for job, run in self._run_records if run["status"] == "failed" and run.get("retryable", True)
        ]
        heading = self.tr("Stopped") if task and task.outcome == "canceled" else self.tr("Finished")
        summary = self.tr(
            "{heading} · {label} · Completed {done}/{total} · "
            "Succeeded {succeeded} / Failed {failed} / Unsupported {unsupported}"
        ).format(
            heading=heading,
            label=self._run_label,
            done=len(self._run_records),
            total=self._run_total,
            succeeded=counts["succeeded"],
            failed=counts["failed"],
            unsupported=counts["unsupported"],
        )
        errors = [
            f"{self._run_names[job]}: {translate_runtime_message(run['error'])}"
            for job, run in self._run_records
            if run["status"] != "succeeded"
        ]
        if task and task.outcome == "failed":
            errors.append(task.error_message)
        if errors:
            self.run_summary.setText(f"{summary}\n{errors[0]}")
        else:
            self.run_summary.setText(
                self.tr("{summary} · Succeeded does not mean diagnostic passed").format(summary=summary)
            )
        self.run_summary.setToolTip("\n".join(errors))
        self.diagnostic_editor.setEnabled(True)
        self.suite_combo.setEnabled(True)
        self.run_selected_button.setText(self.tr("Validate selected models"))
        self.run_selected_button.setIcon(FluentIcon.PLAY)
        self.run_selected_button.dropButton.setEnabled(True)
        current = self.current_model_row()
        self._expand_curves()
        self.refresh(model_id=current["model_id"] if current else None)
        if task is not None:
            task.deleteLater()


__all__ = [
    "CONFIG_SUITE",
    "GroupMetricsTableModel",
    "ModelLibraryWidget",
    "RunDetailPanel",
    "SERIES_COLORS",
    "ScorecardTableModel",
    "VERDICT_COLORS",
    "format_metric",
    "summarize_model_status",
]
