"""Shared non-layout orchestration controller for validation workbenches.

Both :class:`~NepTrainKit.ui.views.model_library.ModelLibraryWidget` and
:class:`~NepTrainKit.ui.views.validation_workspace.ValidationWorkspace`
compose :class:`ValidationController` instead of sharing behaviour through
widget inheritance.

Every user-facing string in this module explicitly resolves through the
``"ModelLibraryWidget"`` Qt translation context via :func:`_tr` so catalog
extraction (``tools/update_translations.py``) and translation audits
(``tools/audit_translations.py``) remain exact.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
import time
from typing import Any

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QSignalBlocker,
    Qt,
    QTimer,
)
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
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
    TransparentPushButton,
    TransparentToolButton,
)

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.validation import SetRejectedError, SetTooLargeError, ValidationService
from NepTrainKit.core.validation.accuracy import compare_frame_errors
from NepTrainKit.core.validation.protocols import protocol_for_set
from NepTrainKit.core.validation.scorecard import DEFAULT_TOLERANCE, compare as compare_scorecard_metric
from NepTrainKit.core.validation.service import (
    ModelDraft,
    ModelRemovedDuringValidation,
    parse_model_header,
)
from NepTrainKit.ui.dialogs import defer_if_popup_active, run_native_file_dialog
from NepTrainKit.ui.messages import translate_runtime_message
from NepTrainKit.ui.threads import BackgroundTask
from NepTrainKit.ui.views.validation_detail_panel import (
    GroupMetricsTableModel,
    RunDetailPanel,
    ScorecardTableModel,
)
from NepTrainKit.ui.views.validation_state import ACCURACY_PROPERTIES, ValidationWorkspaceState
from NepTrainKit.ui.widgets import GetStrMessageBox
from NepTrainKit.ui.widgets.validation_dialogs import BenchmarkImportDialog, save_model_to_project
from NepTrainKit.ui.widgets.validation_presentation import presentation_for, uses_accuracy_cards

CONFIG_SUITE = "suite"


def _tr(text: str) -> str:
    return QCoreApplication.translate("ModelLibraryWidget", text)


def _message_manager():
    """Return ``MessageManager`` while respecting legacy test patches on ``model_library``."""
    module = sys.modules.get("NepTrainKit.ui.views.model_library")
    if module is not None:
        candidate = getattr(module, "MessageManager", None)
        if candidate is not None and candidate is not MessageManager:
            return candidate
    return MessageManager


class ValidationController:
    """Shared business orchestration for validation workbench views.

    Holds library/service access, suite and scorecard loading, background
    validation execution and cancellation, result-cache refreshes, model
    capture/save/star/baseline flows, benchmark/reference/package imports and
    exports, and diagnostic-plan lifecycle coordination.
    """

    def __init__(
        self,
        host: QWidget,
        state: ValidationWorkspaceState,
        service: ValidationService | None = None,
    ) -> None:
        self.host: Any = host
        self.state = state
        host._service = service
        host._session_service = None
        host._run_task = None
        host._run_total = 0
        host._run_records = []
        host._run_names = {}
        host._run_hashes = {}
        host._run_label = ""
        host._failed_jobs = []
        host._failed_context = None
        host._library_root = None
        host._loaded = False
        host._draft = None
        host._unavailable_models = {}
        host._benchmarks = []
        host._scope_hint_text = ""
        host._scope_hint_tooltip = ""
        self._progress_applied_count: int = 0
        self._pending_progress_sets: set[str] = set()
        self._last_progress_flush_at: float = 0.0
        self._progress_flush_timer = QTimer(host)
        self._progress_flush_timer.setSingleShot(True)
        self._progress_flush_timer.setInterval(150)
        self._progress_flush_timer.timeout.connect(self._flush_run_progress)

    # -- shared non-layout actions & models -----------------------------------

    def init_shared_actions(self) -> None:
        """Create shared workbench actions and controls owned by ``self.host``."""
        host = self.host
        host.suite_combo = ComboBox(host)
        host.suite_combo.setMinimumWidth(150)
        host.suite_combo.currentIndexChanged.connect(self.on_suite_changed)

        host.refresh_button = TransparentToolButton(
            FluentIcon.SYNC.colored(palette.ACCENT, palette.ACCENT), host
        )
        host.refresh_button.setToolTip(_tr("Refresh"))
        host.refresh_button.setAccessibleName(_tr("Refresh"))
        host.refresh_button.clicked.connect(lambda: host.refresh())

        host.diagnostic_action = Action(
            FluentIcon.ADD.icon(color=palette.ACCENT),
            _tr("New reference-free diagnostic…"),
            host,
        )
        host.edit_diagnostic_action = Action(
            FluentIcon.EDIT.icon(color=palette.ACCENT),
            _tr("Edit copy of selected diagnostic…"),
            host,
        )
        host.edit_diagnostic_action.triggered.connect(lambda: host.edit_diagnostic_plan())
        host.save_plan_action = Action(
            FluentIcon.SAVE.icon(color=palette.ACCENT),
            _tr("Save diagnostic plan…"),
            host,
        )
        host.diagnostic_action.triggered.connect(lambda: host.show_diagnostic_editor())
        host.save_plan_action.triggered.connect(lambda: host.save_diagnostic_plan())

        host.import_action = Action(
            QIcon(":/images/src/images/open.svg"), _tr("Import reference dataset"), host
        )
        host.import_action.setToolTip(_tr("Import reference dataset"))
        host.accuracy_action = Action(FluentIcon.ADD, _tr("Compare labelled E/F/V/MF errors"), host)
        host.accuracy_action.triggered.connect(lambda: host.import_benchmark(accuracy=True))
        host.import_files_action = Action(
            FluentIcon.FOLDER, _tr("Import multiple reference files…"), host
        )
        host.import_folder_action = Action(
            FluentIcon.FOLDER, _tr("Import reference folder…"), host
        )
        host.import_files_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: host.import_reference_batch()
            )
        )
        host.import_folder_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: host.import_reference_batch(folder=True)
            )
        )
        host.import_package_action = Action(
            FluentIcon.DOWNLOAD.icon(color=palette.ACCENT),
            _tr("Import validation sharing package…"),
            host,
        )
        host.export_package_action = Action(
            FluentIcon.SHARE.icon(color=palette.ACCENT),
            _tr("Export validation sharing package…"),
            host,
        )
        host.import_package_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: host.import_validation_package()
            )
        )
        host.export_package_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: host.export_validation_package()
            )
        )

        host.star_action = Action(
            FluentIcon.HEART.icon(color=palette.PLOT_SELECTED), _tr("Star"), host
        )
        host.star_action.setCheckable(True)
        host.save_action = Action(
            QIcon(":/images/src/images/save.svg"), _tr("Save model version to project…"), host
        )
        host.save_action.setToolTip(
            _tr("Saves the model version to the project; the diagnostic plan is not saved")
        )

        host.run_selected_button = PrimarySplitPushButton(
            FluentIcon.PLAY, _tr("Validate selected models"), host
        )
        host.run_selected_button.setToolTip(
            _tr("Runs the current model and the ticked comparison models; hiding a curve does not untick it.")
        )
        host.run_selected_button.clicked.connect(lambda: host._on_run_clicked())
        host.run_menu = QMenu(host)
        host.run_current_action = Action(FluentIcon.PLAY, _tr("Validate current model only"), host)
        host.run_all_action = Action(
            FluentIcon.PLAY, _tr("Validate all compatible models in library (all projects)"), host
        )
        host.run_current_action.triggered.connect(lambda: host.run_current())
        host.run_all_action.triggered.connect(lambda: host.run_all())
        host.run_menu.addAction(host.run_current_action)
        host.run_menu.addSeparator()
        host.run_menu.addAction(host.run_all_action)
        host.recalculate_action = Action(FluentIcon.SYNC, _tr("Recalculate selected models"), host)
        host.recalculate_action.triggered.connect(
            lambda: host._run_validation(host.selected_model_ids(), force=True)
        )
        host.output_cache_action = Action(
            FluentIcon.FOLDER, _tr("Import .out cache for accuracy datasets…"), host
        )
        host.output_cache_action.setToolTip(
            _tr(
                "Only verified outputs are reused. Missing or mismatched provenance triggers a fresh evaluation; "
                "source files are kept."
            )
        )
        host.output_cache_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: host.import_output_cache()
            )
        )
        host.run_menu.addSeparator()
        host.run_menu.addAction(host.recalculate_action)
        host.run_menu.addAction(host.output_cache_action)
        host.run_selected_button.setFlyout(host.run_menu)
        host.import_action.triggered.connect(lambda: host.import_benchmark())
        host.star_action.triggered.connect(lambda: host.toggle_star())
        host.save_action.triggered.connect(lambda: host.save_current())

    def init_shared_models_and_result_widgets(self) -> None:
        """Create shared table models, ``RunDetailPanel``, diagnostic editor, and status widgets."""
        host = self.host
        host.model = ScorecardTableModel(host)
        host.metrics_model = GroupMetricsTableModel(host.model, host)
        host._group_selection = QItemSelectionModel(host.metrics_model, host)
        host._group_selection.selectionChanged.connect(self.on_group_selection_changed)

        host.detail = RunDetailPanel(host)
        host.detail.load_scan_energies = lambda item, run: host.service().absolute_scan_energies(
            item, run
        )
        host.detail.comparisonRemoved.connect(host.remove_comparison)
        host.detail.baselineRequested.connect(host.set_baseline_for_model)
        host.detail.allGroupsRequested.connect(host._select_all_groups)
        host.detail.groupFocused.connect(host._focus_plot_group)
        host.detail.samplingRequested.connect(host.open_sampling)
        host.detail.inspectFramesRequested.connect(self.inspect_frames)
        host.detail.sendFramesToMakeDatasetRequested.connect(self.send_frames_to_make_dataset)
        host.detail.seriesVisibilityChanged.connect(self.on_detail_series_visibility_changed)
        if hasattr(host.detail, "accuracy_picker"):
            host.detail.accuracy_picker.currentItemChanged.connect(
                self.on_accuracy_property_changed
            )

        host.run_summary = CaptionLabel(host)
        host.run_summary.setWordWrap(True)
        host.run_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        host.retry_button = TransparentPushButton(FluentIcon.SYNC, _tr("Retry failed"), host)
        host.retry_button.clicked.connect(lambda: host.retry_failed())
        host.retry_button.hide()

        host.result_panel = QFrame(host)
        result_layout = QVBoxLayout(host.result_panel)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(0)

        from NepTrainKit.ui.widgets.diagnostic_editor import DiagnosticEditor

        host.diagnostic_editor = DiagnosticEditor(host)
        host.diagnostic_editor.prepared.connect(host._prepare_diagnostic_plan)
        host.diagnostic_editor.readinessChanged.connect(self.sync_save_context)
        host.editor_scroll = QScrollArea(host)
        host.editor_scroll.setWidgetResizable(True)
        host.editor_scroll.setFrameShape(QFrame.Shape.NoFrame)
        host.editor_scroll.setWidget(host.diagnostic_editor)
        host.editor_scroll.hide()
        host.diagnostic_editor.hide()
        host.diagnostic_editor.installEventFilter(host)
        result_layout.addWidget(host.editor_scroll, 1)
        result_layout.addWidget(host.detail, 1)

        host.curves_placeholder = QWidget(host)
        placeholder = QVBoxLayout(host.curves_placeholder)
        placeholder.addStretch()
        host.overview_label = BodyLabel(
            _tr("Select a plan and model version"), host.curves_placeholder
        )
        host.overview_label.setWordWrap(True)
        host.overview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder.addWidget(host.overview_label)
        hint = CaptionLabel(
            _tr(
                'Select a plan and model version, then click "Show curves" to load existing results; validation runs must be started manually.'
            ),
            host.curves_placeholder,
        )
        hint.setWordWrap(True)
        host.curves_hint = hint
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder.addWidget(hint)
        placeholder.addStretch()
        result_layout.addWidget(host.curves_placeholder, 1)

    # -- selector / metadata helpers ------------------------------------------

    def scope_selector_items(self) -> list[tuple[str, str]]:
        return [
            (_tr("Current property · All groups"), "property"),
            (_tr("Current property · Selected groups"), "selection"),
            (_tr("Entire plan · All properties"), "suite"),
        ]

    def property_label(self, kind: str) -> str:
        return {
            "eos": "EOS",
            "diagnostic": _tr("Reference-free diagnostic"),
            "response": _tr("Reference response analysis"),
        }.get(kind, _tr("Energy / force / virial"))

    def property_selector_items(self) -> list[tuple[str, str]]:
        return [(self.property_label(kind), kind) for kind in self.state.available_properties]

    def model_selector_items(self) -> list[tuple[str, int | None]]:
        rows = self.host.model._rows
        if not rows:
            return [(self.empty_model_placeholder(), None)]
        return [(self.model_label(index), row["model_id"]) for index, row in enumerate(rows)]

    def on_detail_series_visibility_changed(self, key: int | None, visible: bool) -> None:
        self.state.set_curve_visible(key, bool(visible))

    def on_accuracy_property_changed(self, key: str) -> None:
        if key in ACCURACY_PROPERTIES:
            self.state.set_accuracy_property(key)

    def sync_curve_visibility(self) -> None:
        expanded = self.state.curves_expanded
        editing = not self.host.editor_scroll.isHidden()
        self.host.detail.setVisible(expanded and not editing)
        self.host.curves_placeholder.setVisible(not expanded and not editing)

    # -- service & library access ---------------------------------------------

    def service(self) -> ValidationService:
        if self.host._service is not None:
            return self.host._service
        from NepTrainKit.core.types import get_configured_nep_backend
        from NepTrainKit.core.validation.library import get_library

        library = get_library()
        configured_backend = get_configured_nep_backend().value
        cached = getattr(self.host, "_session_service", None)
        if cached is None or cached.library.root != library.root:
            self.host._session_service = ValidationService(
                library=library,
                backend=configured_backend,
            )
        elif self.host._run_task is None:
            cached.backend = configured_backend
        return self.host._session_service

    def view_service(self) -> ValidationService | None:
        service = self.host.service()
        if self.host._library_root != service.library.root:
            self.host.refresh()
            return None
        return service

    def on_show(self) -> None:
        """Load the workbench on first show or after switching model libraries."""
        if self.host._run_task is None:
            try:
                needs_load = (
                    not self.host._loaded
                    or self.host._library_root != self.host.service().library.root
                )
            except Exception:
                needs_load = True  # Let refresh report an unavailable library.
            if needs_load:
                self.host.refresh()

    # -- suite & scorecard loading --------------------------------------------

    def refresh(
        self,
        suite_id: int | None = None,
        model_id: int | None = None,
        *,
        expected_hash: str | None = None,
    ) -> None:
        host = self.host
        if host._run_task is not None:
            return
        host._loaded = False
        try:
            service = host.service()
            if host._library_root is not None and host._library_root != service.library.root:
                suite_id, model_id = None, None
                host._draft = None
                self.state.reset_for_library_switch()
                host.detail.reset_series()
                host.suite_combo.blockSignals(True)
                host.suite_combo.clear()
                host.suite_combo.blockSignals(False)
                host.model.set_scorecard(None)
            elif model_id is None:
                current = host.current_model_row()
                model_id = current["model_id"] if current else None
            host._library_root = service.library.root
            if suite_id is None:
                suite_id = host.current_suite_id()
                if suite_id is None:
                    suite_id = Config.getint("validation", CONFIG_SUITE, 0) or None
            suites = service.suites()
            host._unavailable_models = service.snapshot_registered_models()
        except Exception as error:  # noqa: BLE001 - a broken library must not break the page
            _message_manager().send_error_message(
                _tr("Cannot open the model library: {error}").format(error=error)
            )
            host.suite_combo.blockSignals(True)
            host.suite_combo.clear()
            host.suite_combo.blockSignals(False)
            host._benchmarks = []
            self.state.reset_for_library_switch()
            host._sync_property_selector()
            host._sync_model_selector()
            host.detail.reset_series()
            host.metrics_model.set_groups([], -1, "eos")
            host.model.set_scorecard(None)
            host._on_selection_changed()
            return
        host.suite_combo.blockSignals(True)
        host.suite_combo.clear()
        for suite in suites:
            label = (
                _tr("{name} · Temporary").format(name=suite["name"].removesuffix(" · Temporary"))
                if suite.get("temporary")
                else suite["name"]
            )
            host.suite_combo.addItem(label, userData=suite["id"])
        ids = [suite["id"] for suite in suites]
        if ids:
            host.suite_combo.setCurrentIndex(ids.index(suite_id) if suite_id in ids else 0)
        host.suite_combo.blockSignals(False)
        self.state.set_suite(host.suite_combo.currentData())
        host._load_scorecard(model_id, expected_hash=expected_hash)
        host._loaded = True

    def on_suite_changed(self, _index: int) -> None:
        suite_id = self.host.suite_combo.currentData()
        self.state.set_suite(suite_id)
        if suite_id is not None and suite_id > 0:
            Config.set("validation", CONFIG_SUITE, suite_id)
        self.host._load_scorecard()

    def load_scorecard(
        self,
        model_id: int | None = None,
        *,
        comparison_ids=None,
        update_detail: bool = True,
        expected_hash: str | None = None,
    ) -> None:
        host = self.host
        suite_id = host.current_suite_id()
        service = host.service()
        host._benchmarks = service.suite_sets(suite_id) if suite_id is not None else []
        kinds = list(dict.fromkeys(item["protocol"] for item in host._benchmarks))
        kinds.sort(key=lambda kind: kind != "eos")
        self.state.set_available_properties(kinds)
        host._sync_property_selector()
        requested_id = model_id
        digest = expected_hash or (host._draft.content_hash if host._draft is not None else None)
        card = service.scorecard(suite_id, draft=host._draft, include_model=digest or model_id)
        if digest:
            # Resolve against exactly the rows we will display, after library reads have finished.
            matches = [
                row for row in card["rows"] if row["content_hash"] == digest and row["model_id"]
            ]
            matched = min(
                matches,
                key=lambda row: (row["model_id"] != model_id, row["temporary"], row["model_id"]),
                default=None,
            )
            if matched:
                if host._draft is not None:
                    host._draft = None
                    card["rows"] = [row for row in card["rows"] if row["model_id"] != 0]
                if expected_hash or model_id in (None, 0):
                    model_id = matched["model_id"]
            elif expected_hash:
                model_id = 0 if host._draft is not None else None
                if model_id is None:
                    _message_manager().send_info_message(
                        _tr("The opened model is no longer in the library.")
                    )
        host.model.set_scorecard(card)
        suite = (card or {}).get("suite") or {}
        baseline = next((row for row in (card or {}).get("rows", []) if row["is_baseline"]), None)
        baseline_id = baseline["model_id"] if baseline is not None else None
        baseline_note = suite.get("baseline_note") or ""
        tolerance = (card or {}).get("tolerance")
        host._sync_baseline_labels(suite_id, baseline, baseline_note, tolerance)
        missing_requested_model = expected_hash is not None and model_id is None
        current_id = (
            None
            if missing_requested_model
            else host._scorecard_current_id(model_id, comparison_ids)
        )
        if comparison_ids is None:
            comparison_ids = (
                list(self.state.comparison_model_ids)
                if self.state.displayed_suite_id == suite_id
                else [suite.get("baseline_model_id")]
            )
        if expected_hash and requested_id != model_id:
            comparison_ids = [key for key in comparison_ids if key != requested_id]
        if (
            model_id is not None
            and current_id is None
            and baseline
            and model_id == baseline["model_id"]
        ):
            comparison_ids = [*comparison_ids, model_id]
        available_model_ids = [row["model_id"] for row in host.model._rows]
        model_labels = {
            row["model_id"]: self.model_label(index) for index, row in enumerate(host.model._rows)
        }
        self.state.sync_scorecard_metadata(
            suite_id=suite_id,
            available_model_ids=available_model_ids,
            model_labels=model_labels,
            baseline_model_id=baseline_id,
            baseline_note=baseline_note,
            tolerance=tolerance,
            current_model_id=current_id,
            comparison_model_ids=comparison_ids,
        )
        host._sync_model_selector()
        host._load_groups(update_detail=False)
        host._on_selection_changed(update_detail=update_detail)
        host.scorecardChanged.emit()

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
        host = self.host
        if host._run_task is not None:
            _message_manager().send_info_message(
                _tr("Validation is running; finish or stop it before switching plans or model versions.")
            )
            return
        if host._library_root is not None and host._library_root != host.service().library.root:
            host.refresh()
        if draft is not None:
            digest = draft.content_hash
            if expected_hash and expected_hash != digest:
                raise ValueError("Model draft does not match the opened model hash.")
            expected_hash = digest
            if model_id is None:
                model_id = 0
            if suite_id is None:
                elements = set(parse_model_header(draft.data)[1])
                service = host.service()
                suite_id = next(
                    (
                        suite["id"]
                        for suite in service.suites()
                        if any(
                            set(item["elements"]) <= elements
                            for item in service.suite_sets(suite["id"])
                        )
                    ),
                    None,
                )
        host._draft = draft
        # Explicit viewer/history handoffs request a preview; plain navigation does not.
        host._set_curves_expanded(bool(show_curves), update_detail=False)
        host.refresh(suite_id, model_id, expected_hash=expected_hash)

    # -- selection & details --------------------------------------------------

    def current_model_row(self) -> dict | None:
        index = self.host.model.row_of_model(self.state.current_model_id)
        return self.host.model.row(index)

    def model_label(self, index: int, *, include_baseline: bool = True) -> str:
        row = self.host.model.row(index)
        label = self.host.model.model_name(row, include_baseline=include_baseline)
        if (
            sum(
                item["name"] == row["name"] and item.get("project_name") == row.get("project_name")
                for item in self.host.model._rows
            )
            > 1
        ):
            label += f" · #{row['model_id']}"
        return label

    def empty_model_placeholder(self) -> str:
        hidden = self.hidden_model_count()
        if hidden:
            return _tr("No compatible model · {count} hidden").format(count=hidden)
        return (
            _tr("Select a model version to run")
            if any(b["protocol"] == "diagnostic" for b in self.host._benchmarks)
            else _tr("Reference preview only")
        )

    def model_combo_hint(self) -> str:
        hidden = self.hidden_model_count()
        if hidden:
            elements = _tr(", ").join(
                "/".join(item["elements"]) for item in self.host._benchmarks if item["elements"]
            )
            return _tr(
                "{count} model(s) were left out because their elements do not cover this plan ({elements}). "
                "Switch plan, or validate them against a plan covering their elements."
            ).format(count=hidden, elements=elements)
        if not self.host.model._rows:
            return _tr("No model has been captured yet. Open a NEP model to associate it.")
        return _tr("The model whose metrics this page shows.")

    def hidden_model_count(self) -> int:
        try:
            service = self.host.service()
            rows = {row["model_id"] for row in self.host.model._rows}
            wanted = [set(item["elements"]) for item in self.host._benchmarks]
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
        return list(self.state.comparison_model_ids)

    def update_comparison_ids(self, ids=None) -> None:
        ids = self.state.comparison_model_ids if ids is None else ids
        eligible = {row["model_id"] for row in self.host.model._rows}
        self.state.set_comparison_models(ids, eligible_ids=eligible)

    def set_comparison_ids(self, ids) -> None:
        previous = list(self.state.comparison_model_ids)
        self.update_comparison_ids(ids)
        if self.state.comparison_model_ids != previous:
            self.host._on_selection_changed()

    def remove_comparison(self, model_id: int) -> None:
        self.set_comparison_ids(key for key in self.state.comparison_model_ids if key != model_id)

    def selected_model_ids(self) -> list[int]:
        current = self.host.current_model_row()
        return ([current["model_id"]] if current else []) + list(self.state.comparison_model_ids)

    def on_model_changed(self) -> None:
        self.update_comparison_ids()
        self.host._load_groups(update_detail=False)
        self.host._on_selection_changed()

    def sync_selected_groups_state(self) -> None:
        self.state.set_selected_groups(
            self.host.metrics_model.benchmarks[index.row()]["id"]
            for index in self.host._group_selection.selectedRows()
            if 0 <= index.row() < len(self.host.metrics_model.benchmarks)
        )

    def load_groups(self, *, update_detail: bool = True) -> bool:
        host = self.host
        kind = self.state.property_kind or "eos"
        selection = host._group_selection
        selected = {host.metrics_model.benchmarks[i.row()]["id"] for i in selection.selectedRows()}
        benchmarks = [item for item in host._benchmarks if item["protocol"] == kind]
        multi_group = kind in ("eos", "diagnostic", "response")
        with QSignalBlocker(selection):
            host.metrics_model.set_groups(
                benchmarks, host.model.row_of_model(self.state.current_model_id), kind
            )
            if multi_group:
                if selected and selected < {b["id"] for b in benchmarks}:
                    for i, benchmark in enumerate(benchmarks):
                        if benchmark["id"] in selected:
                            selection.select(
                                host.metrics_model.index(i, 0),
                                QItemSelectionModel.SelectionFlag.Select
                                | QItemSelectionModel.SelectionFlag.Rows,
                            )
                else:
                    self.select_all_group_rows()
            elif benchmarks:
                self.select_group_row(
                    next((i for i, b in enumerate(benchmarks) if b["id"] in selected), 0)
                )
        self.sync_selected_groups_state()
        host._on_groups_loaded(multi_group)
        host._update_run_scope()
        if update_detail:
            host._update_detail()
        return multi_group

    def on_group_selection_changed(self, *_args) -> None:
        self.sync_selected_groups_state()
        self.host._update_run_scope()
        self.host._update_detail()

    def select_group_row(self, row: int) -> None:
        index = self.host.metrics_model.index(row, 0)
        if index.isValid():
            self.host._group_selection.select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )

    def select_all_group_rows(self) -> None:
        last_row = self.host.metrics_model.rowCount() - 1
        if last_row >= 0:
            self.host._group_selection.select(
                QItemSelection(
                    self.host.metrics_model.index(0, 0),
                    self.host.metrics_model.index(last_row, 0),
                ),
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )

    def select_all_groups(self) -> None:
        if self.host.metrics_model.kind in ("eos", "diagnostic", "response"):
            self.select_all_group_rows()
        self.host._update_detail()

    def sync_common_actions(self, *, update_detail: bool = True) -> tuple[bool, bool]:
        host = self.host
        row = host.current_model_row()
        has_suite = host.current_suite_id() is not None
        saved = row is not None and not row.get("temporary")
        diagnostic = any(b["protocol"] == "diagnostic" for b in host._benchmarks)
        editing = not host.editor_scroll.isHidden()
        host.edit_diagnostic_action.setEnabled(diagnostic and host._run_task is None and not editing)
        self.sync_save_context()
        host.diagnostic_action.setEnabled(host._run_task is None and not editing)
        host.import_action.setEnabled(host._run_task is None and not editing)
        host.accuracy_action.setEnabled(host.import_action.isEnabled())
        host.import_files_action.setEnabled(host._run_task is None and not editing)
        host.import_folder_action.setEnabled(host._run_task is None and not editing)
        host.import_package_action.setEnabled(host._run_task is None and not editing)
        host.export_package_action.setEnabled(
            has_suite
            and not diagnostic
            and bool(host.metrics_model.benchmarks)
            and host._run_task is None
        )
        host.export_package_action.setToolTip(
            _tr(
                "Sharing reference-free diagnostics will be supported in a future release; save the plan locally for now."
            )
            if diagnostic
            else host.export_package_action.text()
        )
        host.save_action.setEnabled(row is not None and host._run_task is None and not editing)
        host.star_action.setEnabled(saved and host._run_task is None and not editing)
        host.star_action.setText(_tr("Unstar") if row and row["starred"] else _tr("Star"))
        host.star_action.setToolTip(host.star_action.text())
        host.star_action.setChecked(bool(row and row["starred"]))
        host._sync_selector_controls_enabled(saved, has_suite)
        host._update_run_scope()
        if update_detail:
            host._update_detail()
        return saved, has_suite

    def focus_plot_group(self, tag: str) -> None:
        self.select_group_row(int(tag[1:]) - 1)

    def render_detail(self, *, group_rows=None, group_total=None) -> bool:
        host = self.host
        if not self.state.curves_expanded:
            return False  # Do not read result files or instantiate charts for an overview.
        host.detail.baseline_id = self.state.baseline_model_id
        benchmarks = host.metrics_model.benchmarks
        if not benchmarks:
            host.detail.show_runs(None, [])
            return False
        selected = (
            group_rows
            if group_rows is not None
            else sorted(index.row() for index in host._group_selection.selectedRows())
        )
        focused = len(selected) < len(benchmarks)
        host._sync_all_groups_button(focused)
        rows = []
        for model_id in host.comparison_curve_ids():
            row = host.model.row(host.model.row_of_model(model_id))
            if row and row not in rows:
                rows.append(row)
        groups = [
            (f"G{index + 1}", benchmarks[index], host._curve_entries(benchmarks[index], rows))
            for index in selected
        ]
        if not groups:
            host.detail.show_runs(None, [])
        elif presentation_for(host.metrics_model.kind).draw_groups:
            host.detail.show_groups(
                groups, total_groups=len(benchmarks) if group_total is None else group_total
            )
        elif groups:
            host.detail.show_runs(groups[0][1], groups[0][2])
        else:
            host.detail.show_runs(None, [])
        self.state.set_hidden_curves(host.detail._hidden_series)
        accuracy_quantity = getattr(host.detail, "accuracy_quantity", None)
        if accuracy_quantity in ACCURACY_PROPERTIES:
            self.state.set_accuracy_property(accuracy_quantity)
        return focused

    def curve_entries(self, benchmark: dict, rows: list[dict]) -> list[tuple]:
        host = self.host
        service = host.service()
        entries = []
        for row in rows:
            column = host.model.first_column_of_set(benchmark["id"])
            cell = row["cells"][column - 1] if column > 0 else None
            run = (
                service.latest_run(
                    row["model_id"],
                    benchmark["id"],
                    protocol_version=protocol_for_set(benchmark).version,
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
                    self.model_label(
                        host.model.row_of_model(row["model_id"]),
                        include_baseline=not host.detail._adaptive_layout,
                    ),
                    run,
                    details,
                )
            )
        return entries

    # -- diagnostic editor lifecycle ------------------------------------------

    def handle_event_filter(self, watched, event) -> None:
        host = self.host
        if (
            watched is getattr(host, "diagnostic_editor", None)
            and event.type() == QEvent.Type.Hide
            and watched.isHidden()
        ):
            host.editor_scroll.hide()
            host._sync_curve_visibility()
            host.controls_panel.setEnabled(True)
            host.controls_panel.show()
            host.run_summary.show()
            host._on_selection_changed()

    def show_diagnostic_editor(self) -> None:
        host = self.host
        if host._run_task is not None:
            return
        host.controls_panel.setEnabled(False)
        host.controls_panel.hide()
        host.save_plan_action.setEnabled(False)
        host.edit_diagnostic_action.setEnabled(False)
        host.export_package_action.setEnabled(False)
        host.detail.hide()
        host.curves_placeholder.hide()
        host.editor_scroll.show()
        host.diagnostic_editor.show()
        host._on_selection_changed()
        host.run_summary.hide()
        host.retry_button.hide()

    def sync_save_context(self, *_args) -> None:
        host = self.host
        if not hasattr(host, "editor_scroll"):
            return
        editing = not host.editor_scroll.isHidden()
        temporary = host.current_suite_id() is not None and host.current_suite_id() < 0
        ready = host.diagnostic_editor.use_button.isEnabled() if editing else temporary
        host.save_plan_action.setEnabled(ready and host._run_task is None)
        host.save_plan_action.setToolTip(
            _tr("Save the diagnostic plan currently being edited (structure and parameters)")
            if editing
            else _tr("Save the temporary diagnostic plan and existing results")
        )
        host.toolbarContextChanged.emit()

    def edit_diagnostic_plan(self) -> None:
        from NepTrainKit.core.validation.protocols.diagnostic import experiment

        host = self.host
        if host._run_task is not None:
            return
        try:
            selected = [
                host.metrics_model.benchmarks[index.row()]
                for index in host._group_selection.selectedRows()
            ]
            experiments = [
                experiment(host.service().set_frames(item["id"]))
                for item in selected
                if item["protocol"] == "diagnostic"
            ]
            if not experiments:
                raise ValueError("Select or focus a reference-free diagnostic experiment first.")
            host.diagnostic_editor.load_experiments(host.suite_combo.currentText(), experiments)
            host.show_diagnostic_editor()
        except ValueError as exc:
            _message_manager().send_error_message(str(exc))

    def set_diagnostic_seeds(self, seeds) -> None:
        self.host.diagnostic_editor.set_seeds(seeds)

    def prepare_diagnostic_plan(self, name: str, experiments, temporary: bool = False) -> None:
        host = self.host
        try:
            suite = host.service().create_diagnostic_plan(name, experiments, temporary=temporary)
            if not temporary:
                Config.set("validation", CONFIG_SUITE, suite["id"])
            host.diagnostic_editor.hide()
            host._expand_curves()
            host.refresh(suite["id"])
            if not temporary:
                _message_manager().send_success_message(
                    _tr(
                        "Diagnostic plan saved. It will remain available after restart, and run results are saved automatically."
                    )
                )
        except Exception as exc:
            host.diagnostic_editor.preview.setText(translate_runtime_message(exc))
            _message_manager().send_error_message(str(exc))

    def save_diagnostic_plan(self) -> None:
        host = self.host
        if not host.editor_scroll.isHidden():
            if host._run_task is None and host.diagnostic_editor.use_button.isEnabled():
                host.diagnostic_editor.prepare()
            return
        if (
            host._run_task is not None
            or host.current_suite_id() is None
            or host.current_suite_id() >= 0
        ):
            return
        box = GetStrMessageBox(
            host.window(),
            _tr("Save as a new diagnostic plan; existing plans and baseline models will not be overwritten."),
        )
        base_name = (
            host.suite_combo.currentText()
            .removesuffix(_tr("{name} · Temporary").format(name=""))
            .removesuffix(" · Temporary")
        )
        box.lineEdit.setText(base_name)
        if not box.exec():
            return
        try:
            suite = host.service().save_diagnostic_plan(
                host.current_suite_id(), box.lineEdit.text()
            )
            Config.set("validation", CONFIG_SUITE, suite["id"])
            host.refresh(suite["id"])
            _message_manager().send_success_message(
                _tr("Diagnostic plan and existing run results saved.")
            )
        except Exception as exc:
            _message_manager().send_error_message(str(exc))

    # -- model / dataset / package actions ------------------------------------

    def _select_worst_frame_indices(
        self,
        service: ValidationService,
        benchmark: dict,
        all_frames: list,
        *,
        max_frames: int = 20,
    ) -> list[int]:
        """Rank worst-error frames for the current model when run details exist."""
        total = len(all_frames)
        if total == 0:
            return []
        row = self.host.current_model_row()
        model_id = row["model_id"] if row and row["model_id"] else None
        if model_id is None and self.state.baseline_model_id:
            model_id = self.state.baseline_model_id
        if not model_id:
            return list(range(total))
        protocol_version = protocol_for_set(benchmark).version
        run = service.latest_run(model_id, benchmark["id"], protocol_version=protocol_version)
        if not run or run.get("status") != "succeeded":
            return list(range(total))
        try:
            details = dict(service.run_details(run).get("details", {}))
            if uses_accuracy_cards(benchmark):
                details = service.accuracy_view_data(benchmark, run, details)
        except OSError:
            return list(range(total))

        frame_errors = details.get("frame_errors") or {}
        if frame_errors:
            preferred = getattr(self.host.detail, "accuracy_quantity", "force")
            order = (preferred, "force", "energy", "virial", "mforce")
            quantity = next(
                (
                    key
                    for key in dict.fromkeys(order)
                    if any(v is not None for v in frame_errors.get(key, ()))
                ),
                None,
            )
            if quantity is not None:
                baseline_errors = None
                base_id = self.state.baseline_model_id
                if base_id and base_id != model_id:
                    base_run = service.latest_run(
                        base_id, benchmark["id"], protocol_version=protocol_version
                    )
                    if base_run and base_run.get("status") == "succeeded":
                        try:
                            base_details = dict(service.run_details(base_run).get("details", {}))
                            if uses_accuracy_cards(benchmark):
                                base_details = service.accuracy_view_data(
                                    benchmark, base_run, base_details
                                )
                            candidate = (base_details.get("frame_errors") or {}).get(quantity)
                            if candidate and any(v is not None for v in candidate):
                                baseline_errors = candidate
                        except OSError:
                            pass
                points = compare_frame_errors(frame_errors[quantity], baseline_errors)
                if points:
                    has_regressed = baseline_errors is not None and any(
                        p["delta"] > 1e-9 for p in points
                    )
                    if has_regressed:
                        ranked = sorted(
                            (p for p in points if p["delta"] > 1e-9),
                            key=lambda p: (-p["delta"], p["frame"]),
                        )
                    else:
                        ranked = sorted(points, key=lambda p: (-p["error"], p["frame"]))
                    return [
                        int(p["frame"])
                        for p in ranked[:max_frames]
                        if 0 <= int(p["frame"]) < total
                    ]

        errors = details.get("errors")
        if isinstance(errors, list) and errors:
            scored_rows = [
                (abs(float(err)), row_idx)
                for row_idx, err in enumerate(errors)
                if err is not None
            ]
            if scored_rows:
                scored_rows.sort(key=lambda pair: (-pair[0], pair[1]))
                summary = benchmark.get("summary") or {}
                source_rows = summary.get("source_rows")
                rows_meta = summary.get("rows") or []
                picked: list[int] = []
                for _, row_idx in scored_rows:
                    candidates: list[int] = []
                    if isinstance(source_rows, list) and row_idx < len(source_rows):
                        for sr in source_rows[row_idx]:
                            sr_idx = int(sr)
                            if 0 <= sr_idx < len(rows_meta) and rows_meta[sr_idx].get("terms"):
                                candidates.extend(int(term[0]) for term in rows_meta[sr_idx]["terms"])
                            else:
                                candidates.append(sr_idx)
                    elif row_idx < len(rows_meta) and rows_meta[row_idx].get("terms"):
                        candidates = [int(term[0]) for term in rows_meta[row_idx]["terms"]]
                    else:
                        candidates = [row_idx]
                    for frame_idx in candidates:
                        idx = int(frame_idx)
                        if 0 <= idx < total and idx not in picked:
                            picked.append(idx)
                            if len(picked) >= max_frames:
                                return picked
                if picked:
                    return picked

        energy = details.get("energy") or {}
        ref = energy.get("reference") or []
        pred = energy.get("predicted") or []
        if ref and len(ref) == len(pred):
            raw_indices = energy.get("frame_indices")
            if isinstance(raw_indices, list) and len(raw_indices) == len(ref):
                index_map = [int(i) for i in raw_indices]
            elif len(ref) == total:
                index_map = list(range(total))
            else:
                index_map = None
            if index_map is not None:
                scored_frames = [
                    (abs(float(p) - float(r)), index_map[pos])
                    for pos, (r, p) in enumerate(zip(ref, pred))
                    if r is not None and p is not None and 0 <= index_map[pos] < total
                ]
                if scored_frames:
                    scored_frames.sort(key=lambda pair: (-pair[0], pair[1]))
                    return [idx for _, idx in scored_frames[:max_frames]]
            else:
                return []

        return list(range(total))

    def _extract_item_frames(
        self,
        set_id: str,
        frame_indices=None,
        *,
        max_frames: int = 20,
    ) -> tuple[dict, list, str] | None:
        service = self.view_service()
        if service is None:
            return None
        base_set_id, sep, branch_suffix = set_id.partition("/")
        benchmark = service.get_set(base_set_id)
        all_frames = list(service.set_frames(base_set_id))
        if not all_frames:
            return benchmark, [], benchmark["name"]
        if frame_indices is not None:
            chosen: list[int] = []
            for raw in frame_indices:
                try:
                    idx = int(raw)
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < len(all_frames) and idx not in chosen:
                    chosen.append(idx)
        elif sep and branch_suffix:
            from NepTrainKit.ui.widgets.reference_response_plot import response_branches

            branches = response_branches(benchmark)
            matched = next((b for b in branches if b[0] == set_id), None)
            if matched is not None:
                rows_meta = (benchmark.get("summary") or {}).get("rows") or []
                chosen = []
                for ri in matched[2]:
                    if 0 <= ri < len(rows_meta) and rows_meta[ri].get("terms"):
                        for fi, _coeff in rows_meta[ri]["terms"]:
                            idx = int(fi)
                            if 0 <= idx < len(all_frames) and idx not in chosen:
                                chosen.append(idx)
                    elif 0 <= ri < len(all_frames) and ri not in chosen:
                        chosen.append(ri)
            else:
                chosen = self._select_worst_frame_indices(
                    service, benchmark, all_frames, max_frames=max_frames
                )
        else:
            chosen = self._select_worst_frame_indices(
                service, benchmark, all_frames, max_frames=max_frames
            )
        selected_atoms = []
        for idx in chosen:
            atom_copy = all_frames[idx].copy()
            atom_copy.info["validation_source_set"] = benchmark["id"]
            atom_copy.info["validation_source_frame"] = idx
            selected_atoms.append(atom_copy)
        label = f"{benchmark['name']} ({len(selected_atoms)} frames)" if selected_atoms else benchmark["name"]
        return benchmark, selected_atoms, label

    def inspect_frames(self, set_id: str, frame_indices=None):
        """Send selected or worst-error benchmark frames to Dataset Display (Show NEP)."""
        host = self.host
        try:
            extracted = self._extract_item_frames(set_id, frame_indices)
            if extracted is None:
                return None
            _benchmark, atoms, label = extracted
            if not atoms:
                _message_manager().send_info_message(
                    _tr("No frames are available to inspect for this validation item.")
                )
                return None
            signal = getattr(host, "inspectStructuresRequested", None)
            if signal is not None:
                signal.emit(atoms, label)
            return atoms
        except Exception as error:
            _message_manager().send_error_message(str(error))
            return None

    def send_frames_to_make_dataset(self, set_id: str, frame_indices=None):
        """Send selected or worst-error benchmark frames to Make Dataset as active-learning seeds."""
        host = self.host
        try:
            extracted = self._extract_item_frames(set_id, frame_indices)
            if extracted is None:
                return None
            benchmark, atoms, _label = extracted
            if not atoms:
                _message_manager().send_info_message(
                    _tr("No frames are available to send to Make Dataset.")
                )
                return None
            short_name = benchmark["name"].rsplit(" / ", 1)[-1]
            draft_title = _tr("Validation seeds · {name}").format(name=short_name)
            signal = getattr(host, "sendToMakeDatasetRequested", None)
            if signal is not None:
                signal.emit(atoms, draft_title)
            return {
                "kind": "seed_structures",
                "set_id": benchmark["id"],
                "name": benchmark["name"],
                "title": draft_title,
                "structures": atoms,
            }
        except Exception as error:
            _message_manager().send_error_message(str(error))
            return None

    def open_sampling(self, set_id: str, frame_indices=None):
        from NepTrainKit.core.validation.sampling import (
            magnetic_sampling_payload,
            sampling_payload,
        )
        from NepTrainKit.ui.widgets.reference_response_plot import (
            is_magnetic_eos,
            magnetic_branches,
        )

        host = self.host
        service = self.view_service()
        if service is None:
            return None
        try:
            group_id = set_id
            set_id = group_id.partition("/")[0]
            benchmark = service.get_set(set_id)
            if benchmark["protocol"] != "eos" and not is_magnetic_eos(benchmark):
                return self.send_frames_to_make_dataset(group_id, frame_indices=frame_indices)
            row = host.current_model_row()
            model = service.get_model(row["model_id"]) if row and row["model_id"] else None
            run = (
                service.latest_run(
                    model["id"], set_id, protocol_version=protocol_for_set(benchmark).version
                )
                if model
                else None
            )
            if not run or run["status"] != "succeeded":
                run = None
            frames = service.set_frames(set_id)
            if is_magnetic_eos(benchmark):
                branches = magnetic_branches(benchmark)
                if group_id == set_id:
                    group_id = host.detail.eos_current_id or branches[0][0]
                branch = next((b for b in branches if b[0] == group_id), None)
                if branch is None:
                    raise ValueError(f"Unknown scan branch: {group_id}")
                payload = magnetic_sampling_payload(frames, benchmark, branch, model, run)
            else:
                details = service.run_details(run).get("details", {}) if run else None
                payload = sampling_payload(frames, benchmark, details, model, run)
            host.samplingWorkflowRequested.emit(payload)
            return payload
        except Exception as error:
            _message_manager().send_error_message(str(error))
            return None

    def save_model_by_id(self, model_id: int) -> None:
        host = self.host
        service = self.view_service()
        if service is None:
            return
        try:
            if model_id == 0:
                draft = host._draft
                name = draft.name if draft is not None else ""
            else:
                model = service.get_model(model_id)
                draft = ModelDraft(
                    service.model_file(model["id"]).read_bytes(), model["source_path"]
                )
                name = model["name"]
            if draft is None:
                return
            saved = save_model_to_project(host.window(), service, draft, name=name)
            if saved is not None:
                if model_id == 0:
                    host._draft = None
                host.open_scorecard(host.current_suite_id(), saved["id"])
                host.scorecardChanged.emit()
                _message_manager().send_success_message(_tr("Saved to project"))
        except Exception as error:
            _message_manager().send_error_message(str(error))

    def save_current(self) -> None:
        host = self.host
        row = host.current_model_row()
        if row is not None:
            self.save_model_by_id(row["model_id"])

    def toggle_star(self) -> None:
        host = self.host
        service = self.view_service()
        if service is None:
            return
        row = host.current_model_row()
        if row is None:
            return
        starred = not row["starred"]
        try:
            service.star_model(row["model_id"], starred, expected_hash=row["content_hash"])
        except ValueError as error:
            _message_manager().send_error_message(str(error))
            host.refresh()
            return
        row["starred"] = starred
        row_index = host.model.row_of_model(row["model_id"])
        index = host.model.index(row_index, 0)
        self.state.model_labels[row["model_id"]] = self.model_label(row_index)
        host.model.dataChanged.emit(index, index)
        host.star_action.setChecked(starred)
        host.star_action.setText(_tr("Unstar") if starred else _tr("Star"))
        host.star_action.setToolTip(host.star_action.text())
        host.scorecardChanged.emit()

    def set_baseline(self) -> None:
        row = self.host.current_model_row()
        if row is not None:
            self.host.set_baseline_for_model(row["model_id"])

    def set_baseline_for_model(self, model_id: int) -> None:
        host = self.host
        service = self.view_service()
        if service is None:
            return
        suite_id = host.current_suite_id()
        if not model_id or suite_id is None:
            return
        box = GetStrMessageBox(
            host.window(),
            _tr(
                "Note for the baseline model (optional). This changes the comparison version only; reference datasets and original model files stay unchanged."
            ),
        )
        box.yesButton.setText(_tr("Set baseline model"))
        if not box.exec():
            return
        current = host.current_model_row()
        keep_id = current["model_id"] if current else model_id
        service.set_baseline(suite_id, model_id, box.lineEdit.text())
        host.refresh(suite_id, keep_id)

    def confirm_large_copy(self, error: SetTooLargeError) -> bool:
        box = MessageBox(
            _tr("Large benchmark file"),
            _tr(
                "The file is {size:.1f} MB, above the {limit:.0f} MB limit. Copy it into the library anyway?"
            ).format(size=error.size / 1e6, limit=error.limit / 1e6),
            self.host.window(),
        )
        return bool(box.exec())

    def export_validation_package(self) -> None:
        from NepTrainKit.core.validation.package import export_package
        from NepTrainKit.ui.widgets.validation_package_dialogs import (
            ExportValidationPackageDialog,
        )

        host = self.host
        suite_id = host.current_suite_id()
        if suite_id is None:
            return
        try:
            dialog = ExportValidationPackageDialog(
                host.window(), self.view_service(), suite_id, host.selected_model_ids()
            )
            if not dialog.exec():
                return
            path, _ = run_native_file_dialog(
                QFileDialog.getSaveFileName,
                host,
                _tr("Export validation sharing package…"),
                "validation.ntkpack",
                "NepTrainKit (*.ntkpack)",
            )
            if path:
                if not path.lower().endswith(".ntkpack"):
                    path += ".ntkpack"
                export_package(dialog.preview, path)
                _message_manager().send_info_message(_tr("Validation sharing package exported."))
        except (ValueError, OSError) as error:
            _message_manager().send_error_message(str(error))

    def import_validation_package(self) -> None:
        from NepTrainKit.core.validation.package import import_package
        from NepTrainKit.ui.widgets.validation_package_dialogs import (
            ImportValidationPackageDialog,
        )

        host = self.host
        try:
            service = self.view_service()
            dialog = ImportValidationPackageDialog(host.window(), service)
            if not dialog.exec():
                return
            suite = import_package(
                service,
                dialog.preview,
                name=dialog.name_edit.text(),
                project_name=dialog.project_combo.text(),
            )
            host.open_scorecard(suite["id"], suite["baseline_model_id"])
            host.scorecardChanged.emit()
            _message_manager().send_info_message(
                _tr("Sharing package imported as a new validation suite.")
            )
        except (ValueError, OSError) as error:
            _message_manager().send_error_message(str(error))

    def import_reference_batch(self, *, folder: bool = False, paths: list[str] | None = None):
        from NepTrainKit.ui.widgets.reference_batch import ReferenceBatchDialog

        host = self.host
        if paths is None:
            if folder:
                directory = run_native_file_dialog(
                    QFileDialog.getExistingDirectory,
                    host,
                    _tr("Select reference dataset folder"),
                )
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
                paths, _ = run_native_file_dialog(
                    QFileDialog.getOpenFileNames,
                    host,
                    _tr("Select reference datasets"),
                    "",
                    "EXTXYZ (*.xyz *.extxyz)",
                )
        if not paths:
            return None
        dialog = ReferenceBatchDialog(
            host,
            host.service(),
            paths,
            suite_name=host.suite_combo.currentText(),
            group_by_directory=folder,
        )
        if not dialog.exec():
            return None
        try:
            try:
                records = dialog.import_into()
            except SetTooLargeError as error:
                if not self.confirm_large_copy(error):
                    return None
                records = dialog.import_into(allow_large=True)
        except (OSError, ValueError, SetRejectedError) as error:
            _message_manager().send_error_message(str(error))
            return None
        suite = next(s for s in host.service().suites() if s["name"] == dialog.suite.text().strip())
        host.refresh(suite["id"])
        if records and hasattr(host, "checked_ids"):
            host.checked_ids.update(r["id"] for r in records)
            if callable(getattr(host, "_render_workspace", None)):
                host._render_workspace()
            if callable(getattr(host, "_update_run_scope", None)):
                host._update_run_scope()
        return records

    def import_benchmark(
        self, *, accuracy: bool = False, initial_path: str | Path | None = None
    ) -> list[dict] | None:
        """Import one or more reference datasets and return their records."""
        host = self.host
        service = host.service()
        dialog = BenchmarkImportDialog(
            host.window(),
            [s for s in service.suites() if s["id"] > 0],
            host.suite_combo.currentText() if (host.current_suite_id() or 0) > 0 else "",
        )
        if accuracy:
            dialog.protocol_combo.setCurrentIndex(dialog.protocol_combo.findData("accuracy"))
        if initial_path:
            dialog.load_file(initial_path)
        if not dialog.exec():
            return None
        try:
            records = dialog.import_into(service, self.confirm_large_copy)
        except (SetRejectedError, ValueError, OSError) as error:
            _message_manager().send_error_message(_tr("Import failed: {error}").format(error=error))
            return None
        if not records:
            return None
        _message_manager().send_success_message(
            _tr("Imported {count} reference datasets").format(count=len(records))
        )
        suite_name = dialog.values()["suite"]
        suite = next((item for item in service.suites() if item["name"] == suite_name), None)
        host.refresh(suite["id"] if suite else None)
        host._set_property_kind(records[0]["protocol"])
        if hasattr(host, "checked_ids"):
            host.checked_ids.update(r["id"] for r in records)
            if callable(getattr(host, "_render_workspace", None)):
                host._render_workspace()
            if callable(getattr(host, "_update_run_scope", None)):
                host._update_run_scope()
        return records

    # -- run scope & background execution -------------------------------------

    def selected_benchmarks(self) -> list[dict]:
        scope = self.state.normalized_run_scope
        if scope == "suite":
            return list(self.host._benchmarks)
        benchmarks = list(self.host.metrics_model.benchmarks)
        if scope == "selection":
            indexes = {index.row() for index in self.host._group_selection.selectedRows()}
            return [item for i, item in enumerate(benchmarks) if i in indexes]
        return benchmarks

    def scope_hint_texts(self, ids, benchmarks, jobs) -> tuple[str, str]:
        text = _tr("{models} models · {items} items · {runs} validations").format(
            models=len(ids), items=len(benchmarks), runs=len(jobs)
        )
        tooltip = _tr(
            "Current model plus the ticked comparison models; only element-compatible jobs are created. The scope does not change when curves are hidden."
        )
        return text, tooltip

    def update_run_scope(self) -> bool:
        host = self.host
        if not hasattr(host, "metrics_model") or not hasattr(host, "overview_label"):
            return False
        benchmarks = host.selected_benchmarks()
        ids = host.selected_model_ids()
        all_jobs = host.run_jobs()
        jobs = [job for job in all_jobs if job[0] in ids]
        host._scope_hint_text, host._scope_hint_tooltip = self.scope_hint_texts(
            ids, benchmarks, jobs
        )
        idle = host._run_task is None
        host.run_selected_button.setEnabled(bool(jobs) if idle else True)
        host.run_current_action.setEnabled(
            idle and any(job[0] == self.state.current_model_id for job in all_jobs)
        )
        host.run_all_action.setEnabled(idle and bool(all_jobs))
        host.recalculate_action.setEnabled(idle and bool(jobs))
        accuracy_ids = {item["id"] for item in benchmarks if item["protocol"] == "efv"}
        host.output_cache_action.setEnabled(
            idle and any(set_id in accuracy_ids for _, set_id in jobs)
        )
        host.run_all_action.setText(
            _tr(
                "Validate every compatible model in the library ({runs} runs, other projects included)"
            ).format(runs=len(all_jobs))
        )
        host.refresh_button.setEnabled(idle)
        host.retry_button.setVisible(
            idle
            and bool(host._failed_jobs)
            and host._failed_context == (host._library_root, host.current_suite_id())
            and host.editor_scroll.isHidden()
        )
        counts = dict(succeeded=0, failed=0, unsupported=0, missing=0)
        allowed = set(jobs)
        seen = set()
        for row in host.model._rows:
            for col, cell in zip(host.model._columns, row["cells"]):
                key = (row["model_id"], col["set_id"])
                if key in allowed and key not in seen:
                    seen.add(key)
                    status = cell["status"]
                    counts[status if status in counts else "missing"] += 1
        host.overview_label.setText(
            _tr(
                "Selected scope · {jobs} validations\nDone {done}    Pending {pending}    Failed {failed}    Unsupported {unsupported}"
            ).format(
                jobs=len(jobs),
                done=counts["succeeded"],
                pending=counts["missing"],
                failed=counts["failed"],
                unsupported=counts["unsupported"],
            )
            if host._benchmarks
            else _tr("Open the menu above to start a diagnostic plan, or to import reference data.")
        )
        return idle

    def run_jobs(self, model_id=None, *, model_ids=None, benchmarks=None) -> list[tuple[int, str]]:
        """One explicit experiment scope, shared by every model-selection action."""
        host = self.host
        if host.current_suite_id() is None:
            return []
        if model_ids is None and model_id is not None:
            model_ids = [model_id]
        rows = host.service().models()
        if host._draft is not None:
            rows.append({"id": 0, "elements": parse_model_header(host._draft.data)[1]})
        if benchmarks is None:
            benchmarks = host.selected_benchmarks()
        return [
            (model["id"], benchmark["id"])
            for model in rows
            if model_ids is None or model["id"] in model_ids
            for benchmark in benchmarks
            if set(benchmark["elements"]) <= set(model["elements"] or ())
        ]

    def on_run_clicked(self) -> None:
        host = self.host
        if host._run_task is not None:
            host._run_task.stop_work()
            host.run_selected_button.setText(_tr("Stopping…"))
            host.run_selected_button.setEnabled(False)
            return
        host.run_selected()

    def run_all(self):
        return self.host._run_validation()

    def run_current(self):
        row = self.host.current_model_row()
        return self.host._run_validation([row["model_id"]]) if row else None

    def run_selected(self):
        return self.host._run_validation(self.host.selected_model_ids())

    def retry_failed(self):
        host = self.host
        if host._failed_context == (host._library_root, host.current_suite_id()):
            return host._run_validation(
                jobs=list(host._failed_jobs), expected_hashes=host._run_hashes
            )
        return None

    def running_model_ids(self, library_root) -> frozenset[int]:
        """Versions used by the current batch, scoped to its library."""
        host = self.host
        if host._run_task is None or host._library_root != library_root:
            return frozenset()
        return frozenset(model_id for model_id, _ in host._run_names)

    def import_output_cache(self):
        """Import verified outputs for the selected models and accuracy datasets."""
        host = self.host
        accuracy_ids = {
            item["id"] for item in host.selected_benchmarks() if item["protocol"] == "efv"
        }
        jobs = [
            job
            for job in host.run_jobs(model_ids=host.selected_model_ids())
            if job[1] in accuracy_ids
        ]
        if not jobs:
            return None
        folder = run_native_file_dialog(
            QFileDialog.getExistingDirectory,
            host,
            _tr("Select official .out cache folder"),
        )
        if folder:
            return host._run_validation(jobs=jobs, cache_directory=folder)
        return None

    def run_validation(
        self,
        model_ids=None,
        *,
        jobs=None,
        force: bool = False,
        cache_directory=None,
        expected_hashes=None,
    ):
        host = self.host
        if host._run_task is not None or host.current_suite_id() is None:
            return None
        service = self.view_service()
        if service is None:
            return None
        # Freeze the visible scope before capture/refresh can change selections.
        jobs = list(jobs if jobs is not None else host.run_jobs(model_ids=model_ids))
        if not jobs:
            _message_manager().send_info_message(
                _tr(
                    "Nothing in this scope can run. Pick a model version and an experiment with compatible elements."
                )
            )
            return None
        if host._draft is not None and any(model_id == 0 for model_id, _ in jobs):
            try:
                record = service.capture_model(host._draft, temporary=True)
            except Exception as error:
                _message_manager().send_error_message(str(error))
                return None
            host._draft = None
            jobs = [(record["id"] if model_id == 0 else model_id, set_id) for model_id, set_id in jobs]
            primary = self.state.current_model_id
            comparisons = [
                record["id"] if key == 0 else key for key in self.state.comparison_model_ids
            ]
            host._load_scorecard(
                record["id"] if primary == 0 else primary, comparison_ids=comparisons
            )
        models = {row["id"]: row for row in service.models()}
        if expected_hashes is None:
            expected_hashes = {row["model_id"]: row["content_hash"] for row in host.model._rows}
        host._run_hashes = {
            key: expected_hashes.get(key) or models.get(key, {}).get("content_hash")
            for key, _ in jobs
        }
        host._run_records = []
        self._progress_applied_count = 0
        self._pending_progress_sets.clear()
        self._last_progress_flush_at = 0.0
        self._progress_flush_timer.stop()
        host._run_names = {
            job: f"{models.get(job[0], {}).get('name', job[0])} · {service.get_set(job[1])['name']}"
            for job in jobs
        }
        host._failed_jobs = []
        host._failed_context = (host._library_root, host.current_suite_id())
        host._run_total = len(jobs)
        host._run_label = _tr("{suite} · {models} models × {experiments} experiments").format(
            suite=host.suite_combo.currentText(),
            models=len({m for m, _ in jobs}),
            experiments=len({s for _, s in jobs}),
        )

        def evaluate_all():
            options = {}
            if force:
                options["force"] = True
            if cache_directory is not None:
                options["cache_directory"] = cache_directory
            session_ctx = getattr(service, "predictor_session", None)
            with session_ctx() if callable(session_ctx) else nullcontext():
                for model_id, set_id in jobs:
                    if task.isInterruptionRequested():
                        break
                    try:
                        digest = host._run_hashes[model_id]
                        if not digest:
                            raise ModelRemovedDuringValidation()
                        run = service.evaluate(
                            model_id, set_id, expected_model_hash=digest, **options
                        )
                    except ModelRemovedDuringValidation as error:
                        run = {"status": "failed", "error": str(error), "retryable": False}
                    host._run_records.append(((model_id, set_id), run))
                    yield run

        # Completion of a worker is not a successful scientific evaluation.
        task = BackgroundTask(host, show_tip=False, title=_tr("Running validation"))
        task.progressSignal.connect(self.on_run_progress)
        task.finished.connect(host._on_run_finished)
        host._run_task = task
        host._on_selection_changed(update_detail=False)
        host.diagnostic_editor.setEnabled(False)
        host.suite_combo.setEnabled(False)
        host.run_selected_button.setText(_tr("Stop validation"))
        host.run_selected_button.setIcon(FluentIcon.PAUSE)
        host.run_selected_button.dropButton.setEnabled(False)
        host.run_summary.setText(
            _tr("Validating · {label} · 0 / {total}").format(label=host._run_label, total=len(jobs))
        )
        task.start_work(evaluate_all)
        return task

    def _apply_progress_run(self, model_id: int, set_id: str, run: dict) -> bool:
        """Patch in-memory scorecard cells for one completed ``(model_id, set_id)`` run."""
        host = self.host
        columns = host.model._columns
        rows = host.model._rows
        matching_cols = [idx for idx, col in enumerate(columns) if col["set_id"] == set_id]
        if not matching_cols or not rows:
            return False
        run_hash = host._run_hashes.get(model_id)
        target_rows = [
            idx
            for idx, row in enumerate(rows)
            if row["model_id"] == model_id
            or (run_hash and row.get("content_hash") == run_hash)
        ]
        if not target_rows:
            return False

        status = run.get("status", "failed")
        metrics = run.get("metrics") or {}
        error = run.get("error", "")
        run_id = run.get("id")
        tolerance = self.state.tolerance if self.state.tolerance is not None else DEFAULT_TOLERANCE
        baseline_row_idx = (
            host.model.row_of_model(self.state.baseline_model_id)
            if self.state.baseline_model_id is not None
            else -1
        )
        baseline_row = rows[baseline_row_idx] if baseline_row_idx >= 0 else None
        baseline_updated = baseline_row_idx in target_rows

        for col_idx in matching_cols:
            column = columns[col_idx]
            value = metrics.get(column["metric"]) if status == "succeeded" else None
            for row_idx in target_rows:
                cell = rows[row_idx]["cells"][col_idx]
                cell["status"] = status
                cell["value"] = value
                cell["error"] = error
                cell["run_id"] = run_id
                cell["previous_version"] = None

        affected_rows = set(target_rows)
        if baseline_row is not None:
            rows_to_compare = range(len(rows)) if baseline_updated else target_rows
            for col_idx in matching_cols:
                column = columns[col_idx]
                base_cell = baseline_row["cells"][col_idx]
                base_value = base_cell["value"] if base_cell.get("status") == "succeeded" else None
                for row_idx in rows_to_compare:
                    row = rows[row_idx]
                    cell = row["cells"][col_idx]
                    if row.get("is_baseline"):
                        cell["verdict"] = None
                    else:
                        cell_val = cell["value"] if cell.get("status") == "succeeded" else None
                        cell["verdict"] = compare_scorecard_metric(
                            cell_val,
                            base_value,
                            column["better"],
                            tolerance,
                            column.get("abs_tolerance", 0.0),
                        )
                    affected_rows.add(row_idx)

        for row_idx in affected_rows:
            row = rows[row_idx]
            by_set: dict[str, str] = {}
            for col, cell in zip(columns, row["cells"]):
                by_set.setdefault(col["set_id"], cell.get("status", "missing"))
            row["completed_sets"] = sum(s == "succeeded" for s in by_set.values())
            row["failed_sets"] = sum(s == "failed" for s in by_set.values())
            row["regressions"] = sum(cell.get("verdict") == "worse" for cell in row["cells"])
            row["complete"] = bool(by_set) and all(
                s in ("succeeded", "unsupported") for s in by_set.values()
            )
            if baseline_row is not None and not row.get("is_baseline"):
                comparable = [
                    cell
                    for col, cell in zip(columns, row["cells"])
                    if col["better"] != "none" and cell.get("status") == "succeeded"
                ]
                row["comparison_complete"] = row["complete"] and all(
                    cell.get("verdict") is not None for cell in comparable
                )

        min_row, max_row = min(affected_rows), max(affected_rows)
        min_col, max_col = min(matching_cols) + 1, max(matching_cols) + 1
        host.model.dataChanged.emit(
            host.model.index(min_row, min_col),
            host.model.index(max_row, max_col),
        )
        return True

    def _flush_run_progress(self) -> None:
        host = self.host
        if host._run_task is None or not self._pending_progress_sets:
            self._pending_progress_sets.clear()
            return
        completed_sets = set(self._pending_progress_sets)
        self._pending_progress_sets.clear()
        self._last_progress_flush_at = time.monotonic()

        progressive_refresh = getattr(host, "_refresh_progressive_items", None)
        if callable(progressive_refresh):
            progressive_refresh(completed_sets)
        else:
            row_count = host.metrics_model.rowCount()
            col_count = host.metrics_model.columnCount()
            if row_count > 0 and col_count > 0:
                host.metrics_model.dataChanged.emit(
                    host.metrics_model.index(0, 0),
                    host.metrics_model.index(row_count - 1, col_count - 1),
                )
            if self.state.curves_expanded and any(
                item["id"] in completed_sets for item in host.metrics_model.benchmarks
            ):
                host._update_detail()
        host._update_run_scope()

    def on_run_progress(self, index: int) -> None:
        host = self.host
        host.run_summary.setText(
            _tr("Validating · {label} · {done} / {total}").format(
                label=host._run_label, done=index + 1, total=host._run_total
            )
        )
        new_records = host._run_records[self._progress_applied_count:]
        self._progress_applied_count += len(new_records)
        for (model_id, set_id), run in new_records:
            if self._apply_progress_run(model_id, set_id, run):
                self._pending_progress_sets.add(set_id)
        if not self._pending_progress_sets:
            return
        now = time.monotonic()
        elapsed = now - self._last_progress_flush_at
        if index == 0 or index + 1 >= host._run_total or elapsed >= 0.15:
            self._progress_flush_timer.stop()
            self._flush_run_progress()
        elif not self._progress_flush_timer.isActive():
            remaining_ms = max(1, int((0.15 - elapsed) * 1000))
            self._progress_flush_timer.start(remaining_ms)

    def on_run_finished(self) -> None:
        host = self.host
        self._progress_flush_timer.stop()
        self._pending_progress_sets.clear()
        task, host._run_task = host._run_task, None
        if getattr(getattr(host.window(), "_thread_shutdown", None), "closing", False):
            if task is not None:
                task.deleteLater()
            return
        counts = {
            status: sum(run["status"] == status for _, run in host._run_records)
            for status in ("succeeded", "failed", "unsupported")
        }
        host._failed_jobs = [
            job
            for job, run in host._run_records
            if run["status"] == "failed" and run.get("retryable", True)
        ]
        heading = _tr("Stopped") if task and task.outcome == "canceled" else _tr("Finished")
        summary = _tr(
            "{heading} · {label} · Completed {done}/{total} · "
            "Succeeded {succeeded} / Failed {failed} / Unsupported {unsupported}"
        ).format(
            heading=heading,
            label=host._run_label,
            done=len(host._run_records),
            total=host._run_total,
            succeeded=counts["succeeded"],
            failed=counts["failed"],
            unsupported=counts["unsupported"],
        )
        errors = [
            f"{host._run_names[job]}: {translate_runtime_message(run['error'])}"
            for job, run in host._run_records
            if run["status"] != "succeeded"
        ]
        if task and task.outcome == "failed":
            errors.append(task.error_message)
        if errors:
            host.run_summary.setText(f"{summary}\n{errors[0]}")
        else:
            host.run_summary.setText(
                _tr("{summary} · Succeeded does not mean diagnostic passed").format(summary=summary)
            )
        host.run_summary.setToolTip("\n".join(errors))
        host.diagnostic_editor.setEnabled(True)
        host.suite_combo.setEnabled(True)
        host.run_selected_button.setText(_tr("Validate selected models"))
        host.run_selected_button.setIcon(FluentIcon.PLAY)
        host.run_selected_button.dropButton.setEnabled(True)
        current = host.current_model_row()
        host._expand_curves()
        host.refresh(model_id=current["model_id"] if current else None)
        if task is not None:
            task.deleteLater()


__all__ = [
    "CONFIG_SUITE",
    "ValidationController",
]
