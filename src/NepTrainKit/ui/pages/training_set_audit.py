#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scientific dashboard for inspecting Training Set Audit results."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from loguru import logger
from PySide6.QtCore import QMetaMethod, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QTableWidgetItem,
    QTextEdit,
    QWidget,
)
from qfluentwidgets import FluentIcon

from NepTrainKit.core import MessageManager
from NepTrainKit.core.audit.label_ranges import WARD_PLOT_ID
from NepTrainKit.core.audit.report import write_audit_report_html
from NepTrainKit.core.audit.result import (
    AuditDimension,
    AuditResult,
    AuditSlice,
    AuditStatus,
    DatasetInventory,
)
from NepTrainKit.ui.dialogs import call_path_dialog
from NepTrainKit.ui.messages import translate_runtime_error
from NepTrainKit.ui.pages.training_set_audit_overview import (
    OVERVIEW_HEAT_COLORS as _OVERVIEW_HEAT_COLORS,
    ElementSetSummary as _ElementSetSummary,
    MatrixItemDelegate as _MatrixItemDelegate,
    element_set_summaries,
    overview_heat_color,
)
from NepTrainKit.ui.views.audit import (
    DIMENSION_COLUMN_MIN_WIDTH as _DIMENSION_COLUMN_MIN_WIDTH,
    OVERVIEW_COUNT_MIN_CELL as _OVERVIEW_COUNT_MIN_CELL,
    OVERVIEW_COUNT_TEXT_ROLE as _OVERVIEW_COUNT_TEXT_ROLE,
    OVERVIEW_KEY as _OVERVIEW,
    OVERVIEW_MAX_CELL as _OVERVIEW_MAX_CELL,
    TOPIC_CATEGORY_COLORS as _TOPIC_CATEGORY_COLORS,
    AuditTopic as _AuditTopic,
    add_evidence_block,
    add_metric,
    apply_audit_stylesheet,
    apply_composition_target,
    build_audit_ui,
    build_review_topics,
    build_topics,
    chemical_sro_display_name,
    chemical_sro_evidence_plots,
    chemical_sro_evidence_status_text,
    clear_overview_element_filter,
    compact_bin_labels,
    composition_formula,
    composition_plot,
    composition_topic,
    configure_local_chemistry_selectors,
    coupling_display_name,
    dimension_title,
    element_fraction_groups,
    element_order_display_name,
    fallback_topic,
    fit_combo_to_contents,
    label_range_topic,
    local_chemistry_status_text,
    local_chemistry_topic,
    local_metric_kind,
    local_metric_label,
    local_neighbor_element,
    localized_core_finding,
    localized_dimension_reason,
    localized_plot,
    localized_plot_text,
    magnetic_display_name,
    magnetic_evidence_plots,
    magnetic_evidence_status_text,
    on_magnetic_sro_row_selected,
    on_overview_element_set_selected,
    on_overview_matrix_cell_clicked,
    overview_label_counts,
    pair_contact_topic,
    pair_key,
    parse_target_config_types,
    parse_target_points,
    phase_display_name,
    phase_evidence_plots,
    phase_evidence_status_text,
    plot_selector_text,
    populate_composition_table,
    populate_local_center_selector,
    populate_overview_element_sets,
    populate_overview_matrix,
    populate_slice_table,
    populate_ward_table,
    refresh_composition_map,
    refresh_local_chemistry_analysis,
    refresh_magnetic_sro_table,
    refresh_phase_drilldown,
    render_phase_summary,
    resize_overview_matrix,
    review_state_options,
    set_fitted_button_text,
    status_text,
    sync_chemical_sro_dimension_item,
    sync_magnetic_dimension_item,
    sync_phase_dimension_item,
    topic_category_text,
    topic_from_finding,
    update_analysis,
    update_dataset_facts,
    update_element_overview,
    update_label_availability,
    update_magnetic_sro_panel,
    update_model_scope_summary,
    update_overview_selection_status,
    update_review_summary,
    update_summary,
)
from NepTrainKit.ui.widgets.audit_chart import AuditChartWidget


class TrainingSetAuditWidget(QWidget):
    """Render audit plots, findings, and evidence for the active dataset."""

    selectStructuresSignal = Signal(list)
    sendToMakeDatasetSignal = Signal(list, str)
    workflowImportRequested = Signal(dict, bool)
    rerunAuditSignal = Signal()
    requestDatasetOpenSignal = Signal()
    requestStructureEvidenceSignal = Signal()
    detachRequestedSignal = Signal()
    phaseAnalysisProgressSignal = Signal(int, int)

    _set_fitted_button_text = staticmethod(set_fitted_button_text)
    _fit_combo_to_contents = staticmethod(fit_combo_to_contents)
    _composition_formula = staticmethod(composition_formula)
    _element_fraction_groups = staticmethod(element_fraction_groups)
    _pair_key = staticmethod(pair_key)
    _overview_heat_color = staticmethod(overview_heat_color)
    _element_set_summaries = staticmethod(element_set_summaries)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("TrainingSetAuditWidget")
        self._result: AuditResult | None = None
        self._result_data: Any = None
        self._all_slices: list[AuditSlice] = []
        self._all_topics: list[_AuditTopic] = []
        self._topics: list[_AuditTopic] = []
        self._dimensions: dict[str, AuditDimension] = {}
        self._active_plots: list[dict[str, Any]] = []
        self._local_chemistry_plots: list[dict[str, Any]] = []
        self._selected_chart_indices: list[int] = []
        self._selected_composition_indices: list[int] = []
        self._selected_phase_indices: list[int] = []
        self._selected_magnetic_indices: list[int] = []
        self._selected_composition_key: tuple[int, ...] | None = None
        self._selected_target_indices: list[int] = []
        self._review_states: dict[tuple[str, str], str] = {}
        self._target_configured = False
        self._target_dataset_fingerprint = ""
        self._overview_element_sets: tuple[_ElementSetSummary, ...] = ()
        self._overview_elements: tuple[str, ...] = ()
        self._overview_structure_count = 0
        self._overview_element_counts: dict[str, int] = {}
        self._overview_pair_counts: dict[tuple[str, str], int] = {}
        self._overview_exact_pair_counts: dict[tuple[str, str], int] = {}
        self._overview_pure_counts: dict[str, int] = {}
        self._overview_basis_elements: tuple[str, ...] = ()
        self._selected_overview_elements: tuple[str, ...] = ()
        self._selected_overview_cell: tuple[int, int] | None = None
        self._selected_overview_mode = ""
        self._selected_overview_indices: list[int] = []
        self._requested_composition_view = ""
        self._build_ui()
        self.phaseAnalysisProgressSignal.connect(
            self.update_phase_analysis_progress
        )
        self._set_empty_state()

    def _build_ui(self) -> None:
        build_audit_ui(self)

    def set_detached_state(self, detached: bool) -> None:
        """Keep the compact header action honest about the current host."""
        if detached:
            self.detach_button.setIcon(FluentIcon.BACK_TO_WINDOW)
            text = self.tr("Return to main window")
        else:
            self.detach_button.setIcon(FluentIcon.FULL_SCREEN)
            text = self.tr("Open in separate window")
        self.detach_button.setToolTip(text)
        self.detach_button.setAccessibleName(text)

    def _add_metric(
        self,
        layout: QHBoxLayout,
        label_text: str,
        value_text: str,
        *,
        last: bool = False,
    ) -> tuple[QLabel, QLabel]:
        return add_metric(self, layout, label_text, value_text, last=last)

    def _add_evidence_block(
        self,
        layout: QGridLayout,
        column: int,
        title: str,
        parent: QWidget,
    ) -> QTextEdit:
        return add_evidence_block(layout, column, title, parent)

    def _set_empty_state(self) -> None:
        self._result = None
        self._result_data = None
        self._all_slices = []
        self._all_topics = []
        self._topics = []
        self._dimensions = {}
        self._active_plots = []
        self._local_chemistry_plots = []
        self._selected_chart_indices = []
        self._selected_composition_indices = []
        self._selected_phase_indices = []
        self._selected_magnetic_indices = []
        self._selected_composition_key = None
        self._selected_target_indices = []
        self.dimension_list.clear()
        self._set_local_chemistry_controls_visible(False)
        self.local_scope_selector.clear()
        self.local_center_selector.clear()
        self.plot_selector.clear()
        self.chart_widget.clear()
        self.chart_selection_label.clear()
        self.chart_send_button.setEnabled(False)
        if hasattr(self, "sro_evidence_table"):
            self.sro_evidence_table.setRowCount(0)
            self.sro_mode_selector.clear()
            self.sro_evidence_panel.hide()
        self.composition_element_selector.clear()
        self.composition_view_selector.clear()
        self.composition_evidence_button.hide()
        self.target_element_selector.clear()
        self.composition_chart.clear()
        self.composition_phase_summary_label.clear()
        self.composition_phase_summary_label.hide()
        self.composition_phase_progress.hide()
        self.target_chart.clear()
        self.composition_table.setRowCount(0)
        self.target_table.setRowCount(0)
        self._target_configured = False
        self._target_dataset_fingerprint = ""
        self._requested_composition_view = ""
        self.target_result_summary_label.setText(
            self.tr(
                "No target has been set. The dataset inventory remains valid; define a range or key points before comparing support."
            )
        )
        self.composition_selection_label.clear()
        self.composition_phase_selector.clear()
        self.composition_phase_selector.setEnabled(False)
        self.composition_magnetic_selector.clear()
        self.composition_magnetic_selector.setEnabled(False)
        self.composition_show_button.setEnabled(False)
        self.target_selection_label.clear()
        self.target_show_button.setEnabled(False)
        self._overview_element_sets = ()
        self._overview_elements = ()
        self._overview_structure_count = 0
        self._overview_element_counts = {}
        self._overview_pair_counts = {}
        self._overview_exact_pair_counts = {}
        self._overview_pure_counts = {}
        self._overview_basis_elements = ()
        self._selected_overview_elements = ()
        self._selected_overview_cell = None
        self._selected_overview_mode = ""
        self._selected_overview_indices = []
        self.cooccurrence_table.setRowCount(0)
        self.cooccurrence_table.setColumnCount(0)
        self.element_sets_table.setRowCount(0)
        self.element_sets_summary_label.clear()
        self.pair_coverage_label.setText("—")
        self.clear_element_filter_button.hide()
        self.view_element_set_button.setEnabled(False)
        self._update_overview_selection_status()
        for value in self.order_summary_values.values():
            value.setText("—")
        self.review_summary_label.clear()
        if hasattr(self, "select_excluded_review_button"):
            self.select_excluded_review_button.setEnabled(False)
        if hasattr(self, "send_to_make_dataset_button"):
            self.send_to_make_dataset_button.setEnabled(False)
        if hasattr(self, "model_group_selector"):
            self.model_group_selector.hide()
        if hasattr(self, "model_error_table"):
            self.model_error_table.setRowCount(0)
            self.model_error_table.hide()
        self.label_availability_value.clear()
        self._populate_slice_table()
        self._clear_evidence()
        self.no_dataset_state.setText(self.tr("No dataset loaded"))
        self.no_dataset_hint.setText(
            self.tr(
                "Open a structure or result file in NEP Dataset Display before running checks."
            )
        )
        self._reserve_no_dataset_hint_height()
        self.no_dataset_action_button.show()
        self.no_dataset_panel.show()
        self.no_dataset_state.show()
        self.audit_header.hide()
        self.dashboard_body.hide()

    def set_loading(self, dataset_id: str) -> None:
        """Show a quiet progress state while the audit runs off the UI thread."""
        self._set_empty_state()
        self.no_dataset_state.setText(
            self.tr("Analyzing {dataset}...").format(dataset=dataset_id)
        )
        self.no_dataset_hint.setText(self.tr("Please wait while the checks run."))
        self._reserve_no_dataset_hint_height()
        self.no_dataset_action_button.hide()

    def _reserve_no_dataset_hint_height(self) -> None:
        """Keep every wrapped hint line visible at the active font scale."""
        self.no_dataset_hint.ensurePolished()
        self.no_dataset_state.setMinimumHeight(
            self.no_dataset_state.sizeHint().height()
        )
        hint_width = max(
            1,
            self.no_dataset_hint.width(),
            self.no_dataset_hint.minimumWidth(),
        )
        required_height = self.no_dataset_hint.heightForWidth(hint_width)
        if required_height > 0 and self.no_dataset_hint.minimumHeight() != required_height:
            self.no_dataset_hint.setMinimumHeight(required_height)
            self.no_dataset_hint.updateGeometry()
            self.no_dataset_panel.updateGeometry()

    def showEvent(self, event) -> None:
        """Re-measure the empty-state hint after the active style is polished."""
        super().showEvent(event)
        if self.no_dataset_panel.isVisible():
            QTimer.singleShot(0, self._reserve_no_dataset_hint_height)
        elif hasattr(self, "cooccurrence_table") and self.cooccurrence_table.columnCount() > 0:
            QTimer.singleShot(0, self._resize_overview_matrix)

    def open_file(self) -> None:
        """Ask the main window to open a dataset for this page."""
        self.requestDatasetOpenSignal.emit()

    def set_distribution_context(
        self,
        *,
        data=None,
        run_analysis_callback=None,
        apply_selection_callback=None,
    ) -> None:
        """Attach the current ResultData to the embedded distribution explorer."""
        self._result_data = data
        self.distribution_explorer.set_context(
            data=data,
            run_analysis_callback=run_analysis_callback,
            apply_selection_callback=apply_selection_callback,
        )
        if self._result is not None:
            self._update_model_scope_summary()

    def show_distribution_explorer(self) -> None:
        """Switch to the unified numeric-field distribution workspace."""
        self.page_tabs.setCurrentIndex(1)
        self.data_map_tabs.setCurrentWidget(self.distribution_tab)

    def _inventory(self) -> DatasetInventory | None:
        if self._result is None:
            return None
        return self._result.inventory

    @staticmethod
    def _dataset_state_key(result: AuditResult | None) -> str:
        if result is None:
            return ""
        return result.fingerprints.dataset or result.dataset_id

    def _populate_inventory_views(self) -> None:
        inventory = self._inventory()
        preferred_composition_element = (
            self.composition_element_selector.currentData()
        )
        preferred_target_element = self.target_element_selector.currentData()
        self.composition_element_selector.blockSignals(True)
        self.target_element_selector.blockSignals(True)
        self.composition_element_selector.clear()
        self.target_element_selector.clear()
        if inventory is not None:
            for element in inventory.elements:
                self.composition_element_selector.addItem(
                    element, userData=element
                )
                self.target_element_selector.addItem(element, userData=element)
            default_index = max(0, len(inventory.elements) - 1)
            composition_index = self.composition_element_selector.findData(
                preferred_composition_element
            )
            target_index = self.target_element_selector.findData(
                preferred_target_element
            )
            self.composition_element_selector.setCurrentIndex(
                composition_index if composition_index >= 0 else default_index
            )
            self.target_element_selector.setCurrentIndex(
                target_index if target_index >= 0 else default_index
            )
        self.composition_element_selector.blockSignals(False)
        self.target_element_selector.blockSignals(False)
        self._fit_combo_to_contents(self.composition_element_selector, 86)
        phase_ready, magnetic_ready, _ = self._structure_evidence_state()
        self.composition_phase_selector.setVisible(phase_ready)
        self.composition_magnetic_selector.setVisible(magnetic_ready)
        self._populate_composition_view_selector()
        self._refresh_composition_map()
        if self._target_configured:
            self._apply_composition_target()
        else:
            self.target_table.setRowCount(0)
            self.target_chart.clear()
            self.target_result_summary_label.setText(
                self.tr(
                    "No target has been set. The dataset inventory remains valid; define a range or key points before comparing support."
                )
            )

    def _structure_evidence_state(self) -> tuple[bool, bool, bool]:
        if self._result is None:
            return False, False, False
        phase_ready = self._result.phase_inventory is not None
        magnetic_ready = self._result.magnetic_inventory is not None
        magnetic_meta = self._result.overview_metrics.get(
            "magnetic_inventory", {}
        )
        no_spin = (
            isinstance(magnetic_meta, Mapping)
            and magnetic_meta.get("status") == "no-spin"
        )
        return phase_ready, magnetic_ready, no_spin

    def _populate_composition_view_selector(self) -> None:
        current_mode = self.composition_view_selector.currentData() or "count"
        phase_ready, magnetic_ready, no_spin = self._structure_evidence_state()
        self.composition_view_selector.blockSignals(True)
        self.composition_view_selector.clear()
        self.composition_view_selector.addItem(
            self.tr("Sample counts"), userData="count"
        )
        if phase_ready:
            self.composition_view_selector.addItem(
                self.tr("Counts colored by structural phase"),
                userData="structural",
            )
        if magnetic_ready:
            self.composition_view_selector.addItem(
                self.tr("Counts colored by magnetic order"),
                userData="magnetic",
            )
        chemical_sro_ready = (
            self._result is not None
            and self._result.chemical_sro_inventory is not None
            and self._result.chemical_sro_inventory.analyzed_structure_count > 0
        )
        if chemical_sro_ready:
            self.composition_view_selector.addItem(
                self.tr("Counts colored by chemical SRO"),
                userData="chemical_sro",
            )
        selected_index = self.composition_view_selector.findData(current_mode)
        self.composition_view_selector.setCurrentIndex(max(0, selected_index))
        self.composition_view_selector.blockSignals(False)
        self._fit_combo_to_contents(self.composition_view_selector, 170)

        sro_meta = (
            self._result.overview_metrics.get("chemical_sro_inventory", {})
            if self._result is not None
            else {}
        )
        inventory = self._result.inventory if self._result is not None else None
        chemical_sro_complete = (
            self._result is not None
            and (
                self._result.chemical_sro_inventory is not None
                or (
                    isinstance(sro_meta, Mapping)
                    and sro_meta.get("status") == "single-element"
                )
                or (
                    inventory is not None
                    and len(getattr(inventory, "elements", ())) < 2
                )
            )
        )
        chemical_sro_present = (
            self._result is not None
            and self._result.chemical_sro_inventory is not None
        )
        evidence_complete = phase_ready and (magnetic_ready or no_spin) and chemical_sro_complete
        evidence_partial = phase_ready or magnetic_ready or chemical_sro_present
        self.composition_evidence_button.setVisible(not evidence_complete)
        self._set_fitted_button_text(
            self.composition_evidence_button,
            self.tr("Analyze remaining evidence")
            if evidence_partial
            else self.tr("Analyze phases and magnetic order"),
        )
        self.analyze_structure_evidence_button.setEnabled(not evidence_complete)
        self._set_fitted_button_text(
            self.analyze_structure_evidence_button,
            self.tr("Evidence available")
            if evidence_complete
            else (
                self.tr("Analyze remaining")
                if evidence_partial
                else self.tr("Analyze evidence")
            ),
        )

    def _request_composition_structure_evidence(self) -> None:
        self._requested_composition_view = "structural"
        self.requestStructureEvidenceSignal.emit()

    def _composition_plot(
        self,
        element: str,
        *,
        target_points: tuple[float, ...] = (),
    ) -> dict[str, Any] | None:
        return composition_plot(self, element, target_points=target_points)

    def _refresh_composition_view(self, index: int = -1) -> None:
        """Refresh view-dependent chart content without rebuilding the invariant table."""
        self._refresh_composition_map(index, refresh_table=False)

    def _refresh_composition_map(
        self,
        index: int = -1,
        *,
        refresh_table: bool = True,
    ) -> None:
        refresh_composition_map(self, index, refresh_table=refresh_table)

    def _phase_display_name(self, label: str) -> str:
        return phase_display_name(self, label)

    def _magnetic_display_name(self, label: str) -> str:
        return magnetic_display_name(self, label)

    def _element_order_display_name(self, label: str) -> str:
        return element_order_display_name(self, label)

    def _coupling_display_name(self, label: str) -> str:
        return coupling_display_name(self, label)

    def _render_phase_summary(
        self,
        structure_indices: tuple[int, ...] = (),
    ) -> None:
        render_phase_summary(self, structure_indices)

    def _populate_composition_table(self, element: str) -> None:
        populate_composition_table(self, element)

    def _on_composition_table_selection_changed(self) -> None:
        row = self.composition_table.currentRow()
        item = self.composition_table.item(row, 0) if row >= 0 else None
        value = item.data(Qt.ItemDataRole.UserRole) if item is not None else ()
        reduced_counts = (
            item.data(Qt.ItemDataRole.UserRole + 1)
            if item is not None
            else None
        )
        self._selected_composition_key = (
            tuple(int(value) for value in reduced_counts)
            if isinstance(reduced_counts, tuple)
            else None
        )
        self._set_composition_selection(
            value if isinstance(value, tuple) else ()
        )

    def _on_composition_group_selected(
        self, structure_indices: list[int]
    ) -> None:
        self._selected_composition_key = None
        self._set_composition_selection(
            tuple(int(index) for index in structure_indices)
        )

    def _set_composition_selection(
        self, structure_indices: tuple[int, ...]
    ) -> None:
        self._selected_composition_indices = list(structure_indices)
        count = len(structure_indices)
        self.composition_selection_label.setText(
            self.tr("Selected composition point: {count:,} structures").format(
                count=count
            )
        )
        self._set_fitted_button_text(
            self.composition_show_button,
            self.tr("Show {count:,} structures").format(count=count),
        )
        self.composition_show_button.setEnabled(bool(structure_indices))
        self._refresh_phase_drilldown()

    def _selected_phase_evidence(self):
        if self._result is None or self._result.phase_inventory is None:
            return ()
        selected = set(self._selected_composition_indices)
        return tuple(
            structure
            for point in self._result.phase_inventory.composition_points
            for structure in point.structures
            if structure.source_index in selected
        )

    def _selected_magnetic_evidence(self):
        if self._result is None or self._result.magnetic_inventory is None:
            return ()
        selected = set(self._selected_composition_indices)
        return tuple(
            structure
            for point in self._result.magnetic_inventory.composition_points
            for structure in point.structures
            if structure.source_index in selected
        )

    def _refresh_phase_drilldown(self, index: int = -1) -> None:
        refresh_phase_drilldown(self, index)

    def start_phase_analysis(self, total: int) -> None:
        del total
        self.analyze_structure_evidence_button.setEnabled(False)
        self._set_fitted_button_text(
            self.analyze_structure_evidence_button,
            self.tr("Analyzing evidence..."),
        )
        self.composition_evidence_button.show()
        self.composition_evidence_button.setEnabled(False)
        self._set_fitted_button_text(
            self.composition_evidence_button,
            self.tr("Analyzing phases and magnetic order..."),
        )
        self.export_report_button.setEnabled(False)
        self.export_report_button.setToolTip(
            self.tr(
                "Wait for complete structural and magnetic-order analysis before exporting the report."
            )
        )
        self.composition_phase_progress.setValue(0)
        self.composition_phase_progress.show()
        self.composition_map_progress.setValue(0)
        self.composition_map_progress.show()
        self.analysis_status_label.setText(
            self.tr(
                "Structural and magnetic snapshot evidence is being analyzed on demand."
            )
        )
        self.composition_phase_summary_label.setText(
            self.tr(
                "Structural and magnetic snapshot evidence is being analyzed on demand."
            )
        )
        self.composition_phase_summary_label.show()

    def update_phase_analysis_progress(
        self, completed: int, total: int
    ) -> None:
        total = max(1, int(total))
        completed = min(total, max(0, int(completed)))
        progress = round(100 * completed / total)
        self.composition_phase_progress.setValue(progress)
        self.composition_map_progress.setValue(progress)
        if total == self._structure_count():
            progress_text = self.tr(
                "Analyzing local phases: {completed:,}/{total:,} structures. "
                "The chart will update automatically."
            ).format(completed=completed, total=total)
        else:
            progress_text = self.tr(
                "Analyzing structural and magnetic order: {completed:,}/{total:,} checks "
                "across {structures:,} structures. The chart will update automatically."
            ).format(
                completed=completed,
                total=total,
                structures=self._structure_count(),
            )
        self.analysis_status_label.setText(progress_text)
        self.composition_phase_summary_label.setText(progress_text)
        self.composition_phase_summary_label.show()

    def finish_phase_analysis(self, result: AuditResult) -> None:
        """Apply complete background phase evidence without resetting navigation."""
        selected_key = self._selected_composition_key
        selected_dimension = self._selected_dimension_id()
        self._result = result
        self.export_report_button.setEnabled(True)
        self.export_report_button.setToolTip("")
        self.composition_phase_progress.hide()
        self.composition_map_progress.hide()
        phase_ready, magnetic_ready, _ = self._structure_evidence_state()
        if phase_ready and magnetic_ready:
            status = self.tr(
                "Structural and magnetic snapshot evidence is available."
            )
        elif phase_ready:
            status = self._magnetic_evidence_status_text()
        else:
            status = self._phase_evidence_status_text()
        self.analysis_status_label.setText(status)
        self._update_summary()
        self._populate_inventory_views()
        self.composition_evidence_button.setEnabled(True)
        if self._requested_composition_view:
            requested_index = self.composition_view_selector.findData(
                self._requested_composition_view
            )
            if requested_index >= 0:
                self.composition_view_selector.setCurrentIndex(requested_index)
            self._requested_composition_view = ""
        self._sync_phase_dimension_item()
        self._sync_magnetic_dimension_item()
        self._sync_chemical_sro_dimension_item()
        if selected_key is not None:
            for row in range(self.composition_table.rowCount()):
                item = self.composition_table.item(row, 0)
                if (
                    item is not None
                    and item.data(Qt.ItemDataRole.UserRole + 1) == selected_key
                ):
                    self.composition_table.selectRow(row)
                    break
        if selected_dimension == "phase_evidence":
            self._update_analysis("phase_evidence")
        elif selected_dimension == "magnetic_evidence":
            self._update_analysis("magnetic_evidence")
        elif selected_dimension == "chemical_sro_evidence":
            self._update_analysis("chemical_sro_evidence")

    def fail_phase_analysis(self, message: str) -> None:
        if self._result is not None:
            overview = dict(self._result.overview_metrics)
            phase_meta = dict(overview.get("phase_inventory", {}))
            phase_meta.update({"available": False, "status": "unavailable"})
            overview["phase_inventory"] = phase_meta
            magnetic_meta = dict(overview.get("magnetic_inventory", {}))
            magnetic_meta.update({"available": False, "status": "unavailable"})
            overview["magnetic_inventory"] = magnetic_meta
            chemical_sro_meta = dict(overview.get("chemical_sro_inventory", {}))
            chemical_sro_meta.update({"available": False, "status": "unavailable"})
            overview["chemical_sro_inventory"] = chemical_sro_meta
            self._result = replace(self._result, overview_metrics=overview)
        self.composition_phase_progress.hide()
        self.composition_map_progress.hide()
        self.analyze_structure_evidence_button.setEnabled(True)
        self._set_fitted_button_text(
            self.analyze_structure_evidence_button,
            self.tr("Retry evidence"),
        )
        self.composition_evidence_button.show()
        self.composition_evidence_button.setEnabled(True)
        self._set_fitted_button_text(
            self.composition_evidence_button,
            self.tr("Retry phases and magnetic order"),
        )
        self.export_report_button.setEnabled(True)
        self.export_report_button.setToolTip("")
        self.analysis_status_label.setText(
            self.tr(
                "Structural or magnetic-order analysis failed: {message}"
            ).format(message=translate_runtime_error(message))
        )
        self.composition_phase_summary_label.setText(
            self.tr(
                "Structural or magnetic-order analysis failed: {message}"
            ).format(message=translate_runtime_error(message))
        )
        self.composition_phase_summary_label.show()
        self._requested_composition_view = ""
        self._update_summary()
        self._sync_phase_dimension_item()
        self._sync_magnetic_dimension_item()
        self._sync_chemical_sro_dimension_item()

    def _emit_composition_structures(self) -> None:
        if self._selected_phase_indices:
            self.selectStructuresSignal.emit(list(self._selected_phase_indices))

    def _on_target_group_selected(self, structure_indices: list[int]) -> None:
        self._selected_target_indices = [int(index) for index in structure_indices]
        count = len(self._selected_target_indices)
        self.target_selection_label.setText(
            self.tr("Selected chart point: {count:,} structures").format(
                count=count
            )
        )
        self.target_show_button.setEnabled(bool(self._selected_target_indices))

    def _emit_target_structures(self) -> None:
        if self._selected_target_indices:
            self.selectStructuresSignal.emit(list(self._selected_target_indices))

    def _apply_review_state(self) -> None:
        topic = self._selected_topic()
        state = self.review_state_selector.currentData()
        if topic is None or not isinstance(state, str):
            return
        self._review_states[self._review_state_key(topic)] = state
        row = self.slice_table.currentRow()
        if row >= 0:
            self.slice_table.setItem(
                row,
                4,
                QTableWidgetItem(self.review_state_selector.currentText()),
            )
        self._update_review_summary()

    def _excluded_review_indices(self) -> list[int]:
        """Collect all structure indices from topics marked Exclude later or Isolation candidate."""
        indices: set[int] = set()
        for topic in self._topics:
            state = self._review_states.get(
                self._review_state_key(topic), "pending"
            )
            if state in {"exclude", "isolate"}:
                indices.update(int(index) for index in topic.structure_indices)
        return sorted(indices)

    def _emit_excluded_review_structures(self) -> None:
        indices = self._excluded_review_indices()
        if indices:
            self.selectStructuresSignal.emit(indices)

    def _update_review_summary(self) -> None:
        update_review_summary(self)

    def _parse_target_points(self) -> tuple[float, ...]:
        return parse_target_points(self)

    def _parse_target_config_types(self) -> tuple[str, ...]:
        return parse_target_config_types(self)

    def _apply_composition_target(self) -> None:
        apply_composition_target(self)

    def _on_target_selection_changed(self) -> None:
        row = self.target_table.currentRow()
        item = self.target_table.item(row, 5) if row >= 0 else None
        value = item.data(Qt.ItemDataRole.UserRole) if item is not None else ()
        indices = value if isinstance(value, tuple) else ()
        self._selected_target_indices = list(indices)
        self.target_selection_label.setText(
            self.tr("Selected target point: {count:,} structures").format(
                count=len(indices)
            )
        )
        self.target_show_button.setEnabled(bool(indices))

    def _update_model_scope_summary(self, index: int = -1) -> None:
        update_model_scope_summary(self, index)

    def _on_model_error_row_activated(self, row: int, _column: int = 0) -> None:
        if not hasattr(self, "model_error_table"):
            return
        item = self.model_error_table.item(row, 0) if row >= 0 else None
        indices = item.data(Qt.ItemDataRole.UserRole) if item is not None else ()
        if isinstance(indices, (tuple, list)) and indices:
            self.selectStructuresSignal.emit([int(idx) for idx in indices])

    def set_result(self, result: AuditResult) -> None:
        render_started = perf_counter()
        render_timings_ms: dict[str, float] = {}
        stage_started = perf_counter()
        incoming_state_key = self._dataset_state_key(result)
        if (
            self._target_dataset_fingerprint
            and self._target_dataset_fingerprint != incoming_state_key
        ):
            self._target_configured = False
            self.target_table.setRowCount(0)
            self.target_chart.clear()
        self._target_dataset_fingerprint = incoming_state_key
        self._result = result
        self._all_slices = list(result.slices)
        self._dimensions = {
            dimension.id: dimension for dimension in result.dimensions
        }
        self._all_topics = self._build_topics()
        self._topics = self._build_review_topics(self._all_topics)
        render_timings_ms["topic_prepare"] = (
            perf_counter() - stage_started
        ) * 1000.0
        self._selected_chart_indices = []
        self._selected_composition_indices = []
        self.no_dataset_panel.hide()
        self.no_dataset_state.hide()
        self.audit_header.show()
        self.dashboard_body.show()
        self.page_tabs.setCurrentIndex(0)
        structure_count = result.overview_metrics.get(
            "structures", result.inputs.get("structure_count", 0)
        )
        if result.scope is not None:
            self.dataset_label.setText(
                self.tr(
                    "{dataset} · {scope} scope · {count}/{total} structures"
                ).format(
                    dataset=result.dataset_id,
                    scope=result.scope.kind.value,
                    count=result.scope.count,
                    total=result.scope.source_count,
                )
            )
        else:
            self.dataset_label.setText(
                self.tr("{dataset} · {count} structures").format(
                    dataset=result.dataset_id,
                    count=structure_count,
                )
            )
        run_meta = [self._generated_at_text(result.generated_at)]
        if result.ruleset_version:
            run_meta.append(
                self.tr("Rules {version}").format(
                    version=result.ruleset_version
                )
            )
        if result.fingerprints.dataset:
            run_meta.append(
                self.tr("Data {fingerprint}").format(
                    fingerprint=result.fingerprints.dataset[:10]
                )
            )
        if result.fingerprints.model:
            run_meta.append(
                self.tr("Model {fingerprint}").format(
                    fingerprint=result.fingerprints.model[:10]
                )
            )
        backend_timing = result.overview_metrics.get("timings_ms", {})
        if isinstance(backend_timing, Mapping):
            backend_total = float(backend_timing.get("total", 0.0) or 0.0)
            if backend_total > 0.0:
                run_meta.append(
                    self.tr("Audit {seconds} s").format(
                        seconds=f"{backend_total / 1000.0:.2f}"
                    )
                )
        self.generated_at_label.setText(" · ".join(run_meta))

        stage_started = perf_counter()
        self._update_label_availability()
        self._update_summary()
        self._populate_slice_table()
        self._populate_inventory_views()
        self._update_model_scope_summary()
        self._update_review_summary()
        render_timings_ms["dashboard_widgets"] = (
            perf_counter() - stage_started
        ) * 1000.0

        stage_started = perf_counter()
        self.dimension_list.blockSignals(True)
        self.dimension_list.clear()
        overview_title = self.tr("Overview")
        overview = QListWidgetItem(
            f"{overview_title}\n{self._topic_count_text(len(self._topics))}"
        )
        overview.setData(Qt.ItemDataRole.UserRole, _OVERVIEW)
        self.dimension_list.addItem(overview)
        self._sync_phase_dimension_item()
        self._sync_magnetic_dimension_item()
        self._sync_chemical_sro_dimension_item()
        if result.dimensions:
            for dimension in result.dimensions:
                status = self._status_text(dimension.status)
                topic_count = sum(
                    topic.dimension_id == dimension.id
                    for topic in self._all_topics
                )
                item = QListWidgetItem(
                    f"{self._dimension_title(dimension.id)}\n"
                    f"{status} · {self._topic_count_text(topic_count)}"
                )
                item.setData(Qt.ItemDataRole.UserRole, dimension.id)
                item.setToolTip(
                    self._localized_dimension_reason(dimension)
                    or self._dimension_title(dimension.id)
                )
                self.dimension_list.addItem(item)
        else:
            seen: set[str] = set()
            for audit_slice in self._all_slices:
                if audit_slice.dimension_id in seen:
                    continue
                seen.add(audit_slice.dimension_id)
                topic_count = sum(
                    topic.dimension_id == audit_slice.dimension_id
                    for topic in self._all_topics
                )
                item = QListWidgetItem(
                    f"{self._dimension_title(audit_slice.dimension_id)}\n"
                    f"{self._topic_count_text(topic_count)}"
                )
                item.setData(
                    Qt.ItemDataRole.UserRole, audit_slice.dimension_id
                )
                self.dimension_list.addItem(item)
        self.dimension_list.blockSignals(False)
        self.dimension_list.setCurrentRow(0)
        render_timings_ms["dimension_list"] = (
            perf_counter() - stage_started
        ) * 1000.0
        render_timings_ms["total"] = (perf_counter() - render_started) * 1000.0
        self._last_render_timings_ms = {
            key: round(value, 3) for key, value in render_timings_ms.items()
        }

        timing_lines: list[str] = []
        if isinstance(backend_timing, Mapping):
            timing_lines.append(
                self.tr("Backend total: {milliseconds} ms").format(
                    milliseconds=f"{float(backend_timing.get('total', 0.0) or 0.0):.1f}"
                )
            )
            stages = backend_timing.get("stages", {})
            if isinstance(stages, Mapping):
                timing_lines.extend(
                    f"{name}: {float(milliseconds):.1f} ms"
                    for name, milliseconds in sorted(
                        stages.items(),
                        key=lambda item: float(item[1]),
                        reverse=True,
                    )
                )
        for section_name in ("data_quality", "local_chemistry"):
            section = result.overview_metrics.get(section_name, {})
            section_timing = (
                section.get("timings_ms", {})
                if isinstance(section, Mapping)
                else {}
            )
            section_stages = (
                section_timing.get("stages", {})
                if isinstance(section_timing, Mapping)
                else {}
            )
            if isinstance(section_stages, Mapping) and section_stages:
                timing_lines.append(f"[{section_name}]")
                timing_lines.extend(
                    f"  {name}: {float(milliseconds):.1f} ms"
                    for name, milliseconds in sorted(
                        section_stages.items(),
                        key=lambda item: float(item[1]),
                        reverse=True,
                    )
                )
        timing_lines.append(
            self.tr("UI render: {milliseconds} ms").format(
                milliseconds=f"{render_timings_ms['total']:.1f}"
            )
        )
        self.generated_at_label.setToolTip("\n".join(timing_lines))
        logger.debug(
            "Training Set Audit UI timing: total={total:.1f} ms | {stages}",
            total=render_timings_ms["total"],
            stages=" | ".join(
                f"{key}={value:.1f} ms"
                for key, value in sorted(
                    (
                        (key, value)
                        for key, value in render_timings_ms.items()
                        if key != "total"
                    ),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ),
        )

    def _structure_count(self) -> int:
        if self._result is None:
            return 0
        return int(
            self._result.overview_metrics.get(
                "structures", self._result.inputs.get("structure_count", 0)
            )
            or 0
        )

    @staticmethod
    def _metric_value(audit_slice: AuditSlice, name: str) -> Any | None:
        for metric in audit_slice.metrics:
            if metric.name == name:
                return metric.value
        return None

    def _plot_by_id(self, plot_id: str) -> Mapping[str, Any] | None:
        if self._result is None:
            return None
        for dimension in self._result.dimensions:
            for plot in dimension.plots:
                if str(plot.get("id", "")) == plot_id:
                    return plot
        return None

    @staticmethod
    def _unique_indices(
        slices: list[AuditSlice] | tuple[AuditSlice, ...],
    ) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    int(index)
                    for audit_slice in slices
                    for index in audit_slice.structure_indices
                }
            )
        )

    def _compact_bin_labels(self, labels: list[str]) -> str:
        return compact_bin_labels(self, labels)

    def _build_topics(self) -> list[_AuditTopic]:
        return build_topics(self)

    def _build_review_topics(
        self, topics: list[_AuditTopic]
    ) -> list[_AuditTopic]:
        return build_review_topics(self, topics)

    def _review_state_key(self, topic: _AuditTopic) -> tuple[str, str]:
        return self._dataset_state_key(self._result), topic.id

    def _review_state_options(
        self, topic: _AuditTopic
    ) -> tuple[tuple[str, str], ...]:
        return review_state_options(self, topic)

    def _sync_review_state_selector(self, topic: _AuditTopic) -> None:
        current_state = self._review_states.get(
            self._review_state_key(topic), "pending"
        )
        self.review_state_selector.blockSignals(True)
        self.review_state_selector.clear()
        for label, value in self._review_state_options(topic):
            self.review_state_selector.addItem(label, userData=value)
        index = self.review_state_selector.findData(current_state)
        self.review_state_selector.setCurrentIndex(max(0, index))
        self.review_state_selector.blockSignals(False)

    def _topic_from_finding(
        self, finding, source_slices: tuple[AuditSlice, ...] = ()
    ) -> _AuditTopic:
        return topic_from_finding(self, finding, source_slices)

    def _localized_core_finding(self, finding) -> tuple[str, str, str, str]:
        return localized_core_finding(self, finding)

    def _label_range_topic(self, audit_slice: AuditSlice) -> _AuditTopic:
        return label_range_topic(self, audit_slice)

    def _composition_topic(
        self, plot_id: str, source_slices: list[AuditSlice]
    ) -> _AuditTopic:
        return composition_topic(self, plot_id, source_slices)

    def _local_chemistry_topic(
        self, group_id: str, source_slices: list[AuditSlice]
    ) -> _AuditTopic:
        return local_chemistry_topic(self, group_id, source_slices)

    def _pair_contact_topic(self, audit_slice: AuditSlice) -> _AuditTopic:
        return pair_contact_topic(self, audit_slice)

    def _fallback_topic(self, audit_slice: AuditSlice) -> _AuditTopic:
        return fallback_topic(audit_slice)

    def _generated_at_text(self, generated_at: str) -> str:
        compact = generated_at
        try:
            parsed = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc)
                compact = parsed.strftime("%Y-%m-%d %H:%M UTC")
            else:
                compact = parsed.strftime("%Y-%m-%d %H:%M")
        except (TypeError, ValueError):
            pass
        return self.tr("Generated {timestamp}").format(timestamp=compact)

    def _topic_count_text(self, count: int) -> str:
        if count == 1:
            return self.tr("{count} topic").format(count=count)
        return self.tr("{count} topics").format(count=count)

    def _overview_label_counts(self) -> dict[str, int]:
        return overview_label_counts(self)

    def _update_label_availability(self) -> None:
        update_label_availability(self)

    def _selected_dimension_id(self) -> str:
        item = self.dimension_list.currentItem()
        if item is None:
            return _OVERVIEW
        value = item.data(Qt.ItemDataRole.UserRole)
        return value if isinstance(value, str) else _OVERVIEW

    def _apply_dimension_filter(self, row: int) -> None:
        del row
        self._update_analysis(self._selected_dimension_id())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "slice_table"):
            self._update_responsive_columns(event.size().width())
        if hasattr(self, "cooccurrence_table"):
            QTimer.singleShot(0, self._resize_overview_matrix)

    def _update_responsive_columns(self, width: int) -> None:
        self.slice_table.setColumnHidden(3, width < _DIMENSION_COLUMN_MIN_WIDTH)
        self.slice_table.setColumnHidden(2, width < 650)

    def _resize_overview_matrix(self) -> None:
        resize_overview_matrix(self)

    def _update_dataset_facts(self, inventory: DatasetInventory | None) -> None:
        update_dataset_facts(self, inventory)

    def _update_summary(self) -> None:
        update_summary(self)

    def _update_element_overview(
        self, inventory: DatasetInventory | None
    ) -> None:
        update_element_overview(self, inventory)

    def _populate_overview_matrix(self) -> None:
        populate_overview_matrix(self)

    def _on_overview_matrix_cell_clicked(self, row: int, column: int) -> None:
        on_overview_matrix_cell_clicked(self, row, column)

    def _clear_overview_element_filter(self) -> None:
        clear_overview_element_filter(self)

    def _update_overview_selection_status(self) -> None:
        update_overview_selection_status(self)

    def _populate_overview_element_sets(self) -> None:
        populate_overview_element_sets(self)

    def _on_overview_element_set_selected(self) -> None:
        on_overview_element_set_selected(self)

    def _update_analysis(self, dimension_id: str) -> None:
        update_analysis(self, dimension_id)

    def _set_local_chemistry_controls_visible(self, visible: bool) -> None:
        self.local_scope_selector.setVisible(visible)
        self.local_center_label.setVisible(visible)
        self.local_center_selector.setVisible(visible)

    def _configure_local_chemistry_selectors(self) -> None:
        configure_local_chemistry_selectors(self)

    def _populate_local_center_selector(
        self, preferred: str | None = None
    ) -> None:
        populate_local_center_selector(self, preferred)

    def _selected_local_chemistry_plots(self) -> list[dict[str, Any]]:
        scope = self.local_scope_selector.currentData()
        center = self.local_center_selector.currentData()
        return [
            plot
            for plot in self._local_chemistry_plots
            if plot.get("scope") == scope
            and plot.get("center_element") == center
        ]

    def _on_local_scope_changed(self, index: int) -> None:
        del index
        preferred_center = self.local_center_selector.currentData()
        self._populate_local_center_selector(
            preferred_center if isinstance(preferred_center, str) else None
        )
        self._refresh_local_chemistry_analysis()

    def _on_local_center_changed(self, index: int) -> None:
        del index
        self._refresh_local_chemistry_analysis()

    def _refresh_local_chemistry_analysis(self) -> None:
        refresh_local_chemistry_analysis(self)

    def _local_chemistry_status_text(self) -> str:
        return local_chemistry_status_text(self)

    def _local_metric_kind(self, plot: Mapping[str, Any]) -> str:
        return local_metric_kind(plot)

    def _local_neighbor_element(self, plot: Mapping[str, Any]) -> str:
        return local_neighbor_element(plot)

    def _local_metric_label(self, plot: Mapping[str, Any]) -> str:
        return local_metric_label(self, plot)

    def _plot_selector_text(self, plot: Mapping[str, Any]) -> str:
        return plot_selector_text(self, plot)

    def _localized_dimension_reason(self, dimension: AuditDimension) -> str:
        return localized_dimension_reason(self, dimension)

    def _localized_plot_text(self, text: str, plot_id: str) -> str:
        return localized_plot_text(self, text, plot_id)

    def _localized_plot(self, plot: Mapping[str, Any]) -> dict[str, Any]:
        return localized_plot(self, plot)

    def _show_selected_plot(self, index: int = -1) -> None:
        if index < 0:
            index = self.plot_selector.currentIndex()
        plot = (
            self._active_plots[index]
            if 0 <= index < len(self._active_plots)
            else {}
        )
        if plot.get("kind"):
            self.chart_widget.set_plot(plot)
        else:
            self.chart_widget.clear()
        self.chart_widget.setVisible(bool(plot.get("kind")))
        self._selected_chart_indices = []
        self.chart_selection_label.clear()
        self.chart_send_button.setEnabled(False)
        show_ward = plot.get("id") == WARD_PLOT_ID and self._result is not None
        self.ward_summary_label.setVisible(show_ward)
        self.ward_table.setVisible(show_ward)
        if show_ward:
            self._populate_ward_table(plot)

    def _populate_ward_table(self, plot) -> None:
        populate_ward_table(self, plot)

    def _on_ward_row_selected(self) -> None:
        item = self.ward_table.item(self.ward_table.currentRow(), 0)
        if item is not None:
            self._on_chart_group_selected(
                [item.data(Qt.ItemDataRole.UserRole)]
            )

    def _on_chart_group_selected(self, structure_indices: list[int]) -> None:
        self._selected_chart_indices = [int(index) for index in structure_indices]
        count = len(structure_indices)
        self.chart_selection_label.setText(
            self.tr("Chart selection: {count} structures").format(count=count)
        )
        self._set_fitted_button_text(
            self.chart_send_button,
            self.tr("Show {count} structures").format(count=count),
        )
        self.chart_send_button.setEnabled(bool(structure_indices))

    def _emit_chart_structures(self) -> None:
        if self._selected_chart_indices:
            self.selectStructuresSignal.emit(list(self._selected_chart_indices))

    def _populate_slice_table(self) -> None:
        populate_slice_table(self)

    def _selected_topic(self) -> _AuditTopic | None:
        row = self.slice_table.currentRow()
        item = self.slice_table.item(row, 0) if row >= 0 else None
        if item is None:
            return None
        value = item.data(Qt.ItemDataRole.UserRole)
        return value if isinstance(value, _AuditTopic) else None

    def _clear_evidence(self) -> None:
        self.selected_topic_label.setText(
            self.tr("Select a review topic to see the evidence.")
        )
        self.observed_label.clear()
        self.interpretation_label.clear()
        self.limit_label.clear()
        self._set_fitted_button_text(
            self.send_button,
            self.tr("Show {count} structures in Dataset Display").format(
                count=0
            ),
        )
        self.send_button.setEnabled(False)
        if hasattr(self, "send_to_make_dataset_button"):
            self.send_to_make_dataset_button.setEnabled(False)
        self.view_distribution_button.setEnabled(False)

    def _on_slice_selection_changed(self) -> None:
        topic = self._selected_topic()
        if topic is None:
            self._clear_evidence()
            return
        self.selected_topic_label.setText(topic.title)
        self.observed_label.setPlainText(topic.observed)
        self.interpretation_label.setPlainText(topic.interpretation)
        self.limit_label.setPlainText(topic.limit)
        count = len(topic.structure_indices)
        self._set_fitted_button_text(
            self.send_button,
            self.tr("Show {count} structures in Dataset Display").format(
                count=count
            ),
        )
        self.send_button.setEnabled(bool(topic.structure_indices))
        if hasattr(self, "send_to_make_dataset_button"):
            self.send_to_make_dataset_button.setEnabled(bool(topic.structure_indices))
        self.view_distribution_button.setEnabled(bool(topic.plot_id))
        self._sync_review_state_selector(topic)

    def _emit_selected_structures(self) -> None:
        topic = self._selected_topic()
        if topic is not None and topic.structure_indices:
            self.selectStructuresSignal.emit(list(topic.structure_indices))

    def _emit_topic_to_make_dataset(self) -> None:
        topic = self._selected_topic()
        if topic is not None and topic.structure_indices:
            self.sendToMakeDatasetSignal.emit(
                list(topic.structure_indices),
                topic.title,
            )

    def _show_selected_topic_distribution(self) -> None:
        topic = self._selected_topic()
        if topic is None or not topic.plot_id:
            return
        target_row = 0
        for row in range(self.dimension_list.count()):
            item = self.dimension_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == topic.dimension_id:
                target_row = row
                break
        self.dimension_list.setCurrentRow(target_row)

        if topic.dimension_id == "local_chemistry":
            plot = self._plot_by_id(topic.plot_id) or {}
            scope_index = self.local_scope_selector.findData(plot.get("scope"))
            if scope_index >= 0:
                self.local_scope_selector.setCurrentIndex(scope_index)
            center_index = self.local_center_selector.findData(
                plot.get("center_element")
            )
            if center_index >= 0:
                self.local_center_selector.setCurrentIndex(center_index)

        target_plot = next(
            (
                index
                for index, plot in enumerate(self._active_plots)
                if str(plot.get("id", "")) == topic.plot_id
            ),
            -1,
        )
        if target_plot >= 0:
            self.plot_selector.setCurrentIndex(target_plot)
            self._show_selected_plot(target_plot)
        self.page_tabs.setCurrentIndex(1)
        self.data_map_tabs.setCurrentIndex(1)

    def _dimension_title(self, dimension_id: str) -> str:
        return dimension_title(self, dimension_id)

    def _phase_evidence_status_text(self) -> str:
        return phase_evidence_status_text(self)

    def _phase_evidence_plots(self) -> list[dict[str, Any]]:
        return phase_evidence_plots(self)

    def _magnetic_evidence_status_text(self) -> str:
        return magnetic_evidence_status_text(self)

    def _magnetic_evidence_plots(self) -> list[dict[str, Any]]:
        return magnetic_evidence_plots(self)

    def _chemical_sro_display_name(self, label: str) -> str:
        return chemical_sro_display_name(self, label)

    def _chemical_sro_evidence_status_text(self) -> str:
        return chemical_sro_evidence_status_text(self)

    def _chemical_sro_evidence_plots(self) -> list[dict[str, Any]]:
        return chemical_sro_evidence_plots(self)

    def _sync_chemical_sro_dimension_item(self) -> None:
        sync_chemical_sro_dimension_item(self)

    def _update_magnetic_sro_panel(
        self,
        *,
        visible: bool,
        chemical_only: bool = False,
    ) -> None:
        update_magnetic_sro_panel(
            self,
            visible=visible,
            chemical_only=chemical_only,
        )

    def _refresh_magnetic_sro_table(self) -> None:
        refresh_magnetic_sro_table(self)

    def _on_magnetic_sro_row_selected(self) -> None:
        on_magnetic_sro_row_selected(self)

    def _sync_phase_dimension_item(self) -> None:
        sync_phase_dimension_item(self)

    def _sync_magnetic_dimension_item(self) -> None:
        sync_magnetic_dimension_item(self)

    def _topic_category_text(self, category: str) -> str:
        return topic_category_text(self, category)

    def _status_text(self, status: AuditStatus) -> str:
        return status_text(self, status)

    def _connect_chart_export(self, chart: AuditChartWidget) -> None:
        """Route a chart's compact export menu to the page-level dialogs."""
        chart.exportImageRequested.connect(
            lambda current=chart: self._export_chart_image(current)
        )
        chart.exportDataRequested.connect(
            lambda current=chart: self._export_chart_data(current)
        )

    @staticmethod
    def _chart_export_stem(chart: AuditChartWidget) -> str:
        stem = re.sub(r"[^0-9A-Za-z._-]+", "_", chart.plot_id).strip("._-")
        return stem or "audit_chart"

    def _export_chart_image(self, chart: AuditChartWidget) -> None:
        if not chart.has_data:
            MessageManager.send_info_message(
                self.tr("Select a chart before exporting an image.")
            )
            return
        path = call_path_dialog(
            self,
            self.tr("Export audit chart image"),
            "file",
            default_filename=f"{self._chart_export_stem(chart)}.png",
            file_filter=self.tr("PNG images (*.png)"),
        )
        if not path:
            return
        target = Path(path).with_suffix(".png")
        try:
            chart.save_png(target, scale=2.0)
        except Exception:
            logger.exception("Failed to export audit chart image")
            MessageManager.send_warning_message(
                self.tr("Failed to export chart image.")
            )
            return
        MessageManager.send_info_message(
            self.tr("Chart image exported to: {path}").format(path=target)
        )

    def _export_chart_data(self, chart: AuditChartWidget) -> None:
        if not chart.has_data:
            MessageManager.send_info_message(
                self.tr("Select a chart before exporting plotting data.")
            )
            return
        path = call_path_dialog(
            self,
            self.tr("Export audit chart plotting data"),
            "file",
            default_filename=f"{self._chart_export_stem(chart)}.csv",
            file_filter=self.tr("CSV files (*.csv)"),
        )
        if not path:
            return
        target = Path(path).with_suffix(".csv")
        try:
            chart.write_csv(target)
        except Exception:
            logger.exception("Failed to export audit chart plotting data")
            MessageManager.send_warning_message(
                self.tr("Failed to export plotting data.")
            )
            return
        MessageManager.send_info_message(
            self.tr("Plotting data exported to: {path}").format(path=target)
        )

    def export_report(self, path: str | Path) -> None:
        """Export the current audit result as a static HTML report."""
        if self._result is None:
            raise ValueError("No audit result is loaded.")
        write_audit_report_html(self._result, path)

    def _choose_and_export_report(self) -> None:
        if self._result is None:
            MessageManager.send_info_message(
                self.tr("Run Training Set Audit before exporting a report.")
            )
            return
        path = call_path_dialog(
            self,
            self.tr("Export Training Set Audit report"),
            "file",
            default_filename="training_set_check.html",
        )
        if not path:
            return
        self.export_report(path)
        MessageManager.send_info_message(
            self.tr("Training Set Audit report exported to: {path}").format(
                path=path
            )
        )

    def _can_direct_import_workflow(self) -> bool:
        """Return True when a host (e.g. MainWindow) can receive imported workflows."""
        host = self.window()
        if (
            host is not None
            and host is not self
            and callable(getattr(host, "import_workflow_to_make_dataset", None))
        ):
            return True
        try:
            method = QMetaMethod.fromSignal(self.workflowImportRequested)
            if method.isValid() and self.isSignalConnected(method):
                return True
        except Exception:
            pass
        return False

    def create_ai_prompt_pack_dialog(self, *, allow_direct_import: bool | None = None):
        """Build an AI L1 prompt-pack dialog preloaded with the current audit."""
        from NepTrainKit.ui.widgets.ai_assistant_dialog import (
            AIPromptPackDialog,
        )

        direct_import = (
            self._can_direct_import_workflow()
            if allow_direct_import is None
            else bool(allow_direct_import)
        )
        dialog = AIPromptPackDialog(
            self,
            audit_run=self._result,
            allow_direct_import=direct_import,
            initial_tab=0,
        )
        dialog.workflowImportRequested.connect(self.workflowImportRequested.emit)
        return dialog

    def _open_ai_prompt_pack_dialog(self, _checked: bool = False) -> None:
        if self._result is None:
            MessageManager.send_info_message(
                self.tr(
                    "Run Training Set Audit before generating an AI prompt pack."
                )
            )
            return
        dialog = self.create_ai_prompt_pack_dialog()
        dialog.exec()

    def _apply_stylesheet(self) -> None:
        apply_audit_stylesheet(self)
