#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Top-level UI construction and overview tab builder for Training Set Audit."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    FluentIcon,
    PrimaryPushButton,
    PushButton,
    TableWidget,
    ToolButton,
)

from NepTrainKit.ui.pages.training_set_audit_overview import (
    OVERVIEW_HEAT_COLORS as _OVERVIEW_HEAT_COLORS,
    MatrixItemDelegate as _MatrixItemDelegate,
)
from NepTrainKit.ui.views.audit.stylesheet import resolve_tr
from NepTrainKit.ui.views.audit.tabs_builder import (
    build_data_map_tab,
    build_review_tab,
    build_target_tab,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


def add_metric(
    owner: Any,
    layout: QHBoxLayout,
    label_text: str,
    value_text: str,
    *,
    last: bool = False,
) -> tuple[QLabel, QLabel]:
    """Append one KPI cell to the overview metric band."""
    cell = QWidget(owner.metric_band)
    cell.setObjectName("auditMetricCell")
    cell.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    cell_layout = QVBoxLayout(cell)
    cell_layout.setContentsMargins(10, 0, 10, 0)
    cell_layout.setSpacing(1)
    value = QLabel(value_text, cell)
    value.setObjectName("metricValue")
    value.setAlignment(Qt.AlignmentFlag.AlignCenter)
    value.setMinimumWidth(0)
    value.setWordWrap(True)
    value.setSizePolicy(
        QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
    )
    label = QLabel(label_text, cell)
    label.setObjectName("metricLabel")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setWordWrap(True)
    label.setMinimumWidth(0)
    label.setSizePolicy(
        QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
    )
    cell_layout.addWidget(value)
    cell_layout.addWidget(label)
    layout.addWidget(cell, stretch=1)
    if not last:
        divider = QFrame(owner.metric_band)
        divider.setObjectName("metricDivider")
        divider.setFrameShape(QFrame.Shape.VLine)
        layout.addWidget(divider)
    return value, label


def add_evidence_block(
    layout: QGridLayout,
    column: int,
    title: str,
    parent: QWidget,
) -> QTextEdit:
    """Create one titled read-only text column inside the evidence panel."""
    heading = QLabel(title, parent)
    heading.setObjectName("evidenceHeading")
    text = QTextEdit(parent)
    text.setObjectName("evidenceText")
    text.setReadOnly(True)
    text.setAcceptRichText(False)
    text.setMinimumHeight(74)
    text.setMaximumHeight(96)
    layout.addWidget(heading, 1, column)
    layout.addWidget(text, 2, column)
    return text


def _build_no_dataset_panel(owner: Any, root: QVBoxLayout) -> None:
    _tr = resolve_tr(owner)
    owner.no_dataset_panel = QFrame(owner)
    owner.no_dataset_panel.setObjectName("auditNoDatasetPanel")
    no_dataset_layout = QVBoxLayout(owner.no_dataset_panel)
    no_dataset_layout.setContentsMargins(28, 28, 28, 28)
    no_dataset_layout.setSpacing(10)
    no_dataset_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

    owner.no_dataset_state = QLabel(
        QCoreApplication.translate("TrainingSetAuditWidget", "No dataset loaded"),
        owner.no_dataset_panel,
    )
    owner.no_dataset_state.setObjectName("auditNoDatasetState")
    owner.no_dataset_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
    owner.no_dataset_state.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Minimum,
    )
    owner.no_dataset_hint = QLabel(
        _tr(
            "Open a structure or result file in NEP Dataset Display before running checks."
        ),
        owner.no_dataset_panel,
    )
    owner.no_dataset_hint.setObjectName("auditNoDatasetHint")
    owner.no_dataset_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
    owner.no_dataset_hint.setWordWrap(True)
    owner.no_dataset_hint.setMinimumWidth(360)
    owner.no_dataset_hint.setMaximumWidth(480)
    owner.no_dataset_hint.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Minimum,
    )
    owner.no_dataset_action_button = PrimaryPushButton(
        _tr("Open dataset"), owner.no_dataset_panel
    )
    owner.no_dataset_action_button.setAccessibleName(_tr("Open dataset"))
    owner.no_dataset_action_button.clicked.connect(owner.requestDatasetOpenSignal)
    no_dataset_layout.addWidget(owner.no_dataset_state)
    no_dataset_layout.addWidget(owner.no_dataset_hint)
    no_dataset_layout.addWidget(
        owner.no_dataset_action_button,
        alignment=Qt.AlignmentFlag.AlignHCenter,
    )
    owner.retry_audit_button = PrimaryPushButton(FluentIcon.SYNC, _tr("Re-run checks"), owner.no_dataset_panel)
    owner.retry_audit_button.clicked.connect(owner.rerunAuditSignal.emit)
    no_dataset_layout.addWidget(owner.retry_audit_button, alignment=Qt.AlignmentFlag.AlignHCenter)
    owner.no_dataset_panel.setMinimumWidth(430)
    owner.no_dataset_panel.setMaximumWidth(560)
    root.addWidget(
        owner.no_dataset_panel,
        stretch=1,
        alignment=Qt.AlignmentFlag.AlignCenter,
    )


def _build_header(owner: Any) -> None:
    _tr = resolve_tr(owner)
    owner.audit_header = QFrame(owner)
    owner.audit_header.setObjectName("auditHeader")
    header_layout = QHBoxLayout(owner.audit_header)
    header_layout.setContentsMargins(14, 10, 12, 10)
    header_layout.setSpacing(12)

    header_text = QVBoxLayout()
    header_text.setContentsMargins(0, 0, 0, 0)
    header_text.setSpacing(2)
    owner.header_label = QLabel(_tr("Training Set Audit"), owner.audit_header)
    owner.header_label.setObjectName("auditTitle")
    owner.dataset_label = QLabel(
        QCoreApplication.translate("TrainingSetAuditWidget", "No dataset loaded"),
        owner.audit_header,
    )
    owner.dataset_label.setObjectName("auditDataset")
    owner.dataset_label.setWordWrap(True)
    owner.dataset_label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse
    )
    header_text.addWidget(owner.header_label)
    header_text.addWidget(owner.dataset_label)
    owner.generated_at_label = QLabel("", owner.audit_header)
    owner.generated_at_label.setObjectName("auditGeneratedAt")
    header_text.addWidget(owner.generated_at_label)
    header_layout.addLayout(header_text, stretch=1)

    owner.rerun_button = PrimaryPushButton(
        FluentIcon.SYNC,
        _tr("Re-run checks"),
        owner.audit_header,
    )
    owner.rerun_button.clicked.connect(owner.rerunAuditSignal.emit)
    owner.export_report_button = PushButton(
        FluentIcon.SAVE,
        _tr("Export HTML report"),
        owner.audit_header,
    )
    owner.export_report_button.clicked.connect(owner._choose_and_export_report)
    header_layout.addWidget(owner.rerun_button)
    header_layout.addWidget(owner.export_report_button)


def _build_overview_tab(owner: Any) -> None:
    _tr = resolve_tr(owner)
    summary_tab = QWidget(owner.page_tabs)
    summary_layout = QVBoxLayout(summary_tab)
    summary_layout.setContentsMargins(0, 10, 0, 0)
    summary_layout.setSpacing(10)
    owner.summary_tab = summary_tab
    summary_layout.addWidget(owner.audit_header)

    owner.metric_band = QFrame(summary_tab)
    owner.metric_band.setObjectName("auditMetricBand")
    metric_layout = QHBoxLayout(owner.metric_band)
    metric_layout.setContentsMargins(14, 8, 14, 8)
    metric_layout.setSpacing(0)
    owner.metric_structure_value, owner.metric_structure_label = owner._add_metric(
        metric_layout, _tr("Structures"), "0"
    )
    owner.metric_context_value, owner.metric_context_label = owner._add_metric(
        metric_layout, _tr("Label availability"), "E — · F — · V —"
    )
    metric_layout.setStretchFactor(owner.metric_context_value.parentWidget(), 2)
    owner.metric_findings_value, owner.metric_findings_label = owner._add_metric(
        metric_layout, _tr("Exact composition points"), "0"
    )
    owner.metric_dimension_value, owner.metric_dimension_label = owner._add_metric(
        metric_layout, _tr("Elements"), "—"
    )
    owner.fact_total_atoms_value, owner.fact_total_atoms_label = owner._add_metric(
        metric_layout,
        _tr("Total atoms"),
        "—",
    )
    owner.fact_atom_range_value, owner.fact_atom_range_label = owner._add_metric(
        metric_layout,
        _tr("Atoms per structure"),
        "—",
    )
    owner.fact_atom_center_value, owner.fact_atom_center_label = owner._add_metric(
        metric_layout,
        _tr("Mean / median atoms"),
        "—",
        last=True,
    )
    summary_layout.addWidget(owner.metric_band)

    actions = QHBoxLayout()
    owner.overview_review_button = PushButton(_tr("Review queue"), summary_tab)
    owner.overview_review_button.clicked.connect(lambda: owner.page_tabs.setCurrentIndex(2))
    actions.addWidget(owner.overview_review_button)
    owner.label_gap_buttons = {}
    for label in ("energy", "force", "virial"):
        button = PushButton(summary_tab)
        button.clicked.connect(lambda _, key=label: owner.selectStructuresSignal.emit(list(owner._label_gaps[key])))
        actions.addWidget(button)
        owner.label_gap_buttons[label] = button
    actions.addStretch(1)
    owner.matrix_toggle = PushButton(_tr("Element co-occurrence map"), summary_tab)
    owner.matrix_toggle.setCheckable(True)
    actions.addWidget(owner.matrix_toggle)
    summary_layout.addLayout(actions)

    owner.simple_overview = QFrame(summary_tab)
    owner.simple_overview.setObjectName("auditElementSetsPanel")
    compact = QVBoxLayout(owner.simple_overview)
    compact.setContentsMargins(16, 14, 16, 14)
    owner.single_set_label = QLabel(owner.simple_overview)
    owner.single_set_label.setObjectName("panelTitle")
    compact.addWidget(owner.single_set_label)
    owner.review_shortcuts = []
    for row in range(3):
        button = PushButton(owner.simple_overview)
        button.clicked.connect(lambda _, index=row: owner._open_review_topic(index))
        owner.review_shortcuts.append(button)
        compact.addWidget(button)
    summary_layout.addWidget(owner.simple_overview)

    owner.overview_columns = QBoxLayout(QBoxLayout.Direction.LeftToRight)
    owner.overview_columns.setContentsMargins(0, 0, 0, 0)
    owner.overview_columns.setSpacing(10)

    owner.cooccurrence_panel = QFrame(summary_tab)
    owner.cooccurrence_panel.setObjectName("auditCooccurrencePanel")
    cooccurrence_layout = QVBoxLayout(owner.cooccurrence_panel)
    cooccurrence_layout.setContentsMargins(14, 12, 14, 12)
    cooccurrence_layout.setSpacing(7)
    cooccurrence_header = QHBoxLayout()
    cooccurrence_text = QVBoxLayout()
    cooccurrence_title = QLabel(
        _tr("Element co-occurrence map"), owner.cooccurrence_panel
    )
    cooccurrence_title.setObjectName("panelTitle")
    owner.cooccurrence_hint = QLabel(
        _tr(
            "Upper triangle: global pair co-occurrence · Diagonal: element presence · "
            "Select an upper pair to reveal related third and fourth elements below"
        ),
        owner.cooccurrence_panel,
    )
    owner.cooccurrence_hint.setObjectName("panelHint")
    owner.cooccurrence_hint.setWordWrap(True)
    cooccurrence_text.addWidget(cooccurrence_title)
    cooccurrence_text.addWidget(owner.cooccurrence_hint)
    cooccurrence_header.addLayout(cooccurrence_text, stretch=1)
    owner.pair_coverage_label = QLabel("—", owner.cooccurrence_panel)
    owner.pair_coverage_label.setObjectName("coverageBadge")
    owner.pair_coverage_label.setWordWrap(True)
    owner.pair_coverage_label.setMaximumWidth(300)
    owner.pair_coverage_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    cooccurrence_header.addWidget(
        owner.pair_coverage_label,
        alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
    )
    cooccurrence_layout.addLayout(cooccurrence_header)
    owner.order_summary_layout = QHBoxLayout()
    owner.order_summary_layout.setContentsMargins(0, 2, 0, 2)
    owner.order_summary_layout.setSpacing(6)
    owner.order_summary_values = {}
    for key, label in (
        ("1", _tr("Unary")),
        ("2", _tr("Binary")),
        ("3", _tr("Ternary")),
        ("4+", _tr("Quaternary+")),
    ):
        card = QFrame(owner.cooccurrence_panel)
        card.setObjectName("overviewOrderCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(9, 5, 9, 5)
        card_layout.setSpacing(0)
        value = QLabel("—", card)
        value.setObjectName("overviewOrderValue")
        caption = QLabel(label, card)
        caption.setObjectName("overviewOrderLabel")
        card_layout.addWidget(value)
        card_layout.addWidget(caption)
        owner.order_summary_values[key] = value
        owner.order_summary_layout.addWidget(card, stretch=1)
    cooccurrence_layout.addLayout(owner.order_summary_layout)

    heat_legend = QHBoxLayout()
    heat_legend.setContentsMargins(0, 0, 0, 0)
    heat_legend.setSpacing(3)
    heat_legend.addStretch(1)
    heat_legend.addWidget(
        QLabel(_tr("Relative count"), owner.cooccurrence_panel)
    )
    heat_legend.addWidget(QLabel(_tr("Low"), owner.cooccurrence_panel))
    owner.heat_legend_bar = QFrame(owner.cooccurrence_panel)
    owner.heat_legend_bar.setObjectName("overviewHeatLegend")
    owner.heat_legend_bar.setAccessibleName(_tr("Relative count color scale"))
    heat_legend_bar_layout = QHBoxLayout(owner.heat_legend_bar)
    heat_legend_bar_layout.setContentsMargins(0, 0, 0, 0)
    heat_legend_bar_layout.setSpacing(0)
    for color in _OVERVIEW_HEAT_COLORS:
        swatch = QFrame(owner.heat_legend_bar)
        swatch.setFixedSize(20, 9)
        swatch.setStyleSheet(f"background: {color}; border: 0;")
        heat_legend_bar_layout.addWidget(swatch)
    heat_legend.addWidget(owner.heat_legend_bar)
    heat_legend.addWidget(QLabel(_tr("High"), owner.cooccurrence_panel))
    heat_legend.addStretch(1)
    cooccurrence_layout.addLayout(heat_legend)

    owner.matrix_selection_label = QLabel(
        _tr("Filter: none · Click a cell"),
        owner.cooccurrence_panel,
    )
    owner.matrix_selection_label.setObjectName("matrixSelectionStatus")
    owner.matrix_selection_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    owner.matrix_selection_label.setWordWrap(True)
    cooccurrence_layout.addWidget(owner.matrix_selection_label)

    owner.cooccurrence_table = TableWidget(owner.cooccurrence_panel)
    owner.cooccurrence_table.setObjectName("elementCooccurrenceTable")
    default_matrix_delegate = owner.cooccurrence_table.delegate
    matrix_delegate = _MatrixItemDelegate(owner.cooccurrence_table)
    owner.cooccurrence_table.delegate = matrix_delegate
    owner.cooccurrence_table.setItemDelegate(matrix_delegate)
    default_matrix_delegate.deleteLater()
    owner.cooccurrence_table.setEditTriggers(
        QAbstractItemView.EditTrigger.NoEditTriggers
    )
    owner.cooccurrence_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.cooccurrence_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectItems
    )
    owner.cooccurrence_table.setShowGrid(True)
    owner.cooccurrence_table.setAlternatingRowColors(False)
    owner.cooccurrence_table.setCheckedColor(
        QColor(Qt.GlobalColor.transparent),
        QColor(Qt.GlobalColor.transparent),
    )
    owner.cooccurrence_table.setMinimumHeight(260)
    owner.cooccurrence_table.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    owner.cooccurrence_table.setVerticalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    owner.cooccurrence_table.verticalHeader().setDefaultSectionSize(26)
    owner.cooccurrence_table.horizontalHeader().setDefaultSectionSize(26)
    owner.cooccurrence_table.horizontalHeader().setMinimumSectionSize(18)
    owner.cooccurrence_table.verticalHeader().setMinimumSectionSize(18)
    owner.cooccurrence_table.cellClicked.connect(
        owner._on_overview_matrix_cell_clicked
    )
    owner.cooccurrence_table.cellActivated.connect(
        owner._on_overview_matrix_cell_clicked
    )
    cooccurrence_layout.addWidget(owner.cooccurrence_table, stretch=1)
    owner.overview_columns.addWidget(owner.cooccurrence_panel, stretch=3)

    owner.element_sets_panel = QFrame(summary_tab)
    owner.element_sets_panel.setObjectName("auditElementSetsPanel")
    element_sets_layout = QVBoxLayout(owner.element_sets_panel)
    element_sets_layout.setContentsMargins(14, 12, 14, 12)
    element_sets_layout.setSpacing(7)
    element_sets_title = QLabel(
        _tr("Main element sets"), owner.element_sets_panel
    )
    element_sets_title.setObjectName("panelTitle")
    owner.element_sets_summary_label = QLabel("", owner.element_sets_panel)
    owner.element_sets_summary_label.setObjectName("panelHint")
    owner.element_sets_summary_label.setWordWrap(True)
    owner.clear_element_filter_button = PushButton(
        _tr("Show all element sets"), owner.element_sets_panel
    )
    owner.clear_element_filter_button.clicked.connect(
        owner._clear_overview_element_filter
    )
    owner.clear_element_filter_button.hide()
    owner.view_element_set_button = PrimaryPushButton(
        _tr("View selected structures"), owner.element_sets_panel
    )
    owner.view_element_set_button.setEnabled(False)
    owner.view_element_set_button.setToolTip(
        _tr("Select an element set or a matrix cell first")
    )
    owner.view_element_set_button.clicked.connect(
        lambda: owner.selectStructuresSignal.emit(
            list(owner._selected_overview_indices)
        )
    )
    # Keep the action beside the list title instead of floating below a
    # mostly empty table.
    element_sets_header_row = QHBoxLayout()
    element_sets_header_row.setContentsMargins(0, 0, 0, 0)
    element_sets_header_row.addWidget(element_sets_title)
    element_sets_header_row.addStretch(1)
    element_sets_header_row.addWidget(owner.view_element_set_button)
    element_sets_layout.addLayout(element_sets_header_row)
    element_sets_layout.addWidget(owner.element_sets_summary_label)
    element_sets_layout.addWidget(
        owner.clear_element_filter_button,
        alignment=Qt.AlignmentFlag.AlignLeft,
    )
    owner.element_sets_table = TableWidget(owner.element_sets_panel)
    owner.element_sets_table.setObjectName("overviewElementSetsTable")
    owner.element_sets_table.setColumnCount(3)
    owner.element_sets_table.setHorizontalHeaderLabels(
        [_tr("Element set"), _tr("Structures"), _tr("Share")]
    )
    owner.element_sets_table.setEditTriggers(
        QAbstractItemView.EditTrigger.NoEditTriggers
    )
    owner.element_sets_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    owner.element_sets_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.element_sets_table.setShowGrid(False)
    owner.element_sets_table.setAlternatingRowColors(True)
    owner.element_sets_table.setVerticalScrollMode(
        QAbstractItemView.ScrollMode.ScrollPerPixel
    )
    owner.element_sets_table.setVerticalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAsNeeded
    )
    owner.element_sets_table.verticalHeader().setVisible(False)
    owner.element_sets_table.verticalHeader().setDefaultSectionSize(30)
    element_sets_header = owner.element_sets_table.horizontalHeader()
    element_sets_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    element_sets_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
    element_sets_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    owner.element_sets_table.itemSelectionChanged.connect(
        owner._on_overview_element_set_selected
    )
    element_sets_layout.addWidget(owner.element_sets_table, stretch=1)
    owner.overview_columns.addWidget(owner.element_sets_panel, stretch=2)
    summary_layout.addLayout(owner.overview_columns, stretch=1)
    owner.matrix_toggle.toggled.connect(owner.cooccurrence_panel.setVisible)
    owner.matrix_toggle.toggled.connect(owner.element_sets_panel.setVisible)
    owner.matrix_toggle.toggled.connect(owner.simple_overview.setHidden)

    _build_findings_and_evidence_panels(owner, summary_tab)
    owner.page_tabs.addTab(
        summary_tab,
        QCoreApplication.translate("TrainingSetAuditWidget", "Overview"),
    )


def _build_findings_and_evidence_panels(owner: Any, summary_tab: QWidget) -> None:
    _tr = resolve_tr(owner)
    owner.findings_panel = QFrame(summary_tab)
    owner.findings_panel.setObjectName("auditFindingsPanel")
    findings_layout = QVBoxLayout(owner.findings_panel)
    findings_layout.setContentsMargins(12, 10, 12, 10)
    findings_layout.setSpacing(6)
    findings_title = QLabel(_tr("Review first"), owner.findings_panel)
    findings_title.setObjectName("panelTitle")
    findings_hint = QLabel(
        _tr(
            "Related low-frequency bins are grouped into one topic instead of many alarms."
        ),
        owner.findings_panel,
    )
    findings_hint.setObjectName("panelHint")
    findings_hint.setWordWrap(True)
    findings_layout.addWidget(findings_title)
    findings_layout.addWidget(findings_hint)

    owner.findings_empty_label = QLabel("", owner.findings_panel)
    owner.findings_empty_label.setObjectName("auditFindingsEmpty")
    findings_layout.addWidget(owner.findings_empty_label)

    owner.slice_table = TableWidget(owner.findings_panel)
    owner.slice_table.setObjectName("auditFindingsTable")
    owner.slice_table.setColumnCount(5)
    owner.slice_table.setHorizontalHeaderLabels(
        [
            _tr("Type"),
            _tr("What to review"),
            _tr("Structures"),
            _tr("Evidence"),
            _tr("State"),
        ]
    )
    owner.slice_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    owner.slice_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.slice_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.slice_table.setShowGrid(False)
    owner.slice_table.setAlternatingRowColors(True)
    owner.slice_table.verticalHeader().setVisible(False)
    owner.slice_table.verticalHeader().setDefaultSectionSize(32)
    header = owner.slice_table.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
    owner.slice_table.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    owner.slice_table.setCheckedColor("#087f78", "#087f78")
    owner.slice_table.itemSelectionChanged.connect(
        owner._on_slice_selection_changed
    )
    findings_layout.addWidget(owner.slice_table, stretch=1)

    owner.evidence_panel = QFrame(summary_tab)
    owner.evidence_panel.setObjectName("auditEvidencePanel")
    evidence_layout = QGridLayout(owner.evidence_panel)
    evidence_layout.setContentsMargins(12, 10, 12, 10)
    evidence_layout.setHorizontalSpacing(10)
    evidence_layout.setVerticalSpacing(5)
    owner.selected_topic_label = QLabel(
        _tr("Select a review topic to see the evidence."), owner.evidence_panel
    )
    owner.selected_topic_label.setObjectName("selectedTopicTitle")
    owner.selected_topic_label.setWordWrap(True)
    evidence_layout.addWidget(owner.selected_topic_label, 0, 0, 1, 3)
    owner.observed_label = owner._add_evidence_block(
        evidence_layout, 0, _tr("What the data says"), owner.evidence_panel
    )
    owner.interpretation_label = owner._add_evidence_block(
        evidence_layout, 1, _tr("Why it matters"), owner.evidence_panel
    )
    owner.limit_label = owner._add_evidence_block(
        evidence_layout, 2, _tr("Keep in mind"), owner.evidence_panel
    )
    evidence_actions = QHBoxLayout()
    evidence_actions.addStretch(1)
    owner.view_distribution_button = PushButton(
        FluentIcon.VIEW,
        _tr("View distribution"),
        owner.evidence_panel,
    )
    owner.view_distribution_button.clicked.connect(
        owner._show_selected_topic_distribution
    )
    owner.send_button = PrimaryPushButton(
        _tr("Show 0 structures in Dataset Display"),
        owner.evidence_panel,
    )
    owner.send_button.clicked.connect(owner._emit_selected_structures)
    evidence_actions.addWidget(owner.view_distribution_button)
    evidence_actions.addWidget(owner.send_button)
    evidence_layout.addLayout(evidence_actions, 3, 0, 1, 3)


def build_audit_ui(owner: Any) -> None:
    """Build the complete Training Set Audit UI and attach all controls to ``owner``."""
    _tr = resolve_tr(owner)
    root = QVBoxLayout(owner)
    root.setContentsMargins(16, 14, 16, 16)
    root.setSpacing(10)

    _build_no_dataset_panel(owner, root)
    _build_header(owner)

    owner.page_tabs = QTabWidget(owner)
    owner.page_tabs.setObjectName("auditPageTabs")
    owner.page_tabs.setDocumentMode(True)
    owner.page_tabs.tabBar().setExpanding(False)
    owner.page_tabs.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
    owner.page_tabs.tabBar().setUsesScrollButtons(True)
    owner.detach_button = ToolButton(FluentIcon.FULL_SCREEN, owner.page_tabs)
    owner.detach_button.setToolTip(_tr("Open in separate window"))
    owner.detach_button.setAccessibleName(
        _tr("Open Training Set Audit in a separate window")
    )
    owner.detach_button.clicked.connect(owner.detachRequestedSignal)
    owner.page_tabs.setCornerWidget(
        owner.detach_button,
        Qt.Corner.TopRightCorner,
    )
    owner.dashboard_body = owner.page_tabs

    _build_overview_tab(owner)
    build_data_map_tab(owner)
    build_review_tab(owner)
    build_target_tab(owner)

    root.addWidget(owner.page_tabs, stretch=1)
    owner._apply_stylesheet()
    owner._update_responsive_columns(owner.width())
