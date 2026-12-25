#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Data map, review queue, and target/model tab builders for Training Set Audit."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    ComboBox,
    ListWidget,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    TableWidget,
)

from NepTrainKit.ui.views.audit.stylesheet import resolve_tr
from NepTrainKit.ui.widgets.audit_chart import AuditChartWidget
from NepTrainKit.ui.widgets.dialog import DistributionExplorerWidget


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


def _build_composition_map_page(owner: Any) -> QWidget:
    _tr = resolve_tr(owner)
    composition_page = QWidget(owner.data_map_tabs)
    composition_layout = QVBoxLayout(composition_page)
    composition_layout.setContentsMargins(0, 8, 0, 0)
    composition_layout.setSpacing(10)
    composition_header = QFrame(composition_page)
    composition_header.setObjectName("auditCompositionHeader")
    composition_header_layout = QHBoxLayout(composition_header)
    composition_header_layout.setContentsMargins(14, 10, 14, 10)
    composition_text = QVBoxLayout()
    composition_title = QLabel(
        _tr("Composition and structure map"), composition_header
    )
    composition_title.setObjectName("panelTitle")
    owner.composition_map_hint = QLabel("", composition_header)
    owner.composition_map_hint.setObjectName("panelHint")
    owner.composition_map_hint.setWordWrap(True)
    composition_text.addWidget(composition_title)
    composition_text.addWidget(owner.composition_map_hint)
    composition_header_layout.addLayout(composition_text, stretch=1)
    owner.composition_element_selector = ComboBox(composition_header)
    owner.composition_element_selector.setMinimumWidth(86)
    owner.composition_element_selector.currentIndexChanged.connect(
        owner._refresh_composition_map
    )
    composition_header_layout.addWidget(owner.composition_element_selector)
    owner.composition_view_selector = ComboBox(composition_header)
    owner.composition_view_selector.setMinimumWidth(170)
    owner.composition_view_selector.currentIndexChanged.connect(
        owner._refresh_composition_view
    )
    composition_header_layout.addWidget(owner.composition_view_selector)
    owner.composition_evidence_button = PushButton(
        _tr("Analyze phases and magnetic order"), composition_header
    )
    owner.composition_evidence_button.clicked.connect(
        owner._request_composition_structure_evidence
    )
    composition_header_layout.addWidget(owner.composition_evidence_button)
    composition_layout.addWidget(composition_header)

    owner.composition_splitter = QSplitter(
        Qt.Orientation.Horizontal, composition_page
    )
    owner.composition_splitter.setObjectName("auditCompositionSplitter")
    owner.composition_splitter.setChildrenCollapsible(False)
    owner.composition_splitter.setHandleWidth(8)

    composition_visual_panel = QWidget(owner.composition_splitter)
    composition_visual_layout = QVBoxLayout(composition_visual_panel)
    composition_visual_layout.setContentsMargins(0, 0, 0, 0)
    composition_visual_layout.setSpacing(8)

    owner.composition_phase_summary_label = QLabel("", composition_visual_panel)
    owner.composition_phase_summary_label.setObjectName("inventoryDetails")
    owner.composition_phase_summary_label.setTextFormat(Qt.TextFormat.RichText)
    owner.composition_phase_summary_label.setWordWrap(True)
    owner.composition_phase_summary_label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse
    )
    composition_visual_layout.addWidget(owner.composition_phase_summary_label)
    owner.composition_map_progress = ProgressBar(composition_visual_panel)
    owner.composition_map_progress.setRange(0, 100)
    owner.composition_map_progress.hide()
    composition_visual_layout.addWidget(owner.composition_map_progress)
    owner.composition_phase_progress = ProgressBar(composition_visual_panel)
    owner.composition_phase_progress.setRange(0, 100)
    owner.composition_phase_progress.hide()
    composition_visual_layout.addWidget(owner.composition_phase_progress)

    owner.composition_chart = AuditChartWidget(composition_visual_panel)
    owner.composition_chart.setObjectName("auditCompositionChart")
    owner.composition_chart.selectedGroupSignal.connect(
        owner._on_composition_group_selected
    )
    owner._connect_chart_export(owner.composition_chart)
    composition_visual_layout.addWidget(owner.composition_chart, stretch=1)

    composition_table_panel = QWidget(owner.composition_splitter)
    composition_table_layout = QVBoxLayout(composition_table_panel)
    composition_table_layout.setContentsMargins(0, 0, 0, 0)
    composition_table_layout.setSpacing(6)
    composition_table_title = QLabel(
        _tr("Exact composition groups"), composition_table_panel
    )
    composition_table_title.setObjectName("panelTitle")
    composition_table_layout.addWidget(composition_table_title)

    owner.composition_table = TableWidget(composition_table_panel)
    owner.composition_table.setObjectName("auditCompositionTable")
    owner.composition_table.setColumnCount(5)
    owner.composition_table.setHorizontalHeaderLabels(
        [
            _tr("Exact composition"),
            _tr("Structures"),
            _tr("Share"),
            _tr("Atom counts"),
            _tr("Configuration types"),
        ]
    )
    owner.composition_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    owner.composition_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.composition_table.setEditTriggers(
        QAbstractItemView.EditTrigger.NoEditTriggers
    )
    owner.composition_table.verticalHeader().setVisible(False)
    composition_table_header = owner.composition_table.horizontalHeader()
    composition_table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    composition_table_header.setSectionResizeMode(
        1, QHeaderView.ResizeMode.ResizeToContents
    )
    composition_table_header.setSectionResizeMode(
        2, QHeaderView.ResizeMode.ResizeToContents
    )
    composition_table_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    composition_table_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
    owner.composition_table.itemSelectionChanged.connect(
        owner._on_composition_table_selection_changed
    )
    composition_table_layout.addWidget(owner.composition_table, stretch=1)
    composition_actions = QHBoxLayout()
    owner.composition_selection_label = QLabel("", composition_table_panel)
    owner.composition_selection_label.setObjectName("auditChartSelection")
    owner.composition_selection_label.setWordWrap(True)
    owner.composition_phase_selector = ComboBox(composition_table_panel)
    owner.composition_phase_selector.setMinimumWidth(150)
    owner.composition_phase_selector.currentIndexChanged.connect(
        owner._refresh_phase_drilldown
    )
    owner.composition_magnetic_selector = ComboBox(composition_table_panel)
    owner.composition_magnetic_selector.setMinimumWidth(170)
    owner.composition_magnetic_selector.currentIndexChanged.connect(
        owner._refresh_phase_drilldown
    )
    owner.composition_phase_selector.hide()
    owner.composition_magnetic_selector.hide()
    owner.composition_show_button = PrimaryPushButton(
        _tr("Show selected structures"), composition_table_panel
    )
    owner.composition_show_button.setEnabled(False)
    owner.composition_show_button.clicked.connect(
        owner._emit_composition_structures
    )
    composition_table_layout.addWidget(owner.composition_selection_label)
    composition_actions.addStretch(1)
    composition_actions.addWidget(owner.composition_phase_selector)
    composition_actions.addWidget(owner.composition_magnetic_selector)
    composition_actions.addWidget(owner.composition_show_button)
    composition_table_layout.addLayout(composition_actions)

    owner.composition_splitter.addWidget(composition_visual_panel)
    owner.composition_splitter.addWidget(composition_table_panel)
    owner.composition_splitter.setStretchFactor(0, 9)
    owner.composition_splitter.setStretchFactor(1, 11)
    owner.composition_splitter.setSizes([520, 640])
    composition_layout.addWidget(owner.composition_splitter, stretch=1)
    return composition_page


def _build_advanced_evidence_page(owner: Any) -> QWidget:
    _tr = resolve_tr(owner)
    advanced_page = QWidget(owner.data_map_tabs)
    body = QHBoxLayout(advanced_page)
    body.setContentsMargins(0, 8, 0, 0)
    body.setSpacing(10)

    owner.dimension_rail = QFrame(advanced_page)
    owner.dimension_rail.setObjectName("auditDimensionRail")
    owner.dimension_rail.setMinimumWidth(192)
    owner.dimension_rail.setSizePolicy(
        QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding
    )
    rail_layout = QVBoxLayout(owner.dimension_rail)
    rail_layout.setContentsMargins(10, 12, 10, 10)
    rail_layout.setSpacing(8)
    rail_title = QLabel(_tr("Check areas"), owner.dimension_rail)
    rail_title.setObjectName("panelTitle")
    owner.dimension_list = ListWidget(owner.dimension_rail)
    owner.dimension_list.setObjectName("auditDimensionList")
    owner.dimension_list.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    owner.dimension_list.currentRowChanged.connect(owner._apply_dimension_filter)
    rail_layout.addWidget(rail_title)
    rail_layout.addWidget(owner.dimension_list, stretch=1)
    owner.analyze_structure_evidence_button = PushButton(
        _tr("Analyze evidence"), owner.dimension_rail
    )
    owner.analyze_structure_evidence_button.clicked.connect(
        owner.requestStructureEvidenceSignal.emit
    )
    rail_layout.addWidget(owner.analyze_structure_evidence_button)
    rail_layout.addWidget(owner.composition_phase_progress)
    owner.label_availability_title = QLabel(
        _tr("Label availability"), owner.dimension_rail
    )
    owner.label_availability_title.setObjectName("railMetaTitle")
    owner.label_availability_value = QLabel("", owner.dimension_rail)
    owner.label_availability_value.setObjectName("railMetaValue")
    rail_layout.addWidget(owner.label_availability_title)
    rail_layout.addWidget(owner.label_availability_value)
    body.addWidget(owner.dimension_rail)

    workspace = QVBoxLayout()
    workspace.setContentsMargins(0, 0, 0, 0)
    workspace.setSpacing(10)

    owner.analysis_panel = QFrame(advanced_page)
    owner.analysis_panel.setObjectName("auditAnalysisPanel")
    analysis_layout = QVBoxLayout(owner.analysis_panel)
    analysis_layout.setContentsMargins(12, 10, 12, 10)
    analysis_layout.setSpacing(7)
    analysis_title = QLabel(_tr("Detailed distributions"), owner.analysis_panel)
    analysis_title.setObjectName("panelTitle")
    analysis_layout.addWidget(analysis_title)
    analysis_hint = QLabel(
        _tr(
            "Use this view to inspect raw bins, NEP-cutoff scopes, and the structures "
            "behind a selected bar."
        ),
        owner.analysis_panel,
    )
    analysis_hint.setObjectName("panelHint")
    analysis_hint.setWordWrap(True)
    analysis_layout.addWidget(analysis_hint)

    owner.analysis_tabs = QWidget(owner.analysis_panel)
    owner.analysis_tabs.setObjectName("auditAnalysisWorkspace")
    analysis_layout.addWidget(owner.analysis_tabs, stretch=1)

    chart_layout = QVBoxLayout(owner.analysis_tabs)
    chart_layout.setContentsMargins(4, 8, 4, 4)
    chart_layout.setSpacing(6)
    chart_controls = QHBoxLayout()
    chart_controls.setContentsMargins(0, 0, 0, 0)
    owner.local_scope_selector = ComboBox(owner.analysis_tabs)
    owner.local_scope_selector.setObjectName("auditLocalScopeSelector")
    owner.local_scope_selector.setMinimumWidth(116)
    owner.local_scope_selector.currentIndexChanged.connect(
        owner._on_local_scope_changed
    )
    owner.local_center_label = QLabel(_tr("Center element"), owner.analysis_tabs)
    owner.local_center_label.setObjectName("auditLocalCenterLabel")
    owner.local_center_selector = ComboBox(owner.analysis_tabs)
    owner.local_center_selector.setObjectName("auditLocalCenterSelector")
    owner.local_center_selector.setMinimumWidth(72)
    owner.local_center_selector.currentIndexChanged.connect(
        owner._on_local_center_changed
    )
    owner.plot_selector_label = QLabel(_tr("Distribution"), owner.analysis_tabs)
    owner.plot_selector = ComboBox(owner.analysis_tabs)
    owner.plot_selector.setObjectName("auditPlotSelector")
    owner.plot_selector.setMinimumWidth(190)
    owner.plot_selector.setMaximumWidth(320)
    owner.plot_selector.currentIndexChanged.connect(owner._show_selected_plot)
    owner.analysis_status_label = QLabel("", owner.analysis_tabs)
    owner.analysis_status_label.setObjectName("auditAnalysisStatus")
    owner.analysis_status_label.setWordWrap(True)
    chart_controls.addWidget(owner.local_scope_selector)
    chart_controls.addWidget(owner.local_center_label)
    chart_controls.addWidget(owner.local_center_selector)
    chart_controls.addWidget(owner.plot_selector_label)
    chart_controls.addWidget(owner.plot_selector)
    chart_controls.addStretch(1)
    chart_layout.addLayout(chart_controls)
    chart_layout.addWidget(owner.analysis_status_label)
    owner.chart_widget = AuditChartWidget(owner.analysis_tabs)
    owner.chart_widget.setObjectName("auditChart")
    owner.chart_widget.selectedGroupSignal.connect(owner._on_chart_group_selected)
    owner._connect_chart_export(owner.chart_widget)
    chart_layout.addWidget(owner.chart_widget, stretch=1)
    owner.ward_summary_label = QLabel(owner.analysis_tabs)
    owner.ward_summary_label.setWordWrap(True)
    chart_layout.addWidget(owner.ward_summary_label)
    owner.ward_table = TableWidget(owner.analysis_tabs)
    owner.ward_table.setColumnCount(6)
    owner.ward_table.setHorizontalHeaderLabels(
        [
            _tr("Original index"),
            "Config_type",
            "|r|",
            "r (x, y, z)",
            "A (x, y, z)",
            "P (x, y, z)",
        ]
    )
    owner.ward_table.verticalHeader().hide()
    owner.ward_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.ward_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    owner.ward_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.ward_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    owner.ward_table.itemSelectionChanged.connect(owner._on_ward_row_selected)
    owner.ward_table.cellDoubleClicked.connect(
        lambda *_: owner._emit_chart_structures()
    )
    chart_layout.addWidget(owner.ward_table, stretch=1)
    owner.ward_summary_label.hide()
    owner.ward_table.hide()

    owner.sro_evidence_panel = QWidget(owner.analysis_tabs)
    owner.sro_evidence_panel.setObjectName("auditSroEvidencePanel")
    sro_layout = QVBoxLayout(owner.sro_evidence_panel)
    sro_layout.setContentsMargins(0, 4, 0, 0)
    sro_layout.setSpacing(6)
    sro_header = QHBoxLayout()
    sro_header.setContentsMargins(0, 0, 0, 0)
    sro_header.setSpacing(8)
    owner.sro_evidence_title = QLabel(
        _tr("Short-range order & coupling"), owner.sro_evidence_panel
    )
    owner.sro_evidence_title.setObjectName("panelTitle")
    owner.sro_mode_selector = ComboBox(owner.sro_evidence_panel)
    owner.sro_mode_selector.setObjectName("auditSroModeSelector")
    owner.sro_mode_selector.setMinimumWidth(220)
    owner.sro_mode_selector.currentIndexChanged.connect(
        owner._refresh_magnetic_sro_table
    )
    owner.sro_evidence_hint = QLabel("", owner.sro_evidence_panel)
    owner.sro_evidence_hint.setObjectName("panelHint")
    owner.sro_evidence_hint.setWordWrap(True)
    sro_header.addWidget(owner.sro_evidence_title)
    sro_header.addWidget(owner.sro_mode_selector)
    sro_header.addWidget(owner.sro_evidence_hint, stretch=1)
    sro_layout.addLayout(sro_header)
    owner.sro_evidence_table = TableWidget(owner.sro_evidence_panel)
    owner.sro_evidence_table.setObjectName("auditSroEvidenceTable")
    owner.sro_evidence_table.verticalHeader().hide()
    owner.sro_evidence_table.setEditTriggers(
        QAbstractItemView.EditTrigger.NoEditTriggers
    )
    owner.sro_evidence_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    owner.sro_evidence_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.sro_evidence_table.setMinimumHeight(140)
    owner.sro_evidence_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    owner.sro_evidence_table.itemSelectionChanged.connect(
        owner._on_magnetic_sro_row_selected
    )
    owner.sro_evidence_table.cellDoubleClicked.connect(
        lambda *_: owner._emit_chart_structures()
    )
    sro_layout.addWidget(owner.sro_evidence_table, stretch=1)
    chart_layout.addWidget(owner.sro_evidence_panel, stretch=1)
    owner.sro_evidence_panel.hide()

    chart_action_layout = QHBoxLayout()
    owner.chart_selection_label = QLabel("", owner.analysis_tabs)
    owner.chart_selection_label.setObjectName("auditChartSelection")
    owner.chart_send_button = PrimaryPushButton(
        _tr("Show selected structures"), owner.analysis_tabs
    )
    owner.chart_send_button.setEnabled(False)
    owner.chart_send_button.clicked.connect(owner._emit_chart_structures)
    chart_action_layout.addWidget(owner.chart_selection_label, stretch=1)
    chart_action_layout.addWidget(owner.chart_send_button)
    chart_layout.addLayout(chart_action_layout)
    workspace.addWidget(owner.analysis_panel, stretch=1)

    body.addLayout(workspace, stretch=1)
    return advanced_page


def _build_distribution_page(owner: Any) -> QWidget:
    _tr = resolve_tr(owner)
    owner.distribution_tab = QWidget(owner.data_map_tabs)
    distribution_layout = QVBoxLayout(owner.distribution_tab)
    distribution_layout.setContentsMargins(0, 10, 0, 0)
    distribution_layout.setSpacing(8)
    distribution_title = QLabel(
        _tr("Explore numeric fields"), owner.distribution_tab
    )
    distribution_title.setObjectName("panelTitle")
    distribution_hint = QLabel(
        _tr(
            "Inspect reference, prediction, or error distributions and click a bin "
            "to select its structures."
        ),
        owner.distribution_tab,
    )
    distribution_hint.setObjectName("panelHint")
    distribution_hint.setWordWrap(True)
    distribution_layout.addWidget(distribution_title)
    distribution_layout.addWidget(distribution_hint)
    owner.distribution_explorer = DistributionExplorerWidget(
        owner.distribution_tab,
        canvas_type=None,
    )
    distribution_layout.addWidget(owner.distribution_explorer, stretch=1)
    return owner.distribution_tab


def build_data_map_tab(owner: Any) -> None:
    """Build the Data map tab (Composition map, Advanced evidence, Explore distributions)."""
    _tr = resolve_tr(owner)
    detail_tab = QWidget(owner.page_tabs)
    detail_layout = QVBoxLayout(detail_tab)
    detail_layout.setContentsMargins(0, 10, 0, 0)
    detail_layout.setSpacing(0)
    owner.data_map_tabs = QTabWidget(detail_tab)
    owner.data_map_tabs.setDocumentMode(True)

    composition_page = _build_composition_map_page(owner)
    owner.data_map_tabs.addTab(composition_page, _tr("Composition map"))

    advanced_page = _build_advanced_evidence_page(owner)
    owner.data_map_tabs.addTab(advanced_page, _tr("Advanced evidence"))

    distribution_tab = _build_distribution_page(owner)
    owner.data_map_tabs.addTab(distribution_tab, _tr("Explore distributions"))

    detail_layout.addWidget(owner.data_map_tabs, stretch=1)
    owner.page_tabs.addTab(detail_tab, _tr("Data map"))


def build_review_tab(owner: Any) -> None:
    """Build the Review queue tab attaching findings and evidence panels."""
    _tr = resolve_tr(owner)
    review_tab = QWidget(owner.page_tabs)
    review_layout = QVBoxLayout(review_tab)
    review_layout.setContentsMargins(0, 10, 0, 0)
    review_layout.setSpacing(10)
    owner.review_banner = QFrame(review_tab)
    owner.review_banner.setObjectName("auditReviewBanner")
    review_banner_layout = QVBoxLayout(owner.review_banner)
    review_banner_layout.setContentsMargins(14, 10, 14, 10)
    review_banner_layout.setSpacing(8)
    owner.review_summary_label = QLabel("", owner.review_banner)
    owner.review_summary_label.setObjectName("reviewSummary")
    owner.review_summary_label.setWordWrap(True)
    review_banner_layout.addWidget(owner.review_summary_label)
    review_actions = QHBoxLayout()
    review_actions.setContentsMargins(0, 0, 0, 0)
    review_actions.addStretch(1)
    owner.review_state_selector = ComboBox(owner.review_banner)
    for label, value in (
        (_tr("Pending"), "pending"),
        (_tr("Keep"), "keep"),
        (_tr("Exclude later"), "exclude"),
        (_tr("Known duplicate"), "duplicate"),
    ):
        owner.review_state_selector.addItem(label, userData=value)
    translate = resolve_tr(owner)
    owner.apply_review_state_button = PushButton(
        _tr("Set state"), owner.review_banner
    )
    owner.apply_review_state_button.clicked.connect(owner._apply_review_state)
    owner.select_excluded_review_button = PrimaryPushButton(
        translate("Select excluded/isolated structures in Dataset Display"),
        owner.review_banner,
    )
    owner.select_excluded_review_button.setEnabled(False)
    owner.select_excluded_review_button.clicked.connect(
        owner._emit_excluded_review_structures
    )
    review_actions.addWidget(owner.review_state_selector)
    review_actions.addWidget(owner.apply_review_state_button)
    review_actions.addWidget(owner.select_excluded_review_button)
    review_banner_layout.addLayout(review_actions)
    review_layout.addWidget(owner.review_banner)
    owner.send_to_make_dataset_button = PushButton(
        QIcon(":/images/src/images/make.svg"),
        translate("Send topic structures to Make Dataset"),
        owner.evidence_panel,
    )
    owner.send_to_make_dataset_button.setEnabled(False)
    owner.send_to_make_dataset_button.clicked.connect(
        owner._emit_topic_to_make_dataset
    )
    evidence_layout = owner.evidence_panel.layout()
    if evidence_layout is not None and hasattr(evidence_layout, "itemAtPosition"):
        action_item = evidence_layout.itemAtPosition(3, 0)
        actions_box = action_item.layout() if action_item is not None else None
        if actions_box is not None:
            actions_box.addWidget(owner.send_to_make_dataset_button)
    review_layout.addWidget(owner.findings_panel, stretch=3)
    review_layout.addWidget(owner.evidence_panel, stretch=2)
    owner.page_tabs.addTab(review_tab, _tr("Review queue"))


def build_target_tab(owner: Any) -> None:
    """Build the Target & model tab."""
    _tr = resolve_tr(owner)
    target_tab = QWidget(owner.page_tabs)
    target_layout = QHBoxLayout(target_tab)
    target_layout.setContentsMargins(0, 10, 0, 0)
    target_layout.setSpacing(10)
    target_main = QVBoxLayout()
    target_main.setSpacing(10)
    owner.target_definition_panel = QFrame(target_tab)
    owner.target_definition_panel.setObjectName("auditTargetDefinitionPanel")
    target_definition_layout = QHBoxLayout(owner.target_definition_panel)
    target_definition_layout.setContentsMargins(14, 10, 14, 10)
    target_form = QFormLayout()
    owner.target_element_selector = ComboBox(owner.target_definition_panel)
    owner.target_minimum_spin = QDoubleSpinBox(owner.target_definition_panel)
    owner.target_minimum_spin.setRange(0.0, 100.0)
    owner.target_minimum_spin.setSuffix(" %")
    owner.target_maximum_spin = QDoubleSpinBox(owner.target_definition_panel)
    owner.target_maximum_spin.setRange(0.0, 100.0)
    owner.target_maximum_spin.setValue(100.0)
    owner.target_maximum_spin.setSuffix(" %")
    owner.target_points_edit = QLineEdit(owner.target_definition_panel)
    owner.target_points_edit.setPlaceholderText(
        _tr("Optional, e.g. 0, 12.5, 25, 37.5")
    )
    owner.target_config_types_edit = QLineEdit(owner.target_definition_panel)
    owner.target_config_types_edit.setPlaceholderText(
        _tr("Optional exact config_type values, e.g. bulk, vacancy")
    )
    owner.target_quantity_rule_check = QCheckBox(
        _tr("Use a minimum support rule"), owner.target_definition_panel
    )
    owner.target_minimum_count_spin = QSpinBox(owner.target_definition_panel)
    owner.target_minimum_count_spin.setRange(1, 1_000_000_000)
    owner.target_minimum_count_spin.setValue(1000)
    owner.target_minimum_count_spin.setEnabled(False)
    owner.target_quantity_rule_check.toggled.connect(
        owner.target_minimum_count_spin.setEnabled
    )
    target_form.addRow(_tr("Element"), owner.target_element_selector)
    target_form.addRow(_tr("Range"), owner.target_minimum_spin)
    target_form.addRow(_tr("to"), owner.target_maximum_spin)
    target_form.addRow(_tr("Key points (optional)"), owner.target_points_edit)
    target_form.addRow(_tr("Structure families"), owner.target_config_types_edit)
    target_form.addRow(owner.target_quantity_rule_check)
    target_form.addRow(
        _tr("Minimum structures / point"), owner.target_minimum_count_spin
    )
    target_definition_layout.addLayout(target_form, stretch=1)
    target_explanation = QVBoxLayout()
    target_title = QLabel(
        _tr("Define the model scope you intend to support"),
        owner.target_definition_panel,
    )
    target_title.setObjectName("panelTitle")
    owner.target_limit_label = QLabel(
        _tr(
            "This comparison checks whether the requested composition points have enough structures. "
            "It does not prove local-environment or physical coverage."
        ),
        owner.target_definition_panel,
    )
    owner.target_limit_label.setObjectName("panelHint")
    owner.target_limit_label.setWordWrap(True)
    owner.apply_target_button = PrimaryPushButton(
        _tr("Compare with dataset"), owner.target_definition_panel
    )
    owner.apply_target_button.clicked.connect(owner._apply_composition_target)
    target_explanation.addWidget(target_title)
    target_explanation.addWidget(owner.target_limit_label, stretch=1)
    target_explanation.addWidget(
        owner.apply_target_button, alignment=Qt.AlignmentFlag.AlignRight
    )
    target_definition_layout.addLayout(target_explanation, stretch=2)
    target_main.addWidget(owner.target_definition_panel)

    owner.target_result_summary_label = QLabel("", target_tab)
    owner.target_result_summary_label.setObjectName("targetResultSummary")
    owner.target_result_summary_label.setWordWrap(True)
    target_main.addWidget(owner.target_result_summary_label)

    owner.target_chart = AuditChartWidget(target_tab)
    owner.target_chart.setObjectName("auditTargetChart")
    owner._connect_chart_export(owner.target_chart)
    owner.target_chart.setMinimumHeight(160)
    owner.target_chart.selectedGroupSignal.connect(
        owner._on_target_group_selected
    )
    target_main.addWidget(owner.target_chart, stretch=3)
    owner.target_table = TableWidget(target_tab)
    owner.target_table.setColumnCount(6)
    owner.target_table.setHorizontalHeaderLabels(
        [
            _tr("Composition point"),
            _tr("Structure family"),
            _tr("Status"),
            _tr("Observed"),
            _tr("Nearest point"),
            _tr("Action"),
        ]
    )
    owner.target_table.verticalHeader().setVisible(False)
    owner.target_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.target_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    owner.target_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.target_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.Stretch
    )
    owner.target_table.itemSelectionChanged.connect(
        owner._on_target_selection_changed
    )
    target_main.addWidget(owner.target_table, stretch=2)
    target_actions = QHBoxLayout()
    owner.target_selection_label = QLabel("", target_tab)
    owner.target_selection_label.setObjectName("auditChartSelection")
    owner.target_show_button = PrimaryPushButton(
        _tr("Show target structures"), target_tab
    )
    owner.target_show_button.setEnabled(False)
    owner.target_show_button.clicked.connect(owner._emit_target_structures)
    target_actions.addWidget(owner.target_selection_label, stretch=1)
    target_actions.addWidget(owner.target_show_button)
    target_main.addLayout(target_actions)
    target_layout.addLayout(target_main, stretch=3)

    owner.model_panel = QFrame(target_tab)
    owner.model_panel.setObjectName("auditModelPanel")
    model_layout = QVBoxLayout(owner.model_panel)
    model_layout.setContentsMargins(14, 12, 14, 12)
    model_layout.setSpacing(8)
    model_header = QHBoxLayout()
    model_header.setContentsMargins(0, 0, 0, 0)
    model_title = QLabel(_tr("Model comparison"), owner.model_panel)
    model_title.setObjectName("panelTitle")
    translate = resolve_tr(owner)
    owner.model_group_selector = ComboBox(owner.model_panel)
    owner.model_group_selector.setObjectName("auditModelGroupSelector")
    owner.model_group_selector.addItem(translate("By Config_type"), userData="config_type")
    owner.model_group_selector.addItem(translate("By Composition"), userData="composition")
    owner.model_group_selector.currentIndexChanged.connect(
        owner._update_model_scope_summary
    )
    owner.model_group_selector.hide()
    model_header.addWidget(model_title)
    model_header.addStretch(1)
    model_header.addWidget(owner.model_group_selector)
    model_layout.addLayout(model_header)

    owner.model_empty_label = QLabel(
        _tr(
            "No prediction or error result is attached. Open Show NEP and calculate results, "
            "then return here to compare model errors by composition and review group."
        ),
        owner.model_panel,
    )
    owner.model_empty_label.setObjectName("panelHint")
    owner.model_empty_label.setWordWrap(True)
    model_layout.addWidget(owner.model_empty_label)

    owner.model_error_table = TableWidget(owner.model_panel)
    owner.model_error_table.setObjectName("auditModelErrorTable")
    owner.model_error_table.setColumnCount(5)
    owner.model_error_table.setHorizontalHeaderLabels(
        [
            translate("Group"),
            _tr("Structures"),
            translate("E MAE / RMSE\n(meV/atom)"),
            translate("F MAE / RMSE\n(meV/Å)"),
            translate("V MAE / RMSE\n(meV/atom)"),
        ]
    )
    owner.model_error_table.verticalHeader().setVisible(False)
    owner.model_error_table.setEditTriggers(
        QAbstractItemView.EditTrigger.NoEditTriggers
    )
    owner.model_error_table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    owner.model_error_table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    owner.model_error_table.setAlternatingRowColors(True)
    model_error_header = owner.model_error_table.horizontalHeader()
    model_error_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    for col in (1, 2, 3, 4):
        model_error_header.setSectionResizeMode(
            col, QHeaderView.ResizeMode.ResizeToContents
        )
    owner.model_error_table.cellDoubleClicked.connect(
        owner._on_model_error_row_activated
    )
    owner.model_error_table.hide()
    model_layout.addWidget(owner.model_error_table, stretch=1)
    target_layout.addWidget(owner.model_panel, stretch=2)
    owner.page_tabs.addTab(target_tab, _tr("Target & model"))
