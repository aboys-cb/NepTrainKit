#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Composition card, Issues & Gaps tab, Physical Evidence tab, and collapsible Model bar."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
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

from NepTrainKit import palette
from NepTrainKit.ui.views.audit.stylesheet import (
    AuditShareBarDelegate,
    resolve_tr,
)
from NepTrainKit.ui.widgets.audit_chart import AuditChartWidget
from NepTrainKit.ui.widgets.dialog import DistributionExplorerWidget


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


def _compact_toggle_style() -> str:
    return (
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #475569; font-size: 11.5px; font-weight: 500; padding: 0 9px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
        f"QPushButton:checked {{ background: {palette.ACCENT_SOFT}; border-color: {palette.ACCENT}; "
        f"color: {palette.ACCENT_PRESSED}; font-weight: 600; }}"
    )


def build_phase_space_card(owner: Any, parent: QWidget) -> QFrame:
    """Left hero card on View 0: interactive 2D phase-space scatter (E–V, E–|F|max, E–|m|)."""
    _tr = resolve_tr(owner)
    card = QFrame(parent)
    card.setObjectName("auditPhaseSpacePanel")
    owner.phase_space_panel = card
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(7)

    head_row = QHBoxLayout()
    head_row.setContentsMargins(0, 0, 0, 0)
    head_row.setSpacing(8)
    owner.phase_space_title = QLabel(_tr("Phase-space overview"), card)
    owner.phase_space_title.setObjectName("panelTitle")
    head_row.addWidget(owner.phase_space_title)
    head_row.addStretch(1)

    pill_style = _compact_toggle_style()
    owner.phase_space_cooccurrence_toggle = QPushButton(_tr("Element map"), card)
    owner.phase_space_cooccurrence_toggle.setFixedHeight(25)
    owner.phase_space_cooccurrence_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.phase_space_cooccurrence_toggle.setStyleSheet(pill_style)
    owner.phase_space_cooccurrence_toggle.clicked.connect(
        lambda: owner._set_overview_left_mode("cooccurrence")
    )
    owner.phase_space_cooccurrence_toggle.hide()
    head_row.addWidget(owner.phase_space_cooccurrence_toggle)
    layout.addLayout(head_row)

    owner.phase_space_hint = QLabel(
        _tr("Drag a box or click points to select structures; click a row below to spotlight one group."),
        card,
    )
    owner.phase_space_hint.setObjectName("panelHint")
    owner.phase_space_hint.setWordWrap(True)
    layout.addWidget(owner.phase_space_hint)

    controls = QHBoxLayout()
    controls.setContentsMargins(0, 0, 0, 0)
    controls.setSpacing(6)
    owner.phase_space_mode_selector = ComboBox(card)
    owner.phase_space_mode_selector.setMinimumWidth(148)
    owner.phase_space_mode_selector.currentIndexChanged.connect(
        owner._refresh_phase_space_chart
    )
    owner.phase_space_color_selector = ComboBox(card)
    owner.phase_space_color_selector.setMinimumWidth(112)
    owner.phase_space_color_selector.addItem(_tr("Color: Config_type"), userData="config_type")
    owner.phase_space_color_selector.addItem(_tr("Color: Formula"), userData="formula")
    owner.phase_space_color_selector.currentIndexChanged.connect(
        owner._refresh_phase_space_chart
    )
    owner.phase_space_log_check = QCheckBox(_tr("Log Y"), card)
    owner.phase_space_log_check.toggled.connect(owner._refresh_phase_space_chart)
    owner.phase_space_log_check.hide()
    controls.addWidget(owner.phase_space_mode_selector)
    controls.addWidget(owner.phase_space_color_selector)
    controls.addWidget(owner.phase_space_log_check)
    controls.addStretch(1)
    layout.addLayout(controls)

    owner.phase_space_chart = AuditChartWidget(card)
    owner.phase_space_chart.setObjectName("auditPhaseSpaceChart")
    owner.phase_space_chart.setMinimumHeight(248)
    owner.phase_space_chart.selectedGroupSignal.connect(
        owner._on_phase_space_selected
    )
    owner._connect_chart_export(owner.phase_space_chart)
    layout.addWidget(owner.phase_space_chart, stretch=1)

    actions = QHBoxLayout()
    actions.setContentsMargins(0, 0, 0, 0)
    actions.setSpacing(6)
    owner.phase_space_selection_label = QLabel("", card)
    owner.phase_space_selection_label.setObjectName("auditChartSelection")
    owner.phase_space_selection_label.setWordWrap(True)
    owner.phase_space_show_button = PrimaryPushButton(
        _tr("Show selected structures"), card
    )
    owner.phase_space_show_button.setFixedHeight(28)
    owner.phase_space_show_button.setEnabled(False)
    owner.phase_space_show_button.clicked.connect(owner._emit_phase_space_structures)
    actions.addWidget(owner.phase_space_selection_label, stretch=1)
    actions.addWidget(owner.phase_space_show_button)
    layout.addLayout(actions)
    return card


def build_config_overview_card(owner: Any, parent: QWidget) -> QFrame:
    """Full-width adaptive-height grouped physics profile card on View 0 (zero dead void!)."""
    _tr = resolve_tr(owner)
    card = QFrame(parent)
    card.setObjectName("auditConfigPanel")
    card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
    owner.config_overview_panel = card
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 11, 14, 11)
    layout.setSpacing(7)

    head = QHBoxLayout()
    head.setContentsMargins(0, 0, 0, 0)
    head.setSpacing(6)
    owner.config_overview_title = QLabel(_tr("Grouped physics profile"), card)
    owner.config_overview_title.setObjectName("panelTitle")
    head.addWidget(owner.config_overview_title)
    head.addStretch(1)

    pill_style = _compact_toggle_style()
    owner.config_mode_buttons: dict[str, QPushButton] = {}
    for key, label in (
        ("config_type", _tr("Config_type")),
        ("formula", _tr("Formula")),
        ("atom_count", _tr("Cell sizes")),
    ):
        btn = QPushButton(label, card)
        btn.setCheckable(True)
        btn.setFixedHeight(26)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(pill_style)
        btn.clicked.connect(lambda _=False, k=key: owner._set_config_overview_mode(k))
        owner.config_mode_buttons[key] = btn
        head.addWidget(btn)
    owner.config_mode_buttons["config_type"].setChecked(True)

    owner.open_phase_space_button = QPushButton(
        _tr("Explore in Phase Space →"), card
    )
    owner.open_phase_space_button.setFixedHeight(26)
    owner.open_phase_space_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.open_phase_space_button.setStyleSheet(
        f"QPushButton {{ background: transparent; border: none; color: {palette.ACCENT_PRESSED}; "
        f"font-size: 12px; font-weight: 600; padding: 0 6px; }}"
        f"QPushButton:hover {{ color: {palette.ACCENT}; text-decoration: underline; }}"
    )
    owner.open_phase_space_button.clicked.connect(owner.openPhaseSpaceSignal.emit)
    head.addWidget(owner.open_phase_space_button)
    layout.addLayout(head)

    sub_row = QHBoxLayout()
    sub_row.setContentsMargins(0, 0, 0, 0)
    sub_row.setSpacing(8)
    owner.config_overview_summary_label = QLabel("", card)
    owner.config_overview_summary_label.setObjectName("panelHint")
    owner.config_overview_summary_label.setWordWrap(True)
    sub_row.addWidget(owner.config_overview_summary_label, stretch=1)

    owner.config_filter_edit = QLineEdit(card)
    owner.config_filter_edit.setFixedHeight(26)
    owner.config_filter_edit.setFixedWidth(210)
    owner.config_filter_edit.setClearButtonEnabled(True)
    owner.config_filter_edit.setPlaceholderText(_tr("Filter groups..."))
    owner.config_filter_edit.textChanged.connect(owner._populate_config_overview_table)
    owner.config_filter_edit.hide()
    sub_row.addWidget(owner.config_filter_edit)
    layout.addLayout(sub_row)

    owner.config_overview_table = TableWidget(card)
    owner.config_overview_table.setObjectName("overviewConfigTable")
    owner.config_overview_table.setColumnCount(9)
    owner.config_overview_table.setHorizontalHeaderLabels(
        [
            _tr("Config_type"),
            _tr("Frames"),
            _tr("Share"),
            _tr("Atom counts"),
            _tr("V/atom (Å³)"),
            _tr("E/atom (eV)"),
            _tr("|F|max (eV/Å)"),
            _tr("|m| (μB)"),
            _tr("|Fm|max (eV/μB)"),
        ]
    )
    owner.config_overview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.config_overview_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.config_overview_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    owner.config_overview_table.setShowGrid(False)
    owner.config_overview_table.setAlternatingRowColors(False)
    owner.config_overview_table.verticalHeader().setVisible(False)
    owner.config_overview_table.verticalHeader().setDefaultSectionSize(33)
    owner.config_overview_table.setMinimumHeight(86)
    owner.config_overview_table.setMaximumHeight(260)
    owner._config_share_delegate = AuditShareBarDelegate(owner.config_overview_table)
    owner.config_overview_table.setItemDelegateForColumn(2, owner._config_share_delegate)
    cfg_hdr = owner.config_overview_table.horizontalHeader()
    cfg_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    cfg_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    cfg_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    owner.config_overview_table.setColumnWidth(2, 108)
    for col in (3, 4, 5, 6, 7, 8):
        cfg_hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
    owner.config_overview_table.itemSelectionChanged.connect(
        owner._on_config_overview_selected
    )
    owner.config_overview_table.cellDoubleClicked.connect(
        lambda *_: owner._emit_config_overview_structures()
    )
    layout.addWidget(owner.config_overview_table)

    actions = QHBoxLayout()
    actions.setContentsMargins(0, 0, 0, 0)
    actions.setSpacing(6)
    owner.config_selection_label = QLabel("", card)
    owner.config_selection_label.setObjectName("auditChartSelection")
    owner.config_selection_label.setWordWrap(True)
    owner.clear_profile_highlight_button = QPushButton(_tr("Clear highlight"), card)
    owner.clear_profile_highlight_button.setFixedHeight(26)
    owner.clear_profile_highlight_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.clear_profile_highlight_button.setStyleSheet(pill_style)
    owner.clear_profile_highlight_button.clicked.connect(owner._clear_profile_selection)
    owner.clear_profile_highlight_button.hide()
    owner.view_config_group_button = PrimaryPushButton(
        _tr("View selected structures"), card
    )
    owner.view_config_group_button.setFixedHeight(28)
    owner.view_config_group_button.setEnabled(False)
    owner.view_config_group_button.clicked.connect(
        owner._emit_config_overview_structures
    )
    actions.addWidget(owner.config_selection_label, stretch=1)
    actions.addWidget(owner.clear_profile_highlight_button)
    actions.addWidget(owner.view_config_group_button)
    layout.addLayout(actions)
    return card


def build_snapshot_card(owner: Any, parent: QWidget) -> QFrame:
    """Right hero card on View 0 for single-element / single-stoichiometry datasets."""
    _tr = resolve_tr(owner)
    card = QFrame(parent)
    card.setObjectName("auditSnapshotPanel")
    owner.snapshot_panel = card
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(7)

    owner.snapshot_title_label = QLabel(
        _tr("Distribution & phase snapshot"), card
    )
    owner.snapshot_title_label.setObjectName("panelTitle")
    owner.snapshot_hint_label = QLabel("", card)
    owner.snapshot_hint_label.setObjectName("panelHint")
    owner.snapshot_hint_label.setWordWrap(True)
    layout.addWidget(owner.snapshot_title_label)
    layout.addWidget(owner.snapshot_hint_label)

    controls = QHBoxLayout()
    controls.setContentsMargins(0, 0, 0, 0)
    controls.setSpacing(6)

    owner.snapshot_selector = ComboBox(card)
    owner.snapshot_selector.setMinimumWidth(160)
    owner.snapshot_selector.currentIndexChanged.connect(
        owner._show_selected_snapshot_plot
    )
    owner.snapshot_log_check = QCheckBox(_tr("Log Y"), card)
    owner.snapshot_log_check.toggled.connect(owner._show_selected_snapshot_plot)
    owner.snapshot_log_check.hide()
    controls.addWidget(owner.snapshot_selector)
    controls.addWidget(owner.snapshot_log_check)
    controls.addStretch(1)

    owner.snapshot_evidence_button = PushButton(
        _tr("Analyze phases & spin"), card
    )
    owner.snapshot_evidence_button.setFixedHeight(28)
    owner.snapshot_evidence_button.clicked.connect(
        owner.requestStructureEvidenceSignal.emit
    )
    controls.addWidget(owner.snapshot_evidence_button)

    owner.snapshot_more_button = QPushButton(_tr("Full evidence →"), card)
    owner.snapshot_more_button.setFixedHeight(28)
    owner.snapshot_more_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.snapshot_more_button.setStyleSheet(
        f"QPushButton {{ background: transparent; border: none; color: {palette.ACCENT_PRESSED}; "
        f"font-size: 12px; font-weight: 600; padding: 0 6px; }}"
        f"QPushButton:hover {{ color: {palette.ACCENT}; text-decoration: underline; }}"
    )
    owner.snapshot_more_button.clicked.connect(owner._open_snapshot_in_evidence)
    controls.addWidget(owner.snapshot_more_button)
    layout.addLayout(controls)

    owner.overview_snapshot_chart = AuditChartWidget(card)
    owner.overview_snapshot_chart.setObjectName("auditOverviewSnapshotChart")
    owner.overview_snapshot_chart.setMinimumHeight(248)
    owner.overview_snapshot_chart.selectedGroupSignal.connect(
        owner._on_snapshot_group_selected
    )
    owner._connect_chart_export(owner.overview_snapshot_chart)
    layout.addWidget(owner.overview_snapshot_chart, stretch=1)

    actions = QHBoxLayout()
    actions.setContentsMargins(0, 0, 0, 0)
    actions.setSpacing(6)
    owner.snapshot_selection_label = QLabel("", card)
    owner.snapshot_selection_label.setObjectName("auditChartSelection")
    owner.snapshot_selection_label.setWordWrap(True)
    owner.snapshot_show_button = PrimaryPushButton(
        _tr("Show selected structures"), card
    )
    owner.snapshot_show_button.setFixedHeight(28)
    owner.snapshot_show_button.setEnabled(False)
    owner.snapshot_show_button.clicked.connect(owner._emit_snapshot_structures)
    actions.addWidget(owner.snapshot_selection_label, stretch=1)
    actions.addWidget(owner.snapshot_show_button)
    layout.addLayout(actions)
    return card


def build_composition_card(owner: Any, parent: QWidget) -> QFrame:
    """Right-hand card on View 0 for multi-composition systems (Ternary map + 1D projection + Target guides)."""
    _tr = resolve_tr(owner)
    card = QFrame(parent)
    card.setObjectName("auditCompositionPanel")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(7)

    # Row 1: Title + optional Ternary / 1D switcher pill + Analyze phases & spin button
    title_row = QHBoxLayout()
    title_row.setContentsMargins(0, 0, 0, 0)
    title_row.setSpacing(6)
    title = QLabel(_tr("Composition & exact ratios"), card)
    title.setObjectName("panelTitle")
    title_row.addWidget(title)
    title_row.addStretch(1)

    pill_style = _compact_toggle_style()
    owner.composition_ternary_toggle = QPushButton(_tr("Ternary map"), card)
    owner.composition_ternary_toggle.setCheckable(True)
    owner.composition_ternary_toggle.setFixedHeight(25)
    owner.composition_ternary_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.composition_ternary_toggle.setStyleSheet(pill_style)
    owner.composition_ternary_toggle.clicked.connect(owner._toggle_ternary_composition_view)
    owner.composition_ternary_toggle.hide()
    title_row.addWidget(owner.composition_ternary_toggle)

    owner.composition_evidence_button = PushButton(
        _tr("Analyze phases & spin"), card
    )
    owner.composition_evidence_button.setFixedHeight(26)
    owner.composition_evidence_button.clicked.connect(
        owner._request_composition_structure_evidence
    )
    title_row.addWidget(owner.composition_evidence_button)
    layout.addLayout(title_row)

    owner.composition_map_hint = QLabel("", card)
    owner.composition_map_hint.setObjectName("panelHint")
    owner.composition_map_hint.setWordWrap(True)
    layout.addWidget(owner.composition_map_hint)

    # Row 2: Compact 1D controls toolbar (auto-hidden when Ternary map is active -> zero dead row!)
    owner.composition_1d_controls = QWidget(card)
    controls = QHBoxLayout(owner.composition_1d_controls)
    controls.setContentsMargins(0, 0, 0, 0)
    controls.setSpacing(6)

    owner.composition_element_selector = ComboBox(owner.composition_1d_controls)
    owner.composition_element_selector.setMinimumWidth(74)
    owner.composition_element_selector.currentIndexChanged.connect(
        owner._refresh_composition_map
    )
    controls.addWidget(owner.composition_element_selector)

    owner.composition_view_selector = ComboBox(owner.composition_1d_controls)
    owner.composition_view_selector.setMinimumWidth(128)
    owner.composition_view_selector.currentIndexChanged.connect(
        owner._refresh_composition_view
    )
    controls.addWidget(owner.composition_view_selector)

    owner.target_drawer_toggle = QPushButton(_tr("Target guides"), owner.composition_1d_controls)
    owner.target_drawer_toggle.setCheckable(True)
    owner.target_drawer_toggle.setFixedHeight(28)
    owner.target_drawer_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.target_drawer_toggle.setStyleSheet(
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #334155; font-size: 11.5px; font-weight: 500; padding: 0 9px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; }"
        f"QPushButton:checked {{ background: {palette.ACCENT_SOFT}; border-color: {palette.ACCENT}; "
        f"color: {palette.ACCENT_PRESSED}; font-weight: 600; }}"
    )
    controls.addWidget(owner.target_drawer_toggle)
    controls.addStretch(1)
    layout.addWidget(owner.composition_1d_controls)

    # Collapsible target reference drawer (hidden by default; replaces giant empty Tab 3!)
    owner.target_definition_panel = QFrame(card)
    owner.target_definition_panel.setObjectName("auditTargetDefinitionPanel")
    td_layout = QVBoxLayout(owner.target_definition_panel)
    td_layout.setContentsMargins(10, 8, 10, 8)
    td_layout.setSpacing(6)

    td_row1 = QHBoxLayout()
    td_row1.setSpacing(6)
    owner.target_element_selector = ComboBox(owner.target_definition_panel)
    owner.target_element_selector.setMinimumWidth(72)
    owner.target_minimum_spin = QDoubleSpinBox(owner.target_definition_panel)
    owner.target_minimum_spin.setRange(0.0, 100.0)
    owner.target_minimum_spin.setSuffix(" %")
    owner.target_minimum_spin.setFixedHeight(27)
    owner.target_maximum_spin = QDoubleSpinBox(owner.target_definition_panel)
    owner.target_maximum_spin.setRange(0.0, 100.0)
    owner.target_maximum_spin.setValue(100.0)
    owner.target_maximum_spin.setSuffix(" %")
    owner.target_maximum_spin.setFixedHeight(27)
    owner.target_points_edit = QLineEdit(owner.target_definition_panel)
    owner.target_points_edit.setFixedHeight(27)
    owner.target_points_edit.setPlaceholderText(_tr("Key points %, e.g. 25, 50, 75"))
    td_row1.addWidget(QLabel(_tr("Element"), owner.target_definition_panel))
    td_row1.addWidget(owner.target_element_selector)
    td_row1.addWidget(QLabel(_tr("Range"), owner.target_definition_panel))
    td_row1.addWidget(owner.target_minimum_spin)
    td_row1.addWidget(QLabel("–", owner.target_definition_panel))
    td_row1.addWidget(owner.target_maximum_spin)
    td_row1.addWidget(owner.target_points_edit, stretch=1)
    td_layout.addLayout(td_row1)

    td_row2 = QHBoxLayout()
    td_row2.setSpacing(6)
    owner.target_config_types_edit = QLineEdit(owner.target_definition_panel)
    owner.target_config_types_edit.setFixedHeight(27)
    owner.target_config_types_edit.setPlaceholderText(
        _tr("Optional Config_type filter, e.g. bulk, vacancy")
    )
    owner.target_quantity_rule_check = QCheckBox(
        _tr("Min frames"), owner.target_definition_panel
    )
    owner.target_minimum_count_spin = QSpinBox(owner.target_definition_panel)
    owner.target_minimum_count_spin.setRange(1, 1_000_000)
    owner.target_minimum_count_spin.setValue(10)
    owner.target_minimum_count_spin.setFixedHeight(27)
    owner.target_minimum_count_spin.setEnabled(False)
    owner.target_quantity_rule_check.toggled.connect(
        owner.target_minimum_count_spin.setEnabled
    )
    owner.apply_target_button = PrimaryPushButton(
        _tr("Overlay & check"), owner.target_definition_panel
    )
    owner.apply_target_button.setFixedHeight(27)
    owner.apply_target_button.clicked.connect(owner._apply_composition_target)
    td_row2.addWidget(owner.target_config_types_edit, stretch=1)
    td_row2.addWidget(owner.target_quantity_rule_check)
    td_row2.addWidget(owner.target_minimum_count_spin)
    td_row2.addWidget(owner.apply_target_button)
    td_layout.addLayout(td_row2)

    owner.target_result_summary_label = QLabel("", owner.target_definition_panel)
    owner.target_result_summary_label.setObjectName("targetResultSummary")
    owner.target_result_summary_label.setWordWrap(True)
    owner.target_result_summary_label.hide()
    td_layout.addWidget(owner.target_result_summary_label)

    owner.target_table = TableWidget(owner.target_definition_panel)
    owner.target_table.setObjectName("auditTargetTable")
    owner.target_table.setColumnCount(6)
    owner.target_table.setHorizontalHeaderLabels(
        [
            _tr("Target %"),
            _tr("Config_type"),
            _tr("Status"),
            _tr("Count"),
            _tr("Nearest"),
            _tr("Note"),
        ]
    )
    owner.target_table.verticalHeader().setVisible(False)
    owner.target_table.verticalHeader().setDefaultSectionSize(30)
    owner.target_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.target_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.target_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.target_table.setMaximumHeight(150)
    t_hdr = owner.target_table.horizontalHeader()
    t_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    t_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    t_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
    t_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
    t_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
    t_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
    owner.target_table.itemSelectionChanged.connect(owner._on_target_selection_changed)
    owner.target_table.hide()
    td_layout.addWidget(owner.target_table)

    td_actions = QHBoxLayout()
    owner.target_selection_label = QLabel("", owner.target_definition_panel)
    owner.target_selection_label.setObjectName("auditChartSelection")
    owner.target_show_button = PrimaryPushButton(
        _tr("Show target structures"), owner.target_definition_panel
    )
    owner.target_show_button.setFixedHeight(26)
    owner.target_show_button.setEnabled(False)
    owner.target_show_button.clicked.connect(owner._emit_target_structures)
    owner.target_show_button.hide()
    td_actions.addWidget(owner.target_selection_label, stretch=1)
    td_actions.addWidget(owner.target_show_button)
    td_layout.addLayout(td_actions)

    # Hidden compatibility chart synced alongside composition_chart
    owner.target_chart = AuditChartWidget(owner.target_definition_panel)
    owner.target_chart.setObjectName("auditTargetChart")
    owner.target_chart.selectedGroupSignal.connect(owner._on_target_group_selected)
    owner.target_chart.hide()

    owner.target_definition_panel.hide()
    owner.target_drawer_toggle.toggled.connect(owner.target_definition_panel.setVisible)
    layout.addWidget(owner.target_definition_panel)

    owner.composition_phase_summary_label = QLabel("", card)
    owner.composition_phase_summary_label.setObjectName("inventoryDetails")
    owner.composition_phase_summary_label.setTextFormat(Qt.TextFormat.RichText)
    owner.composition_phase_summary_label.setWordWrap(True)
    owner.composition_phase_summary_label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse
    )
    owner.composition_phase_summary_label.hide()
    layout.addWidget(owner.composition_phase_summary_label)

    owner.composition_map_progress = ProgressBar(card)
    owner.composition_map_progress.setRange(0, 100)
    owner.composition_map_progress.hide()
    layout.addWidget(owner.composition_map_progress)
    owner.composition_phase_progress = ProgressBar(card)
    owner.composition_phase_progress.setRange(0, 100)
    owner.composition_phase_progress.hide()
    layout.addWidget(owner.composition_phase_progress)

    owner.composition_chart = AuditChartWidget(card)
    owner.composition_chart.setObjectName("auditCompositionChart")
    owner.composition_chart.setMinimumHeight(176)
    owner.composition_chart.selectedGroupSignal.connect(
        owner._on_composition_group_selected
    )
    owner._connect_chart_export(owner.composition_chart)
    layout.addWidget(owner.composition_chart)

    owner.composition_table = TableWidget(card)
    owner.composition_table.setObjectName("auditCompositionTable")
    owner.composition_table.setColumnCount(5)
    owner.composition_table.setHorizontalHeaderLabels(
        [
            _tr("Exact composition"),
            _tr("Frames"),
            _tr("Share"),
            _tr("Atom counts"),
            _tr("Config_type"),
        ]
    )
    owner.composition_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.composition_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    owner.composition_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.composition_table.setShowGrid(False)
    owner.composition_table.setAlternatingRowColors(False)
    owner.composition_table.verticalHeader().setVisible(False)
    owner.composition_table.verticalHeader().setDefaultSectionSize(34)
    owner.composition_table.setMinimumHeight(115)
    owner.composition_table.setMaximumHeight(175)
    owner._comp_share_delegate = AuditShareBarDelegate(owner.composition_table)
    owner.composition_table.setItemDelegateForColumn(2, owner._comp_share_delegate)
    comp_header = owner.composition_table.horizontalHeader()
    comp_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    comp_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    comp_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    owner.composition_table.setColumnWidth(2, 94)
    comp_header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
    comp_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
    owner.composition_table.itemSelectionChanged.connect(
        owner._on_composition_table_selection_changed
    )
    owner.composition_table.cellDoubleClicked.connect(
        lambda *_: owner._emit_composition_structures()
    )
    layout.addWidget(owner.composition_table)

    comp_actions = QHBoxLayout()
    comp_actions.setContentsMargins(0, 0, 0, 0)
    comp_actions.setSpacing(6)
    owner.composition_selection_label = QLabel("", card)
    owner.composition_selection_label.setObjectName("auditChartSelection")
    owner.composition_selection_label.setWordWrap(True)
    owner.composition_phase_selector = ComboBox(card)
    owner.composition_phase_selector.setMinimumWidth(120)
    owner.composition_phase_selector.currentIndexChanged.connect(
        owner._refresh_phase_drilldown
    )
    owner.composition_magnetic_selector = ComboBox(card)
    owner.composition_magnetic_selector.setMinimumWidth(130)
    owner.composition_magnetic_selector.currentIndexChanged.connect(
        owner._refresh_phase_drilldown
    )
    owner.composition_phase_selector.hide()
    owner.composition_magnetic_selector.hide()
    owner.composition_show_button = PrimaryPushButton(
        _tr("Show selected structures"), card
    )
    owner.composition_show_button.setFixedHeight(28)
    owner.composition_show_button.setEnabled(False)
    owner.composition_show_button.clicked.connect(owner._emit_composition_structures)
    comp_actions.addWidget(owner.composition_selection_label, stretch=1)
    comp_actions.addWidget(owner.composition_phase_selector)
    comp_actions.addWidget(owner.composition_magnetic_selector)
    comp_actions.addWidget(owner.composition_show_button)
    layout.addLayout(comp_actions)

    return card


def build_model_strip(owner: Any, parent: QWidget) -> QFrame:
    """Compact bottom model-error bar on View 0 (1-line slim bar when idle, full card with predictions)."""
    _tr = resolve_tr(owner)
    owner.model_panel = QFrame(parent)
    owner.model_panel.setObjectName("auditModelPanel")
    owner.model_panel.setProperty("compact", True)
    model_layout = QVBoxLayout(owner.model_panel)
    model_layout.setContentsMargins(12, 7, 12, 7)
    model_layout.setSpacing(6)
    owner._model_panel_layout = model_layout

    owner.model_header_widget = QWidget(owner.model_panel)
    model_header = QHBoxLayout(owner.model_header_widget)
    model_header.setContentsMargins(0, 0, 0, 0)
    model_header.setSpacing(8)
    model_title = QLabel(_tr("Active model error breakdown"), owner.model_header_widget)
    model_title.setObjectName("panelTitle")
    owner.model_group_selector = ComboBox(owner.model_header_widget)
    owner.model_group_selector.setObjectName("auditModelGroupSelector")
    owner.model_group_selector.addItem(_tr("By Config_type"), userData="config_type")
    owner.model_group_selector.addItem(_tr("By Composition"), userData="composition")
    owner.model_group_selector.currentIndexChanged.connect(
        owner._update_model_scope_summary
    )
    owner.model_group_selector.hide()
    model_header.addWidget(model_title)
    model_header.addStretch(1)
    model_header.addWidget(owner.model_group_selector)
    owner.model_header_widget.hide()
    model_layout.addWidget(owner.model_header_widget)

    owner.model_empty_label = QLabel(
        _tr(
            "No active predictions attached yet. Run predictions in Dataset Display to browse errors by group here."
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
            _tr("Group"),
            _tr("Frames"),
            _tr("E MAE / RMSE (meV/atom)"),
            _tr("F MAE / RMSE (meV/Å)"),
            _tr("V MAE / RMSE (meV/atom)"),
        ]
    )
    owner.model_error_table.verticalHeader().setVisible(False)
    owner.model_error_table.verticalHeader().setDefaultSectionSize(34)
    owner.model_error_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.model_error_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.model_error_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.model_error_table.setShowGrid(False)
    owner.model_error_table.setAlternatingRowColors(False)
    owner.model_error_table.setMaximumHeight(220)
    hdr = owner.model_error_table.horizontalHeader()
    hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    for col in (1, 2, 3, 4):
        hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
    owner.model_error_table.cellDoubleClicked.connect(owner._on_model_error_row_activated)
    owner.model_error_table.hide()
    model_layout.addWidget(owner.model_error_table)
    return owner.model_panel


def build_review_tab(owner: Any) -> None:
    """View 1: Issues & Gaps (Filter pills + Master-detail split with inline chart)."""
    _tr = resolve_tr(owner)
    review_tab = QWidget(owner.page_tabs)
    review_layout = QVBoxLayout(review_tab)
    review_layout.setContentsMargins(0, 2, 0, 0)
    review_layout.setSpacing(10)

    # Compact filter strip + summary
    filter_bar = QHBoxLayout()
    filter_bar.setContentsMargins(0, 0, 0, 0)
    filter_bar.setSpacing(6)
    owner.issue_filter_buttons: dict[str, QPushButton] = {}
    pill_style = (
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #475569; font-size: 12px; font-weight: 500; padding: 0 11px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
        f"QPushButton:checked {{ background: {palette.ACCENT_SOFT}; border-color: {palette.ACCENT}; "
        f"color: {palette.ACCENT_PRESSED}; font-weight: 600; }}"
    )
    for key, label in (
        ("all", _tr("All")),
        ("blocker", _tr("Severe errors")),
        ("review", _tr("Likely anomalies")),
        ("gap", _tr("Sparse coverage")),
        ("ignored", _tr("Ignored")),
    ):
        btn = QPushButton(label, review_tab)
        btn.setCheckable(True)
        btn.setFixedHeight(28)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(pill_style)
        btn.clicked.connect(lambda _=False, k=key: owner._set_issue_filter(k))
        owner.issue_filter_buttons[key] = btn
        filter_bar.addWidget(btn)
    owner.issue_filter_buttons["all"].setChecked(True)
    filter_bar.addStretch(1)

    owner.review_summary_label = QLabel("", review_tab)
    owner.review_summary_label.setObjectName("panelHint")
    filter_bar.addWidget(owner.review_summary_label)
    review_layout.addLayout(filter_bar)

    # Attach Send to Make Dataset button into evidence panel action row
    owner.send_to_make_dataset_button = PushButton(
        QIcon(":/images/src/images/make.svg"),
        _tr("Send to Make Dataset"),
        owner.evidence_panel,
    )
    owner.send_to_make_dataset_button.setFixedHeight(30)
    owner.send_to_make_dataset_button.setEnabled(False)
    owner.send_to_make_dataset_button.clicked.connect(owner._emit_topic_to_make_dataset)
    if hasattr(owner, "_evidence_actions_layout"):
        # Insert right before the primary send_button
        idx = owner._evidence_actions_layout.indexOf(owner.send_button)
        owner._evidence_actions_layout.insertWidget(max(0, idx), owner.send_to_make_dataset_button)

    # Horizontal splitter: Left = Issues table (42%), Right = Inline chart & explanation workbench (58%)
    owner.review_splitter = QSplitter(Qt.Orientation.Horizontal, review_tab)
    owner.review_splitter.setChildrenCollapsible(False)
    owner.review_splitter.setHandleWidth(8)
    owner.review_splitter.addWidget(owner.findings_panel)
    owner.review_splitter.addWidget(owner.evidence_panel)
    owner.review_splitter.setStretchFactor(0, 42)
    owner.review_splitter.setStretchFactor(1, 58)
    owner.review_splitter.setSizes([460, 640])
    review_layout.addWidget(owner.review_splitter, stretch=1)

    owner.page_tabs.addTab(review_tab, _tr("Issues & gaps"))


def build_evidence_tab(owner: Any) -> None:
    """View 2: Physical & Local Evidence (Left dimension rail + Right evidence / distribution stack)."""
    _tr = resolve_tr(owner)
    evidence_tab = QWidget(owner.page_tabs)
    body = QHBoxLayout(evidence_tab)
    body.setContentsMargins(0, 2, 0, 0)
    body.setSpacing(10)

    owner.dimension_rail = QFrame(evidence_tab)
    owner.dimension_rail.setObjectName("auditDimensionRail")
    owner.dimension_rail.setFixedWidth(226)
    rail_layout = QVBoxLayout(owner.dimension_rail)
    rail_layout.setContentsMargins(9, 10, 9, 10)
    rail_layout.setSpacing(8)
    rail_title = QLabel(_tr("Physical dimensions"), owner.dimension_rail)
    rail_title.setObjectName("panelTitle")
    owner.dimension_list = ListWidget(owner.dimension_rail)
    owner.dimension_list.setObjectName("auditDimensionList")
    owner.dimension_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    owner.dimension_list.currentRowChanged.connect(owner._apply_dimension_filter)
    rail_layout.addWidget(rail_title)
    rail_layout.addWidget(owner.dimension_list, stretch=1)

    owner.analyze_structure_evidence_button = PushButton(
        _tr("Analyze phases & spin"), owner.dimension_rail
    )
    owner.analyze_structure_evidence_button.setFixedHeight(30)
    owner.analyze_structure_evidence_button.clicked.connect(
        owner.requestStructureEvidenceSignal.emit
    )
    rail_layout.addWidget(owner.analyze_structure_evidence_button)

    # Hidden compatibility labels (label coverage already lives in View 0 KPI & top health pills)
    owner.label_availability_title = QLabel("", owner.dimension_rail)
    owner.label_availability_value = QLabel("", owner.dimension_rail)
    owner.label_availability_title.hide()
    owner.label_availability_value.hide()
    body.addWidget(owner.dimension_rail)

    # Right stacked workspace: index 0 = standard charts + SRO/Ward tables; index 1 = DistributionExplorer
    owner.evidence_stack = QStackedWidget(evidence_tab)

    owner.analysis_panel = QFrame(owner.evidence_stack)
    owner.analysis_panel.setObjectName("auditAnalysisPanel")
    analysis_layout = QVBoxLayout(owner.analysis_panel)
    analysis_layout.setContentsMargins(14, 12, 14, 12)
    analysis_layout.setSpacing(8)

    owner.analysis_tabs = owner.analysis_panel
    chart_controls = QHBoxLayout()
    chart_controls.setContentsMargins(0, 0, 0, 0)
    chart_controls.setSpacing(8)
    owner.evidence_heading_label = QLabel(_tr("Distribution & evidence"), owner.analysis_panel)
    owner.evidence_heading_label.setObjectName("panelTitle")
    chart_controls.addWidget(owner.evidence_heading_label)
    chart_controls.addStretch(1)

    owner.local_scope_selector = ComboBox(owner.analysis_panel)
    owner.local_scope_selector.setObjectName("auditLocalScopeSelector")
    owner.local_scope_selector.setMinimumWidth(110)
    owner.local_scope_selector.currentIndexChanged.connect(owner._on_local_scope_changed)
    owner.local_center_label = QLabel(_tr("Center"), owner.analysis_panel)
    owner.local_center_label.setObjectName("auditLocalCenterLabel")
    owner.local_center_selector = ComboBox(owner.analysis_panel)
    owner.local_center_selector.setObjectName("auditLocalCenterSelector")
    owner.local_center_selector.setMinimumWidth(68)
    owner.local_center_selector.currentIndexChanged.connect(owner._on_local_center_changed)
    owner.plot_selector_label = QLabel(_tr("View"), owner.analysis_panel)
    owner.plot_selector = ComboBox(owner.analysis_panel)
    owner.plot_selector.setObjectName("auditPlotSelector")
    owner.plot_selector.setMinimumWidth(180)
    owner.plot_selector.setMaximumWidth(320)
    owner.plot_selector.currentIndexChanged.connect(owner._show_selected_plot)

    chart_controls.addWidget(owner.local_scope_selector)
    chart_controls.addWidget(owner.local_center_label)
    chart_controls.addWidget(owner.local_center_selector)
    chart_controls.addWidget(owner.plot_selector_label)
    chart_controls.addWidget(owner.plot_selector)
    analysis_layout.addLayout(chart_controls)

    owner.analysis_status_label = QLabel("", owner.analysis_panel)
    owner.analysis_status_label.setObjectName("auditAnalysisStatus")
    owner.analysis_status_label.setWordWrap(True)
    analysis_layout.addWidget(owner.analysis_status_label)

    # Vertical splitter prevents chart / table overlap even at 840x560 detached window!
    owner.evidence_vsplit = QSplitter(Qt.Orientation.Vertical, owner.analysis_panel)
    owner.evidence_vsplit.setChildrenCollapsible(False)
    owner.evidence_vsplit.setHandleWidth(8)

    owner.chart_widget = AuditChartWidget(owner.evidence_vsplit)
    owner.chart_widget.setObjectName("auditChart")
    owner.chart_widget.setMinimumHeight(180)
    owner.chart_widget.selectedGroupSignal.connect(owner._on_chart_group_selected)
    owner._connect_chart_export(owner.chart_widget)
    owner.evidence_vsplit.addWidget(owner.chart_widget)

    # Lower detail container (holds Ward table or SRO shell table)
    lower_box = QWidget(owner.evidence_vsplit)
    lower_layout = QVBoxLayout(lower_box)
    lower_layout.setContentsMargins(0, 2, 0, 0)
    lower_layout.setSpacing(6)

    owner.ward_summary_label = QLabel(lower_box)
    owner.ward_summary_label.setObjectName("panelHint")
    owner.ward_summary_label.setWordWrap(True)
    lower_layout.addWidget(owner.ward_summary_label)

    owner.ward_table = TableWidget(lower_box)
    owner.ward_table.setColumnCount(6)
    owner.ward_table.setHorizontalHeaderLabels(
        [_tr("Index"), "Config_type", "|r|", "r (x, y, z)", "A (x, y, z)", "P (x, y, z)"]
    )
    owner.ward_table.verticalHeader().hide()
    owner.ward_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.ward_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.ward_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.ward_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    owner.ward_table.itemSelectionChanged.connect(owner._on_ward_row_selected)
    owner.ward_table.cellDoubleClicked.connect(lambda *_: owner._emit_chart_structures())
    lower_layout.addWidget(owner.ward_table, stretch=1)
    owner.ward_summary_label.hide()
    owner.ward_table.hide()

    owner.sro_evidence_panel = QWidget(lower_box)
    owner.sro_evidence_panel.setObjectName("auditSroEvidencePanel")
    sro_layout = QVBoxLayout(owner.sro_evidence_panel)
    sro_layout.setContentsMargins(0, 2, 0, 0)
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
    owner.sro_mode_selector.setMinimumWidth(200)
    owner.sro_mode_selector.currentIndexChanged.connect(owner._refresh_magnetic_sro_table)
    owner.sro_evidence_hint = QLabel("", owner.sro_evidence_panel)
    owner.sro_evidence_hint.setObjectName("panelHint")
    owner.sro_evidence_hint.setWordWrap(True)
    sro_header.addWidget(owner.sro_evidence_title)
    sro_header.addStretch(1)
    sro_header.addWidget(owner.sro_mode_selector)
    sro_layout.addLayout(sro_header)
    sro_layout.addWidget(owner.sro_evidence_hint)

    owner.sro_evidence_table = TableWidget(owner.sro_evidence_panel)
    owner.sro_evidence_table.setObjectName("auditSroEvidenceTable")
    owner.sro_evidence_table.verticalHeader().hide()
    owner.sro_evidence_table.verticalHeader().setDefaultSectionSize(32)
    owner.sro_evidence_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.sro_evidence_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.sro_evidence_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.sro_evidence_table.setShowGrid(False)
    owner.sro_evidence_table.setMinimumHeight(110)
    owner.sro_evidence_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    owner.sro_evidence_table.itemSelectionChanged.connect(owner._on_magnetic_sro_row_selected)
    owner.sro_evidence_table.cellDoubleClicked.connect(lambda *_: owner._emit_chart_structures())
    sro_layout.addWidget(owner.sro_evidence_table, stretch=1)
    lower_layout.addWidget(owner.sro_evidence_panel, stretch=1)
    owner.sro_evidence_panel.hide()

    owner.evidence_lower_box = lower_box
    lower_box.hide()
    owner.evidence_vsplit.addWidget(lower_box)
    owner.evidence_vsplit.setStretchFactor(0, 6)
    owner.evidence_vsplit.setStretchFactor(1, 4)
    analysis_layout.addWidget(owner.evidence_vsplit, stretch=1)

    chart_action_layout = QHBoxLayout()
    chart_action_layout.setContentsMargins(0, 0, 0, 0)
    owner.chart_selection_label = QLabel("", owner.analysis_panel)
    owner.chart_selection_label.setObjectName("auditChartSelection")
    owner.chart_send_button = PrimaryPushButton(
        _tr("Show selected structures"), owner.analysis_panel
    )
    owner.chart_send_button.setFixedHeight(30)
    owner.chart_send_button.setEnabled(False)
    owner.chart_send_button.clicked.connect(owner._emit_chart_structures)
    chart_action_layout.addWidget(owner.chart_selection_label, stretch=1)
    chart_action_layout.addStretch(1)
    chart_action_layout.addWidget(owner.chart_send_button)
    analysis_layout.addLayout(chart_action_layout)
    owner.evidence_stack.addWidget(owner.analysis_panel)

    # Stacked page 1: Free numeric-field explorer (no broken empty 0..1 form!)
    owner.distribution_tab = QFrame(owner.evidence_stack)
    owner.distribution_tab.setObjectName("auditAnalysisPanel")
    dist_layout = QVBoxLayout(owner.distribution_tab)
    dist_layout.setContentsMargins(14, 12, 14, 12)
    dist_layout.setSpacing(8)
    dist_title = QLabel(_tr("Explore numeric fields"), owner.distribution_tab)
    dist_title.setObjectName("panelTitle")
    dist_layout.addWidget(dist_title)
    owner.distribution_explorer = DistributionExplorerWidget(
        owner.distribution_tab, canvas_type=None
    )
    dist_layout.addWidget(owner.distribution_explorer, stretch=1)
    owner.evidence_stack.addWidget(owner.distribution_tab)

    body.addWidget(owner.evidence_stack, stretch=1)
    owner.page_tabs.addTab(evidence_tab, _tr("Physical evidence"))


# Legacy aliases kept for import stability
build_data_map_tab = build_evidence_tab
build_target_tab = lambda _owner: None
