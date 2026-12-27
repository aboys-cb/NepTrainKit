#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Composition card, Issues & Gaps tab, Physical Evidence tab, and collapsible Model bar."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication, QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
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
    QTableWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    ComboBox,
    FluentIcon,
    ListWidget,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    TableWidget,
)

from NepTrainKit import palette
from NepTrainKit.ui.views.audit.stylesheet import (
    AuditMetricBadgeDelegate,
    AuditPairRminDelegate,
    AuditShareBarDelegate,
    resolve_tr,
    set_audit_cta_emphasis,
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


def _legend_swatch(parent: QWidget, color: str, border: str, text: str) -> QWidget:
    holder = QWidget(parent)
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(5)
    dot = QFrame(holder)
    dot.setFixedSize(11, 11)
    dot.setStyleSheet(
        f"background: {color}; border: 1px solid {border}; border-radius: 3px;"
    )
    lbl = QLabel(text, holder)
    lbl.setObjectName("panelHint")
    row.addWidget(dot)
    row.addWidget(lbl)
    return holder


def build_pair_rmin_card(owner: Any, parent: QWidget) -> QWidget:
    """Adaptive Pair r_min & repulsion wall stage page (works for every dataset, no nep.txt needed)."""
    _tr = resolve_tr(owner)
    page = QWidget(parent)
    owner.pair_rmin_card = page
    owner.pair_rmin_columns = QBoxLayout(QBoxLayout.Direction.LeftToRight, page)
    owner.pair_rmin_columns.setContentsMargins(0, 0, 0, 0)
    owner.pair_rmin_columns.setSpacing(10)

    # Left sub-panel: Element-pair r_min matrix (or crisp single-element stat strip + tile)
    left_panel = QFrame(page)
    left_panel.setObjectName("auditPairMatrixSubPanel")
    left_layout = QVBoxLayout(left_panel)
    left_layout.setContentsMargins(13, 11, 13, 11)
    left_layout.setSpacing(8)
    owner.pair_rmin_matrix_panel = left_panel

    left_head = QHBoxLayout()
    left_head.setContentsMargins(0, 0, 0, 0)
    left_head.setSpacing(6)
    left_title = QLabel(_tr("Shortest interatomic distance (r_min)"), left_panel)
    left_title.setObjectName("panelTitle")
    owner.pair_rmin_badge = QLabel("—", left_panel)
    owner.pair_rmin_badge.setObjectName("coverageBadge")
    left_head.addWidget(left_title)
    left_head.addStretch(1)
    left_head.addWidget(owner.pair_rmin_badge)
    left_layout.addLayout(left_head)

    owner.pair_rmin_hint = QLabel(
        _tr("Model-free shortest distance per element pair (≤ 4.2 Å). Colored by ratio to covalent sum; click a cell to inspect the closest frame."),
        left_panel,
    )
    owner.pair_rmin_hint.setObjectName("panelHint")
    owner.pair_rmin_hint.setWordWrap(True)
    left_layout.addWidget(owner.pair_rmin_hint)

    # Pure-element compact stat cards (visible only when dataset has 1 element so 1x1 never looks sparse!)
    owner.pair_rmin_single_strip = QWidget(left_panel)
    single_row = QHBoxLayout(owner.pair_rmin_single_strip)
    single_row.setContentsMargins(0, 2, 0, 2)
    single_row.setSpacing(8)
    owner.pair_rmin_single_values: dict[str, QLabel] = {}
    for key, label in (
        ("r_min", _tr("Shortest r_min")),
        ("ratio", _tr("Covalent ratio")),
        ("pairs", _tr("Pairs ≤ 4.2 Å")),
    ):
        stat = QFrame(owner.pair_rmin_single_strip)
        stat.setObjectName("pairRminStatCard")
        s_lay = QVBoxLayout(stat)
        s_lay.setContentsMargins(10, 8, 10, 8)
        s_lay.setSpacing(2)
        val_lbl = QLabel("—", stat)
        val_lbl.setObjectName("pairRminStatValue")
        cap_lbl = QLabel(label, stat)
        cap_lbl.setObjectName("pairRminStatLabel")
        s_lay.addWidget(val_lbl)
        s_lay.addWidget(cap_lbl)
        owner.pair_rmin_single_values[key] = val_lbl
        single_row.addWidget(stat, stretch=1)
    owner.pair_rmin_single_strip.hide()
    left_layout.addWidget(owner.pair_rmin_single_strip)

    owner.pair_rmin_table = QTableWidget(left_panel)
    owner.pair_rmin_table.setObjectName("pairRminTable")
    owner._pair_rmin_delegate = AuditPairRminDelegate(owner.pair_rmin_table)
    owner.pair_rmin_table.setItemDelegate(owner._pair_rmin_delegate)
    owner.pair_rmin_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.pair_rmin_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.pair_rmin_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
    owner.pair_rmin_table.setShowGrid(False)
    owner.pair_rmin_table.setAlternatingRowColors(False)
    owner.pair_rmin_table.setCornerButtonEnabled(False)
    owner.pair_rmin_table.horizontalHeader().setStretchLastSection(False)
    owner.pair_rmin_table.verticalHeader().setStretchLastSection(False)
    owner.pair_rmin_table.horizontalHeader().setMinimumSectionSize(44)
    owner.pair_rmin_table.verticalHeader().setMinimumSectionSize(34)
    owner.pair_rmin_table.cellClicked.connect(owner._on_pair_rmin_cell_clicked)
    owner.pair_rmin_table.cellDoubleClicked.connect(
        lambda r, c: (
            owner._on_pair_rmin_cell_clicked(r, c),
            owner._emit_pair_rmin_closest_frame(),
        )
    )
    matrix_holder = QHBoxLayout()
    matrix_holder.setContentsMargins(0, 2, 0, 2)
    matrix_holder.addWidget(owner.pair_rmin_table)
    matrix_holder.addStretch(1)
    left_layout.addLayout(matrix_holder)

    legend_row = QHBoxLayout()
    legend_row.setContentsMargins(0, 2, 0, 0)
    legend_row.setSpacing(10)
    legend_row.addWidget(_legend_swatch(left_panel, "#FEE2E2", "#FCA5A5", _tr("< 0.65× collision")))
    legend_row.addWidget(_legend_swatch(left_panel, "#FEF3C7", "#FCD34D", _tr("0.65–0.85× repulsion")))
    legend_row.addWidget(_legend_swatch(left_panel, "#E0F2FE", "#7DD3FC", _tr("≥ 0.85× normal")))
    legend_row.addStretch(1)
    left_layout.addLayout(legend_row)
    left_layout.addStretch(1)

    left_actions = QHBoxLayout()
    left_actions.setContentsMargins(0, 4, 0, 0)
    left_actions.setSpacing(8)
    owner.pair_rmin_selection_label = QLabel(
        _tr("Click a pair tile to locate its closest-contact frame."),
        left_panel,
    )
    owner.pair_rmin_selection_label.setObjectName("matrixSelectionStatus")
    owner.pair_rmin_selection_label.setWordWrap(True)
    owner.pair_rmin_inspect_button = QPushButton(
        _tr("Inspect closest frame"), left_panel
    )
    owner.pair_rmin_inspect_button.setFixedHeight(28)
    owner.pair_rmin_inspect_button.setCursor(Qt.CursorShape.PointingHandCursor)
    set_audit_cta_emphasis(owner.pair_rmin_inspect_button, primary=True)
    owner.pair_rmin_inspect_button.setEnabled(False)
    owner.pair_rmin_inspect_button.clicked.connect(owner._emit_pair_rmin_closest_frame)
    left_actions.addWidget(owner.pair_rmin_selection_label, stretch=1)
    left_actions.addWidget(owner.pair_rmin_inspect_button)
    left_layout.addLayout(left_actions)

    # Right sub-panel: Interatomic pair-distance histogram
    right_panel = QFrame(page)
    right_panel.setObjectName("auditPairChartSubPanel")
    right_layout = QVBoxLayout(right_panel)
    right_layout.setContentsMargins(12, 10, 12, 10)
    right_layout.setSpacing(6)

    right_title = QLabel(_tr("Pair distance distribution (≤ 4.2 Å)"), right_panel)
    right_title.setObjectName("panelTitle")
    owner.pair_rmin_chart_hint = QLabel(
        _tr("Click any distance bin to select frames containing pairs in that range (orange marks < 0.5 Å overlaps)."),
        right_panel,
    )
    owner.pair_rmin_chart_hint.setObjectName("panelHint")
    owner.pair_rmin_chart_hint.setWordWrap(True)
    owner.pair_rmin_chart_hint.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
    )
    right_layout.addWidget(right_title)
    right_layout.addWidget(owner.pair_rmin_chart_hint)

    owner.pair_rmin_chart = AuditChartWidget(right_panel)
    owner.pair_rmin_chart.setObjectName("auditPairRminChart")
    owner.pair_rmin_chart.set_hide_inline_title(True)
    owner.pair_rmin_chart.setMinimumHeight(210)
    owner.pair_rmin_chart.selectedGroupSignal.connect(owner._on_pair_rmin_chart_selected)
    owner._connect_chart_export(owner.pair_rmin_chart)
    right_layout.addWidget(owner.pair_rmin_chart, stretch=1)

    right_actions = QHBoxLayout()
    right_actions.setContentsMargins(0, 2, 0, 0)
    right_actions.setSpacing(6)
    owner.pair_rmin_chart_selection_label = QLabel("", right_panel)
    owner.pair_rmin_chart_selection_label.setObjectName("auditChartSelection")
    owner.pair_rmin_chart_selection_label.setWordWrap(True)
    owner.pair_rmin_chart_show_button = PrimaryPushButton(
        _tr("Show selected structures"), right_panel
    )
    owner.pair_rmin_chart_show_button.setFixedHeight(27)
    owner.pair_rmin_chart_show_button.setEnabled(False)
    owner.pair_rmin_chart_show_button.clicked.connect(owner._emit_pair_rmin_chart_structures)
    right_actions.addWidget(owner.pair_rmin_chart_selection_label, stretch=1)
    right_actions.addWidget(owner.pair_rmin_chart_show_button)
    right_layout.addLayout(right_actions)

    owner.pair_rmin_columns.addWidget(left_panel, stretch=42)
    owner.pair_rmin_columns.addWidget(right_panel, stretch=58)
    return page


def build_config_overview_card(owner: Any, parent: QWidget) -> QFrame:
    """Full-height grouped physics profile + merged model RMSE stage page on View 0."""
    _tr = resolve_tr(owner)
    card = QFrame(parent)
    card.setObjectName("auditConfigPanel")
    card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    owner.config_overview_panel = card
    layout = QVBoxLayout(card)
    layout.setContentsMargins(2, 2, 2, 2)
    layout.setSpacing(8)

    # Row 1: Grouping toggle pills + Sort by error + filter + model badge + Phase Space CTA (single compact bar!)
    owner.config_overview_title = QLabel(_tr("Grouped physics profile"), card)
    owner.config_overview_title.setObjectName("panelTitle")
    owner.config_overview_title.hide()

    controls_row = QHBoxLayout()
    controls_row.setContentsMargins(0, 0, 0, 0)
    controls_row.setSpacing(6)
    pill_style = _compact_toggle_style()
    owner.config_mode_buttons: dict[str, QPushButton] = {}
    for key, label in (
        ("config_type", _tr("Config_type")),
        ("formula", _tr("Formula")),
        ("atom_count", _tr("Cell sizes")),
        ("phase", _tr("Phase")),
        ("formula_phase", _tr("Formula × Phase")),
        ("magnetic", _tr("Magnetic")),
    ):
        btn = QPushButton(label, card)
        btn.setCheckable(True)
        btn.setFixedHeight(26)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(pill_style)
        btn.clicked.connect(lambda _=False, k=key: owner._set_config_overview_mode(k))
        if key in {"phase", "formula_phase", "magnetic"}:
            btn.hide()
        owner.config_mode_buttons[key] = btn
        controls_row.addWidget(btn)
    owner.config_mode_buttons["config_type"].setChecked(True)

    owner.config_sort_error_button = QPushButton(_tr("Sort by error"), card)
    owner.config_sort_error_button.setCheckable(True)
    owner.config_sort_error_button.setFixedHeight(26)
    owner.config_sort_error_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.config_sort_error_button.setStyleSheet(
        "QPushButton { background: white; border: 1px solid #FDE68A; border-radius: 6px; "
        "color: #92400E; font-size: 11.5px; font-weight: 500; padding: 0 9px; }"
        "QPushButton:hover { background: #FFFBEB; border-color: #F59E0B; }"
        "QPushButton:checked { background: #FEF3C7; border-color: #D97706; color: #78350F; font-weight: 600; }"
    )
    owner.config_sort_error_button.toggled.connect(
        lambda *_: owner._populate_config_overview_table()
    )
    owner.config_sort_error_button.hide()
    controls_row.addWidget(owner.config_sort_error_button)

    owner.config_model_badge = QLabel("", card)
    owner.config_model_badge.setObjectName("auditModelInlineBadge")
    owner.config_model_badge.hide()
    controls_row.addWidget(owner.config_model_badge)
    controls_row.addStretch(1)

    owner.config_filter_edit = QLineEdit(card)
    owner.config_filter_edit.setFixedHeight(26)
    owner.config_filter_edit.setFixedWidth(185)
    owner.config_filter_edit.setClearButtonEnabled(True)
    owner.config_filter_edit.setPlaceholderText(_tr("Filter groups..."))
    owner.config_filter_edit.textChanged.connect(owner._populate_config_overview_table)
    owner.config_filter_edit.hide()
    controls_row.addWidget(owner.config_filter_edit)

    owner.open_phase_space_button = QPushButton(
        _tr("Explore in Phase Space →"), card
    )
    owner.open_phase_space_button.setFixedHeight(26)
    owner.open_phase_space_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.open_phase_space_button.setStyleSheet(
        f"QPushButton {{ background: {palette.ACCENT_SOFT}; border: 1px solid {palette.ACCENT_BORDER}; "
        f"border-radius: 6px; color: {palette.ACCENT_PRESSED}; "
        f"font-size: 11.5px; font-weight: 600; padding: 0 10px; }}"
        f"QPushButton:hover {{ background: #D7F3F5; border-color: {palette.ACCENT}; }}"
    )
    owner.open_phase_space_button.clicked.connect(owner.openPhaseSpaceSignal.emit)
    controls_row.addWidget(owner.open_phase_space_button)
    layout.addLayout(controls_row)

    owner.config_overview_summary_label = QLabel("", card)
    owner.config_overview_summary_label.setObjectName("panelHint")
    owner.config_overview_summary_label.setWordWrap(True)
    layout.addWidget(owner.config_overview_summary_label)

    owner.config_overview_table = TableWidget(card)
    owner.config_overview_table.setObjectName("overviewConfigTable")
    owner.config_overview_table.setColumnCount(13)
    owner.config_overview_table.setHorizontalHeaderLabels(
        [
            _tr("Config_type"),
            _tr("Frames"),
            _tr("Share"),
            _tr("Atoms"),
            _tr("V/at (Å³)"),
            _tr("E/at (eV)"),
            _tr("|F|max"),
            _tr("|m| (μB)"),
            _tr("|Fm|max"),
            _tr("E RMSE"),
            _tr("F RMSE"),
            _tr("V RMSE"),
            _tr("Fm RMSE"),
        ]
    )
    for col_idx, tip in (
        (6, _tr("Maximum force per frame (eV/Å)")),
        (8, _tr("Maximum magnetic force per frame (eV/μB)")),
        (9, _tr("Energy RMSE (meV/atom)")),
        (10, _tr("Force RMSE (meV/Å)")),
        (11, _tr("Virial RMSE (meV/atom)")),
        (12, _tr("Magnetic force RMSE (meV/μB)")),
    ):
        hdr_item = owner.config_overview_table.horizontalHeaderItem(col_idx)
        if hdr_item is not None:
            hdr_item.setToolTip(tip)
    owner.config_overview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.config_overview_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.config_overview_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    owner.config_overview_table.setShowGrid(False)
    owner.config_overview_table.setAlternatingRowColors(False)
    owner.config_overview_table.verticalHeader().setVisible(False)
    owner.config_overview_table.verticalHeader().setDefaultSectionSize(32)
    owner.config_overview_table.setMinimumHeight(180)
    owner.config_overview_table.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
    )
    for col_idx in range(1, 13):
        hdr_item = owner.config_overview_table.horizontalHeaderItem(col_idx)
        if hdr_item is not None:
            hdr_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
    hdr0 = owner.config_overview_table.horizontalHeaderItem(0)
    if hdr0 is not None:
        hdr0.setTextAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
    owner._config_share_delegate = AuditShareBarDelegate(owner.config_overview_table)
    owner.config_overview_table.setItemDelegateForColumn(2, owner._config_share_delegate)
    owner._config_error_delegate = AuditMetricBadgeDelegate(owner.config_overview_table)
    for col in (9, 10, 11, 12):
        owner.config_overview_table.setItemDelegateForColumn(col, owner._config_error_delegate)
    cfg_hdr = owner.config_overview_table.horizontalHeader()
    cfg_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    cfg_hdr.setMinimumSectionSize(44)
    cfg_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    cfg_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    owner.config_overview_table.setColumnWidth(2, 92)
    for col in range(3, 13):
        cfg_hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
    owner.config_overview_table.itemSelectionChanged.connect(
        owner._on_config_overview_selected
    )
    owner.config_overview_table.cellDoubleClicked.connect(
        lambda *_: owner._emit_config_overview_structures()
    )
    layout.addWidget(owner.config_overview_table, stretch=1)

    actions = QHBoxLayout()
    actions.setContentsMargins(0, 0, 0, 0)
    actions.setSpacing(8)
    owner.config_selection_label = QLabel("", card)
    owner.config_selection_label.setObjectName("auditChartSelection")
    owner.config_selection_label.setWordWrap(True)
    owner.clear_profile_highlight_button = QPushButton(_tr("Clear selection"), card)
    owner.clear_profile_highlight_button.setFixedHeight(28)
    owner.clear_profile_highlight_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.clear_profile_highlight_button.setStyleSheet(pill_style)
    owner.clear_profile_highlight_button.clicked.connect(owner._clear_profile_selection)
    owner.clear_profile_highlight_button.hide()

    owner.profile_send_make_button = QPushButton(
        QIcon(":/images/src/images/make.svg"),
        _tr("Send to Make Dataset"),
        card,
    )
    owner.profile_send_make_button.setFixedHeight(28)
    owner.profile_send_make_button.setIconSize(QSize(14, 14))
    owner.profile_send_make_button.setCursor(Qt.CursorShape.PointingHandCursor)
    set_audit_cta_emphasis(owner.profile_send_make_button, primary=False)
    owner.profile_send_make_button.setEnabled(False)
    owner.profile_send_make_button.clicked.connect(owner._emit_config_group_to_make_dataset)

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
    actions.addWidget(owner.profile_send_make_button)
    actions.addWidget(owner.view_config_group_button)
    layout.addLayout(actions)
    return card


def build_composition_card(owner: Any, parent: QWidget) -> QFrame:
    """Right-hand card on View 0 for multi-composition systems (Ternary map + 1D projection + Target guides)."""
    _tr = resolve_tr(owner)
    card = QFrame(parent)
    card.setObjectName("auditCompositionPanel")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(6)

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
    owner.composition_evidence_button.hide()
    layout.addLayout(title_row)

    owner.composition_map_hint = QLabel("", card)
    owner.composition_map_hint.setObjectName("panelHint")
    owner.composition_map_hint.setWordWrap(True)
    owner.composition_map_hint.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
    )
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
    owner.composition_chart.setMinimumHeight(205)
    owner.composition_chart.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
    )
    owner.composition_chart.selectedGroupSignal.connect(
        owner._on_composition_group_selected
    )
    owner._connect_chart_export(owner.composition_chart)
    layout.addWidget(owner.composition_chart, stretch=1)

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
    owner.composition_table.verticalHeader().setDefaultSectionSize(28)
    owner.composition_table.setMinimumHeight(87)
    owner.composition_table.setMaximumHeight(143)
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
    owner.composition_show_button.setFixedHeight(27)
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
    """Embedded single-level Quality Check stage page (Filter pills + Duplicate bar + Master-detail split)."""
    _tr = resolve_tr(owner)
    stage_parent = getattr(owner, "coverage_stage_stack", owner.page_tabs)
    review_tab = QWidget(stage_parent)
    owner.quality_stage_page = review_tab
    review_layout = QVBoxLayout(review_tab)
    review_layout.setContentsMargins(2, 2, 2, 2)
    review_layout.setSpacing(8)

    # Compact filter strip + summary
    filter_bar = QHBoxLayout()
    filter_bar.setContentsMargins(0, 0, 0, 0)
    filter_bar.setSpacing(6)
    owner.issue_filter_buttons: dict[str, QPushButton] = {}
    pill_style = (
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #475569; font-size: 11.5px; font-weight: 500; padding: 0 10px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
        f"QPushButton:checked {{ background: {palette.ACCENT_SOFT}; border-color: {palette.ACCENT}; "
        f"color: {palette.ACCENT_PRESSED}; font-weight: 600; }}"
    )
    for key, label in (
        ("all", _tr("All")),
        ("blocker", _tr("Severe errors")),
        ("review", _tr("Needs check")),
        ("ignored", _tr("Ignored")),
    ):
        btn = QPushButton(label, review_tab)
        btn.setCheckable(True)
        btn.setFixedHeight(26)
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

    # Compact exact-duplicate summary bar (replaces flooding the table with "Repeated geometry group 1..N"!)
    owner.duplicate_summary_bar = QFrame(review_tab)
    owner.duplicate_summary_bar.setObjectName("auditDuplicateBar")
    dup_row = QHBoxLayout(owner.duplicate_summary_bar)
    dup_row.setContentsMargins(12, 7, 12, 7)
    dup_row.setSpacing(8)
    owner.duplicate_summary_label = QLabel("", owner.duplicate_summary_bar)
    owner.duplicate_summary_label.setObjectName("explainBody")
    owner.duplicate_summary_label.setWordWrap(True)
    owner.select_redundant_duplicates_button = QPushButton(
        _tr("Select redundant copies"), owner.duplicate_summary_bar
    )
    owner.select_redundant_duplicates_button.setFixedHeight(26)
    owner.select_redundant_duplicates_button.setCursor(Qt.CursorShape.PointingHandCursor)
    set_audit_cta_emphasis(owner.select_redundant_duplicates_button, primary=True)
    owner.select_redundant_duplicates_button.clicked.connect(
        owner._emit_redundant_duplicates
    )
    owner.select_all_duplicates_button = QPushButton(
        _tr("View all duplicate frames"), owner.duplicate_summary_bar
    )
    owner.select_all_duplicates_button.setFixedHeight(26)
    owner.select_all_duplicates_button.setCursor(Qt.CursorShape.PointingHandCursor)
    set_audit_cta_emphasis(owner.select_all_duplicates_button, primary=False)
    owner.select_all_duplicates_button.clicked.connect(
        owner._emit_all_duplicates
    )
    dup_row.addWidget(owner.duplicate_summary_label, stretch=1)
    dup_row.addWidget(owner.select_redundant_duplicates_button)
    dup_row.addWidget(owner.select_all_duplicates_button)
    owner.duplicate_summary_bar.hide()
    review_layout.addWidget(owner.duplicate_summary_bar)

    # Attach Send to Make Dataset button into evidence panel action row (dynamically promoted for gaps!)
    owner.send_to_make_dataset_button = QPushButton(
        QIcon(":/images/src/images/make.svg"),
        _tr("Send to Make Dataset"),
        owner.evidence_panel,
    )
    owner.send_to_make_dataset_button.setFixedHeight(30)
    owner.send_to_make_dataset_button.setIconSize(QSize(14, 14))
    owner.send_to_make_dataset_button.setCursor(Qt.CursorShape.PointingHandCursor)
    set_audit_cta_emphasis(owner.send_to_make_dataset_button, primary=False)
    owner.send_to_make_dataset_button.setEnabled(False)
    owner.send_to_make_dataset_button.clicked.connect(owner._emit_topic_to_make_dataset)
    if hasattr(owner, "_evidence_actions_layout"):
        idx = owner._evidence_actions_layout.indexOf(owner.send_button)
        owner._evidence_actions_layout.insertWidget(max(0, idx), owner.send_to_make_dataset_button)

    # Horizontal splitter: Left = Defects table (42%), Right = Inline chart & explanation workbench (58%)
    owner.review_splitter = QSplitter(Qt.Orientation.Horizontal, review_tab)
    owner.review_splitter.setChildrenCollapsible(False)
    owner.review_splitter.setHandleWidth(8)
    owner.review_splitter.addWidget(owner.findings_panel)
    owner.review_splitter.addWidget(owner.evidence_panel)
    owner.review_splitter.setStretchFactor(0, 42)
    owner.review_splitter.setStretchFactor(1, 58)
    owner.review_splitter.setSizes([460, 640])
    review_layout.addWidget(owner.review_splitter, stretch=1)

    if hasattr(owner, "coverage_stage_stack"):
        owner.coverage_stage_stack.addWidget(review_tab)
    else:
        owner.page_tabs.addTab(review_tab, _tr("Quality check"))


def build_evidence_tab(owner: Any) -> None:
    """Build full-width physical evidence & field-explorer pages embedded in Tab 0's Coverage Stage."""
    _tr = resolve_tr(owner)
    stage_parent = getattr(owner, "coverage_stage_stack", owner.page_tabs)

    # Hidden backing dimension_list kept synchronized 1-to-1 with Coverage Stage pills
    owner.dimension_rail = QWidget(stage_parent)
    owner.dimension_rail.setObjectName("auditDimensionRail")
    owner.dimension_list = ListWidget(owner.dimension_rail)
    owner.dimension_list.setObjectName("auditDimensionList")
    owner.dimension_list.currentRowChanged.connect(owner._apply_dimension_filter)
    owner.label_availability_title = QLabel("", owner.dimension_rail)
    owner.label_availability_value = QLabel("", owner.dimension_rail)
    owner.dimension_rail.hide()

    # Full-width embedded physical evidence workspace (Phase / Magnetic / SRO / NEP cutoffs / Ward)
    owner.analysis_panel = QFrame(stage_parent)
    owner.analysis_panel.setObjectName("auditAnalysisPanel")
    analysis_layout = QVBoxLayout(owner.analysis_panel)
    analysis_layout.setContentsMargins(2, 2, 2, 2)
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
    owner.plot_selector.setMaximumWidth(340)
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

    # Inline on-demand prompt shown only when Phase / Magnetic / SRO has not been analyzed yet
    owner.evidence_prompt_banner = QFrame(owner.analysis_panel)
    owner.evidence_prompt_banner.setObjectName("auditEvidencePromptBanner")
    prompt_row = QHBoxLayout(owner.evidence_prompt_banner)
    prompt_row.setContentsMargins(14, 12, 14, 12)
    prompt_row.setSpacing(12)
    owner.evidence_prompt_text = QLabel(
        _tr("Run structural phase, magnetic order, and chemical SRO analysis on demand to unlock crystal-phase and spin breakdowns."),
        owner.evidence_prompt_banner,
    )
    owner.evidence_prompt_text.setObjectName("explainBody")
    owner.evidence_prompt_text.setWordWrap(True)
    owner.evidence_prompt_button = QPushButton(
        FluentIcon.PLAY.icon(), _tr("Analyze phases & spin"), owner.evidence_prompt_banner
    )
    owner.evidence_prompt_button.setFixedHeight(30)
    owner.evidence_prompt_button.setIconSize(QSize(13, 13))
    owner.evidence_prompt_button.setCursor(Qt.CursorShape.PointingHandCursor)
    set_audit_cta_emphasis(owner.evidence_prompt_button, primary=True)
    owner.evidence_prompt_button.clicked.connect(owner.requestStructureEvidenceSignal.emit)
    prompt_row.addWidget(owner.evidence_prompt_text, stretch=1)
    prompt_row.addWidget(owner.evidence_prompt_button)
    owner.evidence_prompt_banner.hide()
    analysis_layout.addWidget(owner.evidence_prompt_banner)

    # Vertical splitter prevents chart / table overlap even at narrow detached sizes
    owner.evidence_vsplit = QSplitter(Qt.Orientation.Vertical, owner.analysis_panel)
    owner.evidence_vsplit.setChildrenCollapsible(False)
    owner.evidence_vsplit.setHandleWidth(8)

    owner.chart_widget = AuditChartWidget(owner.evidence_vsplit)
    owner.chart_widget.setObjectName("auditChart")
    owner.chart_widget.setMinimumHeight(180)
    owner.chart_widget.selectedGroupSignal.connect(owner._on_chart_group_selected)
    owner._connect_chart_export(owner.chart_widget)
    owner.evidence_vsplit.addWidget(owner.chart_widget)

    lower_box = QWidget(owner.evidence_vsplit)
    lower_layout = QVBoxLayout(lower_box)
    lower_layout.setContentsMargins(0, 2, 0, 0)
    lower_layout.setSpacing(6)

    owner.ward_kpi_strip = QWidget(lower_box)
    ward_kpi_row = QHBoxLayout(owner.ward_kpi_strip)
    ward_kpi_row.setContentsMargins(0, 0, 0, 2)
    ward_kpi_row.setSpacing(8)
    owner.ward_kpi_values: dict[str, QLabel] = {}
    for w_key, w_lbl in (
        ("calculable", _tr("Calculable frames")),
        ("median", _tr("Median |r| (μeV/at)")),
        ("p95_max", _tr("P95 / Max |r|")),
        ("high", _tr("Frames > 1 μeV/at")),
    ):
        stat = QFrame(owner.ward_kpi_strip)
        stat.setObjectName("pairRminStatCard")
        s_lay = QVBoxLayout(stat)
        s_lay.setContentsMargins(10, 7, 10, 7)
        s_lay.setSpacing(2)
        val_lbl = QLabel("—", stat)
        val_lbl.setObjectName("pairRminStatValue")
        cap_lbl = QLabel(w_lbl, stat)
        cap_lbl.setObjectName("pairRminStatLabel")
        s_lay.addWidget(val_lbl)
        s_lay.addWidget(cap_lbl)
        owner.ward_kpi_values[w_key] = val_lbl
        ward_kpi_row.addWidget(stat, stretch=1)
    lower_layout.addWidget(owner.ward_kpi_strip)
    owner.ward_kpi_strip.hide()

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
    owner.ward_table.verticalHeader().setDefaultSectionSize(32)
    owner.ward_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.ward_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.ward_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.ward_table.setShowGrid(False)
    owner.ward_table.setMinimumHeight(120)
    owner.ward_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    owner.ward_table.horizontalHeader().setStretchLastSection(True)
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
    owner.sro_evidence_table.setMinimumHeight(96)
    owner.sro_evidence_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    owner.sro_evidence_table.itemSelectionChanged.connect(owner._on_magnetic_sro_row_selected)
    owner.sro_evidence_table.cellDoubleClicked.connect(lambda *_: owner._emit_chart_structures())
    sro_layout.addWidget(owner.sro_evidence_table, stretch=1)
    lower_layout.addWidget(owner.sro_evidence_panel, stretch=1)
    owner.sro_evidence_panel.hide()

    # Phase / Magnetic per-group physics & Config_type breakdown table (fills lower half cleanly!)
    owner.evidence_detail_panel = QWidget(lower_box)
    owner.evidence_detail_panel.setObjectName("auditEvidenceDetailPanel")
    detail_layout = QVBoxLayout(owner.evidence_detail_panel)
    detail_layout.setContentsMargins(0, 4, 0, 0)
    detail_layout.setSpacing(6)
    detail_head = QHBoxLayout()
    detail_head.setContentsMargins(0, 0, 0, 0)
    detail_head.setSpacing(8)
    owner.evidence_detail_title = QLabel(
        _tr("Phase breakdown & physics summary"), owner.evidence_detail_panel
    )
    owner.evidence_detail_title.setObjectName("panelTitle")
    owner.evidence_detail_hint = QLabel(
        _tr("Click a row to select matching frames; double-click to inspect in Dataset Display."),
        owner.evidence_detail_panel,
    )
    owner.evidence_detail_hint.setObjectName("panelHint")
    detail_head.addWidget(owner.evidence_detail_title)
    detail_head.addWidget(owner.evidence_detail_hint, stretch=1)
    detail_layout.addLayout(detail_head)

    owner.evidence_detail_table = TableWidget(owner.evidence_detail_panel)
    owner.evidence_detail_table.setObjectName("auditEvidenceDetailTable")
    owner.evidence_detail_table.setColumnCount(8)
    owner.evidence_detail_table.setHorizontalHeaderLabels(
        [
            _tr("Phase"),
            _tr("Frames"),
            _tr("Share"),
            _tr("V/at (Å³)"),
            _tr("E/at (eV)"),
            _tr("|F|max"),
            _tr("|m| (μB)"),
            _tr("Top Config_types"),
        ]
    )
    for col_idx in (1, 2, 3, 4, 5, 6):
        hdr_item = owner.evidence_detail_table.horizontalHeaderItem(col_idx)
        if hdr_item is not None:
            hdr_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
    owner.evidence_detail_table.verticalHeader().hide()
    owner.evidence_detail_table.verticalHeader().setDefaultSectionSize(32)
    owner.evidence_detail_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.evidence_detail_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.evidence_detail_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.evidence_detail_table.setShowGrid(False)
    owner.evidence_detail_table.setMinimumHeight(100)
    owner._evidence_detail_share_delegate = AuditShareBarDelegate(owner.evidence_detail_table)
    owner.evidence_detail_table.setItemDelegateForColumn(2, owner._evidence_detail_share_delegate)
    det_hdr = owner.evidence_detail_table.horizontalHeader()
    det_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    det_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    det_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    owner.evidence_detail_table.setColumnWidth(2, 96)
    for col_idx in (3, 4, 5, 6):
        det_hdr.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.ResizeToContents)
    det_hdr.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
    owner.evidence_detail_table.itemSelectionChanged.connect(
        owner._on_evidence_detail_row_selected
    )
    owner.evidence_detail_table.cellDoubleClicked.connect(
        lambda *_: owner._emit_chart_structures()
    )
    detail_layout.addWidget(owner.evidence_detail_table, stretch=1)
    lower_layout.addWidget(owner.evidence_detail_panel, stretch=1)
    owner.evidence_detail_panel.hide()

    owner.evidence_lower_box = lower_box
    lower_box.hide()
    owner.evidence_vsplit.addWidget(lower_box)
    owner.evidence_vsplit.setStretchFactor(0, 5)
    owner.evidence_vsplit.setStretchFactor(1, 5)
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

    # Free numeric-field explorer embedded as a Coverage Stage page
    owner.distribution_tab = QFrame(stage_parent)
    owner.distribution_tab.setObjectName("auditDistributionPanel")
    dist_layout = QVBoxLayout(owner.distribution_tab)
    dist_layout.setContentsMargins(2, 2, 2, 2)
    dist_layout.setSpacing(8)
    dist_title = QLabel(_tr("Explore numeric fields"), owner.distribution_tab)
    dist_title.setObjectName("panelTitle")
    dist_layout.addWidget(dist_title)
    owner.distribution_explorer = DistributionExplorerWidget(
        owner.distribution_tab, canvas_type=None
    )
    owner.distribution_explorer.setMinimumHeight(300)
    dist_layout.addWidget(owner.distribution_explorer, stretch=1)

    if hasattr(owner, "coverage_stage_stack"):
        owner.coverage_stage_stack.addWidget(owner.analysis_panel)
        owner.coverage_stage_stack.addWidget(owner.distribution_tab)
    owner.evidence_stack = getattr(owner, "coverage_stage_stack", None)


# Legacy aliases kept for import stability
build_data_map_tab = build_evidence_tab
build_target_tab = lambda _owner: None
