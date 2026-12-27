#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Top-level UI construction and View 0 (Overview & Composition) for Training Set Audit."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication, QSize, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    FluentIcon,
    IconWidget,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    TableWidget,
)

from NepTrainKit import palette
from NepTrainKit.ui.pages.training_set_audit_overview import (
    OVERVIEW_HEAT_COLORS as _OVERVIEW_HEAT_COLORS,
    MatrixItemDelegate as _MatrixItemDelegate,
)
from NepTrainKit.ui.views.audit.stylesheet import (
    AuditPillDelegate,
    resolve_tr,
    set_audit_cta_emphasis,
)
from NepTrainKit.ui.views.audit.tabs_builder import (
    build_composition_card,
    build_config_overview_card,
    build_evidence_tab,
    build_model_strip,
    build_pair_rmin_card,
    build_review_tab,
)
from NepTrainKit.ui.widgets.audit_chart import AuditChartWidget
from NepTrainKit.ui.widgets.layout import FlowLayout


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


class _CurrentPageStackedWidget(QWidget):
    """Lightweight page switcher whose size and heightForWidth track ONLY the visible page."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._pages: list[QWidget] = []
        self._current: QWidget | None = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

    def addWidget(self, w: QWidget) -> int:  # noqa: N802
        self._pages.append(w)
        self._layout.addWidget(w)
        if self._current is None:
            self._current = w
            w.show()
        else:
            w.hide()
        self.updateGeometry()
        return len(self._pages) - 1

    def count(self) -> int:
        return len(self._pages)

    def widget(self, index: int) -> QWidget | None:
        return self._pages[index] if 0 <= index < len(self._pages) else None

    def currentWidget(self) -> QWidget | None:  # noqa: N802
        return self._current

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802
        if 0 <= index < len(self._pages):
            self.setCurrentWidget(self._pages[index])

    def setCurrentWidget(self, w: QWidget) -> None:  # noqa: N802
        if w not in self._pages:
            return
        self._current = w
        for page in self._pages:
            page.setVisible(page is w)
        self.updateGeometry()


class _ClickableMetricCell(QWidget):
    """Metric cell that acts like a subtle clickable card when wired."""

    def __init__(self, on_click, parent: QWidget | None = None):
        super().__init__(parent)
        self._on_click = on_click
        self.setObjectName("auditHealthCell")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and callable(self._on_click):
            self._on_click()
        super().mouseReleaseEvent(event)


class _SelectableNoteLabel(QLabel):
    """Crisp adaptive QLabel exposing QTextEdit-compatible setPlainText/toPlainText."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__("", parent)
        self.setObjectName("explainBody")
        self.setWordWrap(True)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

    def setPlainText(self, text: str) -> None:
        self.setText(text)

    def toPlainText(self) -> str:
        return self.text()


def _make_pill_button(
    text: str,
    parent: QWidget,
    *,
    fg: str = "#334155",
    bg: str = "#F1F5F9",
    border: str = "#E2E8F0",
    hover_bg: str = "#E2E8F0",
) -> QPushButton:
    btn = QPushButton(text, parent)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFixedHeight(24)
    btn.setStyleSheet(
        f"QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {border}; "
        f"border-radius: 6px; padding: 0 9px; font-size: 11.5px; font-weight: 600; }}"
        f"QPushButton:hover {{ background: {hover_bg}; }}"
    )
    return btn


def add_metric(
    owner: Any,
    layout: QHBoxLayout,
    label_text: str,
    value_text: str,
    *,
    last: bool = False,
    sub_text: str = "",
) -> tuple[QLabel, QLabel]:
    """Append one compact KPI cell to the overview metric band."""
    cell = QWidget(owner.metric_band)
    cell.setObjectName("auditMetricCell")
    cell.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    cell_layout = QVBoxLayout(cell)
    cell_layout.setContentsMargins(12, 2, 12, 2)
    cell_layout.setSpacing(2)

    label = QLabel(label_text, cell)
    label.setObjectName("metricLabel")
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    label.setWordWrap(False)

    value = QLabel(value_text, cell)
    value.setObjectName("metricValue")
    value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    value.setWordWrap(True)

    cell_layout.addWidget(label)
    cell_layout.addWidget(value)
    if sub_text is not None:
        sub = QLabel(sub_text, cell)
        sub.setObjectName("metricSub")
        sub.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        sub.setWordWrap(True)
        cell_layout.addWidget(sub)
        value._sub_label = sub
    cell_layout.addStretch(1)
    layout.addWidget(cell, stretch=1)
    if not last:
        divider = QFrame(owner.metric_band)
        divider.setObjectName("metricDivider")
        divider.setFrameShape(QFrame.Shape.VLine)
        layout.addWidget(divider)
    return value, label


def add_evidence_block(
    layout: QGridLayout,
    row: int,
    title: str,
    parent: QWidget,
) -> _SelectableNoteLabel:
    """Create one clean inline key-value note row inside the structured explanation card."""
    heading = QLabel(title, parent)
    heading.setStyleSheet("color: #0F172A; font-size: 12px; font-weight: 700;")
    heading.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    text = _SelectableNoteLabel(parent)
    layout.addWidget(heading, row, 0)
    layout.addWidget(text, row, 1)
    return text


def _build_no_dataset_panel(owner: Any, root: QVBoxLayout) -> None:
    _tr = resolve_tr(owner)
    owner.no_dataset_panel = QFrame(owner)
    owner.no_dataset_panel.setObjectName("auditNoDatasetPanel")
    no_dataset_layout = QVBoxLayout(owner.no_dataset_panel)
    no_dataset_layout.setContentsMargins(32, 30, 32, 30)
    no_dataset_layout.setSpacing(10)
    no_dataset_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

    icon = IconWidget(FluentIcon.DOCUMENT, owner.no_dataset_panel)
    icon.setFixedSize(36, 36)
    no_dataset_layout.addWidget(icon, alignment=Qt.AlignmentFlag.AlignHCenter)

    owner.no_dataset_state = QLabel(
        QCoreApplication.translate("TrainingSetAuditWidget", "No dataset loaded"),
        owner.no_dataset_panel,
    )
    owner.no_dataset_state.setObjectName("auditNoDatasetState")
    owner.no_dataset_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
    owner.no_dataset_state.setWordWrap(True)
    owner.no_dataset_state.setMaximumWidth(480)
    owner.no_dataset_state.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Minimum,
    )
    owner.no_dataset_hint = QLabel(
        _tr(
            "Open a structure or result file in Dataset Display to inspect labels, compositions, and anomalies."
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

    cap_row = QHBoxLayout()
    cap_row.setSpacing(6)
    cap_row.setAlignment(Qt.AlignmentFlag.AlignHCenter)
    for cap_text in (
        _tr("Anomaly & label checks"),
        _tr("Composition · Phase · Magnetic · SRO"),
        _tr("One-click 3D inspect & sampling"),
    ):
        pill = QLabel(cap_text, owner.no_dataset_panel)
        pill.setStyleSheet(
            "background: #F1F5F9; color: #475569; border-radius: 5px; padding: 3px 8px; font-size: 11px; font-weight: 500;"
        )
        cap_row.addWidget(pill)

    owner.no_dataset_action_button = PrimaryPushButton(
        _tr("Open dataset"), owner.no_dataset_panel
    )
    owner.no_dataset_action_button.setFixedHeight(32)
    owner.no_dataset_action_button.setAccessibleName(_tr("Open dataset"))
    owner.no_dataset_action_button.clicked.connect(owner.requestDatasetOpenSignal)

    no_dataset_layout.addWidget(owner.no_dataset_state)
    no_dataset_layout.addWidget(owner.no_dataset_hint)
    no_dataset_layout.addLayout(cap_row)
    no_dataset_layout.addSpacing(4)
    no_dataset_layout.addWidget(
        owner.no_dataset_action_button,
        alignment=Qt.AlignmentFlag.AlignHCenter,
    )
    owner.retry_audit_button = PrimaryPushButton(
        FluentIcon.SYNC, _tr("Re-run checks"), owner.no_dataset_panel
    )
    owner.retry_audit_button.setFixedHeight(32)
    owner.retry_audit_button.clicked.connect(owner.rerunAuditSignal.emit)
    no_dataset_layout.addWidget(
        owner.retry_audit_button, alignment=Qt.AlignmentFlag.AlignHCenter
    )
    owner.no_dataset_panel.setMinimumWidth(440)
    owner.no_dataset_panel.setMaximumWidth(560)
    root.addWidget(
        owner.no_dataset_panel,
        stretch=1,
        alignment=Qt.AlignmentFlag.AlignCenter,
    )


def _build_header(owner: Any) -> None:
    """Build a crisp responsive header bar (1 sleek row on desktop, wraps cleanly on narrow detached windows)."""
    _tr = resolve_tr(owner)
    owner.audit_header = QFrame(owner)
    owner.audit_header.setObjectName("auditHeader")
    owner.audit_header_layout = QBoxLayout(
        QBoxLayout.Direction.LeftToRight, owner.audit_header
    )
    owner.audit_header_layout.setContentsMargins(14, 8, 14, 8)
    owner.audit_header_layout.setSpacing(8)

    left_group = QWidget(owner.audit_header)
    left_row = QHBoxLayout(left_group)
    left_row.setContentsMargins(0, 0, 0, 0)
    left_row.setSpacing(8)

    owner.header_label = QLabel(_tr("Dataset Audit"), left_group)
    owner.header_label.setObjectName("auditTitle")
    owner.dataset_label = QLabel(
        QCoreApplication.translate("TrainingSetAuditWidget", "No dataset loaded"),
        left_group,
    )
    owner.dataset_label.setObjectName("auditDataset")
    owner.dataset_label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse
    )
    owner.scope_pill_label = QLabel("", left_group)
    owner.scope_pill_label.setObjectName("auditScopePill")
    owner.scope_pill_label.hide()

    owner.model_badge_label = QLabel("", left_group)
    owner.model_badge_label.setObjectName("auditModelBadge")
    owner.model_badge_label.hide()

    # Keep generated_at_label for diagnostics/tooltip compatibility, hidden from visual clutter.
    owner.generated_at_label = QLabel("", left_group)
    owner.generated_at_label.setObjectName("auditGeneratedAt")
    owner.generated_at_label.hide()

    left_row.addWidget(owner.header_label)
    left_row.addWidget(owner.dataset_label)
    left_row.addWidget(owner.scope_pill_label)
    left_row.addWidget(owner.model_badge_label)
    left_row.addStretch(1)

    right_group = QWidget(owner.audit_header)
    right_row = QHBoxLayout(right_group)
    right_row.setContentsMargins(0, 0, 0, 0)
    right_row.setSpacing(7)

    owner.view_picker = SegmentedWidget(right_group)
    for key, title in (
        ("overview", _tr("Overview & coverage")),
        ("issues", _tr("Quality check")),
    ):
        owner.view_picker.addItem(
            key,
            title,
            lambda _=False, k=key: owner._select_main_view(k),
        )
    owner.view_picker.setCurrentItem("overview")
    owner.view_picker.setSizePolicy(
        QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
    )
    owner.view_picker.hide()

    toolbar_btn_style = (
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #334155; font-size: 12px; font-weight: 500; padding: 0 9px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
        "QPushButton:disabled { color: #CBD5E1; background: #F8FAFC; border-color: #EEF2F6; }"
    )
    owner.rerun_button = QPushButton(
        FluentIcon.SYNC.icon(), _tr("Re-run checks"), right_group
    )
    owner.rerun_button.setFixedHeight(28)
    owner.rerun_button.setIconSize(QSize(13, 13))
    owner.rerun_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.rerun_button.setStyleSheet(toolbar_btn_style)
    owner.rerun_button.clicked.connect(owner.rerunAuditSignal.emit)

    owner.export_report_button = QPushButton(
        FluentIcon.SAVE.icon(), _tr("Export HTML report"), right_group
    )
    owner.export_report_button.setFixedHeight(28)
    owner.export_report_button.setIconSize(QSize(13, 13))
    owner.export_report_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.export_report_button.setStyleSheet(toolbar_btn_style)
    owner.export_report_button.clicked.connect(owner._choose_and_export_report)

    owner.detach_button = QPushButton(
        FluentIcon.FULL_SCREEN.icon(), _tr("Separate window"), right_group
    )
    owner.detach_button.setFixedHeight(28)
    owner.detach_button.setIconSize(QSize(13, 13))
    owner.detach_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.detach_button.setStyleSheet(toolbar_btn_style)
    owner.detach_button.setToolTip(_tr("Open in separate window"))
    owner.detach_button.setAccessibleName(
        _tr("Open Training Set Audit in a separate window")
    )
    owner.detach_button.clicked.connect(owner.detachRequestedSignal)

    right_row.addWidget(owner.rerun_button)
    right_row.addWidget(owner.export_report_button)
    right_row.addWidget(owner.detach_button)

    owner.audit_header_layout.addWidget(left_group, stretch=1)
    owner.audit_header_layout.addWidget(right_group)


def _build_overview_tab(owner: Any) -> None:
    """View 0: Overview & Composition (KPI strip + Co-occurrence & Element sets + Composition map + Collapsible model bar)."""
    _tr = resolve_tr(owner)
    summary_scroll = QScrollArea(owner.page_tabs)
    summary_scroll.setObjectName("auditScrollArea")
    summary_scroll.setFrameShape(QFrame.Shape.NoFrame)
    summary_scroll.setWidgetResizable(True)
    summary_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    summary_tab = QWidget(summary_scroll)
    summary_tab.setObjectName("auditScrollContent")
    summary_layout = QVBoxLayout(summary_tab)
    summary_layout.setContentsMargins(0, 2, 0, 6)
    summary_layout.setSpacing(10)
    owner.summary_tab = summary_scroll

    # Compact 4-slot KPI strip (no duplicate header pills; contextual pills sit right inside their slots!)
    owner.metric_band = QFrame(summary_tab)
    owner.metric_band.setObjectName("auditMetricBand")
    metric_layout = QHBoxLayout(owner.metric_band)
    metric_layout.setContentsMargins(6, 7, 6, 7)
    metric_layout.setSpacing(0)

    owner.metric_structure_value, owner.metric_structure_label = owner._add_metric(
        metric_layout, _tr("Structures"), "0", sub_text=""
    )
    owner.metric_structure_sub = owner.metric_structure_value._sub_label
    owner.metric_context_value, owner.metric_context_label = owner._add_metric(
        metric_layout, _tr("Label coverage"), "E — · F — · V —", sub_text=""
    )
    owner.metric_context_sub = owner.metric_context_value._sub_label

    # Inline clickable missing-label chips right inside Slot 2 (only visible when labels are missing)
    slot2_layout = owner.metric_context_value.parentWidget().layout()
    gap_chips_row = QHBoxLayout()
    gap_chips_row.setContentsMargins(0, 2, 0, 0)
    gap_chips_row.setSpacing(4)
    owner.label_gap_buttons = {}
    for label in ("energy", "force", "virial"):
        btn = _make_pill_button(
            "",
            owner.metric_context_value.parentWidget(),
            fg="#64748B",
            bg="#F8FAFC",
            border="#E2E8F0",
            hover_bg="#EEF2F6",
        )
        btn.setFixedHeight(20)
        btn.clicked.connect(
            lambda _=False, key=label: owner.selectStructuresSignal.emit(
                list(owner._label_gaps[key])
            )
        )
        btn.hide()
        gap_chips_row.addWidget(btn)
        owner.label_gap_buttons[label] = btn
    gap_chips_row.addStretch(1)
    if slot2_layout is not None:
        slot2_layout.insertLayout(max(0, slot2_layout.count() - 1), gap_chips_row)

    owner.metric_dimension_value, owner.metric_dimension_label = owner._add_metric(
        metric_layout, _tr("System"), "—", sub_text=""
    )
    owner.metric_dimension_sub = owner.metric_dimension_value._sub_label

    # Slot 4: Clickable Audit health summary cell with inline clickable severity pills (zero header duplication!)
    health_cell = _ClickableMetricCell(owner._open_health_overview_target, owner.metric_band)
    health_cell.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    health_layout = QVBoxLayout(health_cell)
    health_layout.setContentsMargins(12, 2, 12, 2)
    health_layout.setSpacing(3)
    owner.metric_findings_label = QLabel(_tr("Audit health"), health_cell)
    owner.metric_findings_label.setObjectName("metricLabel")
    owner.metric_findings_value = QLabel("—", health_cell)
    owner.metric_findings_value.setObjectName("metricValue")
    owner.metric_findings_value.setWordWrap(True)
    owner.metric_findings_sub = QLabel("", health_cell)
    owner.metric_findings_sub.setObjectName("metricSub")
    owner.metric_findings_sub.setWordWrap(True)
    owner.metric_findings_sub.hide()

    health_pills_row = QHBoxLayout()
    health_pills_row.setContentsMargins(0, 1, 0, 0)
    health_pills_row.setSpacing(5)
    owner.health_blocker_pill = _make_pill_button(
        _tr("Severe 0"),
        health_cell,
        fg="#0F766E",
        bg="#ECFDF5",
        border="#A7F3D0",
        hover_bg="#D1FAE5",
    )
    owner.health_blocker_pill.setFixedHeight(20)
    owner.health_blocker_pill.clicked.connect(lambda: owner._jump_to_issues("blocker"))

    owner.health_anomaly_pill = _make_pill_button(
        _tr("Anomalies 0"),
        health_cell,
        fg="#B45309",
        bg="#FEF3C7",
        border="#FDE68A",
        hover_bg="#FDE68A",
    )
    owner.health_anomaly_pill.setFixedHeight(20)
    owner.health_anomaly_pill.clicked.connect(lambda: owner._jump_to_issues("review"))

    owner.health_gap_pill = _make_pill_button(
        _tr("Duplicates 0"),
        health_cell,
        fg="#64748B",
        bg="#F8FAFC",
        border="#E2E8F0",
        hover_bg="#EEF2F6",
    )
    owner.health_gap_pill.setFixedHeight(20)
    owner.health_gap_pill.clicked.connect(lambda: owner._jump_to_issues("all"))
    owner.health_gap_pill.hide()
    health_pills_row.addWidget(owner.health_blocker_pill)
    health_pills_row.addWidget(owner.health_anomaly_pill)
    health_pills_row.addWidget(owner.health_gap_pill)
    health_pills_row.addStretch(1)

    health_layout.addWidget(owner.metric_findings_label)
    health_layout.addWidget(owner.metric_findings_value)
    health_layout.addLayout(health_pills_row)
    health_layout.addStretch(1)
    owner.metric_health_cell = health_cell
    metric_layout.addWidget(health_cell, stretch=1)

    # Hidden compatibility labels updated by update_dataset_facts
    owner.fact_total_atoms_value = QLabel("—", owner.metric_band)
    owner.fact_atom_range_value = QLabel("—", owner.metric_band)
    owner.fact_atom_center_value = QLabel("—", owner.metric_band)
    for hidden_lbl in (
        owner.fact_total_atoms_value,
        owner.fact_atom_range_value,
        owner.fact_atom_center_value,
    ):
        hidden_lbl.hide()
    summary_layout.addWidget(owner.metric_band)

    # Hidden compatibility shim for callers invoking overview_review_button.click()
    owner.overview_review_button = PushButton(_tr("Issues & gaps"), summary_tab)
    owner.overview_review_button.clicked.connect(lambda: owner._select_main_view("issues"))
    owner.overview_review_button.hide()

    # Band 2: Full-height Unified Overview Stage Card (all overview views as crisp zero-scroll tabs!)
    owner.coverage_stage_card = QFrame(summary_tab)
    owner.coverage_stage_card.setObjectName("auditCoverageStageCard")
    owner.coverage_stage_card.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
    )
    stage_vbox = QVBoxLayout(owner.coverage_stage_card)
    stage_vbox.setContentsMargins(14, 10, 14, 11)
    stage_vbox.setSpacing(8)

    stage_top_row = QBoxLayout(QBoxLayout.Direction.LeftToRight)
    stage_top_row.setContentsMargins(0, 0, 0, 0)
    stage_top_row.setSpacing(8)
    owner.coverage_header_layout = stage_top_row

    # Keep title/subtitle attributes for compatibility, hidden so the pill bar sits clean & flush-left
    owner.coverage_stage_title = QLabel(_tr("Coverage overview"), owner.coverage_stage_card)
    owner.coverage_stage_title.setObjectName("panelTitle")
    owner.coverage_stage_title.hide()
    owner.coverage_stage_subtitle = QLabel("", owner.coverage_stage_card)
    owner.coverage_stage_subtitle.setObjectName("panelHint")
    owner.coverage_stage_subtitle.hide()

    # Recessed pill strip sits flush-left at the top of the full-height workspace card
    pill_tray = QFrame(owner.coverage_stage_card)
    pill_tray.setObjectName("auditCoveragePillTray")
    pill_tray.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    pill_tray_row = QHBoxLayout(pill_tray)
    pill_tray_row.setContentsMargins(3, 3, 3, 3)
    pill_tray_row.setSpacing(3)
    owner.coverage_pill_buttons: dict[str, QPushButton] = {}
    for key, label in (
        ("profile", _tr("Group profile")),
        ("quality", _tr("Quality check")),
        ("comp", _tr("Composition & simplex")),
        ("pair", _tr("Pair r_min")),
        ("phase", _tr("Phases")),
        ("magnetic", _tr("Magnetic order")),
        ("sro", _tr("Chemical SRO")),
        ("local", _tr("NEP cutoffs")),
        ("ward", _tr("Ward")),
        ("distribution", _tr("Field explorer")),
    ):
        btn = QPushButton(label, pill_tray)
        btn.setObjectName("auditCoveragePill")
        btn.setCheckable(True)
        btn.setFixedHeight(25)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(
            lambda _=False, k=key: owner._select_coverage_tab(k, user_triggered=True)
        )
        owner.coverage_pill_buttons[key] = btn
        pill_tray_row.addWidget(btn)
    stage_top_row.addWidget(pill_tray)
    stage_top_row.addStretch(1)

    owner.analyze_structure_evidence_button = PushButton(
        _tr("Analyze phases & spin"), owner.coverage_stage_card
    )
    owner.analyze_structure_evidence_button.setFixedHeight(27)
    owner.analyze_structure_evidence_button.clicked.connect(
        owner.requestStructureEvidenceSignal.emit
    )
    stage_top_row.addWidget(owner.analyze_structure_evidence_button)
    stage_vbox.addLayout(stage_top_row)

    stage_sep = QFrame(owner.coverage_stage_card)
    stage_sep.setFrameShape(QFrame.Shape.HLine)
    stage_sep.setFixedHeight(1)
    stage_sep.setStyleSheet("background: #F1F5F9; border: none;")
    stage_vbox.addWidget(stage_sep)

    owner.coverage_stage_stack = _CurrentPageStackedWidget(owner.coverage_stage_card)
    owner.coverage_stage_stack.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
    )

    # Page 0: Full-height Grouped Physics Profile + Merged Model RMSE table
    profile_card = build_config_overview_card(owner, owner.coverage_stage_stack)
    owner.coverage_stage_stack.addWidget(profile_card)

    # Page 0: Composition & simplex (2-column adaptive inset panels)
    owner.comp_stage_page = QWidget(owner.coverage_stage_stack)
    owner.overview_columns = QBoxLayout(QBoxLayout.Direction.LeftToRight, owner.comp_stage_page)
    owner.overview_columns.setContentsMargins(0, 0, 0, 0)
    owner.overview_columns.setSpacing(10)

    owner.cooccurrence_panel = QFrame(owner.comp_stage_page)
    owner.cooccurrence_panel.setObjectName("auditCooccurrencePanel")
    cooccurrence_layout = QVBoxLayout(owner.cooccurrence_panel)
    cooccurrence_layout.setContentsMargins(12, 10, 12, 10)
    cooccurrence_layout.setSpacing(6)

    cooccurrence_header = QHBoxLayout()
    cooccurrence_header.setSpacing(6)
    cooccurrence_title = QLabel(_tr("Element co-occurrence"), owner.cooccurrence_panel)
    cooccurrence_title.setObjectName("panelTitle")
    owner.pair_coverage_label = QLabel("—", owner.cooccurrence_panel)
    owner.pair_coverage_label.setObjectName("coverageBadge")
    owner.pair_coverage_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    cooccurrence_header.addWidget(cooccurrence_title)
    cooccurrence_header.addStretch(1)
    cooccurrence_header.addWidget(owner.pair_coverage_label)
    cooccurrence_layout.addLayout(cooccurrence_header)

    owner.cooccurrence_hint = QLabel(
        _tr("Diagonal: structures containing element · Upper: pair co-occurrence"),
        owner.cooccurrence_panel,
    )
    owner.cooccurrence_hint.setObjectName("panelHint")
    owner.cooccurrence_hint.setWordWrap(True)
    owner.cooccurrence_hint.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
    )
    cooccurrence_layout.addWidget(owner.cooccurrence_hint)

    owner.order_summary_layout = QHBoxLayout()
    owner.order_summary_layout.setContentsMargins(0, 0, 0, 0)
    owner.order_summary_layout.setSpacing(5)
    owner.order_summary_values = {}
    owner.order_summary_cards = {}
    for key, label in (
        ("1", _tr("Unary")),
        ("2", _tr("Binary")),
        ("3", _tr("Ternary")),
        ("4+", _tr("Quaternary+")),
    ):
        card = QFrame(owner.cooccurrence_panel)
        card.setObjectName("overviewOrderCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(7, 4, 7, 4)
        card_layout.setSpacing(0)
        value = QLabel("—", card)
        value.setObjectName("overviewOrderValue")
        caption = QLabel(label, card)
        caption.setObjectName("overviewOrderLabel")
        card_layout.addWidget(value)
        card_layout.addWidget(caption)
        owner.order_summary_values[key] = value
        owner.order_summary_cards[key] = card
        owner.order_summary_layout.addWidget(card, stretch=1)
    cooccurrence_layout.addLayout(owner.order_summary_layout)

    owner.cooccurrence_table = TableWidget(owner.cooccurrence_panel)
    owner.cooccurrence_table.setObjectName("elementCooccurrenceTable")
    default_matrix_delegate = owner.cooccurrence_table.delegate
    matrix_delegate = _MatrixItemDelegate(owner.cooccurrence_table)
    owner.cooccurrence_table.delegate = matrix_delegate
    owner.cooccurrence_table.setItemDelegate(matrix_delegate)
    default_matrix_delegate.deleteLater()
    owner.cooccurrence_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.cooccurrence_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.cooccurrence_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
    owner.cooccurrence_table.setShowGrid(False)
    owner.cooccurrence_table.setAlternatingRowColors(False)
    owner.cooccurrence_table.setCheckedColor(
        QColor(Qt.GlobalColor.transparent), QColor(Qt.GlobalColor.transparent)
    )
    owner.cooccurrence_table.verticalHeader().setDefaultSectionSize(34)
    owner.cooccurrence_table.horizontalHeader().setDefaultSectionSize(38)
    owner.cooccurrence_table.horizontalHeader().setMinimumSectionSize(20)
    owner.cooccurrence_table.verticalHeader().setMinimumSectionSize(20)
    owner.cooccurrence_table.cellClicked.connect(owner._on_overview_matrix_cell_clicked)
    owner.cooccurrence_table.cellDoubleClicked.connect(
        lambda r, c: (
            owner._on_overview_matrix_cell_clicked(r, c)
            if owner._selected_overview_cell != (r, c)
            else None,
            owner.selectStructuresSignal.emit(list(owner._selected_overview_indices))
            if owner._selected_overview_indices
            else None,
        )
    )

    matrix_holder = QHBoxLayout()
    matrix_holder.setContentsMargins(0, 0, 0, 0)
    matrix_holder.addWidget(owner.cooccurrence_table)
    matrix_holder.addStretch(1)
    cooccurrence_layout.addLayout(matrix_holder)

    # Compact 1-line legend + pure-element counts right below matrix
    meta_row = QHBoxLayout()
    meta_row.setContentsMargins(0, 0, 0, 0)
    meta_row.setSpacing(6)
    owner.element_pure_summary_label = QLabel("", owner.cooccurrence_panel)
    owner.element_pure_summary_label.setObjectName("panelHint")
    owner.element_pure_summary_label.setWordWrap(True)
    meta_row.addWidget(owner.element_pure_summary_label, stretch=1)

    lbl_low = QLabel(_tr("Low"), owner.cooccurrence_panel)
    lbl_low.setObjectName("panelHint")
    lbl_hi = QLabel(_tr("High"), owner.cooccurrence_panel)
    lbl_hi.setObjectName("panelHint")
    owner.heat_legend_bar = QFrame(owner.cooccurrence_panel)
    owner.heat_legend_bar.setObjectName("overviewHeatLegend")
    heat_bar_layout = QHBoxLayout(owner.heat_legend_bar)
    heat_bar_layout.setContentsMargins(0, 0, 0, 0)
    heat_bar_layout.setSpacing(0)
    for color in _OVERVIEW_HEAT_COLORS:
        swatch = QFrame(owner.heat_legend_bar)
        swatch.setFixedSize(11, 6)
        swatch.setStyleSheet(f"background: {color}; border: 0;")
        heat_bar_layout.addWidget(swatch)
    meta_row.addWidget(lbl_low)
    meta_row.addWidget(owner.heat_legend_bar)
    meta_row.addWidget(lbl_hi)
    cooccurrence_layout.addLayout(meta_row)

    sets_sep = QFrame(owner.cooccurrence_panel)
    sets_sep.setFrameShape(QFrame.Shape.HLine)
    sets_sep.setFixedHeight(1)
    sets_sep.setStyleSheet("background: #E2E8F0; border: none;")
    cooccurrence_layout.addWidget(sets_sep)

    owner.element_sets_panel = QWidget(owner.cooccurrence_panel)
    element_sets_layout = QVBoxLayout(owner.element_sets_panel)
    element_sets_layout.setContentsMargins(0, 0, 0, 0)
    element_sets_layout.setSpacing(5)

    element_sets_header_row = QHBoxLayout()
    element_sets_header_row.setContentsMargins(0, 0, 0, 0)
    element_sets_header_row.setSpacing(6)
    element_sets_title = QLabel(_tr("Exact element sets"), owner.element_sets_panel)
    element_sets_title.setObjectName("panelTitle")
    owner.element_sets_summary_label = QLabel("", owner.element_sets_panel)
    owner.element_sets_summary_label.setObjectName("panelHint")
    element_sets_header_row.addWidget(element_sets_title)
    element_sets_header_row.addWidget(owner.element_sets_summary_label, stretch=1)
    element_sets_layout.addLayout(element_sets_header_row)

    owner.element_sets_table = TableWidget(owner.element_sets_panel)
    owner.element_sets_table.setObjectName("overviewElementSetsTable")
    owner.element_sets_table.setColumnCount(3)
    owner.element_sets_table.setHorizontalHeaderLabels(
        [_tr("Element set"), _tr("Structures"), _tr("Share")]
    )
    owner.element_sets_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.element_sets_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.element_sets_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.element_sets_table.setShowGrid(False)
    owner.element_sets_table.setAlternatingRowColors(False)
    owner.element_sets_table.verticalHeader().setVisible(False)
    owner.element_sets_table.verticalHeader().setDefaultSectionSize(28)
    owner.element_sets_table.setMinimumHeight(87)
    owner.element_sets_table.setMaximumHeight(143)
    element_sets_header = owner.element_sets_table.horizontalHeader()
    element_sets_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    element_sets_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
    element_sets_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    owner.element_sets_table.itemSelectionChanged.connect(
        owner._on_overview_element_set_selected
    )
    owner.element_sets_table.cellDoubleClicked.connect(
        lambda *_: (
            owner.selectStructuresSignal.emit(list(owner._selected_overview_indices))
            if owner._selected_overview_indices
            else None
        )
    )
    element_sets_layout.addWidget(owner.element_sets_table)
    cooccurrence_layout.addWidget(owner.element_sets_panel)
    cooccurrence_layout.addStretch(1)

    # Bottom footer aligned horizontally with right panel's footer!
    left_footer = QHBoxLayout()
    left_footer.setContentsMargins(0, 2, 0, 0)
    left_footer.setSpacing(6)
    owner.matrix_selection_label = QLabel(
        _tr("Click any cell to filter and view matching structures"),
        owner.cooccurrence_panel,
    )
    owner.matrix_selection_label.setObjectName("matrixSelectionStatus")
    owner.matrix_selection_label.setWordWrap(True)
    owner.matrix_selection_label.setSizePolicy(
        QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
    )
    owner.clear_element_filter_button = PushButton(
        _tr("Clear filter"), owner.cooccurrence_panel
    )
    owner.clear_element_filter_button.setFixedHeight(26)
    owner.clear_element_filter_button.clicked.connect(owner._clear_overview_element_filter)
    owner.clear_element_filter_button.hide()
    owner.view_element_set_button = PrimaryPushButton(
        _tr("View selected structures"), owner.cooccurrence_panel
    )
    owner.view_element_set_button.setFixedHeight(27)
    owner.view_element_set_button.setEnabled(False)
    owner.view_element_set_button.setToolTip(
        _tr("Select an element set or a matrix cell first")
    )
    owner.view_element_set_button.clicked.connect(
        lambda: owner.selectStructuresSignal.emit(list(owner._selected_overview_indices))
    )
    left_footer.addWidget(owner.matrix_selection_label, stretch=1)
    left_footer.addWidget(owner.clear_element_filter_button)
    left_footer.addWidget(owner.view_element_set_button)
    cooccurrence_layout.addLayout(left_footer)

    owner.composition_card = build_composition_card(owner, owner.comp_stage_page)
    owner.overview_columns.addWidget(owner.cooccurrence_panel, stretch=44)
    owner.overview_columns.addWidget(owner.composition_card, stretch=56)
    owner.coverage_stage_stack.addWidget(owner.comp_stage_page)

    # Page 1: Model-free Pair r_min & repulsion wall (always available!)
    pair_rmin_page = build_pair_rmin_card(owner, owner.coverage_stage_stack)
    owner.coverage_stage_stack.addWidget(pair_rmin_page)

    # Pages 3 & 4 (analysis_panel & distribution_tab) added by build_evidence_tab(owner)
    stage_vbox.addWidget(owner.coverage_stage_stack, stretch=1)
    summary_layout.addWidget(owner.coverage_stage_card, stretch=1)

    # Hidden compatibility model strip (model errors are merged directly into Group profile!)
    model_strip = build_model_strip(owner, summary_tab)
    model_strip.hide()

    summary_scroll.setWidget(summary_tab)
    _build_findings_and_evidence_panels(owner, summary_tab)
    owner.page_tabs.addTab(
        summary_scroll,
        _tr("Overview & coverage"),
    )


def _build_findings_and_evidence_panels(owner: Any, parent: QWidget) -> None:
    """Build the clean flat Issues & Gaps table and inline-chart detail workbench."""
    _tr = resolve_tr(owner)
    owner.findings_panel = QFrame(parent)
    owner.findings_panel.setObjectName("auditFindingsPanel")
    findings_layout = QVBoxLayout(owner.findings_panel)
    findings_layout.setContentsMargins(12, 10, 12, 10)
    findings_layout.setSpacing(6)

    owner.findings_empty_label = QLabel("", owner.findings_panel)
    owner.findings_empty_label.setObjectName("auditFindingsEmpty")
    owner.findings_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    findings_layout.addWidget(owner.findings_empty_label)

    owner.slice_table = TableWidget(owner.findings_panel)
    owner.slice_table.setObjectName("auditFindingsTable")
    owner.slice_table.setColumnCount(5)
    owner.slice_table.setHorizontalHeaderLabels(
        [
            _tr("Category"),
            _tr("Finding"),
            _tr("Frames"),
            _tr("Details"),
            _tr("Status"),
        ]
    )
    owner.slice_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.slice_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.slice_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.slice_table.setShowGrid(False)
    owner.slice_table.setAlternatingRowColors(False)
    owner.slice_table.verticalHeader().setVisible(False)
    owner.slice_table.verticalHeader().setDefaultSectionSize(38)
    owner._pill_delegate = AuditPillDelegate(owner.slice_table)
    owner.slice_table.setItemDelegateForColumn(0, owner._pill_delegate)
    owner.slice_table.setItemDelegateForColumn(4, owner._pill_delegate)
    header = owner.slice_table.horizontalHeader()
    header.setMinimumSectionSize(64)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
    owner.slice_table.setColumnWidth(0, 88)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
    owner.slice_table.setColumnWidth(4, 76)
    owner.slice_table.setColumnHidden(3, True)
    owner.slice_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    owner.slice_table.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
    )
    owner.slice_table.setMinimumHeight(140)
    owner.slice_table.itemSelectionChanged.connect(owner._on_slice_selection_changed)
    owner.slice_table.cellDoubleClicked.connect(lambda *_: owner._emit_selected_structures())
    findings_layout.addWidget(owner.slice_table, stretch=1)

    # Right inline detail workbench: Header + Ignore toggle + Inline AuditChart + 2-line plain card + Actions
    owner.evidence_panel = QFrame(parent)
    owner.evidence_panel.setObjectName("auditEvidencePanel")
    ev_vbox = QVBoxLayout(owner.evidence_panel)
    ev_vbox.setContentsMargins(14, 10, 14, 10)
    ev_vbox.setSpacing(8)

    ev_head = QHBoxLayout()
    ev_head.setContentsMargins(0, 0, 0, 0)
    ev_head.setSpacing(8)
    owner.selected_topic_label = QLabel(
        _tr("Select an item on the left to inspect its distribution and structures."),
        owner.evidence_panel,
    )
    owner.selected_topic_label.setObjectName("selectedTopicTitle")
    owner.selected_topic_label.setWordWrap(True)
    ev_head.addWidget(owner.selected_topic_label, stretch=1)

    owner.ignore_topic_button = QPushButton(_tr("Ignore"), owner.evidence_panel)
    owner.ignore_topic_button.setFixedHeight(28)
    owner.ignore_topic_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.ignore_topic_button.setStyleSheet(
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #475569; font-size: 12px; font-weight: 500; padding: 0 11px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
        "QPushButton:disabled { color: #CBD5E1; }"
    )
    owner.ignore_topic_button.setEnabled(False)
    owner.ignore_topic_button.clicked.connect(owner._toggle_selected_topic_ignored)
    ev_head.addWidget(owner.ignore_topic_button)
    ev_vbox.addLayout(ev_head)

    # Quantitative summary chips strip (conflict groups, max ΔE/ΔF, cross-tag count, etc.)
    owner.review_stats_bar = QWidget(owner.evidence_panel)
    owner.review_stats_bar.setObjectName("auditReviewStatsBar")
    owner.review_stats_bar.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
    )
    owner.review_stats_flow = FlowLayout(owner.review_stats_bar, spacing=6)
    owner.review_stats_flow.setContentsMargins(0, 0, 0, 0)
    owner.review_stats_bar.hide()
    ev_vbox.addWidget(owner.review_stats_bar)

    # Plain-language compact explanation card (no 3 clunky scrolled QTextEdits!)
    explain_card = QFrame(owner.evidence_panel)
    explain_card.setObjectName("auditExplainCard")
    explain_card.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
    )
    explain_grid = QGridLayout(explain_card)
    explain_grid.setContentsMargins(12, 8, 12, 8)
    explain_grid.setHorizontalSpacing(10)
    explain_grid.setVerticalSpacing(4)
    explain_grid.setColumnStretch(1, 1)
    owner.observed_label = add_evidence_block(
        explain_grid, 0, _tr("Observation"), explain_card
    )
    owner.interpretation_label = add_evidence_block(
        explain_grid, 1, _tr("Guidance"), explain_card
    )
    owner.limit_label = _SelectableNoteLabel(explain_card)
    owner.limit_label.hide()
    ev_vbox.addWidget(explain_card)

    # Inline distribution chart right inside the review workbench (shown when issue has a plot)
    owner.review_chart = AuditChartWidget(owner.evidence_panel)
    owner.review_chart.setObjectName("auditReviewChart")
    owner.review_chart.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
    )
    owner.review_chart.setMinimumHeight(120)
    owner.review_chart.selectedGroupSignal.connect(owner._on_review_chart_selected)
    owner._connect_chart_export(owner.review_chart)
    owner.review_chart.hide()
    ev_vbox.addWidget(owner.review_chart, stretch=4)

    # Interactive per-group / per-frame quantitative difference breakdown table
    owner.review_detail_container = QWidget(owner.evidence_panel)
    owner.review_detail_container.setObjectName("auditReviewDetailContainer")
    owner.review_detail_container.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
    )
    owner.review_detail_container.setMinimumHeight(100)
    detail_vbox = QVBoxLayout(owner.review_detail_container)
    detail_vbox.setContentsMargins(0, 0, 0, 0)
    detail_vbox.setSpacing(4)

    detail_head = QHBoxLayout()
    detail_head.setContentsMargins(0, 0, 0, 0)
    detail_head.setSpacing(8)
    owner.review_detail_title = QLabel("", owner.review_detail_container)
    owner.review_detail_title.setObjectName("auditDetailSubtitle")
    owner.review_detail_title.setWordWrap(True)
    detail_head.addWidget(owner.review_detail_title, stretch=1)

    owner.reset_review_selection_button = QPushButton("", owner.review_detail_container)
    owner.reset_review_selection_button.setObjectName("auditGhostLinkBtn")
    owner.reset_review_selection_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.reset_review_selection_button.setFixedHeight(24)
    owner.reset_review_selection_button.clicked.connect(owner._reset_review_detail_selection)
    owner.reset_review_selection_button.hide()
    detail_head.addWidget(owner.reset_review_selection_button)
    detail_vbox.addLayout(detail_head)

    owner.review_detail_table = TableWidget(owner.review_detail_container)
    owner.review_detail_table.setObjectName("auditReviewDetailTable")
    owner.review_detail_table.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
    )
    owner.review_detail_table.setMinimumHeight(76)
    owner.review_detail_table.setBorderVisible(True)
    owner.review_detail_table.setBorderRadius(8)
    owner.review_detail_table.setWordWrap(False)
    owner.review_detail_table.setAlternatingRowColors(False)
    owner.review_detail_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.review_detail_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    owner.review_detail_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    owner.review_detail_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    owner.review_detail_table.verticalHeader().hide()
    owner.review_detail_table.verticalHeader().setDefaultSectionSize(30)
    owner.review_detail_table.itemSelectionChanged.connect(owner._on_review_detail_row_selected)
    owner.review_detail_table.cellDoubleClicked.connect(owner._on_review_detail_row_activated)
    detail_vbox.addWidget(owner.review_detail_table, stretch=1)
    owner.review_detail_container.hide()
    ev_vbox.addWidget(owner.review_detail_container, stretch=5)

    owner.review_spacer = QWidget(owner.evidence_panel)
    owner.review_spacer.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
    )
    ev_vbox.addWidget(owner.review_spacer, stretch=1)

    # Contextual actions row
    evidence_actions = QHBoxLayout()
    evidence_actions.setContentsMargins(0, 0, 0, 0)
    evidence_actions.setSpacing(8)
    owner.view_distribution_button = PushButton(
        FluentIcon.VIEW, _tr("Open in Coverage view"), owner.evidence_panel
    )
    owner.view_distribution_button.setFixedHeight(30)
    owner.view_distribution_button.clicked.connect(owner._show_selected_topic_distribution)
    owner.send_button = QPushButton(
        _tr("Inspect 0 frames in Dataset Display"), owner.evidence_panel
    )
    owner.send_button.setFixedHeight(30)
    owner.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
    set_audit_cta_emphasis(owner.send_button, primary=True)
    owner.send_button.clicked.connect(owner._emit_selected_structures)
    evidence_actions.addWidget(owner.view_distribution_button)
    evidence_actions.addStretch(1)
    evidence_actions.addWidget(owner.send_button)
    owner._evidence_actions_layout = evidence_actions
    ev_vbox.addLayout(evidence_actions)


def build_audit_ui(owner: Any) -> None:
    """Build the 2-tab Plan A Training Set Audit workspace with persistent global header."""
    root = QVBoxLayout(owner)
    root.setContentsMargins(14, 12, 14, 12)
    root.setSpacing(10)

    _build_no_dataset_panel(owner, root)
    _build_header(owner)
    root.addWidget(owner.audit_header)

    owner.page_tabs = QTabWidget(owner)
    owner.page_tabs.setObjectName("auditPageTabs")
    owner.page_tabs.setDocumentMode(True)
    owner.page_tabs.tabBar().hide()
    owner.page_tabs.currentChanged.connect(owner._on_page_tab_changed)
    owner.dashboard_body = owner.page_tabs

    _build_overview_tab(owner)
    build_evidence_tab(owner)
    build_review_tab(owner)

    root.addWidget(owner.page_tabs, stretch=1)
    owner._apply_stylesheet()
    owner._update_responsive_columns(owner.width())
