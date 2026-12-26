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
    AuditShareBarDelegate,
    resolve_tr,
)
from NepTrainKit.ui.views.audit.tabs_builder import (
    build_composition_card,
    build_config_overview_card,
    build_evidence_tab,
    build_model_strip,
    build_phase_space_card,
    build_review_tab,
    build_snapshot_card,
)
from NepTrainKit.ui.widgets.audit_chart import AuditChartWidget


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
    """Build the persistent global header card shared across all 3 flat views."""
    _tr = resolve_tr(owner)
    owner.audit_header = QFrame(owner)
    owner.audit_header.setObjectName("auditHeader")
    header_vbox = QVBoxLayout(owner.audit_header)
    header_vbox.setContentsMargins(14, 10, 14, 9)
    header_vbox.setSpacing(8)

    # Row 1: Title + clean dataset/scope/model pills + global actions
    row1 = QHBoxLayout()
    row1.setContentsMargins(0, 0, 0, 0)
    row1.setSpacing(8)

    owner.header_label = QLabel(_tr("Dataset Audit"), owner.audit_header)
    owner.header_label.setObjectName("auditTitle")
    owner.dataset_label = QLabel(
        QCoreApplication.translate("TrainingSetAuditWidget", "No dataset loaded"),
        owner.audit_header,
    )
    owner.dataset_label.setObjectName("auditDataset")
    owner.dataset_label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse
    )
    owner.scope_pill_label = QLabel("", owner.audit_header)
    owner.scope_pill_label.setObjectName("auditScopePill")
    owner.scope_pill_label.hide()

    owner.model_badge_label = QLabel("", owner.audit_header)
    owner.model_badge_label.setObjectName("auditModelBadge")
    owner.model_badge_label.hide()

    # Keep generated_at_label for diagnostics/tooltip compatibility, hidden from visual clutter.
    owner.generated_at_label = QLabel("", owner.audit_header)
    owner.generated_at_label.setObjectName("auditGeneratedAt")
    owner.generated_at_label.hide()

    row1.addWidget(owner.header_label)
    row1.addWidget(owner.dataset_label)
    row1.addWidget(owner.scope_pill_label)
    row1.addWidget(owner.model_badge_label)
    row1.addStretch(1)

    toolbar_btn_style = (
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #334155; font-size: 12px; font-weight: 500; padding: 0 10px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
        "QPushButton:disabled { color: #CBD5E1; background: #F8FAFC; border-color: #EEF2F6; }"
    )
    owner.rerun_button = QPushButton(
        FluentIcon.SYNC.icon(), _tr("Re-run checks"), owner.audit_header
    )
    owner.rerun_button.setFixedHeight(30)
    owner.rerun_button.setIconSize(QSize(13, 13))
    owner.rerun_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.rerun_button.setStyleSheet(toolbar_btn_style)
    owner.rerun_button.clicked.connect(owner.rerunAuditSignal.emit)

    owner.export_report_button = QPushButton(
        FluentIcon.SAVE.icon(), _tr("Export HTML report"), owner.audit_header
    )
    owner.export_report_button.setFixedHeight(30)
    owner.export_report_button.setIconSize(QSize(13, 13))
    owner.export_report_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.export_report_button.setStyleSheet(toolbar_btn_style)
    owner.export_report_button.clicked.connect(owner._choose_and_export_report)

    owner.detach_button = QPushButton(
        FluentIcon.FULL_SCREEN.icon(), _tr("Separate window"), owner.audit_header
    )
    owner.detach_button.setFixedHeight(30)
    owner.detach_button.setIconSize(QSize(13, 13))
    owner.detach_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.detach_button.setStyleSheet(toolbar_btn_style)
    owner.detach_button.setToolTip(_tr("Open in separate window"))
    owner.detach_button.setAccessibleName(
        _tr("Open Training Set Audit in a separate window")
    )
    owner.detach_button.clicked.connect(owner.detachRequestedSignal)

    row1.addWidget(owner.rerun_button)
    row1.addWidget(owner.export_report_button)
    row1.addWidget(owner.detach_button)
    header_vbox.addLayout(row1)

    sep = QFrame(owner.audit_header)
    sep.setFrameShape(QFrame.Shape.HLine)
    sep.setFixedHeight(1)
    sep.setStyleSheet("background: #F1F5F9; border: none;")
    header_vbox.addWidget(sep)

    # Row 2: Health snapshot clickable pills on left + 3-view SegmentedWidget on right
    row2 = QHBoxLayout()
    row2.setContentsMargins(0, 0, 0, 0)
    row2.setSpacing(6)

    owner.health_blocker_pill = _make_pill_button(
        _tr("Severe 0"),
        owner.audit_header,
        fg="#0F766E",
        bg="#ECFDF5",
        border="#A7F3D0",
        hover_bg="#D1FAE5",
    )
    owner.health_blocker_pill.clicked.connect(lambda: owner._jump_to_issues("blocker"))

    owner.health_anomaly_pill = _make_pill_button(
        _tr("Anomalies 0"),
        owner.audit_header,
        fg="#B45309",
        bg="#FEF3C7",
        border="#FDE68A",
        hover_bg="#FDE68A",
    )
    owner.health_anomaly_pill.clicked.connect(lambda: owner._jump_to_issues("review"))

    owner.health_gap_pill = _make_pill_button(
        _tr("Sparse 0"),
        owner.audit_header,
        fg="#1971C2",
        bg="#E7F5FF",
        border="#BFDBFE",
        hover_bg="#DBEAFE",
    )
    owner.health_gap_pill.clicked.connect(lambda: owner._jump_to_issues("gap"))

    row2.addWidget(owner.health_blocker_pill)
    row2.addWidget(owner.health_anomaly_pill)
    row2.addWidget(owner.health_gap_pill)

    owner.label_gap_buttons = {}
    for label in ("energy", "force", "virial"):
        btn = _make_pill_button(
            "",
            owner.audit_header,
            fg="#64748B",
            bg="#F8FAFC",
            border="#E2E8F0",
            hover_bg="#EEF2F6",
        )
        btn.clicked.connect(
            lambda _=False, key=label: owner.selectStructuresSignal.emit(
                list(owner._label_gaps[key])
            )
        )
        btn.hide()
        row2.addWidget(btn)
        owner.label_gap_buttons[label] = btn

    row2.addStretch(1)

    owner.view_picker = SegmentedWidget(owner.audit_header)
    for key, title in (
        ("overview", _tr("Overview")),
        ("issues", _tr("Issues & gaps")),
        ("evidence", _tr("Physical evidence")),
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
    row2.addWidget(owner.view_picker)
    header_vbox.addLayout(row2)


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

    # Compact 4-slot KPI strip (merges 3 noisy atom KPIs into slot 1's subtext)
    owner.metric_band = QFrame(summary_tab)
    owner.metric_band.setObjectName("auditMetricBand")
    metric_layout = QHBoxLayout(owner.metric_band)
    metric_layout.setContentsMargins(6, 9, 6, 9)
    metric_layout.setSpacing(0)

    owner.metric_structure_value, owner.metric_structure_label = owner._add_metric(
        metric_layout, _tr("Structures"), "0", sub_text=""
    )
    owner.metric_structure_sub = owner.metric_structure_value._sub_label
    owner.metric_context_value, owner.metric_context_label = owner._add_metric(
        metric_layout, _tr("Label coverage"), "E — · F — · V —", sub_text=""
    )
    owner.metric_context_sub = owner.metric_context_value._sub_label
    owner.metric_dimension_value, owner.metric_dimension_label = owner._add_metric(
        metric_layout, _tr("System"), "—", sub_text=""
    )
    owner.metric_dimension_sub = owner.metric_dimension_value._sub_label

    # Slot 4: Clickable Audit health summary cell (jumps directly to Issues & gaps)
    health_cell = _ClickableMetricCell(owner._open_health_overview_target, owner.metric_band)
    health_cell.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    health_layout = QVBoxLayout(health_cell)
    health_layout.setContentsMargins(12, 2, 12, 2)
    health_layout.setSpacing(2)
    owner.metric_findings_label = QLabel(_tr("Audit health"), health_cell)
    owner.metric_findings_label.setObjectName("metricLabel")
    owner.metric_findings_value = QLabel("—", health_cell)
    owner.metric_findings_value.setObjectName("metricValue")
    owner.metric_findings_value.setWordWrap(True)
    owner.metric_findings_sub = QLabel("", health_cell)
    owner.metric_findings_sub.setObjectName("metricSub")
    owner.metric_findings_sub.setWordWrap(True)
    health_layout.addWidget(owner.metric_findings_label)
    health_layout.addWidget(owner.metric_findings_value)
    health_layout.addWidget(owner.metric_findings_sub)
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

    # Main 2-column adaptive workspace:
    # - Multi-composition: Left = Co-occurrence (1-click toggle to Config_type), Right = Composition & exact ratios
    # - Single-element / single-stoichiometry: Left = Config_type & Cell sizes, Right = Distribution & physics snapshot
    owner.overview_columns = QBoxLayout(QBoxLayout.Direction.LeftToRight)
    owner.overview_columns.setContentsMargins(0, 0, 0, 0)
    owner.overview_columns.setSpacing(10)

    owner.overview_left_stack = _CurrentPageStackedWidget(summary_tab)
    owner.overview_right_stack = _CurrentPageStackedWidget(summary_tab)

    # Left stack page 0: Element co-occurrence + Exact element sets
    owner.cooccurrence_panel = QFrame(owner.overview_left_stack)
    owner.cooccurrence_panel.setObjectName("auditCooccurrencePanel")
    cooccurrence_layout = QVBoxLayout(owner.cooccurrence_panel)
    cooccurrence_layout.setContentsMargins(14, 12, 14, 12)
    cooccurrence_layout.setSpacing(8)

    cooccurrence_header = QHBoxLayout()
    cooccurrence_header.setSpacing(6)
    cooccurrence_text = QVBoxLayout()
    cooccurrence_text.setSpacing(2)
    cooccurrence_title = QLabel(_tr("Element co-occurrence"), owner.cooccurrence_panel)
    cooccurrence_title.setObjectName("panelTitle")
    owner.cooccurrence_hint = QLabel(
        _tr("Diagonal: structures containing element · Upper: pair co-occurrence"),
        owner.cooccurrence_panel,
    )
    owner.cooccurrence_hint.setObjectName("panelHint")
    owner.cooccurrence_hint.setWordWrap(True)
    cooccurrence_text.addWidget(cooccurrence_title)
    cooccurrence_text.addWidget(owner.cooccurrence_hint)
    cooccurrence_header.addLayout(cooccurrence_text, stretch=1)

    header_right_col = QVBoxLayout()
    header_right_col.setSpacing(4)
    header_right_col.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
    owner.pair_coverage_label = QLabel("—", owner.cooccurrence_panel)
    owner.pair_coverage_label.setObjectName("coverageBadge")
    owner.pair_coverage_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    owner.switch_to_config_view_button = QPushButton(
        _tr("Phase space"), owner.cooccurrence_panel
    )
    owner.switch_to_config_view_button.setFixedHeight(24)
    owner.switch_to_config_view_button.setCursor(Qt.CursorShape.PointingHandCursor)
    owner.switch_to_config_view_button.setStyleSheet(
        "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
        "color: #475569; font-size: 11px; font-weight: 500; padding: 0 8px; }"
        "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
    )
    owner.switch_to_config_view_button.clicked.connect(
        lambda: owner._set_overview_left_mode("phase_space")
    )
    owner.switch_to_config_view_button.hide()
    header_right_col.addWidget(owner.pair_coverage_label)
    header_right_col.addWidget(
        owner.switch_to_config_view_button, alignment=Qt.AlignmentFlag.AlignRight
    )
    cooccurrence_header.addLayout(header_right_col)
    cooccurrence_layout.addLayout(cooccurrence_header)

    owner.order_summary_layout = QHBoxLayout()
    owner.order_summary_layout.setContentsMargins(0, 0, 0, 0)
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
        card_layout.setContentsMargins(8, 5, 8, 5)
        card_layout.setSpacing(1)
        value = QLabel("—", card)
        value.setObjectName("overviewOrderValue")
        caption = QLabel(label, card)
        caption.setObjectName("overviewOrderLabel")
        card_layout.addWidget(value)
        card_layout.addWidget(caption)
        owner.order_summary_values[key] = value
        owner.order_summary_layout.addWidget(card, stretch=1)
    cooccurrence_layout.addLayout(owner.order_summary_layout)

    # Compact matrix + legend + pure-element breakdown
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
    owner.cooccurrence_table.verticalHeader().setDefaultSectionSize(36)
    owner.cooccurrence_table.horizontalHeader().setDefaultSectionSize(40)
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
    matrix_holder.setContentsMargins(0, 2, 0, 2)
    matrix_holder.addWidget(owner.cooccurrence_table)
    matrix_holder.addStretch(1)
    cooccurrence_layout.addLayout(matrix_holder)

    owner.element_pure_summary_label = QLabel("", owner.cooccurrence_panel)
    owner.element_pure_summary_label.setObjectName("panelHint")
    owner.element_pure_summary_label.setWordWrap(True)
    cooccurrence_layout.addWidget(owner.element_pure_summary_label)

    heat_legend = QHBoxLayout()
    heat_legend.setContentsMargins(0, 0, 0, 0)
    heat_legend.setSpacing(4)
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
        swatch.setFixedSize(14, 7)
        swatch.setStyleSheet(f"background: {color}; border: 0;")
        heat_bar_layout.addWidget(swatch)
    heat_legend.addWidget(lbl_low)
    heat_legend.addWidget(owner.heat_legend_bar)
    heat_legend.addWidget(lbl_hi)
    heat_legend.addStretch(1)
    owner.matrix_selection_label = QLabel(
        _tr("Click any cell to filter and view matching structures"),
        owner.cooccurrence_panel,
    )
    owner.matrix_selection_label.setObjectName("matrixSelectionStatus")
    heat_legend.addWidget(owner.matrix_selection_label)
    cooccurrence_layout.addLayout(heat_legend)

    # Exact element sets section inside the left column (keeps both compact & connected!)
    sets_sep = QFrame(owner.cooccurrence_panel)
    sets_sep.setFrameShape(QFrame.Shape.HLine)
    sets_sep.setFixedHeight(1)
    sets_sep.setStyleSheet("background: #EEF2F6; border: none;")
    cooccurrence_layout.addWidget(sets_sep)

    owner.element_sets_panel = QWidget(owner.cooccurrence_panel)
    element_sets_layout = QVBoxLayout(owner.element_sets_panel)
    element_sets_layout.setContentsMargins(0, 2, 0, 0)
    element_sets_layout.setSpacing(6)

    element_sets_header_row = QHBoxLayout()
    element_sets_header_row.setContentsMargins(0, 0, 0, 0)
    element_sets_header_row.setSpacing(6)
    element_sets_title = QLabel(_tr("Exact element sets"), owner.element_sets_panel)
    element_sets_title.setObjectName("panelTitle")
    owner.clear_element_filter_button = PushButton(
        _tr("Clear filter"), owner.element_sets_panel
    )
    owner.clear_element_filter_button.setFixedHeight(26)
    owner.clear_element_filter_button.clicked.connect(owner._clear_overview_element_filter)
    owner.clear_element_filter_button.hide()
    owner.view_element_set_button = PrimaryPushButton(
        _tr("View selected structures"), owner.element_sets_panel
    )
    owner.view_element_set_button.setFixedHeight(28)
    owner.view_element_set_button.setEnabled(False)
    owner.view_element_set_button.setToolTip(
        _tr("Select an element set or a matrix cell first")
    )
    owner.view_element_set_button.clicked.connect(
        lambda: owner.selectStructuresSignal.emit(list(owner._selected_overview_indices))
    )
    element_sets_header_row.addWidget(element_sets_title)
    element_sets_header_row.addStretch(1)
    element_sets_header_row.addWidget(owner.clear_element_filter_button)
    element_sets_header_row.addWidget(owner.view_element_set_button)
    element_sets_layout.addLayout(element_sets_header_row)

    owner.element_sets_summary_label = QLabel("", owner.element_sets_panel)
    owner.element_sets_summary_label.setObjectName("panelHint")
    owner.element_sets_summary_label.setWordWrap(True)
    element_sets_layout.addWidget(owner.element_sets_summary_label)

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
    owner.element_sets_table.verticalHeader().setDefaultSectionSize(34)
    owner.element_sets_table.setMinimumHeight(115)
    owner.element_sets_table.setMaximumHeight(185)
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

    phase_space_card = build_phase_space_card(owner, owner.overview_left_stack)
    owner.overview_left_stack.addWidget(phase_space_card)
    owner.overview_left_stack.addWidget(owner.cooccurrence_panel)
    owner.overview_columns.addWidget(owner.overview_left_stack, stretch=54)

    # Right stack: page 0 = Composition map (+ Ternary map for 3 elements); page 1 = Force / Label / Phase snapshot
    owner.composition_card = build_composition_card(owner, owner.overview_right_stack)
    owner.snapshot_card = build_snapshot_card(owner, owner.overview_right_stack)
    owner.overview_right_stack.addWidget(owner.composition_card)
    owner.overview_right_stack.addWidget(owner.snapshot_card)
    owner.overview_columns.addWidget(owner.overview_right_stack, stretch=46)
    summary_layout.addLayout(owner.overview_columns)

    # Full-width adaptive-height Grouped Physics Profile table directly below the dual hero plots
    profile_card = build_config_overview_card(owner, summary_tab)
    summary_layout.addWidget(profile_card)

    # Bottom compact model prediction bar (1-line slim banner when idle, expands with live predictions)
    model_strip = build_model_strip(owner, summary_tab)
    summary_layout.addWidget(model_strip)
    summary_layout.addStretch(1)

    summary_scroll.setWidget(summary_tab)
    _build_findings_and_evidence_panels(owner, summary_tab)
    owner.page_tabs.addTab(
        summary_scroll,
        _tr("Overview"),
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
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
    owner.slice_table.setColumnWidth(0, 82)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    owner.slice_table.setColumnWidth(2, 56)
    header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
    owner.slice_table.setColumnWidth(4, 72)
    owner.slice_table.setColumnHidden(3, True)
    owner.slice_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    owner.slice_table.itemSelectionChanged.connect(owner._on_slice_selection_changed)
    owner.slice_table.cellDoubleClicked.connect(lambda *_: owner._emit_selected_structures())
    findings_layout.addWidget(owner.slice_table, stretch=1)

    # Right inline detail workbench: Header + Ignore toggle + Inline AuditChart + 2-line plain card + Actions
    owner.evidence_panel = QFrame(parent)
    owner.evidence_panel.setObjectName("auditEvidencePanel")
    ev_vbox = QVBoxLayout(owner.evidence_panel)
    ev_vbox.setContentsMargins(14, 12, 14, 12)
    ev_vbox.setSpacing(10)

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

    # Inline distribution chart right inside the review workbench!
    owner.review_chart = AuditChartWidget(owner.evidence_panel)
    owner.review_chart.setObjectName("auditReviewChart")
    owner.review_chart.setMinimumHeight(200)
    owner.review_chart.selectedGroupSignal.connect(owner._on_review_chart_selected)
    owner._connect_chart_export(owner.review_chart)
    owner.review_chart.hide()
    ev_vbox.addWidget(owner.review_chart, stretch=1)

    # Plain-language compact explanation card (no 3 clunky scrolled QTextEdits!)
    explain_card = QFrame(owner.evidence_panel)
    explain_card.setObjectName("auditExplainCard")
    explain_card.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
    )
    explain_grid = QGridLayout(explain_card)
    explain_grid.setContentsMargins(12, 9, 12, 9)
    explain_grid.setHorizontalSpacing(10)
    explain_grid.setVerticalSpacing(6)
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
        FluentIcon.VIEW, _tr("Open in Evidence view"), owner.evidence_panel
    )
    owner.view_distribution_button.setFixedHeight(30)
    owner.view_distribution_button.clicked.connect(owner._show_selected_topic_distribution)
    owner.send_button = PrimaryPushButton(
        _tr("Inspect 0 frames in Dataset Display"), owner.evidence_panel
    )
    owner.send_button.setFixedHeight(30)
    owner.send_button.clicked.connect(owner._emit_selected_structures)
    evidence_actions.addWidget(owner.view_distribution_button)
    evidence_actions.addStretch(1)
    evidence_actions.addWidget(owner.send_button)
    owner._evidence_actions_layout = evidence_actions
    ev_vbox.addLayout(evidence_actions)


def build_audit_ui(owner: Any) -> None:
    """Build the 3-view flat Training Set Audit workspace (Scheme A) with persistent global header."""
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
    build_review_tab(owner)
    build_evidence_tab(owner)

    root.addWidget(owner.page_tabs, stretch=1)
    owner._apply_stylesheet()
    owner._update_responsive_columns(owner.width())
