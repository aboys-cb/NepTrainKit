"""Scorecard table models and per-set validation detail panel."""

from __future__ import annotations

from types import SimpleNamespace

from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QScrollArea,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    FlowLayout,
    FluentIcon,
    PushButton,
    SegmentedWidget,
    TableWidget,
    TransparentToolButton,
)

from NepTrainKit import palette
from NepTrainKit.core.validation.protocols import headline_metrics_for_set, protocol_for_set
from NepTrainKit.ui.canvas.curve_factory import create_curve_plot
from NepTrainKit.ui.messages import translate_runtime_message
from NepTrainKit.ui.plot_style import mkPen
from NepTrainKit.ui.widgets.eos_plot import EOS_REFERENCE_WIDTH, update_residual_placeholder
from NepTrainKit.ui.widgets.validation_model_picker import GroupMarkerButton
from NepTrainKit.ui.widgets.validation_presentation import (
    presentation_for,
    uses_accuracy_cards,
    uses_curve_chart,
)

VERDICT_COLORS = {
    "better": QColor(47, 158, 68, 70),
    "worse": QColor(224, 49, 49, 80),
    "same": QColor(134, 142, 150, 40),
}
SERIES_COLORS = (
    "#2F6FA8",
    "#F76707",
    "#2F9E44",
    "#AE3EC9",
    "#E03131",
    "#1098AD",
    "#A66B00",
    "#D63384",
    "#5F3DC4",
    "#607D8B",
)


def format_metric(value: float | None, better: str) -> str:
    if value is None:
        return ""
    return f"{value:+.2f}" if better == "closer-to-zero" else f"{value:.3g}"


class ScorecardTableModel(QAbstractTableModel):
    """Rows are models, columns are the headline metrics of each set in a suite."""

    CellRole = Qt.ItemDataRole.UserRole + 1

    def __init__(self, parent=None):
        super().__init__(parent)
        self._columns: list[dict] = []
        self._rows: list[dict] = []

    def set_scorecard(self, card: dict | None) -> None:
        self.beginResetModel()
        self._columns = list((card or {}).get("columns", []))
        self._rows = list((card or {}).get("rows", []))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else 1 + len(self._columns)

    def row(self, row: int) -> dict | None:
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def column(self, column: int) -> dict | None:
        return self._columns[column - 1] if 1 <= column <= len(self._columns) else None

    def row_of_model(self, model_id: int) -> int:
        return next((i for i, row in enumerate(self._rows) if row["model_id"] == model_id), -1)

    def first_column_of_set(self, set_id: str) -> int:
        return next((i + 1 for i, column in enumerate(self._columns) if column["set_id"] == set_id), -1)

    def metric_label(self, column):
        labels = {
            "shape_rmse": self.tr("Curve RMSE (offset removed)"),
            "max_shape_error": self.tr("Max curve error"),
            "raw_rmse": self.tr("Raw RMSE"),
            "v0_error": self.tr("V₀ error"),
            "b0_error": self.tr("B₀ error"),
            "energy_rmse": self.tr("Energy RMSE"),
            "force_rmse": self.tr("Force RMSE"),
            "mforce_rmse": self.tr("Magnetic force RMSE"),
            "virial_rmse": self.tr("Virial RMSE"),
            "response_rmse": self.tr("Response RMSE"),
            "max_response_error": self.tr("Max response error"),
            "energy_span": self.tr("Response energy span"),
            "check_failures": self.tr("Consistency check failures"),
        }
        return labels.get(column.get("metric"), column["label"])

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation != Qt.Orientation.Horizontal:
            return None
        column = self.column(section)
        if role == Qt.ItemDataRole.DisplayRole:
            if column is None:
                return self.tr("Model version")
            unit = f" ({column['unit']})" if column["unit"] else ""
            label = self.metric_label(column)
            return f"{column['set_name']}\n{label}{unit}"
        if role == Qt.ItemDataRole.ToolTipRole and column is not None:
            return self.tr("{set} · {protocol}").format(set=column["set_name"], protocol=column["protocol"])
        return None

    def model_name(self, row, *, include_baseline=True):
        name = f"★ {row['name']}" if row["starred"] else row["name"]
        if row["model_id"] == 0:
            name = self.tr("{name} (unsaved)").format(name=name)
        elif row.get("temporary"):
            name = self.tr("{name} (temporary)").format(name=name)
        elif row.get("project_name"):
            name = f"{row['project_name']} / {name}"
        return self.tr("{name} (baseline model)").format(name=name) if include_baseline and row["is_baseline"] else name

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        row = self.row(index.row()) if index.isValid() else None
        if row is None:
            return None
        column = self.column(index.column())
        if column is None:
            if role == Qt.ItemDataRole.DisplayRole:
                return self.model_name(row)
            if role == Qt.ItemDataRole.FontRole and row["is_baseline"]:
                font = QFont()
                font.setBold(True)
                return font
            if role == Qt.ItemDataRole.ToolTipRole:
                if not row.get("complete", False):
                    return self.tr("Validation incomplete")
                if row["is_baseline"]:
                    return self.tr("Baseline model: other versions are compared with this model")
                if not any(column["better"] != "none" for column in self._columns):
                    return self.tr("Diagnostics complete. These metrics do not rank models.")
                if not row.get("comparison_complete", False):
                    return self.tr("Baseline model comparison incomplete")
                return self.tr("{count} regressions").format(count=row["regressions"])
            return None
        cell = row["cells"][index.column() - 1]
        if role == self.CellRole:
            return cell
        if role == Qt.ItemDataRole.DisplayRole:
            if cell["status"] == "succeeded":
                return format_metric(cell["value"], column["better"]) or self.tr("n/a")
            return {
                "missing": self.tr("not run"),
                "failed": self.tr("failed"),
                "unsupported": self.tr("unsupported"),
            }.get(cell["status"], cell["status"])
        if role == Qt.ItemDataRole.BackgroundRole:
            return VERDICT_COLORS.get(cell.get("verdict"))
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ToolTipRole:
            if cell["error"]:
                # Stored diagnostics keep their raw text when no template matches.
                return translate_runtime_message(cell["error"])
            return {
                "better": self.tr("Better than the baseline model"),
                "worse": self.tr("Worse than the baseline model"),
                "same": self.tr("Within tolerance of the baseline model"),
            }.get(cell.get("verdict"))
        return None


class GroupMetricsTableModel(QAbstractTableModel):
    """One reference group per row, reusing scorecard values and verdicts."""

    def __init__(self, scorecard, parent=None):
        super().__init__(parent)
        self.scorecard = scorecard
        self.benchmarks = []
        self.model_row = -1
        self.metric_columns = []
        self.kind = "eos"
        self._metrics = ()
        self._metric_keys = ()

    def set_groups(self, benchmarks, model_row, kind):
        self.beginResetModel()
        self.benchmarks = list(benchmarks)
        self.model_row = model_row
        self.kind = kind
        self._metrics = tuple(dict.fromkeys(metric for item in self.benchmarks for metric in headline_metrics_for_set(item)))
        self._metric_keys = tuple(metric.key for metric in self._metrics)
        indices = {(c["set_id"], c["metric"], c["unit"]): i + 1 for i, c in enumerate(self.scorecard._columns)}
        self.metric_columns = [
            [indices.get((item["id"], metric.key, metric.unit), -1) for metric in self._metrics]
            for item in self.benchmarks
        ]
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.benchmarks)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._metric_keys) + 2

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation != Qt.Orientation.Horizontal or role != Qt.ItemDataRole.DisplayRole:
            return None
        if section == 0:
            return self.tr("Diagnostic experiment") if self.kind == "diagnostic" else self.tr("Reference group")
        if section == len(self._metrics) + 1:
            return self.tr("Run status") if self.kind == "diagnostic" else self.tr("Status")
        if not 1 <= section <= len(self._metrics):
            return None
        metric = self._metrics[section - 1]
        label = self.scorecard.metric_label({"metric": metric.key, "label": metric.label})
        return f"{label}\n({metric.unit})" if metric.unit else label

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.benchmarks):
            return None
        benchmark = self.benchmarks[index.row()]
        if index.column() == 0:
            if role == Qt.ItemDataRole.DisplayRole:
                name = presentation_for(benchmark["protocol"]).item_title(benchmark)
                if benchmark["protocol"] == "diagnostic":
                    kind = (benchmark.get("summary") or {}).get("kind")
                    name = {
                        "volume": self.tr("Volume response"),
                        "displacement": self.tr("Local displacement"),
                        "spin_angle": self.tr("Local spin rotation"),
                        "spin_magnitude": self.tr("Local spin magnitude"),
                    }.get(kind, name)
                return f"G{index.row() + 1} · {name}"
            if role == Qt.ItemDataRole.ToolTipRole:
                return benchmark["name"]
            return None
        columns = self.metric_columns[index.row()]
        if index.column() < self.columnCount() - 1:
            column = columns[index.column() - 1]
            if self.model_row < 0 or column < 0:
                return "—" if role == Qt.ItemDataRole.DisplayRole else None
            source_index = self.scorecard.index(self.model_row, column)
            cell = self.scorecard.data(source_index, ScorecardTableModel.CellRole)
            if role == Qt.ItemDataRole.DisplayRole and cell and cell["status"] != "succeeded":
                return "—"
            return self.scorecard.data(source_index, role)
        status_column = next((column for column in columns if column >= 0), -1)
        cell = (
            self.scorecard.data(self.scorecard.index(self.model_row, status_column), ScorecardTableModel.CellRole)
            if self.model_row >= 0 and status_column >= 0
            else None
        )
        warnings = benchmark.get("summary", {}).get("warnings", [])
        if role == Qt.ItemDataRole.ToolTipRole:
            return "\n".join(
                [translate_runtime_message(w) for w in warnings]
                + ([translate_runtime_message(cell["error"])] if cell and cell.get("error") else [])
            )
        if role == Qt.ItemDataRole.DisplayRole:
            status = {
                "missing": self.tr("Not run"),
                "succeeded": self.tr("Completed"),
                "failed": self.tr("Failed"),
                "unsupported": self.tr("Unsupported"),
            }.get((cell or {}).get("status"), self.tr("Reference only"))
            return status + (" · " + self.tr("Fit warning") if warnings else "")
        return None


def summarize_model_status(service, model_id: int, preferred_suite_id: int | None = None) -> dict | None:
    """Pick the suite to report for one model and count its regressions.

    The preferred suite wins when it holds sets the model covers; otherwise the
    first such suite by name. ``None`` means no suite applies to this model.
    """
    covered = {item["id"] for item in service.matching_sets(model_id)}
    if not covered:
        return None
    suites = service.suites()
    suites.sort(key=lambda suite: suite["id"] != preferred_suite_id)
    for suite in suites:
        if not covered & {item["id"] for item in service.suite_sets(suite["id"])}:
            continue
        card = service.scorecard(suite["id"], [model_id])
        row = next(item for item in card["rows"] if item["model_id"] == model_id)
        return {
            "suite_id": suite["id"],
            "suite_name": suite["name"],
            "model_id": model_id,
            "is_baseline": row["is_baseline"],
            "has_baseline": suite["baseline_model_id"] is not None,
            "has_ranked_metrics": any(column["better"] != "none" for column in card["columns"]),
            "evaluated": any(cell["status"] == "succeeded" for cell in row["cells"]),
            "regressions": row["regressions"],
            **{
                key: row[key]
                for key in ("total_sets", "completed_sets", "failed_sets", "complete", "comparison_complete")
            },
        }
    return None


class RunDetailPanel(QWidget):
    """Protocol details of one set, overlaying every selected model."""

    _plot_style = SimpleNamespace(mkPen=mkPen)
    _pg = _plot_style

    seriesVisibilityChanged = Signal(object, bool)
    groupFocused = Signal(str)
    groupRemoved = Signal(str)
    markerRequested = Signal(str, str)
    allGroupsRequested = Signal()
    comparisonRemoved = Signal(int)
    samplingRequested = Signal(str)
    baselineRequested = Signal(int)
    inspectorExpandedChanged = Signal(bool)
    inspectFramesRequested = Signal(str, object)
    sendFramesToMakeDatasetRequested = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = None
        self._args = None
        self._groups = None
        self._total_groups = 0
        self._series_styles = {}
        self.model_colors = {}
        self.baseline_id = None
        self._current_key = None
        self.response_kind = "response"
        self.response_view_changed = self._redraw
        self._hidden_series = set()
        self._curves = {}
        self._redrawing = False
        self._redraw_pending = False
        self._eos_overlay = False
        self._eos_residual = False
        self.load_scan_energies = None
        self.magnetic_selection = None
        self.magnetic_can_focus = False
        self.eos_current_id = None
        self.group_markers = {}
        self._adaptive_layout = False
        self._inspector_expanded = True
        self.legend_buttons = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(6)
        header = QHBoxLayout()
        # Attach before populating: the validation workspace later moves these widgets.
        layout.addLayout(header)
        self.header_layout = header
        from NepTrainKit.ui.widgets.accuracy_comparison_plot import accuracy_controls

        self.accuracy_tools = accuracy_controls(self)
        header.addWidget(self.accuracy_tools)
        self.exchange_picker = SegmentedWidget(self)

        def choose_response(kind):
            self.response_kind = kind
            self.response_view_changed()

        for key, label in (
            ("response", "Energy response"),
            ("projections", "Bilinear projection"),
            ("symmetric", "Symmetric projection"),
            ("d_projection", "Chiral D projection"),
        ):
            self.exchange_picker.addItem(key, self.tr(label), lambda checked=False, k=key: choose_response(k))
        self.exchange_picker.setCurrentItem("response")
        self.exchange_picker.hide()
        header.addWidget(self.exchange_picker)
        header.setSpacing(16)
        self.title_label = BodyLabel(self)
        self.offset_checkbox = CheckBox(self.tr("Remove constant offset"), self)
        self.offset_checkbox.setChecked(True)
        self.offset_checkbox.setToolTip(self.tr("Shift each model curve by its mean error, as the shape metrics do"))
        self.offset_checkbox.stateChanged.connect(lambda _state: self._redraw())
        self.relative_checkbox = CheckBox(self.tr("Relative energy"), self)
        self.relative_checkbox.setChecked(True)
        self.relative_checkbox.setToolTip(
            self.tr("Show energies relative to the group's reference state.")
        )
        self.relative_checkbox.stateChanged.connect(lambda _state: self._redraw())
        header.addWidget(self.title_label, 1)
        self.diagnostic_mode = ComboBox(self)
        self.diagnostic_mode.addItem(self.tr("Energy response"), userData="relative_energy")
        self.diagnostic_mode.addItem(self.tr("Energy derivatives"), userData="derivative")
        self.diagnostic_mode.addItem(self.tr("Derivative residual"), userData="derivative_residual")
        self.diagnostic_mode.setToolTip(
            self.tr("Switches every diagnostic chart at once; the derivative view uses total energy.")
        )
        self._diagnostic_charts = []
        from NepTrainKit.ui.widgets.diagnostic_plot import set_response_metric

        self.diagnostic_mode.currentIndexChanged.connect(lambda *_: set_response_metric(self))
        header.addWidget(self.diagnostic_mode)
        self.wheel_zoom_checkbox = CheckBox(self.tr("Wheel zoom"), self)
        self.wheel_zoom_checkbox.setToolTip(
            self.tr("Off: scroll the chart list. On: use the wheel to zoom the chart under the pointer.")
        )
        header.addWidget(self.wheel_zoom_checkbox)
        header.addWidget(self.relative_checkbox)
        header.addWidget(self.offset_checkbox)
        self.info_label = CaptionLabel(self)
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet(f"color:{palette.TEXT_SECONDARY};")
        layout.addWidget(self.info_label)
        self.legend_panel = QWidget(self)
        self.legend_flow = FlowLayout(self.legend_panel, needAni=False)
        self.legend_flow.setContentsMargins(0, 0, 0, 2)
        self.legend_flow.setHorizontalSpacing(8)
        self.legend_flow.setVerticalSpacing(4)
        layout.addWidget(self.legend_panel)

        # Horizontal splitter: Left = Plot Canvas / Multi-Group Grid; Right = Side-by-Side Quantitative Inspector
        self.content_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.content_splitter.setChildrenCollapsible(False)

        self.plot_pane = QWidget(self.content_splitter)
        plot_pane_layout = QVBoxLayout(self.plot_pane)
        plot_pane_layout.setContentsMargins(0, 0, 0, 0)
        plot_pane_layout.setSpacing(0)

        self.grid_scroll = QScrollArea(self.plot_pane)
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.grid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.grid_container = QWidget()
        self.grid_layout = QGridLayout(self.grid_container)
        self.grid_layout.setContentsMargins(0, 0, 8, 0)
        self.grid_layout.setSpacing(14)
        self.grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.grid_scroll.setWidget(self.grid_container)
        self.grid_container.setAutoFillBackground(False)
        self.grid_scroll.viewport().setAutoFillBackground(False)
        plot_pane_layout.addWidget(self.grid_scroll, 1)

        # Right-hand Side-by-Side Multi-Model Quantitative Comparison & Verdict Inspector
        self.inspector_panel = QFrame(self.content_splitter)
        self.inspector_panel.setObjectName("multiModelInspector")
        self.inspector_panel.setStyleSheet(
            f"#multiModelInspector {{ background: {palette.SURFACE}; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
        )
        self.inspector_panel.setMinimumWidth(310)
        inspector_layout = QVBoxLayout(self.inspector_panel)
        inspector_layout.setContentsMargins(12, 10, 12, 10)
        inspector_layout.setSpacing(8)

        inspector_header = QHBoxLayout()
        self.inspector_title = BodyLabel(self.tr("Physical metrics"), self.inspector_panel)
        inspector_font = self.inspector_title.font()
        inspector_font.setBold(True)
        self.inspector_title.setFont(inspector_font)
        inspector_header.addWidget(self.inspector_title, 1)
        self.inspector_badge = CaptionLabel("", self.inspector_panel)
        self.inspector_badge.setStyleSheet(
            f"color: {palette.ACCENT}; background: {palette.ACCENT_SOFT}; padding: 2px 8px; border-radius: 5px; font-weight: 600;"
        )
        inspector_header.addWidget(self.inspector_badge)
        self.inspector_close_button = TransparentToolButton(FluentIcon.CLOSE, self.inspector_panel)
        self.inspector_close_button.setFixedSize(24, 24)
        self.inspector_close_button.setIconSize(QSize(12, 12))
        self.inspector_close_button.setToolTip(self.tr("Hide metrics & verdict"))
        self.inspector_close_button.setAccessibleName(self.inspector_close_button.toolTip())
        self.inspector_close_button.clicked.connect(lambda: self.set_inspector_expanded(False))
        inspector_header.addWidget(self.inspector_close_button)
        inspector_layout.addLayout(inspector_header)

        self.multi_model_table = TableWidget(self.inspector_panel)
        self.multi_model_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.multi_model_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.multi_model_table.verticalHeader().hide()
        self.multi_model_table.verticalHeader().setDefaultSectionSize(30)
        self.multi_model_table.setMinimumHeight(140)
        inspector_layout.addWidget(self.multi_model_table, 1)

        self.verdict_card = QFrame(self.inspector_panel)
        self.verdict_card.setObjectName("verdictCard")
        self.verdict_card.setStyleSheet(
            f"#verdictCard {{ background: {palette.ACCENT_SOFT}; border: 1px solid {palette.BORDER}; border-radius: 8px; }}"
        )
        verdict_layout = QVBoxLayout(self.verdict_card)
        verdict_layout.setContentsMargins(10, 8, 10, 8)
        verdict_layout.setSpacing(4)
        self.verdict_heading = BodyLabel(self.tr("Layered diagnosis and comparison verdict"), self.verdict_card)
        v_font = self.verdict_heading.font()
        v_font.setBold(True)
        self.verdict_heading.setFont(v_font)
        verdict_layout.addWidget(self.verdict_heading)
        self.verdict_summary_label = CaptionLabel(self.verdict_card)
        self.verdict_summary_label.setWordWrap(True)
        self.verdict_summary_label.setStyleSheet(f"color: {palette.TEXT_PRIMARY};")
        verdict_layout.addWidget(self.verdict_summary_label)

        verdict_actions = QVBoxLayout()
        verdict_actions.setSpacing(6)
        self.inspector_inspect_button = PushButton(
            FluentIcon.VIEW, self.tr("Inspect in Dataset Display"), self.verdict_card
        )
        self.inspector_inspect_button.setToolTip(
            self.tr("Open failing or benchmark frames in 3D Dataset Display")
        )
        self.inspector_inspect_button.clicked.connect(self._emit_active_inspect)
        verdict_actions.addWidget(self.inspector_inspect_button)
        self.inspector_sample_button = PushButton(
            QIcon(":/images/src/images/make.svg"), self.tr("Send to card workflow for sampling"), self.verdict_card
        )
        self.inspector_sample_button.setToolTip(self.tr("Create sampling workflow"))
        self.inspector_sample_button.clicked.connect(self._emit_active_sampling)
        verdict_actions.addWidget(self.inspector_sample_button)
        verdict_layout.addLayout(verdict_actions)
        inspector_layout.addWidget(self.verdict_card)

        self.content_splitter.addWidget(self.plot_pane)
        self.content_splitter.addWidget(self.inspector_panel)
        self.content_splitter.setStretchFactor(0, 7)
        self.content_splitter.setStretchFactor(1, 5)
        self.content_splitter.setSizes([620, 420])
        self.inspector_panel.hide()
        layout.addWidget(self.content_splitter, 1)

        self.eos_cards = []
        self.eos_plots = []
        self._grid_columns = 0
        self.plot_pane.installEventFilter(self)
        self.show_runs(None, [])

    def set_adaptive_layout(self, enabled: bool) -> None:
        """Enable full-width responsive plot cards and the side-by-side multi-model inspector."""
        self._adaptive_layout = bool(enabled)
        self.set_inspector_expanded(self._inspector_expanded)
        self._layout_cards()

    def set_inspector_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        changed = self._inspector_expanded != expanded
        self._inspector_expanded = expanded
        has_item = bool(self._groups or (self._args and self._args[0]))
        self.inspector_panel.setVisible(self._adaptive_layout and expanded and has_item)
        if changed:
            self.inspectorExpandedChanged.emit(expanded)

    def _active_benchmark(self):
        return (
            self._groups[0][1]
            if self._groups
            else (self._args[0] if self._args and self._args[0] else None)
        )

    def _emit_active_inspect(self) -> None:
        benchmark = self._active_benchmark()
        if benchmark and benchmark.get("id"):
            self.inspectFramesRequested.emit(benchmark["id"], None)

    def _emit_active_sampling(self) -> None:
        benchmark = self._active_benchmark()
        if benchmark and benchmark.get("id"):
            self.samplingRequested.emit(benchmark["id"])

    def show_runs(self, benchmark: dict | None, entries: list[tuple[int, str, dict | None, dict]]) -> None:
        """``entries`` are ``(model id, label, run or None, run details)`` in overlay order."""
        self._args = (benchmark, entries)
        self._total_groups = 1 if benchmark else 0
        self._groups = (
            [("G1", benchmark, entries)]
            if benchmark and presentation_for(benchmark["protocol"]).draw_groups
            else None
        )
        self._redraw()

    def show_groups(self, groups, *, total_groups=None):
        """EOS curves across selected reference groups; entries are already per atom."""
        if not groups:
            self.show_runs(None, [])
            return
        self._groups = groups
        self._total_groups = len(groups) if total_groups is None else total_groups
        self._args = (groups[0][1], groups[0][2]) if groups else (None, [])
        self._redraw()

    def _redraw(self) -> None:
        # Native GL creation can process selection events while cards are still being built.
        if self._redrawing:
            self._redraw_pending = True
            return
        self._redrawing = True
        try:
            self._redraw_contents()
        finally:
            self._redrawing = False
        if self._redraw_pending:
            self._redraw_pending = False
            QTimer.singleShot(0, self, self._redraw)

    def _redraw_contents(self) -> None:
        groups = self._groups if self._groups is not None else [("", *self._args)] if self._args[0] else []
        self._diagnostic_charts = []
        diagnostic = bool(groups and groups[0][1]["protocol"] == "diagnostic")
        self.accuracy_tools.setVisible(bool(groups and uses_accuracy_cards(groups[0][1])))
        exchange = groups[0][1].get("summary", {}).get("exchange", {}) if groups else {}
        self.exchange_picker.setVisible(bool(exchange.get("projections")))
        for key in ("symmetric", "d_projection"):
            self.exchange_picker.items[key].setEnabled(bool(exchange.get("symmetric_chiral")))
        if self.response_kind != "response" and not (
            exchange.get("projections") if self.response_kind == "projections" else exchange.get("symmetric_chiral")
        ):
            self.response_kind = "response"
        self.exchange_picker.setCurrentItem(self.response_kind)
        self.diagnostic_mode.setVisible(diagnostic)
        self.wheel_zoom_checkbox.setVisible(bool(self._groups))
        self._rebuild_legend(groups)
        self.relative_checkbox.setVisible(self._groups is not None)
        self.grid_scroll.setVisible(self._groups is not None)
        if self.plot is None and self._groups is None and self._args[0]:
            self.plot = create_curve_plot(self.plot_pane)
            self.plot.setMinimumHeight(240)
            self.plot_pane.layout().insertWidget(0, self.plot, 1)
        if self.plot is not None:
            self.plot.setVisible(self._groups is None and bool(self._args[0]))
        self._update_inspector(groups)
        if self._groups is not None:
            presentation_for(self._groups[0][1]["protocol"]).draw_groups(self)
            return
        benchmark, entries = self._args
        if self.plot is not None:
            self.plot.clear()
            plot_item = getattr(self.plot, "plotItem", None)
            if plot_item is not None and getattr(plot_item, "legend", None) is not None:
                plot_item.legend.clear()
        self.offset_checkbox.setVisible(bool(benchmark) and benchmark["protocol"] == "eos")
        if not benchmark:
            self.title_label.setText(self.tr("Click a cell to see its details"))
            self.info_label.setText("")
            return
        protocol = protocol_for_set(benchmark)
        provenance = benchmark.get("provenance") or {}
        source = provenance.get("source_kind")
        source = {"Demo": self.tr("Demo"), "Other": self.tr("Other")}.get(source, source)
        self.title_label.setText(self.tr("Reference dataset: {name}").format(name=benchmark["name"]))
        notes = []
        if source:
            notes.append(
                self.tr("Reference: {source}, {conditions}").format(
                    source=source, conditions=provenance.get("conditions", "-")
                )
            )
        elif provenance.get("conditions"):
            notes.append(self.tr("Notes: {notes}").format(notes=provenance["conditions"]))
        if provenance.get("notes"):
            notes.append(self.tr("Notes: {notes}").format(notes=provenance["notes"]))
        notes.append(
            self.tr("Fixed reference geometries")
            if protocol.mode == "fixed-geometry"
            else self.tr("Mode: {mode}").format(mode=protocol.mode)
        )
        summary = benchmark.get("summary") or {}
        if protocol.kind == "eos" and summary.get("volumes"):
            notes.append(
                self.tr("{count} volumes · {low:.3f}–{high:.3f} Å³/atom").format(
                    count=len(summary["volumes"]),
                    low=summary["volumes"][0],
                    high=summary["volumes"][-1],
                )
            )
            fit = summary.get("fit") or {}
            if "v0" in fit:
                notes.append(
                    self.tr("Reference fit: V₀ = {v0:.3f} Å³/atom · B₀ = {b0:.2f} GPa").format(
                        v0=fit["v0"], b0=fit["b0_gpa"]
                    )
                )
            else:
                notes.append(self.tr("Reference fit unavailable: E–V curve comparison only."))
        for _key, name, run, _details in entries:
            if run is None:
                notes.append(self.tr("{name}: not run").format(name=name))
            elif run["status"] != "succeeded":
                status = {"failed": self.tr("failed"), "unsupported": self.tr("unsupported")}.get(
                    run["status"], run["status"]
                )
                notes.append(
                    self.tr("{name}: {status} {error}")
                    .format(name=name, status=status, error=translate_runtime_message(run["error"]))
                    .rstrip()
                )
            elif _details.get("label_counts"):
                counts = _details["label_counts"]
                notes.append(
                    self.tr("RMSE E/F/V/MF: {values}").format(
                        values=" / ".join(
                            "—"
                            if run["metrics"].get(key + "_rmse") is None
                            else f"{run['metrics'][key + '_rmse']:.6g}"
                            for key in ("energy", "force", "virial", "mforce")
                        )
                    )
                )
                notes.append(
                    self.tr(
                        "{name}: valid labels — E {energy} structures; F {force} atoms; "
                        "V {virial} structures; MF {mforce} atoms."
                    ).format(
                        name=name,
                        energy=counts["energy"]["structures"],
                        force=counts["force"]["atoms"],
                        virial=counts["virial"]["structures"],
                        mforce=counts["mforce"]["atoms"],
                    )
                )
                notes.append(
                    self.tr("Compared components E/F/V/MF: {counts}").format(
                        counts=" / ".join(
                            str(counts[key]["evaluated_components"])
                            for key in ("energy", "force", "virial", "mforce")
                        )
                    )
                )
                scope = _details.get("evaluation_scope", {})
                source = _details.get("prediction_source", {}).get("kind")
                notes.append(
                    self.tr("Model {model} · data {data} · {frames} frames / {atoms} atoms · {source}").format(
                        model=_details.get("model_sha256", "")[:12],
                        data=_details.get("dataset_sha256", "")[:12],
                        frames=len(scope.get("frame_indices", [])),
                        atoms=sum(scope.get("atom_counts", [])),
                        source=self.tr("Verified cache")
                        if source == "verified_cache"
                        else self.tr("Saved predictions")
                        if source == "prediction_cache"
                        else self.tr("Recalculated"),
                    )
                )
                notes.extend(translate_runtime_message(warning) for warning in _details.get("warnings", []))
        self.info_label.setText("\n".join(notes))
        self.info_label.setToolTip(
            "\n".join(
                self.tr("{name}\nModel SHA-256: {model}\nDataset SHA-256: {data}").format(
                    name=name, model=details.get("model_sha256", ""), data=details.get("dataset_sha256", "")
                )
                for _, name, run, details in entries
                if run and details.get("model_sha256")
            )
        )
        renderer = {"efv": self._plot_efv}.get(protocol.kind)
        if renderer is not None:
            renderer(
                benchmark,
                [
                    (key, name, details)
                    for key, name, run, details in entries
                    if run and run["status"] == "succeeded" and details
                ],
            )

    def _update_inspector(self, groups) -> None:
        """Populate the side-by-side multi-model metrics table and 3-tier diagnostic verdict card."""
        if not self._adaptive_layout or not groups:
            self.inspector_panel.hide()
            return
        self.inspector_panel.setVisible(self._inspector_expanded)
        from NepTrainKit.ui.widgets.reference_response_plot import is_magnetic_eos

        tag, benchmark, entries = groups[0]
        protocol_kind = benchmark.get("protocol", "eos")
        summary = benchmark.get("summary") or {}
        short_name = benchmark.get("name", "").rsplit(" / ", 1)[-1]
        self.inspector_badge.setText(f"{tag or protocol_kind.upper()} · {summary.get('formula') or short_name}")
        is_eos_sampling = protocol_kind == "eos" or is_magnetic_eos(benchmark)
        self.inspector_inspect_button.setVisible(True)
        self.inspector_sample_button.setVisible(True)
        if is_eos_sampling:
            self.inspector_sample_button.setText(self.tr("Send to card workflow for sampling"))
            self.inspector_sample_button.setToolTip(self.tr("Create sampling workflow"))
        else:
            self.inspector_sample_button.setText(self.tr("Send to Make Dataset"))
            self.inspector_sample_button.setToolTip(
                self.tr("Send failing or benchmark frames to Make Dataset as active-learning seeds")
            )

        protocol = protocol_for_set(benchmark)
        headers = [self.tr("Metric")]
        for key, name, _, _ in entries:
            # Keep units in the row and compact role labels above the numbers.
            headers.append(
                self.tr("Current model")
                if key == self._current_key
                else name.split(" / ")[-1].split(" (")[0].split("（")[0].strip()
            )
        self.multi_model_table.setColumnCount(len(headers))
        self.multi_model_table.setHorizontalHeaderLabels(headers)
        for column, (_, name, _, _) in enumerate(entries, 1):
            self.multi_model_table.horizontalHeaderItem(column).setToolTip(name)
        header_view = self.multi_model_table.horizontalHeader()
        header_view.setStretchLastSection(False)
        header_view.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header_view.setMinimumSectionSize(54)
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.multi_model_table.setColumnWidth(0, 170)
        rows_data = []
        diagnostic_labels = {
            "energy_span": self.tr("Response energy span"),
            "check_failures": self.tr("Consistency check failures"),
        }
        for metric in protocol.metrics:
            values = []
            for _, _, run, _ in entries:
                value = (run.get("metrics") or {}).get(metric.key) if run and run["status"] == "succeeded" else None
                values.append(format_metric(value, metric.better) if value is not None else "—")
            if metric.headline or any(v != "—" for v in values):
                label = diagnostic_labels.get(metric.key, self.tr(metric.label)) + (
                    f" ({metric.unit})" if metric.unit else ""
                )
                rows_data.append((label, values))
        if protocol_kind == "eos":
            for key, label in (("v0", "V₀ (Å³/atom)"), ("b0_gpa", "B₀ (GPa)")):
                fits = [(details or {}).get("model_fit") or {} for _, _, _, details in entries]
                ref = (summary.get("fit") or {}).get(key)
                if ref is not None:
                    label += f" · {self.tr('Reference')} {ref:.3g}"
                rows_data.append((label, [format(fit[key], ".4g") if key in fit else "—" for fit in fits]))

        self.multi_model_table.setRowCount(len(rows_data))
        for r_idx, (metric_label, values) in enumerate(rows_data):
            label_item = QTableWidgetItem(metric_label)
            label_item.setToolTip(metric_label)
            self.multi_model_table.setItem(r_idx, 0, label_item)
            for c_idx, val_text in enumerate(values, 1):
                item = QTableWidgetItem(str(val_text))
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.multi_model_table.setItem(r_idx, c_idx, item)

        warnings = summary.get("warnings") or []
        self.verdict_card.setVisible(bool(groups))
        self.verdict_heading.hide()
        self.verdict_summary_label.setVisible(bool(warnings))
        self.verdict_summary_label.setText("\n".join(map(translate_runtime_message, warnings)))

    def reset_series(self):
        self._series_styles.clear()
        self.model_colors.clear()
        self._hidden_series.clear()

    def _series_pen(self, key):
        eos = bool(self._adaptive_layout and self._groups and uses_curve_chart(self._groups[0][1]))
        if key is None:
            pen = QPen(QColor(palette.PLOT_AXIS), EOS_REFERENCE_WIDTH if eos else 1.5, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            return pen
        if key not in self._series_styles:
            index = len(self._series_styles)
            styles = (
                Qt.PenStyle.SolidLine,
                Qt.PenStyle.DashDotLine,
                Qt.PenStyle.DashLine,
                Qt.PenStyle.DotLine,
            )
            self._series_styles[key] = (
                SERIES_COLORS[index % len(SERIES_COLORS)],
                styles[index % len(styles)],
            )
        color, style = self._series_styles[key]
        width = 2.8 if key == self._current_key else 1.8
        pen = QPen(QColor(self.model_colors.get(key, color)), width + (0.9 if eos else 0), style)
        pen.setCosmetic(True)
        return pen

    def _rebuild_legend(self, groups):
        while self.legend_flow.count():
            widget = self.legend_flow.takeAt(0)
            widget.hide()
            widget.deleteLater()
        self._curves = {}
        self.legend_buttons = {}
        entries = groups[0][2] if groups else []
        diagnostic = bool(groups and groups[0][1]["protocol"] == "diagnostic")
        if not self._adaptive_layout:
            self._current_key = entries[0][0] if entries else None
        keys = ([] if groups and groups[0][1]["protocol"] == "diagnostic" else [None]) + [
            entry[0] for entry in entries
        ]
        if self._adaptive_layout:
            residual = self._eos_residual and groups and uses_curve_chart(groups[0][1])
            keys = [key for key in keys if key is None and not residual]
        else:
            self._hidden_series.intersection_update(keys)
        self.legend_panel.setVisible(bool(groups and keys))
        for key in keys if groups else []:
            if key is None:
                label = self.tr("Reference")
            else:
                label = next(entry[1] for entry in entries if entry[0] == key)
                if key == self._current_key:
                    label += " · " + self.tr("Current model")
                matches = [entry for _tag, _benchmark, items in groups for entry in items if entry[0] == key]
                ready = sum(
                    bool(run and run["status"] == "succeeded" and details)
                    for _key, _name, run, details in matches
                )
                if matches and all(run is None for _key, _name, run, _details in matches):
                    label += " · " + self.tr("Not run")
                elif ready < len(matches):
                    label += " · " + self.tr("{ready}/{total} curves ready").format(
                        ready=ready, total=len(matches)
                    )
            holder = QWidget(self.legend_panel)
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(0)
            swatch = QPixmap(32, 16)
            swatch.fill(Qt.GlobalColor.transparent)
            painter = QPainter(swatch)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(self._series_pen(key))
            painter.drawLine(1, 8, 31, 8)
            if key is None:
                painter.setBrush(QColor(palette.PLOT_AXIS))
                painter.drawEllipse(13, 5, 6, 6)
            painter.end()
            button = PushButton(
                QIcon(swatch),
                self.fontMetrics().elidedText(label, Qt.TextElideMode.ElideMiddle, 280),
                holder,
            )
            button.setIconSize(QSize(32, 16))
            button.setStyleSheet(
                button.styleSheet() + "\nPushButton[hasIcon=true] { padding: 5px 12px 6px 52px; }"
            )
            if diagnostic:
                button.setStyleSheet(
                    button.styleSheet()
                    + f"\nPushButton {{border:0;background:transparent;color:{palette.TEXT_PRIMARY};border-radius:6px;}} PushButton:hover {{background:{palette.ACCENT_SOFT};}}"
                )
            button.setCheckable(True)
            button.setChecked(key not in self._hidden_series)
            font = button.font()
            font.setStrikeOut(key in self._hidden_series)
            button.setFont(font)
            button.setToolTip(label + "\n" + self.tr("Click to hide or show this curve in every chart."))
            button.toggled.connect(lambda checked, series=key: self.set_series_visible(series, checked))
            row.addWidget(button)
            if key is not None and key != self._current_key and not self._adaptive_layout:
                pin_btn = TransparentToolButton(
                    FluentIcon.PIN.colored(palette.PLOT_CURRENT, palette.PLOT_CURRENT), holder
                )
                pin_btn.setToolTip(self.tr("Set baseline model"))
                pin_btn.setFixedSize(26, 26)
                pin_btn.clicked.connect(lambda _checked=False, series=key: self.baselineRequested.emit(series))
                row.addWidget(pin_btn)
                remove = TransparentToolButton(
                    FluentIcon.CLOSE.colored(
                        palette.TEXT_SECONDARY if diagnostic else palette.PLOT_REJECT,
                        palette.TEXT_SECONDARY if diagnostic else palette.PLOT_REJECT,
                    ),
                    holder,
                )
                remove.setToolTip(self.tr("Remove comparison model"))
                remove.setAccessibleName(self.tr("Remove comparison model"))
                remove.clicked.connect(lambda _checked=False, series=key: self.comparisonRemoved.emit(series))
                row.addWidget(remove)
            self.legend_flow.addWidget(holder)
            self.legend_buttons[key] = button

    def _register_curve(self, key, curve):
        curve.setProperty("modelId", key)
        self._curves.setdefault(key, []).append(curve)
        curve.setVisible(key not in self._hidden_series and curve.property("viewVisible") is not False)

    def series_visible(self, key):
        return key not in self._hidden_series

    def set_series_color(self, key, color):
        self.model_colors[key] = color.name()
        if self._groups and uses_accuracy_cards(self._groups[0][1]):
            self._redraw()
            return
        for curve in self._curves.get(key, ()):
            if curve.opts["pen"] is not None:
                pen = QPen(curve.opts["pen"]) if curve.property("auxiliary") or curve.property("fixedStyle") else self._series_pen(key)
                pen.setColor(color)
                curve.setPen(pen)
            if curve.opts["symbol"] is not None and hasattr(curve, "setSymbolBrush"):
                curve.setSymbolBrush(color)
                if curve.opts["symbolPen"] is not None:
                    curve.setSymbolPen(color)

    def set_current_series(self, key):
        previous = self._current_key
        if previous == key:
            return
        self._current_key = key
        for model in (previous, key):
            if model is not None:
                for curve in self._curves.get(model, ()):
                    if curve.opts["pen"] is not None and not (curve.property("auxiliary") or curve.property("fixedStyle")):
                        curve.setPen(self._series_pen(model))
        if self._args[0]:
            self._update_inspector(self._groups or [("", *self._args)])

    def set_series_visible(self, key, visible):
        button = self.legend_buttons.get(key)
        if button is not None:
            button.blockSignals(True)
            button.setChecked(visible)
            button.blockSignals(False)
            font = button.font()
            font.setStrikeOut(not visible)
            button.setFont(font)
        if visible:
            self._hidden_series.discard(key)
        else:
            self._hidden_series.add(key)
        if self._groups and uses_accuracy_cards(self._groups[0][1]):
            self._redraw()
            self.seriesVisibilityChanged.emit(key, visible)
            return
        for curve in self._curves.get(key, []):
            curve.setVisible(visible and curve.property("viewVisible") is not False)
        if self._diagnostic_charts:
            from NepTrainKit.ui.widgets.diagnostic_plot import set_response_metric

            set_response_metric(self)
        for plot in self.eos_plots:
            update_residual_placeholder(plot)
            self._reset_plot_view(plot)
        self.seriesVisibilityChanged.emit(key, visible)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Native macOS checkbox size hints can undercount translated text.
        for checkbox in (self.relative_checkbox, self.offset_checkbox, self.wheel_zoom_checkbox):
            checkbox.setMinimumWidth(checkbox.fontMetrics().horizontalAdvance(checkbox.text()) + 40)
        self._layout_cards()

    def _configure_subplot(self, plot):
        plot.viewport().installEventFilter(self)
        if hasattr(plot, "getViewBox"):
            plot.getViewBox().state["wheelScaleFactor"] = -0.03

    def eventFilter(self, obj, event):
        if obj is self.plot_pane and event.type() == QEvent.Type.Resize and self._adaptive_layout:
            self._layout_cards()
        if event.type() == QEvent.Type.Wheel and not self.wheel_zoom_checkbox.isChecked():
            # A graphics view consumes wheel events before the surrounding scroll area.
            pixels = event.pixelDelta()
            if not pixels.isNull():
                self.grid_scroll.verticalScrollBar().setValue(
                    self.grid_scroll.verticalScrollBar().value() - pixels.y()
                )
                self.grid_scroll.horizontalScrollBar().setValue(
                    self.grid_scroll.horizontalScrollBar().value() - pixels.x()
                )
                event.accept()
            else:
                QApplication.sendEvent(self.grid_scroll.viewport(), event)
            return True
        return super().eventFilter(obj, event)

    def _layout_cards(self):
        protocol = self._groups[0][1]["protocol"] if self._groups else None
        adaptive_eos = self._adaptive_layout and self._groups and (
            uses_curve_chart(self._groups[0][1]) or uses_accuracy_cards(self._groups[0][1]) or protocol == "diagnostic"
        )
        single_eos = adaptive_eos and len(self.eos_cards) == 1
        limit = 2 if adaptive_eos or protocol == "diagnostic" else 3
        available_width = self.plot_pane.width() if self._adaptive_layout and self.plot_pane.width() > 200 else self.width()
        columns = min(limit, max(1, (available_width - 30) // 360))
        if self._adaptive_layout:
            columns = min(columns, max(1, len(self.eos_cards)))
            width = max(320, (available_width - 24 - 14 * (columns - 1)) // columns)
            for card in self.eos_cards:
                if not adaptive_eos:
                    card.setFixedSize(min(520, width), 274)
                elif not single_eos:
                    card.setMinimumHeight(308)
        elif limit == 2:
            columns = min(columns, max(1, len(self.eos_cards)))
        else:
            width = min(460, max(1, (self.width() - 30 - 14 * (columns - 1)) // columns))
            for card in self.eos_cards:
                card.setFixedWidth(width)
        if columns == self._grid_columns:
            return
        self._grid_columns = columns
        while self.grid_layout.count():
            self.grid_layout.takeAt(0)
        self.grid_layout.setContentsMargins(0, 0, 0 if adaptive_eos else 8, 0)
        self.grid_layout.setSpacing(4 if adaptive_eos else 14)
        fill_row = adaptive_eos and len(self.eos_cards) <= columns
        alignment = Qt.AlignmentFlag(0) if fill_row else Qt.AlignmentFlag.AlignTop
        self.grid_layout.setAlignment(alignment)
        if self._adaptive_layout and len(self.eos_cards) == 1 and not single_eos:
            alignment |= Qt.AlignmentFlag.AlignHCenter
        elif not self._adaptive_layout and limit != 2:
            alignment |= Qt.AlignmentFlag.AlignLeft
        for index, card in enumerate(self.eos_cards):
            self.grid_layout.addWidget(
                card,
                index // columns,
                index % columns,
                alignment,
            )
        for column in range(3):
            self.grid_layout.setColumnStretch(column, 1 if column < columns else 0)

    def set_group_marker(self, key, symbol):
        self.group_markers[key] = symbol
        for card, plot in zip(self.eos_cards, self.eos_plots):
            for marker in card.findChildren(GroupMarkerButton):
                if marker.property("groupId") == key:
                    marker.set_marker(symbol)
            for curve in plot.listDataItems():
                if curve.property("groupId") == key:
                    curve.setSymbol(symbol)

    def set_eos_overlay(self, enabled):
        self._eos_overlay = bool(enabled)
        self._redraw()

    def _change_eos_view(self, index):
        self._eos_residual = index == 1
        self._redraw()

    @staticmethod
    def _reset_plot_view(plot):
        if hasattr(plot, "fit"):
            plot.fit()
            return
        view = plot.getViewBox()
        view.enableAutoRange(x=True, y=True)
        view.updateAutoRange()

    def _plot_efv(self, _benchmark: dict, runs: list[tuple[int, str, dict]]) -> None:
        xlabel = self.tr("Reference energy (eV/atom)")
        ylabel = self.tr("Predicted energy (eV/atom)")
        self.plot.axis_titles = (xlabel, ylabel)
        self.plot.configure(xlabel, ylabel, False)
        bounds = []
        for key, name, details in runs:
            energy = details.get("energy") or {}
            reference, predicted = energy.get("reference", []), energy.get("predicted", [])
            bounds += reference + predicted
            color = self._series_pen(key).color()
            curve = self.plot.plot(
                reference,
                predicted,
                pen=None,
                symbol="o",
                symbolBrush=color,
                symbolPen=color,
                symbolSize=6,
            )
            self._register_curve(key, curve)
        if bounds:
            low, high = min(bounds), max(bounds)
            self._register_curve(
                None,
                self.plot.plot(
                    [low, high],
                    [low, high],
                    pen=mkPen(palette.PLOT_LINE, style=Qt.PenStyle.DashLine),
                    antialias=True,
                ),
            )
        self.plot.finish()


__all__ = [
    "GroupMetricsTableModel",
    "RunDetailPanel",
    "SERIES_COLORS",
    "ScorecardTableModel",
    "VERDICT_COLORS",
    "format_metric",
    "summarize_model_status",
]
