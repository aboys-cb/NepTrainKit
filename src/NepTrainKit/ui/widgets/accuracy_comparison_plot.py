"""Per-frame regression changes against one explicitly chosen baseline."""
from functools import partial
from html import escape

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QFrame, QHBoxLayout, QTableWidgetItem, QVBoxLayout, QWidget
from qfluentwidgets import BodyLabel, CaptionLabel, ComboBox, FlowLayout, FluentIcon, PushButton, SegmentedWidget, TogglePushButton, TransparentToolButton

from NepTrainKit import palette
from NepTrainKit.core.validation.accuracy import compare_frame_errors
from NepTrainKit.ui.widgets.eos_plot import energy_curve_canvas
from NepTrainKit.ui.widgets.validation_values import TABLE_ICON, values_dialog, values_table


QUANTITIES = (("force", "Force", "meV/Å"), ("energy", "Energy", "meV/atom"),
              ("virial", "Virial", "meV/atom"), ("mforce", "Magnetic force", "meV/μB"))


def accuracy_controls(panel):
    tools = QWidget(panel)
    layout = FlowLayout(tools, needAni=False)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setHorizontalSpacing(8)
    layout.setVerticalSpacing(3)
    panel.accuracy_quantity = "force"
    panel.accuracy_picker = SegmentedWidget(tools)

    def choose(key):
        panel.accuracy_quantity = key
        panel._redraw()

    for key, title, _ in QUANTITIES:
        panel.accuracy_picker.addItem(key, panel.tr(title), lambda checked=False, q=key: choose(q))
    layout.addWidget(panel.accuracy_picker)
    panel.accuracy_compare = TogglePushButton(panel.tr("Error comparison"), tools)
    panel.accuracy_compare.setToolTip(panel.tr("Compare baseline and model frame errors. Points below the diagonal improve."))
    panel.accuracy_compare.toggled.connect(lambda *_: panel._redraw())
    layout.addWidget(panel.accuracy_compare)
    panel.accuracy_filter = ComboBox(tools)
    panel.accuracy_filter.setAccessibleName(panel.tr("Configuration group"))
    panel.accuracy_filter.setMinimumWidth(130)
    panel.accuracy_filter.setMaximumWidth(180)
    panel.accuracy_filter.currentIndexChanged.connect(lambda *_: panel._redraw())
    layout.addWidget(panel.accuracy_filter)
    tools.hide()
    return tools


def _frame_text(panel, point, unit):
    text = panel.tr("Frame {frame} (zero based)").format(frame=point["frame"])
    text += f" · {panel.tr('Error')} {point['error']:.4g} {unit}"
    if point["baseline"] is not None:
        text += f" · {panel.tr('Baseline')} {point['baseline']:.4g}"
    return text


def _pin_frame(panel, readout, points, unit, curve, index):
    point = points[index]
    readout.setText(_frame_text(panel, point, unit) + (f" · Δ {point['delta']:+.4g} {unit}" if point["baseline"] is not None else ""))
    readout.show()


def _show_frames(
    panel,
    name,
    points,
    groups,
    unit,
    statistics=None,
    *,
    set_id=None,
    on_inspect=None,
    on_send_to_make_dataset=None,
):
    dialog, layout = values_dialog(panel, name + " · " + panel.tr("Frame errors"))
    layout.addWidget(BodyLabel(panel.tr("Largest deterioration first") if any(p["baseline"] is not None for p in points)
                               else panel.tr("Largest error first"), dialog))
    table = values_table(dialog)
    table.setSelectionBehavior(table.SelectionBehavior.SelectRows)
    table.setSelectionMode(table.SelectionMode.ExtendedSelection)
    headers = [panel.tr("Frame (zero based)"), panel.tr("Rank"), panel.tr("Error") + f" ({unit})",
               panel.tr("Baseline") + f" ({unit})", "Δ " + f"({unit})"] + list(groups)
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    ordered = sorted(points, key=lambda p: (-p["delta"], p["frame"]))
    table.setRowCount(len(ordered))
    for row, point in enumerate(ordered):
        values = [point["frame"], point["rank"], point["error"], point["baseline"],
                  point["delta"] if point["baseline"] is not None else None]
        values += [labels[point["frame"]] for labels in groups.values()]
        for column, value in enumerate(values):
            cell = QTableWidgetItem()
            cell.setData(Qt.ItemDataRole.DisplayRole, "—" if value is None else value)
            cell.setToolTip(str(value) if value is not None else "—")
            table.setItem(row, column, cell)
    table.resizeColumnsToContents()
    table.horizontalHeader().setStretchLastSection(True)
    table.horizontalHeader().setSortIndicator(4 if any(p["baseline"] is not None for p in points) else 2,
                                             Qt.SortOrder.DescendingOrder)
    table.setSortingEnabled(True)
    layout.addWidget(table)

    def _selected_frame_indices() -> list[int]:
        selected_rows = sorted(idx.row() for idx in table.selectionModel().selectedRows())
        target_rows = selected_rows if selected_rows else list(range(min(20, table.rowCount())))
        indices = []
        for row_idx in target_rows:
            item = table.item(row_idx, 0)
            if item is None:
                continue
            raw = item.data(Qt.ItemDataRole.DisplayRole)
            try:
                frame_idx = int(raw)
            except (TypeError, ValueError):
                continue
            if frame_idx not in indices:
                indices.append(frame_idx)
        return indices

    has_handoff = bool(set_id is not None or on_inspect is not None or on_send_to_make_dataset is not None)
    if has_handoff:
        hint = CaptionLabel(
            panel.tr("Select rows to target specific frames, or click directly to use the top worst frames."),
            dialog,
        )
        hint.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        layout.addWidget(hint)

    actions_row = QHBoxLayout()
    actions_row.setSpacing(8)
    statistics_button = None
    if statistics is not None:
        statistics_button = PushButton(panel.tr("Dataset statistics and export"), dialog, icon=TABLE_ICON)
        statistics_button.clicked.connect(lambda checked=False: statistics())
    if has_handoff:
        inspect_cb = on_inspect or (lambda indices: panel.inspectFramesRequested.emit(set_id, indices))
        send_cb = on_send_to_make_dataset or (
            lambda indices: panel.sendFramesToMakeDatasetRequested.emit(set_id, indices)
        )
        inspect_button = PushButton(FluentIcon.VIEW, panel.tr("Inspect in Dataset Display"), dialog)
        inspect_button.setObjectName("inspectFramesButton")
        inspect_button.setEnabled(bool(ordered))
        inspect_button.clicked.connect(
            lambda checked=False: (inspect_cb(_selected_frame_indices()), dialog.accept())
        )
        send_button = PushButton(
            QIcon(":/images/src/images/make.svg"), panel.tr("Send to Make Dataset"), dialog
        )
        send_button.setObjectName("sendFramesToMakeDatasetButton")
        send_button.setEnabled(bool(ordered))
        send_button.clicked.connect(
            lambda checked=False: (send_cb(_selected_frame_indices()), dialog.accept())
        )
        actions_row.addWidget(inspect_button)
        actions_row.addWidget(send_button)
    actions_row.addStretch(1)
    if statistics_button is not None:
        actions_row.addWidget(statistics_button)
    if has_handoff or statistics_button is not None:
        layout.addLayout(actions_row)
    bounds = dialog.screen().availableGeometry()
    dialog.resize(min(1000, bounds.width() - 32), min(600, bounds.height() - 64))
    dialog.exec()


def draw_accuracy_cards(panel, benchmark, entries):
    from NepTrainKit.ui.widgets.reference_response_plot import _show_values

    panel.legend_panel.hide()
    panel.title_label.hide()
    panel.info_label.hide()
    panel.accuracy_tools.show()
    groups = next((d.get("frame_groups", {}) for _, _, _, d in entries if d.get("frame_groups")),
                  benchmark["summary"].get("frame_groups", {}))
    options = [(panel.tr("All configurations"), None)]
    for field, labels in groups.items():
        for label in sorted(set(labels), key=lambda v: (v is None, v or "")):
            options.append((f"{field} · {label or panel.tr('Unassigned')}", (field, label)))
    combo = panel.accuracy_filter
    previous = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    for title, key in options:
        combo.addItem(title, userData=key)
    combo.setCurrentIndex(next((i for i, (_, key) in enumerate(options) if key == previous), 0))
    combo.blockSignals(False)
    combo.setVisible(len(options) > 1)
    selection = combo.currentData()
    selected = [i for i, label in enumerate(groups[selection[0]]) if label == selection[1]] if selection else None
    ready = {key: details for key, _, run, details in entries if run and run["status"] == "succeeded" and details}
    available = {q for details in ready.values() for q, values in details.get("frame_errors", {}).items()
                 if any(v is not None for v in values)}
    if panel.accuracy_quantity not in available and available:
        panel.accuracy_quantity = next(key for key, _, _ in QUANTITIES if key in available)
    for key, _, _ in QUANTITIES:
        panel.accuracy_picker.items[key].setEnabled(key in available)
    panel.accuracy_picker.setCurrentItem(panel.accuracy_quantity)
    quantity, quantity_title, unit = next(q for q in QUANTITIES if q[0] == panel.accuracy_quantity)
    baseline = ready.get(panel.baseline_id, {}).get("frame_errors", {}).get(quantity)
    if baseline is not None and not any(v is not None for v in baseline):
        baseline = None
    baseline_name = next((name for key, name, _, _ in entries if key == panel.baseline_id), "")
    targets = [e for e in entries if e[0] not in panel._hidden_series and e[0] != panel.baseline_id]
    if not targets:
        targets = [e for e in entries if e[0] not in panel._hidden_series]
    can_compare = baseline is not None and any(key != panel.baseline_id for key, *_ in targets)
    panel.accuracy_compare.setEnabled(can_compare)
    if not can_compare:
        panel.accuracy_compare.blockSignals(True)
        panel.accuracy_compare.setChecked(False)
        panel.accuracy_compare.blockSignals(False)
    compare = panel.accuracy_compare.isChecked()
    all_values = []
    for key, name, run, details in targets:
        card = QFrame(panel.grid_container)
        card.setObjectName("accuracyComparisonCard")
        color = panel._series_pen(key).color().name()
        card.setStyleSheet(f"#accuracyComparisonCard {{background:{palette.SURFACE};border:1px solid {palette.BORDER};border-radius:10px;}}")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 8, 6)
        layout.setSpacing(4)
        heading = QHBoxLayout()
        title = BodyLabel(card)
        title.setTextFormat(Qt.TextFormat.RichText)
        title.setText(f'<span style="color:{color}">●</span> <b>{escape(name)}</b>')
        title.setMinimumWidth(0)
        heading.addWidget(title, 1)
        reset = TransparentToolButton(FluentIcon.SYNC, card)
        reset.setToolTip(panel.tr("Reset view"))
        reset.setAccessibleName(reset.toolTip())
        heading.addWidget(reset)
        inspect_btn = TransparentToolButton(FluentIcon.VIEW, card)
        inspect_btn.setObjectName("inspectAccuracyFramesButton")
        inspect_btn.setToolTip(panel.tr("Inspect worst frames in Dataset Display"))
        inspect_btn.setAccessibleName(inspect_btn.toolTip())
        heading.addWidget(inspect_btn)
        send_btn = TransparentToolButton(QIcon(":/images/src/images/make.svg"), card)
        send_btn.setObjectName("sendAccuracyFramesButton")
        send_btn.setToolTip(panel.tr("Send worst frames to Make Dataset"))
        send_btn.setAccessibleName(send_btn.toolTip())
        heading.addWidget(send_btn)
        data = TransparentToolButton(TABLE_ICON, card)
        data.setToolTip(panel.tr("Frame errors"))
        data.setAccessibleName(data.toolTip())
        heading.addWidget(data)
        layout.addLayout(heading)
        errors = ready.get(key, {}).get("frame_errors", {}).get(quantity, [])
        paired = baseline is not None and key != panel.baseline_id
        points = compare_frame_errors(errors, baseline if paired else None, selected) if errors else []
        description = CaptionLabel(card)
        description.setWordWrap(True)
        if paired:
            improved = sum(p["delta"] < -1e-9 for p in points)
            worse = sum(p["delta"] > 1e-9 for p in points)
            description.setText(f"{panel.tr('Baseline')} · {baseline_name}  |  " + panel.tr("{count} paired frames").format(count=len(points)))
            stats = CaptionLabel(card)
            stats.setTextFormat(Qt.TextFormat.RichText)
            stats.setText(f'<span style="color:#16875b">↓ {panel.tr("Improved")} {improved} ({improved / max(1, len(points)):.0%})</span>　'
                          f'<span style="color:#c03936">↑ {panel.tr("Worse")} {worse} ({worse / max(1, len(points)):.0%})</span>　'
                          + panel.tr("Unchanged {count}").format(count=len(points) - improved - worse))
            layout.addWidget(stats)
        else:
            description.setText(panel.tr("Absolute frame errors · {count} frames").format(count=len(points)))
            description.setToolTip(panel.tr("Choose and evaluate a baseline model to compare frame errors."))
        roles = {"training": "Training regression", "development": "Development validation",
                 "validation": "Validation (user declared)", "unknown": "Not declared"}
        description.setText(description.text() + " · " + panel.tr(roles[benchmark["summary"]["analysis"]["role"]]))
        layout.addWidget(description)
        xlabel = panel.tr("Rank · baseline error descending") if paired else panel.tr("Rank · model error descending")
        metric = panel.tr("Absolute energy error") if quantity == "energy" else panel.tr("Frame RMS")
        ylabel = (panel.tr("{metric} change").format(metric=metric) if paired else metric) + f" ({unit})"
        if compare:
            xlabel = panel.tr("Baseline frame error") + f" ({unit})"
            ylabel = panel.tr("Model frame error") + f" ({unit})"
        plot, readout = energy_curve_canvas(panel, card, layout, reset, xlabel, ylabel,
                                            panel.tr("Baseline error {:.6g}") if compare else panel.tr("Rank {}"), unit, paired and not compare)
        plot.comparison_points = points
        if points:
            drawn = sorted(points, key=lambda p: (p["baseline"], p["frame"])) if compare else points
            x = [p["baseline"] if compare else p["rank"] for p in drawn]
            y = [p["error"] if compare else p["delta"] for p in drawn]
            curve = plot.plot(x, y, pen=None,
                              symbol="o", symbolSize=7, symbolBrush=color, symbolPen=color, name=escape(name))
            curve.point_ids = [p["frame"] for p in drawn]
            curve.point_index = {key: i for i, key in enumerate(curve.point_ids)}
            curve.point_labels = [_frame_text(panel, p, unit) for p in drawn]
            panel._register_curve(key, curve)
            plot.category_labels = {p["rank"]: _frame_text(panel, p, unit) for p in points}
            if readout is not None:
                curve.read_point = partial(_pin_frame, panel, readout, drawn, unit)
            all_values.extend(x + y if compare else y)
            plot.finish()
        else:
            plot.hide()
            if hasattr(plot, "residual_placeholder"):
                plot.residual_placeholder.hide()
            empty = BodyLabel(panel.tr("No valid frame errors. Double-click the item to evaluate it."), card)
            empty.setWordWrap(True)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(empty, 1)
        worst_indices = [
            p["frame"] for p in sorted(points, key=lambda p: (-p["delta"], p["frame"]))[:20]
        ]
        inspect_btn.setEnabled(bool(worst_indices))
        inspect_btn.clicked.connect(
            lambda checked=False, sid=benchmark["id"], idxs=worst_indices:
            panel.inspectFramesRequested.emit(sid, idxs)
        )
        send_btn.setEnabled(bool(worst_indices))
        send_btn.clicked.connect(
            lambda checked=False, sid=benchmark["id"], idxs=worst_indices:
            panel.sendFramesToMakeDatasetRequested.emit(sid, idxs)
        )
        data.setEnabled(bool(points))
        statistics = partial(_show_values, panel, benchmark["summary"],
                             list(range(len(benchmark["summary"]["rows"]))), entries)
        data.clicked.connect(
            lambda checked=False, n=name + " · " + panel.tr(quantity_title), p=points, sid=benchmark["id"]:
            _show_frames(panel, n, p, groups, unit, statistics, set_id=sid)
        )
        panel.eos_cards.append(card)
        panel.eos_plots.append(plot)
    # Same limits across cards are essential for comparing the size of a regression.
    if all_values:
        lo, hi = (0., max(all_values)) if compare else (min(0., min(all_values)), max(0., max(all_values)))
        if lo == hi:
            lo, hi = (0., 1.) if compare else (lo - 1, hi + 1)
        for plot in panel.eos_plots:
            if compare:
                plot.plot([0., hi], [0., hi], pen=panel._series_pen(None), auxiliary=True)
            plot.comparison_y_range = (lo, hi)
            plot.fit()
