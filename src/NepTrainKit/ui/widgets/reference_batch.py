"""Review multiple independent reference datasets without running model predictions."""

import os
from pathlib import Path

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QApplication, QDialog, QFrame, QHBoxLayout, QHeaderView, QTableWidgetItem, QVBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    EditableComboBox,
    FluentIcon,
    PrimaryPushButton,
    PushButton,
    SubtitleLabel,
    TableWidget,
)

from NepTrainKit import palette

from NepTrainKit.core.validation.library import sha256_bytes
from NepTrainKit.core.validation.protocols import get_protocol, read_frames
from NepTrainKit.core.validation.protocols.response import suggest_response_settings
from NepTrainKit.core.validation.recognition import AUTO_EOS_GROUP, eos_scan_groups
from NepTrainKit.ui.messages import translate_runtime_message
from NepTrainKit.ui.threads import BackgroundTask


def reference_files_in_folder(directory, stopped):
    """Discover visible EXTXYZ sources without walking hidden subtrees."""
    found = []
    for root, dirs, files in os.walk(directory):
        if stopped():
            break
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if stopped():
                break
            if not name.startswith(".") and name.lower().endswith((".xyz", ".extxyz")):
                path = Path(root) / name
                if path.is_file():
                    found.append(path.resolve())
    return sorted(found)


def _inspect_sources(paths, stopped):
    files = set()
    for path in map(Path, paths):
        if stopped():
            return []
        if path.is_dir():
            files.update(reference_files_in_folder(path, stopped))
        else:
            files.add(path.resolve())
    return inspect_references(sorted(files), stopped)


def inspect_references(paths, stopped=lambda: False):
    from NepTrainKit.core.magnetic_response import structure_fingerprint

    result = []
    for source in paths:
        if stopped():
            break
        path = Path(source)
        row = dict(path=str(path), name=path.parent.name + " / " + path.stem, protocol="response", provenance={})
        try:
            data = path.read_bytes()
            frames = read_frames(data)
            settings = suggest_response_settings(frames)
            protocol = get_protocol("response", analysis=settings)
            inferred_groups = eos_scan_groups(frames)
            # A real volume scan may use the dedicated EOS fit. Other scans keep their own axis.
            eos = get_protocol("eos")
            if inferred_groups or (
                settings["mode"] == "scan"
                and settings["x_field"] == "volume_ratio"
                and not settings["second_axis"]
                and not any(i.level == "error" for i in eos.check(frames))
            ):
                protocol = eos
            if protocol.kind == "eos" and inferred_groups:
                row.update(group_field=AUTO_EOS_GROUP, group_names=list(inferred_groups))
                issues = [issue for indices in inferred_groups.values()
                          for issue in protocol.check([frames[i] for i in indices])]
            else:
                issues = protocol.check(frames)
            row.update(
                expected_hash=sha256_bytes(data),
                protocol=protocol.kind,
                analysis=settings if protocol.kind == "response" else None,
                frames=len(frames),
            )
            errors = [i.message for i in issues if i.level == "error"]
            row["error"] = "\n".join(errors)
            if not errors:
                row["summary"] = (dict(frames=len(frames), unit="meV/atom", groups=len(inferred_groups))
                                  if protocol.kind == "eos" and inferred_groups else protocol.summarize_reference(frames))
            fingerprints, geometries = [], []
            for frame in frames:
                if stopped():
                    return result
                fingerprints.append(structure_fingerprint(frame))
                geometry = frame.copy()
                for key in ("spin", "spins", "initial_magmoms", "magmom", "magmoms"):
                    geometry.arrays.pop(key, None)
                geometries.append(structure_fingerprint(geometry))
            row["_inputs"], row["_geometries"] = fingerprints, geometries
        except (OSError, ValueError, TypeError, KeyError) as error:
            row["error"] = str(error)
        result.append(row)
    for row in result:
        overlaps = []
        for other in result:
            if other is row:
                continue
            inputs, geometries = set(other.get("_inputs", [])), set(other.get("_geometries", []))
            exact = sum(value in inputs for value in row.get("_inputs", []))
            geometry = sum(value in geometries for value in row.get("_geometries", []))
            if exact or geometry:
                overlaps.append(
                    dict(
                        dataset=other["name"],
                        dataset_sha256=other.get("expected_hash"),
                        exact_inputs=exact,
                        geometries=geometry,
                    )
                )
        row["provenance"]["batch_overlap"] = dict(
            method="ordered atoms; geometry/spins rounded to 12 decimals", datasets=overlaps
        )
    for row in result:
        row.pop("_inputs", None)
        row.pop("_geometries", None)
    return result


class ReferenceBatchDialog(QDialog):
    def __init__(self, parent, service, paths, *, suite_name="", group_by_directory=False):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Import reference datasets"))
        self.setObjectName("referenceBatchDialog")
        self.setStyleSheet(
            f"#referenceBatchDialog {{ background: #F6F8FB; }}"
            f"QFrame#batchCard {{ background: white; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
            f"QFrame#batchFooter {{ background: white; border-top: 1px solid {palette.BORDER}; }}"
        )
        self.resize(1020, 640)
        self.service = service
        self.rows = []
        self.task = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        body = QVBoxLayout()
        body.setContentsMargins(16, 14, 16, 12)
        body.setSpacing(10)

        title = SubtitleLabel(self.tr("Import reference datasets"), self)
        title.setStyleSheet(f"font-size: 17px; font-weight: 650; color: {palette.TEXT_PRIMARY};")
        subtitle = CaptionLabel(
            self.tr("Each EXTXYZ file is inspected automatically to suggest its validation type; review or adjust any file before importing."),
            self,
        )
        subtitle.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 12px;")
        body.addWidget(title)
        body.addWidget(subtitle)

        top_card = QFrame(self)
        top_card.setObjectName("batchCard")
        top_row = QHBoxLayout(top_card)
        top_row.setContentsMargins(14, 10, 14, 10)
        top_row.setSpacing(10)
        suite_lbl = BodyLabel(self.tr("Target suite"), top_card)
        suite_lbl.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-weight: 600;")
        self.suite = EditableComboBox(top_card)
        self.suite.setMinimumWidth(260)
        self.suite.addItems([s["name"] for s in service.suites()])
        source = Path(paths[0]) if paths else None
        folder = source if source and source.is_dir() else source.parent if source else None
        default_suite = suite_name.strip() or (folder.name if folder else "") or self.tr("Default validation suite")
        self.suite.setText(default_suite)
        self.suite.setPlaceholderText(self.tr("Choose or name a validation suite"))
        self.directory_groups = CheckBox(self.tr("Use source folders as topics"), top_card)
        self.directory_groups.setChecked(group_by_directory)
        top_row.addWidget(suite_lbl)
        top_row.addWidget(self.suite, 1)
        top_row.addWidget(self.directory_groups)
        body.addWidget(top_card)

        table_card = QFrame(self)
        table_card.setObjectName("batchCard")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 10, 12, 10)
        table_layout.setSpacing(8)
        self.table = TableWidget(table_card)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            [
                self.tr("Import / file"),
                self.tr("Frames"),
                self.tr("Analysis"),
                self.tr("Groups"),
                self.tr("Status"),
            ]
        )
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(0, 400)
        self.table.setColumnWidth(1, 68)
        self.table.setColumnWidth(2, 148)
        self.table.setColumnWidth(3, 68)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setSelectionBehavior(TableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(TableWidget.EditTrigger.NoEditTriggers)
        table_layout.addWidget(self.table, 1)

        controls = QHBoxLayout()
        self.edit = PushButton(FluentIcon.EDIT, self.tr("Review selected dataset…"), table_card)
        self.edit.clicked.connect(self._edit)
        self.edit.setEnabled(False)
        controls.addWidget(self.edit)
        controls.addStretch()
        table_layout.addLayout(controls)
        body.addWidget(table_card, 1)
        root.addLayout(body, 1)

        footer = QFrame(self)
        footer.setObjectName("batchFooter")
        footer_row = QHBoxLayout(footer)
        footer_row.setContentsMargins(16, 10, 16, 10)
        footer_row.setSpacing(8)
        self.status = CaptionLabel(
            self.tr("Inspecting reference datasets in the background; no predictions are run."), footer
        )
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        self.cancel_button = PushButton(self.tr("Cancel"), footer)
        self.cancel_button.clicked.connect(self.reject)
        self.import_button = PrimaryPushButton(self.tr("Import"), footer)
        self.import_button.setMinimumWidth(96)
        self.import_button.clicked.connect(self.accept)
        footer_row.addWidget(self.status, 1)
        footer_row.addWidget(self.cancel_button)
        footer_row.addWidget(self.import_button)
        root.addWidget(footer)

        self.suite.textChanged.connect(self._validate)
        self.table.itemChanged.connect(self._validate)
        self._validate()
        task = BackgroundTask(QApplication.instance(), show_tip=False)
        self.task = task
        task.succeeded.connect(self._loaded)
        task.failed.connect(self.status.setText)
        task.finished.connect(self._finished)
        task.finished.connect(task.deleteLater)
        self.destroyed.connect(task.stop_work)
        task.start_work(_inspect_sources, paths, task.isInterruptionRequested)

    @Slot(object)
    def _loaded(self, rows):
        self.rows = rows
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            self._paint_row(i, row)
        self.table.blockSignals(False)
        self.status.setText(
            self.tr("Review detected validation types before importing. Invalid files are unchecked automatically.")
            if rows else self.tr("No supported files found in the selected folders.")
        )
        self.edit.setEnabled(bool(rows))

    def _paint_row(self, index, row):
        item = QTableWidgetItem(row["name"])
        item.setToolTip(row["path"])
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Unchecked if row.get("error") else Qt.CheckState.Checked)
        self.table.setItem(index, 0, item)
        recipe = row.get("analysis") or {}
        summary = row.get("summary") or {}
        modes = {
            key: self.tr(label)
            for key, label in [
                ("scan", "Reference scan"),
                ("difference", "State energy differences"),
                ("four_state", "Four-state response"),
                ("cross", "Cross response"),
                ("combination", "Signed state combination"),
                ("slices", "Accuracy by group"),
            ]
        }
        roles = {
            key: self.tr(label)
            for key, label in [
                ("unknown", "Ready"),
                ("training", "Training regression"),
                ("development", "Development validation"),
                ("validation", "Validation (user declared)"),
            ]
        }
        protocol_names = {
            "eos": self.tr("Equation of state"),
            "efv": self.tr("Energy / force / virial"),
            "diagnostic": self.tr("Reference-free diagnostic"),
        }
        for column, value in enumerate(
            (
                row.get("frames", "—"),
                modes.get(recipe.get("mode"), protocol_names.get(row["protocol"], row["protocol"])),
                len(row.get("group_names") or []) or summary.get("groups") or len(summary.get("series", [])) or 1,
                row.get("error") or roles.get(recipe.get("role", "unknown")),
            ),
            1,
        ):
            cell = QTableWidgetItem(translate_runtime_message(str(value)))
            overlaps = row.get("provenance", {}).get("batch_overlap", {}).get("datasets", [])
            cell.setToolTip(
                cell.text()
                + "\n"
                + self.tr("Overlap within this batch (same ordered inputs / geometry):")
                + "\n"
                + "\n".join(f"{o['dataset']}: {o['exact_inputs']} / {o['geometries']}" for o in overlaps)
            )
            if column == 4 and overlaps and not row.get("error"):
                cell.setText(cell.text() + " · " + self.tr("Overlap found"))
            self.table.setItem(index, column, cell)

    @Slot()
    def _finished(self):
        self.task = None
        self._validate()

    def _validate(self, *_):
        selected = [
            row for i, row in enumerate(self.rows) if self.table.item(i, 0).checkState() == Qt.CheckState.Checked
        ]
        ready = (
            self.task is None
            and bool(self.suite.text().strip())
            and bool(selected)
            and not any(row.get("error") for row in selected)
        )
        self.import_button.setEnabled(ready)

    def _edit(self):
        from .validation_dialogs import BenchmarkImportDialog

        index = self.table.currentRow()
        if not 0 <= index < len(self.rows):
            return
        row = self.rows[index]
        dialog = BenchmarkImportDialog(self, suites=self.service.suites(), suite_name=self.suite.text())
        dialog.protocol_combo.setCurrentIndex(dialog.protocol_combo.findData(row["protocol"]))
        dialog.load_file(row["path"])
        dialog.name_edit.setText(row["name"])
        if row.get("analysis"):
            dialog.analysis_editor.set_settings(row["analysis"])
        elif row["protocol"] == "eos":
            dialog.group_field_combo.setCurrentIndex(dialog.group_field_combo.findData(row.get("group_field") or ""))
            if row.get("group_names"):
                for i, group in enumerate(dialog.eos_groups):
                    if group["key"] not in row["group_names"]:
                        dialog.group_table.item(i, 0).setCheckState(Qt.CheckState.Unchecked)
        dialog.yesButton.setText(self.tr("Use these settings"))
        if dialog.exec():
            values = dialog.values()
            grouped = values["protocol"] == "eos" and bool(dialog.group_field_combo.currentData())
            row.update(
                name=values["name"],
                protocol=values["protocol"],
                provenance=values["provenance"],
                analysis=dialog.analysis_editor.settings() if values["protocol"] == "response" else None,
                expected_hash=sha256_bytes(dialog._loaded_bytes),
                summary=dialog.reference_summary,
                error="",
                group_field=dialog.group_field_combo.currentData() if grouped else None,
                group_names=[g["key"] for g in dialog.eos_groups if g["include"]] if grouped else None,
            )
            self._paint_row(index, row)
            self._validate()

    def import_into(self, *, allow_large=False):
        selected = [
            row for i, row in enumerate(self.rows) if self.table.item(i, 0).checkState() == Qt.CheckState.Checked
        ]
        return self.service.import_reference_batch(
            [dict(row, allow_large=allow_large) for row in selected],
            suite_name=self.suite.text(), group_by_directory=self.directory_groups.isChecked(),
        )

    def done(self, result):
        if self.task is not None:
            self.task.stop_work()
        super().done(result)
