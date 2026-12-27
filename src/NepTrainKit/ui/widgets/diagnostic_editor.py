"""Inline experiment setup for the existing validation workbench."""
import json
import math

from sqlalchemy.exc import SQLAlchemyError
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog, QWidget, QSizePolicy
from qfluentwidgets import BodyLabel, CaptionLabel, LineEdit, ComboBox, SpinBox, DoubleSpinBox, CheckBox, PushButton, PrimaryPushButton, TransparentToolButton, TransparentPushButton, FluentIcon, SubtitleLabel, ScrollArea

from NepTrainKit.ui.widgets.input import AdaptiveCompactDoubleSpinBox, AdaptiveCompactSpinBox
from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core.validation.protocols.diagnostic import DiagnosticSpec, KINDS, clean_seed, read_seed_structures
from NepTrainKit.ui.dialogs import run_native_file_dialog
from NepTrainKit.ui.messages import translate_runtime_message

PARAMETERS_OPTION = "diagnostic_editor_parameters"


class DiagnosticEditor(QFrame):
    prepared = Signal(str, object, bool)
    readinessChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("diagnosticEditor")
        self.setStyleSheet(f"#diagnosticEditor {{background:{palette.SURFACE}; border:1px solid {palette.BORDER}; border-radius:10px;}}")
        self._seeds = []
        self._restoring_parameters = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(14)
        heading = QHBoxLayout()
        close = TransparentToolButton(FluentIcon.RETURN, self)
        close.setToolTip(self.tr("Back to the workbench, keeping what you entered"))
        close.setAccessibleName(self.tr("Back to workbench"))
        close.clicked.connect(self.hide)
        heading.addWidget(close)
        heading.addWidget(SubtitleLabel(self.tr("New diagnostic plan"), self))
        heading.addStretch()
        heading.addWidget(CaptionLabel(self.tr("No DFT required · Start from an initial structure"), self))
        layout.addLayout(heading)

        self.body_scroll = ScrollArea(self)
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.body_scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget {background: transparent;}")
        body = QWidget(self)
        content = QVBoxLayout(body)
        content.setContentsMargins(0, 0, 10, 0)
        content.setSpacing(14)
        self.body_scroll.setWidget(body)
        layout.addWidget(self.body_scroll, 1)

        content.addWidget(BodyLabel(self.tr("1  Initial structure"), self))
        source = QGridLayout()
        source.setHorizontalSpacing(12)
        source.addWidget(CaptionLabel(self.tr("Plan name"), self), 0, 0)
        source.addWidget(CaptionLabel(self.tr("Choose a configuration as the scan starting point"), self), 0, 1)
        self.name = LineEdit(self)
        self.name.setAccessibleName(self.tr("Plan name"))
        self.name.setPlaceholderText(self.tr("For example: Fe lattice and magnetism"))
        self.name.setText(self.tr("Structural response diagnostic"))
        self.load_button = PushButton(FluentIcon.FOLDER, self.tr("Import structure…"), self)
        self.load_button.clicked.connect(self.load_file)
        self.seed_combo = ComboBox(self)
        self.seed_combo.setAccessibleName(self.tr("Initial configuration"))
        self.seed_combo.setMinimumWidth(180)
        self.seed_combo.currentIndexChanged.connect(self._seed_changed)
        source.addWidget(self.name, 1, 0)
        source.addWidget(self.seed_combo, 1, 1)
        source.addWidget(self.load_button, 1, 2)
        source.setColumnStretch(0, 2)
        source.setColumnStretch(1, 3)
        content.addLayout(source)
        self.seed_hint = CaptionLabel(self)
        self.seed_hint.setWordWrap(True)
        content.addWidget(self.seed_hint)
        parameters_heading = QHBoxLayout()
        parameters_heading.addWidget(BodyLabel(self.tr("2  Choose experiments and scan range"), self))
        parameters_heading.addStretch()
        self.reset_button = TransparentPushButton(FluentIcon.SYNC, self.tr("Reset defaults"), self)
        self.reset_button.setToolTip(self.tr("Restore the default experiment and parameters and clear the physics ticks; the plan name and imported structures are kept."))
        self.reset_button.clicked.connect(self.reset_parameters)
        parameters_heading.addWidget(self.reset_button)
        content.addLayout(parameters_heading)
        self.parameters_hint = CaptionLabel(self.tr("Parameters are remembered automatically; after changing the structure, re-check the target atoms and physics conditions."), self)
        self.parameters_hint.setWordWrap(True)
        content.addWidget(self.parameters_hint)

        self.rows = {}
        self.experiment_panels = {}
        self.experiment_cards = {}
        cards = QGridLayout()
        cards.setSpacing(12)
        defaults = (
            ("volume", -8, 8, .2, self.tr("Scale the cell uniformly to check energy and pressure response"), "%"),
            ("displacement", -.1, .1, .01, self.tr("Displace one atom to check local energy and force"), " Å"),
            ("spin_angle", -20, 20, 1., self.tr("Rotate one magnetic moment to check angular response and magnetic force"), "°"),
            ("spin_magnitude", .8, 1.2, .02, self.tr("Scale one magnetic moment to check longitudinal magnetic response"), self.tr("×")),
        )
        for i, (kind, low, high, step, description, unit) in enumerate(defaults):
            kind_label = self._kind_label(kind)
            card = QFrame(self)
            card.setObjectName("experimentChoice")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(14, 12, 14, 12)
            card_layout.setSpacing(9)
            enabled = CheckBox(kind_label, card)
            enabled.setChecked(not kind.startswith("spin"))
            card_layout.addWidget(enabled)
            caption = CaptionLabel(description, card)
            caption.setWordWrap(True)
            card_layout.addWidget(caption)
            panel = QWidget(card)
            params = QGridLayout(panel)
            params.setContentsMargins(0, 2, 0, 0)
            params.setHorizontalSpacing(8)
            lo, hi, h = [AdaptiveCompactDoubleSpinBox(self) for _ in range(3)]
            for box in (lo, hi, h):
                box.setDecimals(4)
                box.setRange(-1000, 1000)
                box.valueChanged.connect(self.update_preview)
            lo.setValue(low)
            hi.setValue(high)
            for box in (lo, hi):
                box.setSingleStep({"volume": 1., "displacement": .01, "spin_angle": 1., "spin_magnitude": .05}[kind])
            lo.setSuffix(unit)
            hi.setSuffix(unit)
            h.setRange(.0001, 100)
            h.setValue(step)
            h.setSingleStep(step / 10)
            count = AdaptiveCompactSpinBox(self)
            count.setRange(3, 101)
            count.setValue(17)
            count.valueChanged.connect(self.update_preview)
            for column, (label, widget) in enumerate(((self.tr("Start"), lo), (self.tr("End"), hi), (self.tr("Sample points"), count))):
                widget.setMinimumWidth(90)
                widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                widget.setAccessibleName(self.tr("{kind} {field}").format(kind=kind_label, field=label))
                params.addWidget(CaptionLabel(label, card), 0, column)
                params.addWidget(widget, 1, column)
                params.setColumnStretch(column, 1)
            h.setAccessibleName(self.tr("{kind} derivative step").format(kind=kind_label))
            card_layout.addWidget(panel)
            card_layout.addStretch()
            enabled.toggled.connect(self.update_preview)
            self.rows[kind] = enabled, lo, hi, count, h
            self.experiment_panels[kind] = panel
            self.experiment_cards[kind] = card
            cards.addWidget(card, i // 2, i % 2)
        cards.setColumnStretch(0, 1)
        cards.setColumnStretch(1, 1)
        content.addLayout(cards)

        self.target_panel = QWidget(self)
        axes = QHBoxLayout(self.target_panel)
        axes.setContentsMargins(0, 0, 0, 0)
        axes.addWidget(CaptionLabel(self.tr("Target atom (1-based)"), self))
        self.atom = SpinBox(self)
        self.atom.setRange(1, 1)
        self.atom.setAccessibleName(self.tr("Target atom index"))
        axes.addWidget(self.atom)
        self.direction_label = CaptionLabel(self.tr("Displacement / rotation axis"), self)
        axes.addWidget(self.direction_label)
        self.axis = ComboBox(self)
        self.axis.setAccessibleName(self.tr("Displacement direction or rotation axis"))
        for axis in ("X", "Y", "Z"):
            self.axis.addItem(axis)
        axes.addWidget(self.axis)
        self.atom_hint = CaptionLabel(self)
        axes.addWidget(self.atom_hint, 1)
        content.addWidget(self.target_panel)

        self.magnetic_panel = QWidget(self)
        magnetic = QVBoxLayout(self.magnetic_panel)
        magnetic.setContentsMargins(0, 0, 0, 0)
        self.variable = CheckBox(self.tr("Model supports continuously variable magnetic moment magnitudes"), self)
        self.variable_hint = CaptionLabel(self.tr("Confirm that the model supports this; when undeclared, the magnitude experiment is skipped at runtime."), self)
        self.variable_hint.setWordWrap(True)
        self.zero_field = CheckBox(self.tr("Zero external field and no time-reversal-breaking terms: check time reversal"), self)
        self.no_soc = CheckBox(self.tr("No SOC and no spin anisotropy: check global spin rotation"), self)
        for widget in (self.variable, self.variable_hint, self.zero_field, self.no_soc):
            magnetic.addWidget(widget)
        for box in (self.variable, self.zero_field, self.no_soc):
            box.toggled.connect(self.update_preview)
        content.addWidget(self.magnetic_panel)

        self.advanced_button = CheckBox(self.tr("Advanced settings · Derivative step and tolerances"), self)
        content.addWidget(self.advanced_button)
        self.advanced = QWidget(self)
        advanced = QGridLayout(self.advanced)
        advanced.setContentsMargins(0, 0, 0, 0)
        self.step_labels = {}
        for i, (kind, (_, lo, hi, count, h)) in enumerate(self.rows.items()):
            label = CaptionLabel(self.tr("{kind} derivative step").format(kind=self._kind_label(kind)), self)
            self.step_labels[kind] = label
            advanced.addWidget(label, i // 2, (i % 2) * 2)
            advanced.addWidget(h, i // 2, (i % 2) * 2 + 1)
        self.atol = DoubleSpinBox(self)
        self.atol.setDecimals(7)
        self.atol.setRange(.0000001, 10)
        self.atol.setValue(.000001)
        self.rtol = DoubleSpinBox(self)
        self.rtol.setDecimals(3)
        self.rtol.setRange(0, 1)
        self.rtol.setValue(.02)
        for column, (label, widget) in enumerate(((self.tr("Absolute tolerance (eV / x-axis unit)"), self.atol), (self.tr("Relative tolerance"), self.rtol))):
            widget.setAccessibleName(label)
            advanced.addWidget(CaptionLabel(label, self), 2, column * 2)
            advanced.addWidget(widget, 2, column * 2 + 1)
        content.addWidget(self.advanced)
        self.advanced.hide()
        self.advanced_button.toggled.connect(self.advanced.setVisible)
        content.addStretch(1)

        divider = QFrame(self)
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background: {palette.BORDER};")
        layout.addWidget(divider)
        bottom = QHBoxLayout()
        summary = QVBoxLayout()
        self.preview = CaptionLabel(self)
        self.preview.setWordWrap(True)
        summary.addWidget(self.preview)
        persistence_hint = CaptionLabel(self.tr("Creates and saves the structure, parameters, and run results; temporary trial plans are cleared on restart."), self)
        persistence_hint.setWordWrap(True)
        summary.addWidget(persistence_hint)
        bottom.addLayout(summary, 1)
        self.temporary_button = PushButton(self.tr("Temporary trial only"), self)
        self.temporary_button.setToolTip(self.tr("Valid for this session only; the plan and its results are cleared on restart. You can still save it from the menu above."))
        self.temporary_button.setEnabled(False)
        self.temporary_button.clicked.connect(lambda: self.prepare(temporary=True))
        bottom.addWidget(self.temporary_button)
        self.use_button = PrimaryPushButton(FluentIcon.SAVE, self.tr("Create and save"), self)
        self.use_button.setEnabled(False)
        self.use_button.clicked.connect(lambda: self.prepare())
        bottom.addWidget(self.use_button)
        layout.addLayout(bottom)
        for widget in (self.atom, self.atol, self.rtol):
            widget.valueChanged.connect(self.update_preview)
        self.axis.currentIndexChanged.connect(self.update_preview)
        self.name.textChanged.connect(self.update_preview)
        tab_order = [close, self.name, self.seed_combo, self.load_button, self.reset_button]
        for enabled, lo, hi, count, _h in self.rows.values():
            tab_order.extend((enabled, lo, hi, count))
        tab_order.extend((self.atom, self.axis, self.variable, self.zero_field, self.no_soc, self.advanced_button))
        tab_order.extend(row[4] for row in self.rows.values())
        tab_order.extend((self.atol, self.rtol, self.temporary_button, self.use_button))
        for before, after in zip(tab_order, tab_order[1:]):
            QWidget.setTabOrder(before, after)
        self._numeric_parameters = {"abs_tolerance": self.atol, "rel_tolerance": self.rtol}
        for kind, (_, lo, hi, count, h) in self.rows.items():
            self._numeric_parameters.update(zip(
                (f"{kind}.{key}" for key in ("low", "high", "points", "step")), (lo, hi, count, h)
            ))
        self._default_parameters = self._parameter_values()
        try:
            stored = json.loads(Config.get("validation", PARAMETERS_OPTION) or "{}")
        except (ValueError, TypeError):
            stored = {}
        self._apply_parameters(stored)
        for widget in self._numeric_parameters.values():
            widget.valueChanged.connect(self._remember_parameters)
        for enabled, *_ in self.rows.values():
            enabled.toggled.connect(self._remember_parameters)
        self.axis.currentIndexChanged.connect(self._remember_parameters)

    def _kind_label(self, kind: str) -> str:
        return {
            "volume": self.tr("Volume response"),
            "displacement": self.tr("Local displacement"),
            "spin_angle": self.tr("Local spin rotation"),
            "spin_magnitude": self.tr("Local spin magnitude"),
        }.get(kind, KINDS.get(kind, (kind, ""))[0])

    def _parameter_values(self):
        # Structure/model-specific declarations and atom indices are never preferences.
        return dict(values={key: widget.value() for key, widget in self._numeric_parameters.items()},
                    experiments={kind: row[0].isChecked() for kind, row in self.rows.items()},
                    axis=self.axis.currentIndex())

    def _apply_parameters(self, parameters):
        self._restoring_parameters = True
        try:
            if isinstance(parameters, dict):
                values = parameters.get("values", {})
                for key, widget in self._numeric_parameters.items():
                    value = values.get(key) if isinstance(values, dict) else None
                    if type(value) not in (int, float) or not math.isfinite(value):
                        continue
                    if type(widget.value()) is int and type(value) is not int:
                        continue
                    if widget.minimum() <= value <= widget.maximum():
                        widget.setValue(value)
                enabled = parameters.get("experiments", {})
                for kind, row in self.rows.items():
                    value = enabled.get(kind) if isinstance(enabled, dict) else None
                    if type(value) is bool:
                        row[0].setChecked(value)
                axis = parameters.get("axis")
                if type(axis) is int and 0 <= axis < self.axis.count():
                    self.axis.setCurrentIndex(axis)
        finally:
            self._restoring_parameters = False
        self.update_preview()

    def _remember_parameters(self, *_args):
        if not self._restoring_parameters:
            try:
                Config.set("validation", PARAMETERS_OPTION, json.dumps(self._parameter_values()))
                self.parameters_hint.setText(self.tr("Parameters are remembered automatically; after changing the structure, re-check the target atoms and physics conditions."))
            except (SQLAlchemyError, OSError):
                self.parameters_hint.setText(self.tr("Saving the remembered parameters failed. What you entered still works, but it may not survive a restart."))

    def reset_parameters(self):
        self._apply_parameters(self._default_parameters)
        self.advanced_button.setChecked(False)
        self._seed_changed()
        self._remember_parameters()

    def _seed_changed(self, *_args):
        self.atom.setValue(1)
        for box in (self.variable, self.zero_field, self.no_soc):
            box.setChecked(False)
        self.update_preview()

    def load_experiments(self, name, experiments):
        """Edit a copy of compatible selected experiments, never mutate a saved plan."""
        from dataclasses import asdict
        from NepTrainKit.core.validation.protocols.diagnostic import encode_experiment
        seed, spec = experiments[0]
        shared = lambda item: {k: v for k, v in asdict(item).items() if k not in ("kind", "low", "high", "points", "derivative_step")}
        snapshot = encode_experiment(seed, spec)
        if len({item.kind for _, item in experiments}) != len(experiments) or any(
            shared(item) != shared(spec) or encode_experiment(atoms, spec) != snapshot
            for atoms, item in experiments
        ):
            raise ValueError("Selected experiments have different initial structures or shared conditions; focus one experiment before editing a copy.")
        self.set_seeds([seed])
        base_name = name.removesuffix(self.tr("{name} · Temporary").format(name="")).removesuffix(" · Temporary")
        self.name.setText(self.tr("{name} (copy)").format(name=base_name))
        self.atom.setValue(spec.atom + 1)
        self.axis.setCurrentIndex(max(range(3), key=lambda i: abs(spec.axis[i])))
        axis = tuple(float(i == self.axis.currentIndex()) for i in range(3))
        if tuple(spec.axis) != axis:
            raise ValueError("This experiment uses a custom direction; the editor currently supports +X, +Y, and +Z directions only.")
        self.atol.setValue(spec.abs_tolerance)
        self.rtol.setValue(spec.rel_tolerance)
        self.variable.setChecked(spec.variable_moments)
        self.zero_field.setChecked(spec.zero_field)
        self.no_soc.setChecked(spec.no_soc)
        selected = {item.kind: item for _, item in experiments}
        for kind, (enabled, lo, hi, count, h) in self.rows.items():
            enabled.setChecked(kind in selected)
            if kind in selected:
                item = selected[kind]
                lo.setValue(item.low)
                hi.setValue(item.high)
                count.setValue(item.points)
                h.setValue(item.derivative_step)
        self.update_preview()

    def load_file(self):
        path, _ = run_native_file_dialog(
            QFileDialog.getOpenFileName,
            self,
            self.tr("Select initial structure"),
            "",
            self.tr("Structure files (*.xyz *.extxyz *.vasp *.cif POSCAR CONTCAR);;All files (*)"),
        )
        if not path:
            return
        # A failed replacement cannot leave a stale preview available for submission.
        self.set_seeds([])
        try:
            self.set_seeds(read_seed_structures(path))
        except Exception as exc:
            self.preview.setText(
                self.tr("Failed to read structure: {error}").format(error=translate_runtime_message(exc))
            )

    def set_seeds(self, seeds):
        self._seeds = [clean_seed(seed) for seed in seeds]
        self.seed_combo.blockSignals(True)
        self.seed_combo.clear()
        for index, seed in enumerate(self._seeds):
            self.seed_combo.addItem(
                self.tr("{index} · {formula} · {count} atoms").format(
                    index=index + 1, formula=seed.get_chemical_formula(), count=len(seed)
                )
            )
        self.seed_combo.blockSignals(False)
        self._seed_changed()

    def experiments(self):
        if not self.name.text().strip() or not self._seeds:
            raise ValueError("Enter a plan name and choose an initial structure.")
        seed = self._seeds[self.seed_combo.currentIndex()]
        axis = tuple(float(i == self.axis.currentIndex()) for i in range(3))
        experiments = []
        for kind, (enabled, lo, hi, count, h) in self.rows.items():
            if not enabled.isChecked():
                continue
            spec = DiagnosticSpec(kind=kind, low=lo.value(), high=hi.value(), points=count.value(),
                derivative_step=h.value(), atom=self.atom.value()-1, axis=axis,
                abs_tolerance=self.atol.value(), rel_tolerance=self.rtol.value(),
                zero_field=self.zero_field.isChecked(), no_soc=self.no_soc.isChecked(),
                variable_moments=self.variable.isChecked())
            spec.validate(seed)
            experiments.append((seed.copy(), spec))
        if not experiments:
            raise ValueError("Select at least one experiment.")
        return experiments

    def update_preview(self, *_args):
        if not hasattr(self, "use_button"):
            return
        selected = {kind for kind, row in self.rows.items() if row[0].isChecked()}
        for kind, panel in self.experiment_panels.items():
            active = kind in selected
            panel.setVisible(active)
            self.rows[kind][4].setVisible(active)
            self.step_labels[kind].setVisible(active)
            border = palette.ACCENT if active else palette.BORDER
            self.experiment_cards[kind].setStyleSheet(
                f"#experimentChoice {{background: {palette.SURFACE}; border: 1px solid {border}; border-radius: 8px;}}")
        self.target_panel.setVisible(bool(selected - {"volume"}))
        direction = bool(selected & {"displacement", "spin_angle"})
        self.axis.setVisible(direction)
        self.direction_label.setVisible(direction)
        magnetic = bool(selected & {"spin_angle", "spin_magnitude"})
        self.magnetic_panel.setVisible(magnetic)
        self.variable.setVisible("spin_magnitude" in selected)
        self.variable_hint.setVisible("spin_magnitude" in selected and not self.variable.isChecked())
        self.no_soc.setEnabled(self.zero_field.isChecked())
        if self._seeds:
            from NepTrainKit.core.magnetism import existing_moment_vectors
            seed = self._seeds[self.seed_combo.currentIndex()]
            self.atom.setMaximum(max(1, len(seed)))
            moments = existing_moment_vectors(seed, lift_scalar=False)
            moment_note = (
                self.tr("vector magnetic moments present; magnetic experiments available")
                if moments is not None
                else self.tr("no vector magnetic moments; magnetic experiments require spin or magnetic moment data")
            )
            self.seed_hint.setText(self.tr("Loaded {count} structures · {moments} · existing energy and force labels are not used").format(count=len(self._seeds), moments=moment_note))
            index = self.atom.value() - 1
            if len(seed):
                atom_text = seed[index].symbol
                if moments is not None:
                    atom_text = self.tr("{symbol} · moment ({mx:.2f}, {my:.2f}, {mz:.2f})").format(
                        symbol=atom_text, mx=moments[index][0], my=moments[index][1], mz=moments[index][2]
                    )
                self.atom_hint.setText(atom_text)
            else:
                self.atom_hint.setText(self.tr("Empty structure"))
        else:
            self.seed_hint.setText(self.tr("Use the structures brought in from show_nep, or import XYZ / POSCAR / CIF; energy and force labels are not required."))
            self.atom_hint.clear()
        try:
            experiments = self.experiments()
            count = sum(len(spec.coordinates()) for _, spec in experiments)
            note = self.tr(
                "{experiments} experiments · {count} scan structures (including initial state) · finite-difference and symmetry checks run at evaluation time"
            ).format(experiments=len(experiments), count=count)
            if any(spec.kind == "spin_magnitude" and not spec.variable_moments for _, spec in experiments):
                note = self.tr(
                    "{note}; magnitude experiment applicability is undeclared and will be skipped at runtime"
                ).format(note=note)
            self.preview.setText(note)
            self.use_button.setEnabled(True)
            self.temporary_button.setEnabled(True)
        except ValueError as exc:
            self.preview.setText(translate_runtime_message(exc))
            self.use_button.setEnabled(False)
            self.temporary_button.setEnabled(False)

        self.readinessChanged.emit()

    def prepare(self, *, temporary=False):
        try:
            self.prepared.emit(self.name.text().strip(), self.experiments(), temporary)
        except ValueError as exc:
            self.preview.setText(translate_runtime_message(exc))
