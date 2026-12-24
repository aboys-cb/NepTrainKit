#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dataset filtering, sampling, metadata editing, and processing dialogs."""

from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QEvent, QUrl
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    CheckBox,
    ComboBox,
    DoubleSpinBox,
    EditableComboBox,
    FluentIcon,
    Flyout,
    HyperlinkLabel,
    InfoBarIcon,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    PrimaryPushButton,
    SimpleCardWidget,
    SpinBox,
    StrongBodyLabel,
    ToolTipFilter,
    ToolTipPosition,
    TransparentToolButton,
)

from NepTrainKit.core import MessageManager
from NepTrainKit.ui.dialogs import call_path_dialog
from ..button import TagGroup, TagPushButton


class SparseMessageBox(MessageBoxBase):
    """Dialog for configuring sparsity-related parameters."""

    def __init__(self, parent=None, tip=""):
        super().__init__(parent)
        self.titleLabel = StrongBodyLabel(tip, self)
        self.titleLabel.setWordWrap(True)
        self._frame = SimpleCardWidget(self)
        self._frame.setBorderRadius(8)
        self.frame_layout = QGridLayout(self._frame)
        self.frame_layout.setContentsMargins(14, 12, 14, 12)
        self.frame_layout.setHorizontalSpacing(16)
        self.frame_layout.setVerticalSpacing(10)
        self.frame_layout.setColumnMinimumWidth(0, 140)
        self.frame_layout.setColumnStretch(1, 1)
        self.intSpinBox = SpinBox(self)

        self.intSpinBox.setMaximum(9999999)
        self.intSpinBox.setMinimum(0)
        self.doubleSpinBox = DoubleSpinBox(self)
        self.doubleSpinBox.setDecimals(5)
        self.doubleSpinBox.setMinimum(0)
        self.doubleSpinBox.setMaximum(10)

        self.strategyCombo = ComboBox(self)
        self.strategyCombo.addItem(self.tr("Global FPS (compatible)"), userData="global")
        self.strategyCombo.addItem(
            self.tr("Element-set balanced FPS"),
            userData="element_set",
        )
        self.strategyCombo.addItem(
            self.tr("Structure and local-environment coverage"),
            userData="physics",
        )
        self.strategyHint = CaptionLabel("", self)
        self.strategyHint.setWordWrap(True)
        self.strategyLabel = CaptionLabel(self.tr("Selection strategy"), self)
        self.frame_layout.addWidget(self.strategyLabel, 0, 0, 1, 1)
        self.frame_layout.addWidget(self.strategyCombo, 0, 1, 1, 2)
        self.frame_layout.addWidget(self.strategyHint, 1, 1, 1, 2)

        self.modeCombo = ComboBox(self)
        self.modeCombo.addItem(self.tr("Fixed count (FPS)"), userData="count")
        self.modeCombo.addItem(self.tr("Coverage R^2 stop (FPS)"), userData="r2")
        self.modeLabel = CaptionLabel(self.tr("Sampling mode"), self)
        self.frame_layout.addWidget(self.modeLabel, 2, 0, 1, 1)
        self.frame_layout.addWidget(self.modeCombo, 2, 1, 1, 2)

        self.physicsCountModeCombo = ComboBox(self)
        self.physicsCountModeCombo.addItem(
            self.tr("User-defined total limit"),
            userData="limit",
        )
        self.physicsCountModeCombo.addItem(
            self.tr("Automatic local-environment coverage"),
            userData="automatic",
        )
        self.physicsCountModeLabel = CaptionLabel(
            self.tr("Sampling count"),
            self,
        )
        # Keep conditional controls in separate rows: hidden widgets sharing a
        # grid cell can suppress the spacing around the visible control.
        self.frame_layout.addWidget(self.physicsCountModeLabel, 3, 0, 1, 1)
        self.frame_layout.addWidget(self.physicsCountModeCombo, 3, 1, 1, 2)

        self.coverageRadiusLabel = CaptionLabel(self.tr("Coverage distance threshold"), self)
        self.coverageRadiusSpinBox = DoubleSpinBox(self)
        self.coverageRadiusSpinBox.setDecimals(3)
        self.coverageRadiusSpinBox.setRange(0.001, 10.0)
        self.coverageRadiusSpinBox.setSingleStep(0.05)
        self.coverageRadiusSpinBox.setValue(0.25)
        self.coverageRadiusHint = CaptionLabel(
            self.tr("Normalized distance, not an error percentage. Smaller values select more structures; larger values select fewer."),
            self,
        )
        self.coverageRadiusHint.setWordWrap(True)
        self.frame_layout.addWidget(self.coverageRadiusLabel, 4, 0, 1, 1)
        self.frame_layout.addWidget(self.coverageRadiusSpinBox, 4, 1, 1, 2)
        self.frame_layout.addWidget(self.coverageRadiusHint, 5, 1, 1, 2)

        self.maxNumLabel = CaptionLabel(self.tr("Sample limit"), self)
        self.frame_layout.addWidget(self.maxNumLabel, 6, 0, 1, 1)
        self.frame_layout.addWidget(self.intSpinBox, 6, 1, 1, 2)
        self.minDistanceLabel = CaptionLabel(self.tr("Min distance"), self)
        self.frame_layout.addWidget(self.minDistanceLabel, 7, 0, 1, 1)

        self.frame_layout.addWidget(self.doubleSpinBox, 7, 1, 1, 2)

        self.r2Label = CaptionLabel(self.tr("Coverage R^2 threshold"), self)
        self.r2SpinBox = DoubleSpinBox(self)
        self.r2SpinBox.setDecimals(4)
        self.r2SpinBox.setRange(0.0, 1.0)
        self.r2SpinBox.setSingleStep(0.01)
        self.frame_layout.addWidget(self.r2Label, 8, 0, 1, 1)
        self.frame_layout.addWidget(self.r2SpinBox, 8, 1, 1, 2)

        self.descriptorCombo = ComboBox(self)
        self.descriptorCombo.addItem(self.tr("Reduced (PCA)"), userData="reduced")
        self.descriptorCombo.addItem(self.tr("Raw descriptor"), userData="raw")
        self.descriptorLabel = CaptionLabel(self.tr("Descriptor source"), self)
        self.frame_layout.addWidget(self.descriptorLabel, 9, 0, 1, 1)
        self.frame_layout.addWidget(self.descriptorCombo, 9, 1, 1, 2)

        self.advancedFrame = SimpleCardWidget(self)
        self.advancedFrame.setBorderRadius(8)
        self.advancedFrame.setVisible(False)
        self.advancedLayout = QGridLayout(self.advancedFrame)
        self.advancedLayout.setContentsMargins(14, 12, 14, 12)
        self.advancedLayout.setHorizontalSpacing(12)
        self.advancedLayout.setVerticalSpacing(10)
        self.advancedLayout.setColumnMinimumWidth(0, 140)
        self.advancedLayout.setColumnStretch(1, 1)

        self.trainingPathEdit = LineEdit(self)
        self.trainingPathEdit.setPlaceholderText(self.tr("Optional training dataset path (.xyz or folder)"))
        self.trainingPathEdit.setClearButtonEnabled(True)
        trainingPathWidget = QWidget(self)
        trainingPathLayout = QHBoxLayout(trainingPathWidget)
        trainingPathLayout.setContentsMargins(0, 0, 0, 0)
        trainingPathLayout.setSpacing(4)
        trainingPathLayout.addWidget(self.trainingPathEdit, 1)
        self.trainingBrowseButton = TransparentToolButton(FluentIcon.FOLDER_ADD, trainingPathWidget)
        trainingPathLayout.addWidget(self.trainingBrowseButton, 0)
        self.trainingBrowseButton.clicked.connect(self._pick_training_path)
        self.trainingBrowseButton.setToolTip(self.tr("Browse for an existing training dataset"))
        self.trainingBrowseButton.setAccessibleName(
            self.tr("Browse for an existing training dataset")
        )

        self.advancedLayout.addWidget(CaptionLabel(self.tr("Training dataset"), self), 1, 0)
        self.advancedLayout.addWidget(trainingPathWidget, 1, 1)

        # region option: use current selection as FPS region
        self.regionCheck = CheckBox(self.tr("Use current selection as region"), self)
        self.regionCheck.setToolTip(
            self.tr("When FPS sampling is performed in the selected region, the program will automatically deselect it so you can delete it directly.")
        )
        self.regionCheck.installEventFilter(ToolTipFilter(self.regionCheck, 300, ToolTipPosition.TOP))

        # training overlay option
        self.trainingOverlayCheck = CheckBox(self.tr("Show training overlay"), self)
        self.trainingOverlayCheck.setToolTip(
            self.tr("Display a scatter plot showing training data, loaded data, and selected structures in PCA space after sampling.")
        )
        self.trainingOverlayCheck.installEventFilter(ToolTipFilter(self.trainingOverlayCheck, 300, ToolTipPosition.TOP))

        self.advancedLayout.addWidget(self.regionCheck, 2, 0, 1, 2)
        self.advancedLayout.addWidget(self.trainingOverlayCheck, 3, 0, 1, 2)

        self.contentWidget = QWidget(self)
        self.contentWidget.setObjectName("sparseDialogContent")
        self.contentLayout = QVBoxLayout(self.contentWidget)
        self.contentLayout.setContentsMargins(0, 0, 0, 0)
        self.contentLayout.setSpacing(12)
        self.contentLayout.addWidget(self.titleLabel)
        self.contentLayout.addWidget(self._frame)
        self.contentLayout.addWidget(self.advancedFrame)
        self.contentWidget.setStyleSheet(
            "QWidget#sparseDialogContent { background: transparent; }"
        )
        self.viewLayout.addWidget(self.contentWidget)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))

        self.widget.setMinimumWidth(600)
        self.advancedFrame.setVisible(True)
        self._structured_strategy_active = False
        self.modeCombo.currentIndexChanged.connect(self._update_mode_visibility)
        self.physicsCountModeCombo.currentIndexChanged.connect(
            self._update_mode_visibility
        )
        self.strategyCombo.currentIndexChanged.connect(self._update_strategy_visibility)
        self._update_strategy_visibility()

    def _pick_training_path(self):
        """Prompt the user to choose a training dataset path."""
        path = call_path_dialog(
            self,
            self.tr("Select training dataset"),
            "select",
            file_filter="XYZ files (*.xyz);;All files (*.*)",
        )
        if not path:
            path = call_path_dialog(self, self.tr("Select training dataset folder"), "directory")
        if path:
            self.trainingPathEdit.setText(path)

    def _update_mode_visibility(self):
        """Toggle UI elements based on sampling mode selection."""
        strategy = self.strategyCombo.currentData()
        structured = strategy in {"element_set", "physics"}
        physics = strategy == "physics"
        automatic = physics and self.physicsCountModeCombo.currentData() == "automatic"
        r2_mode = not structured and self.modeCombo.currentData() == "r2"
        self.physicsCountModeLabel.setVisible(physics)
        self.physicsCountModeCombo.setVisible(physics)
        self.coverageRadiusLabel.setVisible(automatic)
        self.coverageRadiusSpinBox.setVisible(automatic)
        self.coverageRadiusHint.setVisible(automatic)
        self.maxNumLabel.setVisible(not automatic)
        self.intSpinBox.setVisible(not automatic)
        self.minDistanceLabel.setVisible(not automatic)
        self.doubleSpinBox.setVisible(not automatic)
        self.r2Label.setVisible(r2_mode)
        self.r2SpinBox.setVisible(r2_mode)

    def _update_strategy_visibility(self):
        """Keep structured FPS on the validated raw-descriptor workflow."""
        strategy = self.strategyCombo.currentData()
        structured = strategy in {"element_set", "physics"}
        if structured and not self._structured_strategy_active:
            self._global_mode_index = self.modeCombo.currentIndex()
            self._global_descriptor_index = self.descriptorCombo.currentIndex()
        elif not structured and self._structured_strategy_active:
            self.modeCombo.setCurrentIndex(getattr(self, "_global_mode_index", 0))
            self.descriptorCombo.setCurrentIndex(
                getattr(self, "_global_descriptor_index", 0)
            )

        self._structured_strategy_active = structured
        if structured:
            self.modeCombo.setCurrentIndex(self.modeCombo.findData("count"))
            self.descriptorCombo.setCurrentIndex(self.descriptorCombo.findData("raw"))
        if strategy == "element_set":
            self.strategyHint.setText(
                self.tr(
                    "Groups by element set, assigns sqrt-size quotas, and uses raw descriptors."
                )
            )
        elif strategy == "physics":
            self.strategyHint.setText(
                self.tr(
                    "Covers structures and atomic environments while preserving element-set and phase representatives. "
                    "Magnetic features are used only for spin models."
                )
            )
        else:
            self.strategyHint.setText(
                self.tr(
                    "Uses one global FPS budget with descriptor and coverage-R^2 options."
                )
            )
        self.modeCombo.setEnabled(not structured)
        self.descriptorCombo.setEnabled(not structured)
        self.modeLabel.setVisible(not structured)
        self.modeCombo.setVisible(not structured)
        self.descriptorLabel.setVisible(not structured)
        self.descriptorCombo.setVisible(not structured)
        self._update_mode_visibility()


class IndexSelectMessageBox(MessageBoxBase):
    """Dialog for selecting structures by index."""

    def __init__(self, parent=None, tip="Specify index or slice"):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(tip, self)
        self.titleLabel.setWordWrap(True)
        self.indexEdit = LineEdit(self)
        self.checkBox = CheckBox(self.tr("Use original indices"), self)
        self.checkBox.setChecked(True)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.indexEdit)
        self.viewLayout.addWidget(self.checkBox)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(200)


class RangeSelectMessageBox(MessageBoxBase):
    """Dialog for selecting structures by axis range."""

    def __init__(self, parent=None, tip="Specify x/y range"):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(tip, self)
        self.titleLabel.setWordWrap(True)

        self._frame = QFrame(self)
        self.frame_layout = QGridLayout(self._frame)
        self.frame_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_layout.setSpacing(2)

        self.xMinSpin = DoubleSpinBox(self)
        self.xMinSpin.setDecimals(6)
        self.xMinSpin.setRange(-1e8, 1e8)
        self.xMaxSpin = DoubleSpinBox(self)
        self.xMaxSpin.setDecimals(6)
        self.xMaxSpin.setRange(-1e8, 1e8)
        self.yMinSpin = DoubleSpinBox(self)
        self.yMinSpin.setDecimals(6)
        self.yMinSpin.setRange(-1e8, 1e8)
        self.yMaxSpin = DoubleSpinBox(self)
        self.yMaxSpin.setDecimals(6)
        self.yMaxSpin.setRange(-1e8, 1e8)

        self.logicCombo = ComboBox(self)
        self.logicCombo.addItems(["AND", "OR"])

        self.frame_layout.addWidget(CaptionLabel(self.tr("X min"), self), 0, 0)
        self.frame_layout.addWidget(self.xMinSpin, 0, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("X max"), self), 0, 2)
        self.frame_layout.addWidget(self.xMaxSpin, 0, 3)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Y min"), self), 1, 0)
        self.frame_layout.addWidget(self.yMinSpin, 1, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Y max"), self), 1, 2)
        self.frame_layout.addWidget(self.yMaxSpin, 1, 3)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Logic"), self), 2, 0)
        self.frame_layout.addWidget(self.logicCombo, 2, 1, 1, 3)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self._frame)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(300)


class LatticeRangeSelectMessageBox(MessageBoxBase):
    """Dialog for selecting structures by lattice parameters range."""

    def __init__(self, parent=None, tip="Specify lattice parameters range"):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(tip, self)
        self.titleLabel.setWordWrap(True)

        self._frame = QFrame(self)
        self.frame_layout = QGridLayout(self._frame)
        self.frame_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_layout.setSpacing(2)

        self.aMinSpin = DoubleSpinBox(self)
        self.aMaxSpin = DoubleSpinBox(self)
        self.bMinSpin = DoubleSpinBox(self)
        self.bMaxSpin = DoubleSpinBox(self)
        self.cMinSpin = DoubleSpinBox(self)
        self.cMaxSpin = DoubleSpinBox(self)

        self.alphaMinSpin = DoubleSpinBox(self)
        self.alphaMaxSpin = DoubleSpinBox(self)
        self.betaMinSpin = DoubleSpinBox(self)
        self.betaMaxSpin = DoubleSpinBox(self)
        self.gammaMinSpin = DoubleSpinBox(self)
        self.gammaMaxSpin = DoubleSpinBox(self)

        spins = [
            self.aMinSpin,
            self.aMaxSpin,
            self.bMinSpin,
            self.bMaxSpin,
            self.cMinSpin,
            self.cMaxSpin,
            self.alphaMinSpin,
            self.alphaMaxSpin,
            self.betaMinSpin,
            self.betaMaxSpin,
            self.gammaMinSpin,
            self.gammaMaxSpin,
        ]
        for spin in spins:
            spin.setDecimals(4)
            spin.setRange(0, 1e6)

        # Lattice constants labels
        self.frame_layout.addWidget(CaptionLabel(self.tr("a min"), self), 0, 0)
        self.frame_layout.addWidget(self.aMinSpin, 0, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("a max"), self), 0, 2)
        self.frame_layout.addWidget(self.aMaxSpin, 0, 3)

        self.frame_layout.addWidget(CaptionLabel(self.tr("b min"), self), 1, 0)
        self.frame_layout.addWidget(self.bMinSpin, 1, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("b max"), self), 1, 2)
        self.frame_layout.addWidget(self.bMaxSpin, 1, 3)

        self.frame_layout.addWidget(CaptionLabel(self.tr("c min"), self), 2, 0)
        self.frame_layout.addWidget(self.cMinSpin, 2, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("c max"), self), 2, 2)
        self.frame_layout.addWidget(self.cMaxSpin, 2, 3)

        # Lattice angles labels
        self.frame_layout.addWidget(CaptionLabel(self.tr("α min"), self), 3, 0)
        self.frame_layout.addWidget(self.alphaMinSpin, 3, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("α max"), self), 3, 2)
        self.frame_layout.addWidget(self.alphaMaxSpin, 3, 3)

        self.frame_layout.addWidget(CaptionLabel(self.tr("β min"), self), 4, 0)
        self.frame_layout.addWidget(self.betaMinSpin, 4, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("β max"), self), 4, 2)
        self.frame_layout.addWidget(self.betaMaxSpin, 4, 3)

        self.frame_layout.addWidget(CaptionLabel(self.tr("γ min"), self), 5, 0)
        self.frame_layout.addWidget(self.gammaMinSpin, 5, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("γ max"), self), 5, 2)
        self.frame_layout.addWidget(self.gammaMaxSpin, 5, 3)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self._frame)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(400)


class ArrowMessageBox(MessageBoxBase):
    """Dialog for selecting arrow display options."""

    def __init__(self, parent=None, props=None):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(self.tr("Vector property"), self)
        self.titleLabel.setWordWrap(True)

        self._frame = QFrame(self)
        self.frame_layout = QGridLayout(self._frame)
        self.frame_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_layout.setSpacing(2)

        self.propCombo = ComboBox(self)
        if props:
            self.propCombo.addItems(props)

        self.scaleSpin = DoubleSpinBox(self)
        self.scaleSpin.setDecimals(3)
        self.scaleSpin.setRange(0, 1000)
        self.scaleSpin.setValue(1.0)

        self.colorCombo = ComboBox(self)
        self.colorCombo.addItems(["viridis", "magma", "plasma", "inferno", "jet"])

        self.showCheck = CheckBox(self.tr("Show arrows"), self)
        self.showCheck.setChecked(True)

        self.frame_layout.addWidget(CaptionLabel(self.tr("Property"), self), 0, 0)
        self.frame_layout.addWidget(self.propCombo, 0, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Scale"), self), 1, 0)
        self.frame_layout.addWidget(self.scaleSpin, 1, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Colormap"), self), 2, 0)
        self.frame_layout.addWidget(self.colorCombo, 2, 1)
        self.frame_layout.addWidget(self.showCheck, 3, 0, 1, 2)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self._frame)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(250)


class InputInfoMessageBox(MessageBoxBase):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(self.tr("New structure info"), self)
        self.titleLabel.setWordWrap(True)

        self._frame = QFrame(self)
        self.frame_layout = QGridLayout(self._frame)
        self.frame_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_layout.setSpacing(2)

        self.keyEdit = LineEdit(self)
        self.valueEdit = LineEdit(self)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Key"), self), 1, 0)
        self.frame_layout.addWidget(self.keyEdit, 1, 1, 1, 3)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Value"), self), 2, 0)
        self.frame_layout.addWidget(self.valueEdit, 2, 1, 1, 3)
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self._frame)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(100)

    def validate(self):
        if self.keyEdit.text().strip() != "":
            return True
        Flyout.create(
            icon=InfoBarIcon.INFORMATION,
            title=self.tr("Tip"),
            content=self.tr("A valid value must be entered"),
            target=self.keyEdit,
            parent=self,
            isClosable=True,
        )
        return False


class EditInfoMessageBox(MessageBoxBase):
    """Dialog for editing structure information."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(self.tr("Edit info"), self)
        self.titleLabel.setWordWrap(True)
        self.new_tag_button = PrimaryPushButton(QIcon(":/images/src/images/copy_figure.svg"), self.tr("Add new tag"), self)
        self.new_tag_button.setMaximumWidth(200)
        self.new_tag_button.setObjectName("new_tag_button")
        self.new_tag_button.clicked.connect(self.new_tag)
        self.tag_group = TagGroup(parent=self)
        self.tag_group.tagRemovedSignal.connect(self.tag_removed)
        self.viewLayout.addWidget(self.new_tag_button)

        self.viewLayout.addWidget(self.tag_group)
        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(600)
        self.remove_tag = set()
        self.new_tag_info = {}
        self.rename_tag_map = {}
        self._display_to_original = {}
        self._suppress_tag_removed = False

    def new_tag(self):
        box = InputInfoMessageBox(self)
        if not box.exec():
            return
        key = box.keyEdit.text()
        value = box.valueEdit.text()

        if key.strip():
            self.add_tag(key.strip(), value)

    def init_tags(self, tags):
        for tag in tags:
            if tag == "species_id":
                continue
            btn = self.tag_group.add_tag(tag)
            btn.installEventFilter(self)
            self._display_to_original[tag] = tag

    def tag_removed(self, tag):
        if self._suppress_tag_removed:
            return
        if tag in self.new_tag_info.keys():
            self.new_tag_info.pop(tag)
        self.remove_tag.add(tag)

    def add_tag(self, tag, value):
        if self.tag_group.has_tag(tag):
            MessageManager.send_message_box(f"{tag} already exists, please delete it first")
            return
        self.remove_tag.discard(tag)
        self.new_tag_info[tag] = value
        btn = self.tag_group.add_tag(tag)
        btn.installEventFilter(self)

    def eventFilter(self, obj, event):
        if isinstance(obj, TagPushButton) and event.type() == QEvent.ContextMenu:
            old_name = obj.text()
            dlg = RenameTagMessageBox(old_name, self)
            if dlg.exec():
                new_name = dlg.nameEdit.text().strip()
                if not new_name or new_name == old_name:
                    return True
                self._rename_tag(old_name, new_name, obj)
            return True
        return super().eventFilter(obj, event)

    def _confirm_merge(self, title: str, content: str) -> bool:
        w = MessageBox(title, content, self)
        w.setClosableOnMaskClicked(True)
        return bool(w.exec())

    def _redirect_rename_targets(self, old_target: str, new_target: str) -> None:
        if old_target == new_target:
            return
        for src, dst in list(self.rename_tag_map.items()):
            if dst == old_target:
                self.rename_tag_map[src] = new_target

    def _remove_tag_silently(self, tag: str) -> None:
        self._suppress_tag_removed = True
        try:
            self.tag_group.del_tag(tag)
        finally:
            self._suppress_tag_removed = False

    def _rename_tag(self, old_name: str, new_name: str, obj: TagPushButton) -> None:
        if old_name in self.new_tag_info:
            value = self.new_tag_info[old_name]
            if self.tag_group.has_tag(new_name):
                content = (
                    f"Merge rename detected because '{new_name}' already exists.\n\n"
                    f"Effect after clicking Ok:\n"
                    f"- The new tag '{old_name}' will be merged into '{new_name}'.\n"
                    f"- On apply, key '{new_name}' will be set to the value entered for '{old_name}'.\n"
                    f"- If '{new_name}' already has a value, it will be overwritten.\n"
                    f"- The temporary key '{old_name}' will be discarded.\n"
                )
                if not self._confirm_merge("Merge rename confirmation", content):
                    return
                self.remove_tag.discard(new_name)
                self.new_tag_info[new_name] = value
                self.new_tag_info.pop(old_name, None)
                self._remove_tag_silently(old_name)
                return

            self.new_tag_info.pop(old_name, None)
            self.new_tag_info[new_name] = value
            obj.setText(new_name)
            self.tag_group.tags[new_name] = self.tag_group.tags.pop(old_name)
            return

        original_old = self._display_to_original.get(old_name, old_name)
        if self.tag_group.has_tag(new_name):
            content = (
                f"Merge rename detected because '{new_name}' already exists.\n\n"
                f"Effect after clicking Ok:\n"
                f"- For each selected structure, value under key '{original_old}' will be moved to '{new_name}'.\n"
                f"- If '{new_name}' already exists, it will be overwritten by the value from '{original_old}'.\n"
                f"- Key '{original_old}' will be removed.\n"
            )
            if not self._confirm_merge("Merge rename confirmation", content):
                return
            self.remove_tag.discard(new_name)
            self.rename_tag_map[original_old] = new_name
            self._redirect_rename_targets(old_name, new_name)
            self._display_to_original.pop(old_name, None)
            self._remove_tag_silently(old_name)
            return

        self.remove_tag.discard(new_name)
        self.rename_tag_map[original_old] = new_name
        self._redirect_rename_targets(old_name, new_name)
        obj.setText(new_name)
        self.tag_group.tags[new_name] = self.tag_group.tags.pop(old_name)
        self._display_to_original.pop(old_name, None)
        self._display_to_original[new_name] = original_old

    def validate(self):
        if len(self.new_tag_info) != 0 or len(self.remove_tag) != 0 or len(self.rename_tag_map) != 0:
            title = "Modify information confirmation"
            remove_info = ";".join(self.remove_tag)
            add_info = "\n".join([f"{k}={v}" for k, v in self.new_tag_info.items()])
            rename_info = "\n".join([f"{k} -> {v}" for k, v in self.rename_tag_map.items()])
            content = (
                f"You removed the following information from the structure:\n{remove_info}\n\n"
                f"You renamed the following information keys:\n{rename_info}\n\n"
                f"You added the following information to the structure:\n{add_info}"
            )

            w = MessageBox(title, content, self)

            w.setClosableOnMaskClicked(True)

            if w.exec():
                return True
            else:
                return False
        return True


class RenameTagMessageBox(MessageBoxBase):
    def __init__(self, old_name: str, parent=None):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(self.tr("Rename tag: {name}").format(name=old_name), self)
        self.titleLabel.setWordWrap(True)
        self.nameEdit = LineEdit(self)
        self.nameEdit.setText(old_name)
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.nameEdit)
        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(320)

    def validate(self):
        if self.nameEdit.text().strip() != "":
            return True
        Flyout.create(
            icon=InfoBarIcon.INFORMATION,
            title=self.tr("Tip"),
            content=self.tr("A valid value must be entered"),
            target=self.nameEdit,
            parent=self,
            isClosable=True,
        )
        return False


@dataclass
class ShiftEnergyDialogValues:
    """Collected user inputs for energy baseline shifting."""

    group_patterns: list[str] = field(default_factory=list)
    alignment_mode: str = "DFT_TO_NEP"
    max_generations: int = 100000
    population_size: int = 40
    convergence_tol: float = 1e-8
    selected_preset_name: str = ""
    save_preset: bool = False
    preset_name: str = ""


class ShiftEnergyMessageBox(MessageBoxBase):
    """Dialog for energy baseline shift parameters."""

    def __init__(
        self,
        parent=None,
        tip="Use .* for one shared baseline; separate different Config_type baseline groups with semicolons.",
    ):
        super().__init__(parent)
        self._preset_placeholder = "None"
        self.titleLabel = CaptionLabel(tip, self)
        self.titleLabel.setWordWrap(True)
        self.groupEdit = LineEdit(self)
        self.presetCombo = ComboBox(self)
        # self.presetCombo.setEnabled(False)
        self.importButton = TransparentToolButton(FluentIcon.FOLDER_ADD, self)
        self.exportButton = TransparentToolButton(FluentIcon.SAVE, self)
        self.deleteButton = TransparentToolButton(FluentIcon.DELETE, self)
        self.deleteButton.setToolTip(self.tr("Delete selected preset"))
        self.deleteButton.installEventFilter(ToolTipFilter(self.deleteButton, 300, ToolTipPosition.TOP))
        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(4)
        preset_row.addWidget(self.presetCombo, 1)
        preset_row.addWidget(self.importButton, 0)
        preset_row.addWidget(self.exportButton, 0)
        preset_row.addWidget(self.deleteButton, 0)
        self.savePresetCheck = CheckBox(self.tr("Save baseline as preset"), self)
        self.presetNameEdit = LineEdit(self)
        self.presetNameEdit.setPlaceholderText(self.tr("Preset name"))
        self.presetNameEdit.setEnabled(False)
        self.savePresetCheck.toggled.connect(self.presetNameEdit.setEnabled)

        self._frame = QFrame(self)
        self.frame_layout = QGridLayout(self._frame)
        self.frame_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_layout.setSpacing(2)

        self.genSpinBox = SpinBox(self)
        self.genSpinBox.setMaximum(100000000)
        self.sizeSpinBox = SpinBox(self)
        self.sizeSpinBox.setMaximum(999999)
        self.tolSpinBox = DoubleSpinBox(self)
        self.tolSpinBox.setDecimals(10)
        self.tolSpinBox.setMinimum(0)
        self.modeCombo = ComboBox(self)
        self.modeCombo.addItem(self.tr("Reference group"), userData="REF_GROUP")
        self.modeCombo.addItem(self.tr("Zero baseline"), userData="ZERO_BASELINE")
        self.modeCombo.addItem(self.tr("DFT to NEP"), userData="DFT_TO_NEP")
        self._set_alignment_mode("DFT_TO_NEP")

        self.frame_layout.addWidget(CaptionLabel(self.tr("Max generations"), self), 0, 0)
        self.frame_layout.addWidget(self.genSpinBox, 0, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Population size"), self), 1, 0)
        self.frame_layout.addWidget(self.sizeSpinBox, 1, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("Convergence tolerance"), self), 2, 0)
        self.frame_layout.addWidget(self.tolSpinBox, 2, 1)
        self.frame_layout.addWidget(
            HyperlinkLabel(
                QUrl(
                    "https://github.com/brucefan1983/GPUMD/tree/master/tools/Analysis_and_Processing/energy-reference-aligner"
                ),
                self.tr("Alignment mode"),
                self,
            ),
            3,
            0,
        )
        self.frame_layout.addWidget(self.modeCombo, 3, 1)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(CaptionLabel(self.tr("Use existing preset (optional)"), self))
        self.viewLayout.addLayout(preset_row)
        save_row = QHBoxLayout()
        save_row.setContentsMargins(0, 0, 0, 0)
        save_row.setSpacing(4)
        save_row.addWidget(self.savePresetCheck)
        save_row.addWidget(self.presetNameEdit)
        self.viewLayout.addLayout(save_row)
        self.viewLayout.addWidget(self.groupEdit)
        self.viewLayout.addWidget(self._frame)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(250)

    def _set_alignment_mode(self, mode: str) -> None:
        for index in range(self.modeCombo.count()):
            if self.modeCombo.itemData(index) == mode:
                self.modeCombo.setCurrentIndex(index)
                return
        self.modeCombo.setCurrentIndex(2)

    def _alignment_mode(self) -> str:
        value = self.modeCombo.currentData()
        return str(value) if value else "DFT_TO_NEP"

    def set_defaults(
        self,
        suggested_patterns: list[str] | None,
        max_generations: int,
        population_size: int,
        convergence_tol: float,
    ) -> None:
        """Populate dialog inputs with default values."""
        patterns = [p.strip() for p in (suggested_patterns or []) if str(p).strip()]
        self.groupEdit.setText(";".join(patterns))
        self.genSpinBox.setValue(int(max_generations))
        self.sizeSpinBox.setValue(int(population_size))
        self.tolSpinBox.setValue(float(convergence_tol))

    def set_preset_names(self, names: list[str], placeholder: str = "None") -> None:
        """Refresh available preset names and keep the placeholder entry."""
        self._preset_placeholder = placeholder
        blocked = self.presetCombo.blockSignals(True)
        self.presetCombo.clear()
        self.presetCombo.addItem(placeholder)
        for name in names:
            text = (name or "").strip()
            if text and text != placeholder:
                self.presetCombo.addItem(text)
        self.presetCombo.setCurrentText(placeholder)
        self.presetCombo.blockSignals(blocked)

    def apply_preset_to_inputs(self, preset: Any, fallback_patterns: list[str] | None) -> None:
        """Apply preset values to editable widgets, or fallback defaults."""
        fallback = ";".join([p.strip() for p in (fallback_patterns or []) if str(p).strip()])
        if preset is None:
            self.groupEdit.setText(fallback)
            return
        patterns = list(getattr(preset, "group_patterns", []) or [])
        self.groupEdit.setText(";".join(patterns) if patterns else fallback)
        mode = getattr(preset, "alignment_mode", "")
        if mode:
            self._set_alignment_mode(str(mode))
        optimizer = dict(getattr(preset, "optimizer", {}) or {})
        try:
            if "max_generations" in optimizer:
                self.genSpinBox.setValue(int(optimizer["max_generations"]))
            if "population_size" in optimizer:
                self.sizeSpinBox.setValue(int(optimizer["population_size"]))
            if "convergence_tol" in optimizer:
                self.tolSpinBox.setValue(float(optimizer["convergence_tol"]))
        except Exception:
            pass

    def collect_values(self) -> ShiftEnergyDialogValues:
        """Read all user inputs and return a typed payload."""
        pattern_text = self.groupEdit.text().strip()
        group_patterns = [p.strip() for p in pattern_text.split(";") if p.strip()]
        selected_preset_name = self.presetCombo.currentText().strip()
        if selected_preset_name == self._preset_placeholder:
            selected_preset_name = ""
        return ShiftEnergyDialogValues(
            group_patterns=group_patterns,
            alignment_mode=self._alignment_mode(),
            max_generations=int(self.genSpinBox.value()),
            population_size=int(self.sizeSpinBox.value()),
            convergence_tol=float(self.tolSpinBox.value()),
            selected_preset_name=selected_preset_name,
            save_preset=bool(self.savePresetCheck.isChecked()),
            preset_name=self.presetNameEdit.text().strip(),
        )


class DFTD3MessageBox(MessageBoxBase):
    """Dialog for DFTD3 parameters."""

    def __init__(self, parent=None, tip="DFTD3 correction"):
        super().__init__(parent)
        self.titleLabel = CaptionLabel(tip, self)
        self.titleLabel.setWordWrap(True)
        self.functionEdit = EditableComboBox(self)
        self.functionEdit.setPlaceholderText(self.tr("DFT D3 functional"))
        functionals = [
            "b1b95",
            "b2gpplyp",
            "b2plyp",
            "b3lyp",
            "b3pw91",
            "b97d",
            "bhlyp",
            "blyp",
            "bmk",
            "bop",
            "bp86",
            "bpbe",
            "camb3lyp",
            "dsdblyp",
            "hcth120",
            "hf",
            "hse-hjs",
            "lc-wpbe08",
            "lcwpbe",
            "m11",
            "mn12l",
            "mn12sx",
            "mpw1b95",
            "mpwb1k",
            "mpwlyp",
            "n12sx",
            "olyp",
            "opbe",
            "otpss",
            "pbe",
            "pbe0",
            "pbe38",
            "pbesol",
            "ptpss",
            "pw6b95",
            "pwb6k",
            "pwpb95",
            "revpbe",
            "revpbe0",
            "revpbe38",
            "revssb",
            "rpbe",
            "rpw86pbe",
            "scan",
            "sogga11x",
            "ssb",
            "tpss",
            "tpss0",
            "tpssh",
            "b2kplyp",
            "dsd-pbep86",
            "b97m",
            "wb97x",
            "wb97m",
        ]
        self.functionEdit.addItems(functionals)
        self._frame = QFrame(self)
        self.frame_layout = QGridLayout(self._frame)
        self.frame_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_layout.setSpacing(2)

        self.d1SpinBox = DoubleSpinBox(self)
        self.d1SpinBox.setMaximum(100000000)
        self.d1SpinBox.setDecimals(3)

        self.d1cnSpinBox = DoubleSpinBox(self)
        self.d1cnSpinBox.setMaximum(999999)

        self.modeCombo = ComboBox(self)
        self.modeCombo.addItem(self.tr("Add DFT-D3"))
        self.modeCombo.addItem(self.tr("Subtract DFT-D3"))
        self.modeCombo.setCurrentIndex(0)

        self.frame_layout.addWidget(CaptionLabel(self.tr("D3 cutoff"), self), 0, 0)
        self.frame_layout.addWidget(self.d1SpinBox, 0, 1)
        self.frame_layout.addWidget(CaptionLabel(self.tr("D3 cutoff _cn"), self), 1, 0)
        self.frame_layout.addWidget(self.d1cnSpinBox, 1, 1)

        self.frame_layout.addWidget(CaptionLabel(self.tr("Alignment mode"), self), 3, 0)
        self.frame_layout.addWidget(self.modeCombo, 3, 1)

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.functionEdit)
        self.viewLayout.addWidget(self._frame)

        self.yesButton.setText(self.tr("OK"))
        self.cancelButton.setText(self.tr("Cancel"))
        self.widget.setMinimumWidth(250)

    def validate(self):
        if self.modeCombo.currentIndex() != 0:
            if len(self.functionEdit.text()) == 0:
                self.functionEdit.setFocus()
                return False
        return True


__all__ = [
    "ArrowMessageBox",
    "DFTD3MessageBox",
    "EditInfoMessageBox",
    "IndexSelectMessageBox",
    "InputInfoMessageBox",
    "LatticeRangeSelectMessageBox",
    "RangeSelectMessageBox",
    "RenameTagMessageBox",
    "ShiftEnergyDialogValues",
    "ShiftEnergyMessageBox",
    "SparseMessageBox",
]
