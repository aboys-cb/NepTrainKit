#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Project, model registry, advanced search, and tag management dialogs."""

from pathlib import Path
from typing import Any, Dict

from PySide6.QtCore import QEvent, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDoubleValidator
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    ColorDialog,
    ComboBox,
    FluentIcon,
    LineEdit,
    MessageBoxBase,
    PrimaryPushButton,
    PushButton,
    StrongBodyLabel,
    TextEdit,
    TitleLabel,
    ToolButton,
    TransparentToolButton,
)

from NepTrainKit import palette
from NepTrainKit.core import MessageManager
from NepTrainKit.ui.dialogs import call_path_dialog
from ..button import TagGroup, TagPushButton


def _optional_float(text: str) -> float | None:
    """Training metrics are optional for models captured from the viewer."""
    text = text.strip()
    return float(text) if text else None


class ProjectInfoMessageBox(MessageBoxBase):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.existing_names = set()
        self.widget.setMinimumWidth(440)

        self._widget = QWidget(self)
        root = QVBoxLayout(self._widget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.titleLabel = StrongBodyLabel(self.tr("Project info"), self._widget)
        self.titleLabel.setStyleSheet(
            f"font-size: 18px; font-weight: 650; color: {palette.TEXT_PRIMARY};"
        )
        root.addWidget(self.titleLabel)

        form_host = QWidget(self._widget)
        self.widget_layout = QGridLayout(form_host)
        self.widget_layout.setContentsMargins(0, 0, 0, 0)
        self.widget_layout.setHorizontalSpacing(12)
        self.widget_layout.setVerticalSpacing(10)

        def _make_label(text: str) -> CaptionLabel:
            lbl = CaptionLabel(text, form_host)
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            lbl.setMinimumWidth(64)
            lbl.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 12px;")
            return lbl

        self.parent_label = _make_label(self.tr("Parent"))
        self.parent_combox = ComboBox(form_host)
        self.project_name = LineEdit(form_host)
        self.project_name.setPlaceholderText(self.tr("Project name"))

        self.project_note = TextEdit(form_host)
        self.project_note.setMinimumSize(260, 96)
        self.project_note.setPlaceholderText(self.tr("Project notes"))
        self.widget_layout.addWidget(self.parent_label, 0, 0)
        self.widget_layout.addWidget(self.parent_combox, 0, 1)

        self.widget_layout.addWidget(_make_label(self.tr("Project name")), 1, 0)
        self.widget_layout.addWidget(self.project_name, 1, 1)
        note_label = _make_label(self.tr("Project notes"))
        note_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        note_label.setContentsMargins(0, 6, 0, 0)
        self.widget_layout.addWidget(note_label, 2, 0)
        self.widget_layout.addWidget(self.project_note, 2, 1)
        self.name_error = CaptionLabel(self.tr("Project name already exists."), form_host)
        self.name_error.setStyleSheet(f"color: {palette.DANGER}; font-size: 11px;")
        self.widget_layout.addWidget(self.name_error, 3, 1)
        self.name_error.hide()
        self.widget_layout.setColumnStretch(1, 1)
        self.project_name.textChanged.connect(self.name_error.hide)
        self.set_parent_visible(False)
        root.addWidget(form_host)
        self.viewLayout.addWidget(self._widget)

    def set_parent_visible(self, visible: bool) -> None:
        self.parent_label.setVisible(bool(visible))
        self.parent_combox.setVisible(bool(visible))

    def validate(self):
        project_name = self.project_name.text().strip()
        duplicate = project_name in self.existing_names
        self.name_error.setVisible(duplicate)
        return bool(project_name) and not duplicate


class ModelInfoMessageBox(MessageBoxBase):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.widget.setMinimumWidth(560)

        self._widget = QWidget(self)
        self.viewLayout.addWidget(self._widget)
        root = QVBoxLayout(self._widget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.titleLabel = StrongBodyLabel(self.tr("Edit potential"), self._widget)
        self.titleLabel.setStyleSheet(
            f"font-size: 18px; font-weight: 650; color: {palette.TEXT_PRIMARY};"
        )
        root.addWidget(self.titleLabel)

        self.summary_label = CaptionLabel(self._widget)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            f"background: {palette.SURFACE_SUBTLE}; color: {palette.TEXT_SECONDARY};"
            f" border: 1px solid {palette.BORDER}; border-radius: 8px; padding: 7px 12px;"
            f" font-size: 12px;"
        )
        self.summary_label.hide()
        root.addWidget(self.summary_label)

        form_host = QWidget(self._widget)
        grid = QGridLayout(form_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)

        def _make_label(text: str, *, top: bool = False) -> CaptionLabel:
            lbl = CaptionLabel(text, form_host)
            align = (
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
                if top
                else Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            lbl.setAlignment(align)
            lbl.setFixedWidth(64)
            if top:
                lbl.setContentsMargins(0, 7, 0, 0)
            lbl.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 12px;")
            return lbl

        row = 0
        self._model_type = "NEP"
        self.model_name_edit = LineEdit(form_host)
        self.model_name_edit.setPlaceholderText(self.tr("Model name"))
        grid.addWidget(_make_label(self.tr("Name")), row, 0)
        grid.addWidget(self.model_name_edit, row, 1)
        row += 1

        self.parent_label = _make_label(self.tr("Parent"))
        self.parent_combox = ComboBox(form_host)
        grid.addWidget(self.parent_label, row, 0)
        grid.addWidget(self.parent_combox, row, 1)
        row += 1

        path_row = QWidget(form_host)
        ph = QHBoxLayout(path_row)
        ph.setContentsMargins(0, 0, 0, 0)
        ph.setSpacing(6)
        self.train_path_edit = LineEdit(path_row)
        self.train_path_edit.setPlaceholderText(self.tr("NEP model file or folder"))
        self.train_path_edit.editingFinished.connect(self.check_path)
        browse = ToolButton(FluentIcon.FOLDER_ADD, path_row)
        browse.setFixedSize(33, 33)
        browse.setToolTip(self.tr("Select NEP model file"))
        browse.clicked.connect(self._pick_file)
        ph.addWidget(self.train_path_edit, 1)
        ph.addWidget(browse, 0)
        grid.addWidget(_make_label(self.tr("Path")), row, 0)
        grid.addWidget(path_row, row, 1)
        row += 1

        version_hint = CaptionLabel(
            self.tr(
                "Editing a saved potential: identical bytes update only the path; "
                "changed weights create a new version while preserving history."
            ),
            form_host,
        )
        version_hint.setWordWrap(True)
        version_hint.setStyleSheet(f"color: {palette.TEXT_MUTED}; font-size: 11px;")
        grid.addWidget(version_hint, row, 1)
        row += 1

        dataset_row = QWidget(form_host)
        dh = QHBoxLayout(dataset_row)
        dh.setContentsMargins(0, 0, 0, 0)
        dh.setSpacing(6)
        self.dataset_path_edit = LineEdit(dataset_row)
        self.dataset_path_edit.setPlaceholderText(
            self.tr("Optional training dataset file or folder (e.g. train.xyz)")
        )
        dataset_browse = ToolButton(FluentIcon.FOLDER_ADD, dataset_row)
        dataset_browse.setFixedSize(33, 33)
        dataset_browse.setToolTip(self.tr("Choose training dataset file"))
        dataset_browse.clicked.connect(self._pick_dataset)
        self.dataset_open_button = ToolButton(FluentIcon.FOLDER, dataset_row)
        self.dataset_open_button.setFixedSize(33, 33)
        self.dataset_open_button.setToolTip(self.tr("Open dataset folder"))
        self.dataset_open_button.clicked.connect(self._open_dataset_folder)
        dh.addWidget(self.dataset_path_edit, 1)
        dh.addWidget(dataset_browse, 0)
        dh.addWidget(self.dataset_open_button, 0)
        self.dataset_path_edit.textChanged.connect(self._sync_dataset_open_button)
        self._sync_dataset_open_button()
        grid.addWidget(_make_label(self.tr("Training data")), row, 0)
        grid.addWidget(dataset_row, row, 1)
        row += 1

        rmse_box = QFrame(form_host)
        rmse_box.setObjectName("editRmseCard")
        rmse_box.setStyleSheet(
            f"#editRmseCard {{ background: {palette.SURFACE_SUBTLE};"
            f" border: 1px solid #EEF2F6; border-radius: 8px; }}"
        )
        rmse_outer = QVBoxLayout(rmse_box)
        rmse_outer.setContentsMargins(10, 8, 10, 9)
        rmse_outer.setSpacing(6)
        rmse_title = CaptionLabel(self.tr("Historical RMSE (unverified)"), rmse_box)
        rmse_title.setStyleSheet(f"color: {palette.TEXT_MUTED}; font-size: 11px; font-weight: 600;")
        rmse_outer.addWidget(rmse_title)

        rmse_cols = QHBoxLayout()
        rmse_cols.setContentsMargins(0, 0, 0, 0)
        rmse_cols.setSpacing(10)
        self.energy_spinBox = LineEdit(rmse_box)
        self.force_spinBox = LineEdit(rmse_box)
        self.virial_spinBox = LineEdit(rmse_box)
        validator = QDoubleValidator(bottom=-1e12, top=1e12, decimals=4)
        for field, title_text, unit_text in (
            (self.energy_spinBox, self.tr("energy"), "meV/atom"),
            (self.force_spinBox, self.tr("force"), "meV/Å"),
            (self.virial_spinBox, self.tr("virial"), "meV/atom"),
        ):
            field.setValidator(validator)
            field.setPlaceholderText("—")
            col = QVBoxLayout()
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(3)
            hdr = CaptionLabel(f"{title_text} ({unit_text})", rmse_box)
            hdr.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 11px;")
            col.addWidget(hdr)
            col.addWidget(field)
            rmse_cols.addLayout(col, 1)
        rmse_outer.addLayout(rmse_cols)
        grid.addWidget(_make_label("RMSE", top=True), row, 0)
        grid.addWidget(rmse_box, row, 1)
        row += 1

        tags_wrap = QWidget(form_host)
        tv = QVBoxLayout(tags_wrap)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(6)
        self.new_tag_edit = LineEdit(tags_wrap)
        self.new_tag_edit.setPlaceholderText(self.tr("Enter the tag and press Enter"))
        self.new_tag_edit.returnPressed.connect(lambda: self.add_tag(self.new_tag_edit.text()))
        self.tag_group = TagGroup(parent=tags_wrap)
        self.tag_group._layout.needAni = False
        self.tag_group._layout.setContentsMargins(0, 2, 0, 0)
        self.tag_group._layout.setHorizontalSpacing(6)
        self.tag_group._layout.setVerticalSpacing(6)
        tv.addWidget(self.new_tag_edit)
        tv.addWidget(self.tag_group)
        grid.addWidget(_make_label(self.tr("Tags"), top=True), row, 0)
        grid.addWidget(tags_wrap, row, 1)
        row += 1

        self.model_note_edit = TextEdit(form_host)
        self.model_note_edit.setPlaceholderText(self.tr("Model notes"))
        self.model_note_edit.setMinimumHeight(78)
        self.model_note_edit.setMaximumHeight(112)
        self.model_note_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        grid.addWidget(_make_label(self.tr("Notes"), top=True), row, 0)
        grid.addWidget(self.model_note_edit, row, 1)

        root.addWidget(form_host)

    def set_parent_visible(self, visible: bool) -> None:
        self.parent_label.setVisible(bool(visible))
        self.parent_combox.setVisible(bool(visible))

    def set_model_type(self, model_type: str) -> None:
        self._model_type = str(model_type or "NEP").strip() or "NEP"

    def set_model_summary(
        self,
        *,
        model_kind: str = "",
        elements: tuple[str, ...] | list[str] = (),
        snapshotted: bool = False,
        accuracy_status: str = "",
    ) -> None:
        parts = []
        if model_kind:
            parts.append(model_kind.upper())
        if elements:
            parts.append(self.tr("Elements: {elements}").format(elements=", ".join(elements)))
        parts.append(
            self.tr("Weights snapshotted in library")
            if snapshotted
            else self.tr("Path reference only (no snapshot)")
        )
        if accuracy_status:
            parts.append(accuracy_status)
        self.summary_label.setText("  ·  ".join(parts))
        self.summary_label.setVisible(bool(parts))

    def _pick_file(self):
        path = call_path_dialog(self, self.tr("Select NEP model file"), "select", file_filter="NEP (*.txt);;All files (*)")

        if path:
            self.train_path_edit.setText(path)
            self.check_path()

    def _pick_dataset(self):
        path = call_path_dialog(
            self,
            self.tr("Select training dataset"),
            "select",
            file_filter="EXTXYZ (*.xyz *.extxyz);;All files (*)",
        )
        if path:
            self.dataset_path_edit.setText(path)

    def _sync_dataset_open_button(self, *_args):
        raw = self.dataset_path_edit.text().strip()
        self.dataset_open_button.setEnabled(bool(raw))

    def _open_dataset_folder(self):
        raw = self.dataset_path_edit.text().strip()
        if not raw:
            return
        target = Path(raw).expanduser()
        folder = target.parent if target.is_file() else target
        if folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve())))
        else:
            MessageManager.send_info_message(
                self.tr("Dataset path does not exist: {path}").format(path=raw)
            )

    def add_tag(self, tag, color=None):
        cleaned = str(tag or "").strip()
        if not cleaned:
            return
        if self.tag_group.has_tag(cleaned):
            MessageManager.send_info_message(self.tr("{tag} already exists!").format(tag=cleaned))
            return

        pill_color = None
        if color:
            base = QColor(color)
            if base.isValid():
                # Soften dark tag colors onto white so dark text/icons inside TagPushButton stay legible.
                luminance = 0.299 * base.red() + 0.587 * base.green() + 0.114 * base.blue()
                if luminance < 175:
                    pill_color = QColor(
                        int(base.red() * 0.20 + 255 * 0.80),
                        int(base.green() * 0.20 + 255 * 0.80),
                        int(base.blue() * 0.20 + 255 * 0.80),
                    )
                else:
                    pill_color = base
        self.tag_group.add_tag(cleaned, color=pill_color)
        self.new_tag_edit.clear()

    def check_path(self):
        from NepTrainKit.core.validation.service import find_model_files

        models = find_model_files(self.train_path_edit.text())
        if len(models) != 1:
            MessageManager.send_message_box(self.tr("Choose one valid NEP model file; accuracy data is selected separately."))
            return
        self.train_path_edit.setText(str(models[0]))

    def get_dict(self):
        return dict(
            name=self.model_name_edit.text().strip(),
            model_type=self._model_type,
            model_path=self.train_path_edit.text().strip(),
            dataset_path=self.dataset_path_edit.text().strip(),
            data_size=None,
            energy=_optional_float(self.energy_spinBox.text()),
            force=_optional_float(self.force_spinBox.text()),
            virial=_optional_float(self.virial_spinBox.text()),
            notes=self.model_note_edit.toPlainText(),
            tags=list(self.tag_group.tags.keys()),
            parent_id=self.parent_combox.currentData(),
        )


class AdvancedModelSearchDialog(MessageBoxBase):
    searchRequested = Signal(dict)

    def __init__(self, parent=None, *, projects: list[tuple[int, str]] | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Advanced search - potentials"))
        self.setModal(False)
        self.widget.setMinimumWidth(460)
        self._build_ui()
        self._wire_events()
        if projects:
            self.set_projects(projects)

    # ---------- UI ----------
    def _build_ui(self):
        root = QVBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        self.viewLayout.addLayout(root)
        self.titleLabel = StrongBodyLabel(self.tr("Advanced potential search"), self)
        self.titleLabel.setStyleSheet(
            f"font-size: 18px; font-weight: 650; color: {palette.TEXT_PRIMARY};"
        )
        root.addWidget(self.titleLabel)

        formCard = QFrame(self)
        form = QGridLayout(formCard)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        form.setColumnStretch(1, 1)

        def _make_label(text: str) -> CaptionLabel:
            lbl = CaptionLabel(text, formCard)
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            lbl.setMinimumWidth(68)
            lbl.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 12px;")
            return lbl

        self.projectCombo = ComboBox(formCard)
        self.projectCombo.addItem(self.tr("All projects"), userData=None)

        self.elementsEdit = LineEdit(formCard)
        self.elementsEdit.setPlaceholderText(self.tr("e.g. Fe, Ni (contains all)"))
        elementsRow = QWidget(formCard)
        eh = QHBoxLayout(elementsRow)
        eh.setContentsMargins(0, 0, 0, 0)
        eh.setSpacing(6)
        self.elementsPickerBtn = ToolButton(FluentIcon.APPLICATION, elementsRow)
        self.elementsPickerBtn.setFixedSize(33, 33)
        self.elementsPickerBtn.setToolTip(self.tr("Pick elements from the periodic table"))
        self.elementsPickerBtn.clicked.connect(self._pick_elements)
        eh.addWidget(self.elementsEdit, 1)
        eh.addWidget(self.elementsPickerBtn, 0)

        self.tagsAllEdit = LineEdit(formCard)
        self.tagsAllEdit.setPlaceholderText(self.tr("tag1, tag2 (must include all)"))
        self.tagsNoneEdit = LineEdit(formCard)
        self.tagsNoneEdit.setPlaceholderText(self.tr("tag1, tag2 (exclude)"))
        for field in (self.projectCombo, self.elementsEdit, self.tagsAllEdit, self.tagsNoneEdit):
            field.setMinimumWidth(280)

        form.addWidget(_make_label(self.tr("Project:")), 0, 0)
        form.addWidget(self.projectCombo, 0, 1)
        form.addWidget(_make_label(self.tr("Elements:")), 1, 0)
        form.addWidget(elementsRow, 1, 1)
        form.addWidget(_make_label(self.tr("Include tags:")), 2, 0)
        form.addWidget(self.tagsAllEdit, 2, 1)
        form.addWidget(_make_label(self.tr("Exclude tags:")), 3, 0)
        form.addWidget(self.tagsNoneEdit, 3, 1)

        root.addWidget(formCard)

        self.buttonLayout.removeWidget(self.yesButton)
        self.buttonLayout.removeWidget(self.cancelButton)
        self.yesButton.hide()
        self.cancelButton.hide()
        self.resetBtn = PushButton(self.tr("Reset"), self)
        self.closeBtn = PushButton(self.tr("Close"), self)
        self.searchBtn = PrimaryPushButton(self.tr("Search"), self)
        self.buttonLayout.addWidget(self.resetBtn)
        self.buttonLayout.addWidget(self.closeBtn)
        self.buttonLayout.addWidget(self.searchBtn)

        root.addStretch(1)

    def set_projects(self, projects: list[tuple[int, str]]) -> None:
        selected = self.projectCombo.currentData()
        self.projectCombo.blockSignals(True)
        self.projectCombo.clear()
        self.projectCombo.addItem(self.tr("All projects"), userData=None)
        for project_id, name in projects:
            self.projectCombo.addItem(name, userData=project_id)
        index = self.projectCombo.findData(selected)
        self.projectCombo.setCurrentIndex(max(0, index))
        self.projectCombo.blockSignals(False)

    def _wire_events(self):
        self.searchBtn.clicked.connect(self._emit_params)
        self.resetBtn.clicked.connect(self._on_reset)
        self.closeBtn.clicked.connect(self.reject)
        self.elementsEdit.returnPressed.connect(self._emit_params)
        self.tagsAllEdit.returnPressed.connect(self._emit_params)
        self.tagsNoneEdit.returnPressed.connect(self._emit_params)

    @staticmethod
    def _split_csv(text: str) -> list[str]:
        if not text:
            return []
        out, seen = [], set()
        for part in text.split(","):
            s = part.strip()
            if not s:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
        return out

    def build_params(self) -> Dict[str, Any]:
        """Collect search parameters matching ``ModelService.search_models_advanced``."""
        return dict(
            project_id=self.projectCombo.currentData(),
            include_descendants=True,
            elements_all=self._split_csv(self.elementsEdit.text()),
            tags_all=self._split_csv(self.tagsAllEdit.text()),
            tags_none=self._split_csv(self.tagsNoneEdit.text()),
            order_by_created_asc=True,
        )

    def _pick_elements(self):
        from NepTrainKit.ui.widgets.periodic_table import PeriodicTableDialog

        dialog = PeriodicTableDialog(self.window(), multi_select=True)
        dialog.set_selected_elements(self._split_csv(self.elementsEdit.text()))
        if dialog.exec():
            self.elementsEdit.setText(", ".join(dialog.selected_symbols))

    def _emit_params(self):
        params = self.build_params()
        self.searchRequested.emit(params)

    def _on_reset(self):
        self.projectCombo.setCurrentIndex(0)
        self.elementsEdit.clear()
        self.tagsAllEdit.clear()
        self.tagsNoneEdit.clear()


class TagEditDialog(MessageBoxBase):
    """Dialog for editing tag properties."""

    def __init__(self, name: str, color: str, notes: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Edit tag"))
        # self.resize(300, 200)

        layout = QVBoxLayout()
        self.viewLayout.addLayout(layout)
        form = QFormLayout()
        self.nameEdit = LineEdit(self)
        self.nameEdit.setText(name)
        self.colorEdit = LineEdit(self)
        self.colorEdit.setText(color)
        self.colorBtn = PrimaryPushButton("...", self)
        self.colorBtn.setFixedWidth(30)
        colorLayout = QHBoxLayout()
        colorLayout.setContentsMargins(0, 0, 0, 0)
        colorLayout.setSpacing(3)
        colorLayout.addWidget(self.colorEdit)
        colorLayout.addWidget(self.colorBtn)
        colorWidget = QWidget(self)
        colorWidget.setLayout(colorLayout)
        self.notesEdit = TextEdit(self)
        self.notesEdit.setPlainText(notes)

        form.addRow(self.tr("Name"), self.nameEdit)
        form.addRow(self.tr("Color"), colorWidget)
        form.addRow(self.tr("Notes"), self.notesEdit)
        layout.addLayout(form)

        self.colorBtn.clicked.connect(self._choose_color)

    def _choose_color(self):
        color_dialog = ColorDialog(QColor(self.colorEdit.text()), self.tr("Edit tag color"), self)
        if color_dialog.exec():
            self.colorEdit.setText(color_dialog.color.name())

    def get_values(self) -> tuple[str, str, str]:
        return (
            self.nameEdit.text().strip(),
            self.colorEdit.text().strip(),
            self.notesEdit.toPlainText().strip(),
        )


class TagManageDialog(MessageBoxBase):
    """Dialog to create, edit and remove tags."""

    def __init__(self, tag_service, parent=None):
        super().__init__(parent)
        self._parent = parent
        self.tag_changed = False
        self.setWindowTitle(self.tr("Manage tags"))
        self.tag_service = tag_service
        self._tag_map: dict[str, int] = {}
        # self.resize(360, 240)

        self._layout = QVBoxLayout()
        self.new_tag_edit = LineEdit(self)
        self.new_tag_edit.setMinimumWidth(300)
        self.new_tag_edit.setPlaceholderText(self.tr("Enter the tag and press Enter"))
        self.new_tag_edit.returnPressed.connect(self.add_tag)
        self.tag_group = TagGroup(parent=self)
        self.tag_group.setMinimumHeight(100)
        self.tag_group.tagRemovedSignal.connect(self.remove_tag)
        self._layout.addWidget(self.new_tag_edit)
        self._layout.addWidget(self.tag_group)
        self.viewLayout.addLayout(self._layout)

        self._load_tags()

    def _load_tags(self):
        for tag in self.tag_service.get_tags():
            btn = self.tag_group.add_tag(tag.name, color=tag.color)
            btn.setToolTip(tag.notes)
            btn.installEventFilter(self)
            self._tag_map[tag.name] = tag.tag_id

    def add_tag(self):
        name = self.new_tag_edit.text().strip()
        if not name:
            return
        if self.tag_group.has_tag(name):
            MessageManager.send_info_message(f"{name} already exists!")
            return
        item = self.tag_service.create_tag(name)
        if item:
            btn = self.tag_group.add_tag(item.name, color=item.color)
            btn.setToolTip(item.notes)
            btn.installEventFilter(self)
            self._tag_map[item.name] = item.tag_id
        self.new_tag_edit.clear()

    def remove_tag(self, name: str):
        tag_id = self._tag_map.pop(name, None)
        if tag_id is not None:
            self.tag_service.remove_tag(tag_id)

    def eventFilter(self, obj, event):

        if isinstance(obj, TagPushButton) and event.type() == QEvent.ContextMenu:
            old_name = obj.text()
            tag_id = self._tag_map.get(old_name)
            dlg = TagEditDialog(old_name, obj.backgroundColor, obj.toolTip(), self._parent)
            if dlg.exec():
                new_name, color, notes = dlg.get_values()
                if not new_name:
                    return True
                if new_name != old_name and self.tag_group.has_tag(new_name):
                    MessageManager.send_info_message(f"{new_name} already exists!")
                    return True
                self.tag_changed = True
                self.tag_service.update_tag(tag_id, name=new_name, color=color, notes=notes)
                obj.setText(new_name)
                obj.setBackgroundColor(color)
                obj.setToolTip(notes)
                if new_name != old_name:
                    self.tag_group.tags[new_name] = self.tag_group.tags.pop(old_name)
                    self._tag_map[new_name] = self._tag_map.pop(old_name)
            return True
        return super().eventFilter(obj, event)


__all__ = [
    "AdvancedModelSearchDialog",
    "ModelInfoMessageBox",
    "ProjectInfoMessageBox",
    "TagEditDialog",
    "TagManageDialog",
    "_optional_float",
]
