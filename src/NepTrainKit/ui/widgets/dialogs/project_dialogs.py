#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Project, model registry, advanced search, and tag management dialogs."""

from typing import Any, Dict

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QDoubleValidator, QIntValidator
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
    CheckBox,
    ColorDialog,
    ComboBox,
    FluentIcon,
    LineEdit,
    MessageBoxBase,
    PrimaryPushButton,
    TextEdit,
    TitleLabel,
    TransparentToolButton,
)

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

        self._widget = QWidget(self)

        self.widget_layout = QGridLayout(self._widget)

        self.parent_combox = ComboBox(self._widget)
        self.project_name = LineEdit(self._widget)
        self.project_name.setPlaceholderText(self.tr("Project name"))

        self.project_note = TextEdit(self._widget)
        self.project_note.setMinimumSize(200, 100)
        self.project_note.setPlaceholderText(self.tr("Project notes"))
        self.widget_layout.addWidget(CaptionLabel(self.tr("Parent"), self), 0, 0)

        self.widget_layout.addWidget(self.parent_combox, 0, 1)

        self.widget_layout.addWidget(CaptionLabel(self.tr("Project name"), self), 1, 0)
        self.widget_layout.addWidget(self.project_name, 1, 1)
        self.widget_layout.addWidget(CaptionLabel(self.tr("Project notes"), self), 2, 0)
        self.widget_layout.addWidget(self.project_note, 2, 1)
        self.name_error = CaptionLabel(self.tr("Project name already exists."), self)
        self.widget_layout.addWidget(self.name_error, 3, 1)
        self.name_error.hide()
        self.project_name.textChanged.connect(self.name_error.hide)
        self.viewLayout.addWidget(self._widget)

    def validate(self):
        project_name = self.project_name.text().strip()
        duplicate = project_name in self.existing_names
        self.name_error.setVisible(duplicate)
        return bool(project_name) and not duplicate


class ModelInfoMessageBox(MessageBoxBase):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

        self._widget = QWidget(self)
        self.viewLayout.addWidget(self._widget)
        root = QVBoxLayout(self._widget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        titleBar = QFrame(self._widget)
        tLayout = QHBoxLayout(titleBar)
        tLayout.setContentsMargins(0, 0, 0, 0)
        tLayout.setSpacing(0)
        self.titleLabel = TitleLabel(self.tr("Create / edit model"), titleBar)

        self.titleLabel.setAlignment(Qt.AlignCenter)
        tLayout.addWidget(self.titleLabel)
        root.addWidget(titleBar)

        infoCard = QFrame(self._widget)
        info = QFormLayout(infoCard)
        info.setLabelAlignment(Qt.AlignRight)
        info.setHorizontalSpacing(5)
        info.setVerticalSpacing(2)

        self.parent_combox = ComboBox(infoCard)
        self.model_type_combox = ComboBox(infoCard)
        self.model_type_combox.addItems(["NEP"])
        self.model_name_edit = LineEdit(infoCard)
        self.model_name_edit.setPlaceholderText(self.tr("Model name"))

        info.addRow(CaptionLabel(self.tr("Parent"), self), self.parent_combox)
        info.addRow(CaptionLabel(self.tr("Type"), self), self.model_type_combox)
        info.addRow(CaptionLabel(self.tr("Name"), self), self.model_name_edit)

        rmseCard = QFrame(self._widget)
        rmse = QGridLayout(rmseCard)
        rmse.setContentsMargins(0, 0, 0, 0)
        rmse.setHorizontalSpacing(5)
        rmse.setVerticalSpacing(2)

        titleRmse = CaptionLabel(self.tr("Historical RMSE (unverified)"), self)
        tf = titleRmse.font()
        tf.setBold(True)
        titleRmse.setFont(tf)

        self.energy_spinBox = LineEdit(rmseCard)
        self.force_spinBox = LineEdit(rmseCard)
        self.virial_spinBox = LineEdit(rmseCard)

        validator = QDoubleValidator(bottom=-1e12, top=1e12, decimals=2)
        for w in (self.energy_spinBox, self.force_spinBox, self.virial_spinBox):
            w.setValidator(validator)
            w.setPlaceholderText("0.0")

        r = 0
        rmse.addWidget(titleRmse, r, 0, 1, 3)
        r += 1
        rmse.addWidget(CaptionLabel(self.tr("energy"), self), r, 0)
        rmse.addWidget(self.energy_spinBox, r, 1)
        rmse.addWidget(CaptionLabel("meV/atom", self), r, 2)
        r += 1
        rmse.addWidget(CaptionLabel(self.tr("force"), self), r, 0)
        rmse.addWidget(self.force_spinBox, r, 1)
        rmse.addWidget(CaptionLabel("meV/Å", self), r, 2)
        r += 1
        rmse.addWidget(CaptionLabel(self.tr("virial"), self), r, 0)
        rmse.addWidget(self.virial_spinBox, r, 1)
        rmse.addWidget(CaptionLabel("meV/atom", self), r, 2)
        r += 1
        rmse.setColumnStretch(1, 1)

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(2)
        row1.addWidget(infoCard, 2)
        row1.addWidget(rmseCard, 1)
        root.addLayout(row1)

        pathCard = QFrame(self._widget)
        path = QFormLayout(pathCard)
        path.setLabelAlignment(Qt.AlignRight)
        path.setHorizontalSpacing(5)
        path.setVerticalSpacing(3)

        structureRow = QWidget(pathCard)
        h = QHBoxLayout(structureRow)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(3)
        self.train_path_edit = LineEdit(structureRow)
        self.train_path_edit.setPlaceholderText(self.tr("NEP model file or folder"))
        self.train_path_edit.editingFinished.connect(self.check_path)
        browse = TransparentToolButton(FluentIcon.FOLDER_ADD, structureRow)
        browse.setFixedHeight(self.train_path_edit.sizeHint().height())
        browse.clicked.connect(self._pick_file)
        h.addWidget(self.train_path_edit, 1)
        h.addWidget(browse, 0)

        path.addRow(CaptionLabel(self.tr("Path"), self), structureRow)
        version_hint = CaptionLabel("编辑已保存的势：相同内容只更新路径；内容变化会创建新版本，保留原版本及结果。", pathCard)
        version_hint.setWordWrap(True)
        path.addRow(version_hint)

        root.addWidget(pathCard)

        tagsCard = QFrame(self._widget)
        tags = QFormLayout(tagsCard)
        tags.setLabelAlignment(Qt.AlignRight)
        tags.setHorizontalSpacing(0)
        tags.setVerticalSpacing(0)

        self.new_tag_edit = LineEdit(tagsCard)
        self.new_tag_edit.setPlaceholderText(self.tr("Enter the tag and press Enter"))
        self.new_tag_edit.returnPressed.connect(lambda: self.add_tag(self.new_tag_edit.text()))
        self.tag_group = TagGroup(parent=self)

        tags.addRow(CaptionLabel(self.tr("Tags"), self), self.new_tag_edit)
        tags.addRow(CaptionLabel(""), self.tag_group)
        root.addWidget(tagsCard)

        notesCard = QFrame(self._widget)
        notes = QFormLayout(notesCard)
        notes.setLabelAlignment(Qt.AlignRight)
        notes.setHorizontalSpacing(5)
        notes.setVerticalSpacing(0)

        self.model_note_edit = TextEdit(notesCard)
        self.model_note_edit.setPlaceholderText(self.tr("Model notes"))
        self.model_note_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        # self.model_note_edit.setMinimumHeight(30)

        notes.addRow(CaptionLabel(self.tr("Notes"), self), self.model_note_edit)
        root.addWidget(notesCard)

        root.addStretch(1)

    def _pick_file(self):
        path = call_path_dialog(self, self.tr("Select NEP model file"), "select", file_filter="NEP (*.txt);;All files (*)")

        if path:
            self.train_path_edit.setText(path)
            self.check_path()

    def add_tag(self, tag):
        if self.tag_group.has_tag(tag):
            MessageManager.send_info_message(self.tr("{tag} already exists!").format(tag=tag))
            return

        self.tag_group.add_tag(tag)

    def check_path(self):
        from NepTrainKit.core.validation.service import find_model_files

        models = find_model_files(self.train_path_edit.text())
        if len(models) != 1:
            MessageManager.send_message_box(self.tr("Choose one valid NEP model file; accuracy data is selected separately."))
            return
        self.train_path_edit.setText(str(models[0]))

    def get_dict(self):
        return dict(
            # project_id=self.,
            name=self.model_name_edit.text().strip(),
            model_type=self.model_type_combox.currentText(),
            model_path=self.train_path_edit.text().strip(),
            # model_file=path.joinpath("nep.txt"),
            # data_file=data_file,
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

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Advanced search - models"))
        # self.setDraggable(True)
        self.setModal(False)
        # self.resize(640, 520)
        self._build_ui()
        self._wire_events()

    # ---------- UI ----------
    def _build_ui(self):
        root = QVBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)
        self.viewLayout.addLayout(root)
        # Title
        titleBar = QFrame(self)
        tLay = QHBoxLayout(titleBar)
        tLay.setContentsMargins(0, 0, 0, 0)
        self.titleLabel = TitleLabel(self.tr("Advanced model search"), titleBar)
        # f = self.titleLabel.font(); f.setPointSize(f.pointSize() + 3); f.setBold(True)
        # self.titleLabel.setFont(f)
        self.titleLabel.setAlignment(Qt.AlignCenter)
        tLay.addWidget(self.titleLabel)
        root.addWidget(titleBar)

        formCard = QFrame(self)
        form = QFormLayout(formCard)
        form.setLabelAlignment(Qt.AlignRight)
        form.setHorizontalSpacing(3)
        form.setVerticalSpacing(3)

        self.projectIdsEdit = LineEdit(formCard)
        self.projectIdsEdit.setPlaceholderText(self.tr("e.g. 1 or 1,3,5"))
        self.includeDescendantsChk = CheckBox(self.tr("Include sub-projects"), formCard)
        self.includeDescendantsChk.setChecked(True)

        # Parent id
        self.parentIdEdit = LineEdit(formCard)
        self.parentIdEdit.setPlaceholderText(self.tr("None or integer"))
        self.parentIdEdit.setValidator(QIntValidator())

        self.nameContainsEdit = LineEdit(formCard)
        self.nameContainsEdit.setPlaceholderText(self.tr("contains in name"))
        self.notesContainsEdit = LineEdit(formCard)
        self.notesContainsEdit.setPlaceholderText(self.tr("contains in notes"))

        self.modelTypeCombo = ComboBox(formCard)
        self.modelTypeCombo.addItem(self.tr("<Any>"), userData=None)
        self.modelTypeCombo.addItem("NEP", userData="NEP")
        self.modelTypeCombo.addItem("DeepMD", userData="DeepMD")
        self.modelTypeCombo.addItem(self.tr("Other"), userData="Other")

        self.tagsAllEdit = LineEdit(formCard)
        self.tagsAllEdit.setPlaceholderText(self.tr("tag1, tag2 (AND)"))
        self.tagsAnyEdit = LineEdit(formCard)
        self.tagsAnyEdit.setPlaceholderText(self.tr("tag1, tag2 (OR)"))
        self.tagsNoneEdit = LineEdit(formCard)
        self.tagsNoneEdit.setPlaceholderText(self.tr("tag1, tag2 (NOT)"))

        self.orderAscChk = CheckBox(self.tr("Order by created_at ascending"), formCard)
        self.orderAscChk.setChecked(True)
        self.limitEdit = LineEdit(formCard)
        self.limitEdit.setPlaceholderText(self.tr("e.g. 100"))
        self.limitEdit.setValidator(QIntValidator(0, 10**9))
        self.offsetEdit = LineEdit(formCard)
        self.offsetEdit.setPlaceholderText(self.tr("e.g. 0"))
        self.offsetEdit.setValidator(QIntValidator(0, 10**9))

        form.addRow(CaptionLabel(self.tr("Project ID(s):"), self), self.projectIdsEdit)
        form.addRow(CaptionLabel("", self), self.includeDescendantsChk)
        form.addRow(CaptionLabel(self.tr("Parent ID:"), self), self.parentIdEdit)
        form.addRow(CaptionLabel(self.tr("Model type:"), self), self.modelTypeCombo)
        form.addRow(CaptionLabel(self.tr("Name contains:"), self), self.nameContainsEdit)
        form.addRow(CaptionLabel(self.tr("Notes contains:"), self), self.notesContainsEdit)
        form.addRow(CaptionLabel(self.tr("Tags (ALL):"), self), self.tagsAllEdit)
        form.addRow(CaptionLabel(self.tr("Tags (ANY):"), self), self.tagsAnyEdit)
        form.addRow(CaptionLabel(self.tr("Tags (NOT):"), self), self.tagsNoneEdit)
        form.addRow(CaptionLabel(self.tr("Order:"), self), self.orderAscChk)
        form.addRow(CaptionLabel(self.tr("Limit:"), self), self.limitEdit)
        form.addRow(CaptionLabel(self.tr("Offset:"), self), self.offsetEdit)

        root.addWidget(formCard)

        self.buttonLayout.removeWidget(self.yesButton)
        self.buttonLayout.removeWidget(self.cancelButton)
        self.yesButton.hide()
        self.cancelButton.hide()
        self.searchBtn = PrimaryPushButton(self.tr("Search"), self)
        self.resetBtn = PrimaryPushButton(self.tr("Reset"), self)
        self.closeBtn = PrimaryPushButton(self.tr("Close"), self)
        self.buttonLayout.addWidget(self.searchBtn)
        self.buttonLayout.addWidget(self.resetBtn)
        self.buttonLayout.addWidget(self.closeBtn)

        root.addStretch(1)

    def _wire_events(self):
        self.searchBtn.clicked.connect(self._emit_params)
        self.resetBtn.clicked.connect(self._on_reset)
        self.closeBtn.clicked.connect(self.reject)
        self.projectIdsEdit.returnPressed.connect(self._emit_params)
        self.nameContainsEdit.returnPressed.connect(self._emit_params)
        self.notesContainsEdit.returnPressed.connect(self._emit_params)
        self.tagsAllEdit.returnPressed.connect(self._emit_params)
        self.tagsAnyEdit.returnPressed.connect(self._emit_params)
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

    @staticmethod
    def _parse_project_ids(text: str) -> list[int]:
        if not text.strip():
            return []
        ids = []
        for part in text.split(","):
            p = part.strip()
            if not p:
                continue
            try:
                ids.append(int(p))
            except ValueError:
                pass
        return ids

    def build_params(self) -> Dict[str, Any]:
        """收集并返回与 search_models_advanced 对应的参数字典。"""
        project_ids = self._parse_project_ids(self.projectIdsEdit.text())
        model_type = self.modelTypeCombo.currentData()

        parent_text = self.parentIdEdit.text().strip()
        parent_id_val = int(parent_text) if parent_text.isdigit() else None

        params: Dict[str, Any] = dict(
            project_id=(project_ids[0] if len(project_ids) == 1 else (project_ids if project_ids else None)),
            include_descendants=self.includeDescendantsChk.isChecked(),
            parent_id=parent_id_val,
            name_contains=(self.nameContainsEdit.text().strip() or None),
            notes_contains=(self.notesContainsEdit.text().strip() or None),
            model_type=model_type,
            tags_all=self._split_csv(self.tagsAllEdit.text()),
            tags_any=self._split_csv(self.tagsAnyEdit.text()),
            tags_none=self._split_csv(self.tagsNoneEdit.text()),
            order_by_created_asc=self.orderAscChk.isChecked(),
        )

        limit_text = self.limitEdit.text().strip()
        if limit_text:
            params["limit"] = int(limit_text)
        offset_text = self.offsetEdit.text().strip()
        if offset_text:
            params["offset"] = int(offset_text)

        return params

    def _emit_params(self):
        params = self.build_params()
        self.searchRequested.emit(params)

    def _on_reset(self):
        self.projectIdsEdit.clear()
        self.includeDescendantsChk.setChecked(True)
        self.parentIdEdit.clear()
        self.modelTypeCombo.setCurrentIndex(0)
        self.nameContainsEdit.clear()
        self.notesContainsEdit.clear()
        self.tagsAllEdit.clear()
        self.tagsAnyEdit.clear()
        self.tagsNoneEdit.clear()
        self.orderAscChk.setChecked(True)
        self.limitEdit.clear()
        self.offsetEdit.clear()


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
