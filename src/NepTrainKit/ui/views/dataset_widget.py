"""Widgets for browsing and editing NEP model datasets."""

import os
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QItemSelectionModel, QModelIndex, QPoint, QSignalBlocker, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QMenu,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    ComboBox,
    PrimarySplitPushButton,
    SearchLineEdit,
    StrongBodyLabel,
    TogglePushButton,
    ToolButton,
    TransparentToolButton,
    CaptionLabel,
    FluentIcon,
    PushButton,
    RoundMenu,
    TreeView,
    setCustomStyleSheet,
)

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.dataset import DatasetManager
from NepTrainKit.core.dataset.services import ModelItem, ProjectItem
from NepTrainKit.core.validation.library import (
    Library, VIEWER_DEFAULT_MODEL_OPTION, VIEWER_MODEL_SECTION, get_library, sha256_bytes,
)
from NepTrainKit.core.validation.model_registry import resolve_local_model_path
from NepTrainKit.ui.widgets.project_registry import (
    RMSE_COLUMNS,
    RegistryDelegate,
    RegistryHeader,
    confirm_bulk_registry_deletion,
    confirm_registry_deletion,
    is_unrecorded_zero_rmse,
)
from NepTrainKit.ui.widgets.validation_model_picker import model_role
from NepTrainKit.ui.dialogs import call_path_dialog, defer_if_popup_active
from NepTrainKit.ui.messages import translate_runtime_error
from NepTrainKit.ui.widgets import (
    AdvancedModelSearchDialog,
    ModelInfoMessageBox,
    TagDelegate,
    TagManageDialog,
    TreeItem,
    TreeModel,
)


def _button_caption(button, caption, compact):
    """Keep icon-only Fluent buttons square when the toolbar contracts."""
    text = "" if compact else caption
    if button.text() != text:
        button.setText(text)
        style = 'QPushButton[hasIcon="true"] { padding: 0; min-width: 32px; max-width: 32px; }' if compact else ""
        setCustomStyleSheet(button, style, style)
    button.setAccessibleName(caption)


class _VersionTitle(StrongBodyLabel):
    def set_name(self, name):
        self.setToolTip(name)
        self.setText(self.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.set_name(self.toolTip())


class RegistryModel(TreeModel):
    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and section == 8 and self.registry.metric_index >= 0:
            col = self.registry.score_columns[self.registry.metric_index]
            if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
                return col["display_label"] + "\n" + col["set_name"]
        if orientation == Qt.Orientation.Horizontal and section in (3, 4, 5):
            if role == Qt.ItemDataRole.ToolTipRole:
                return self.registry.tr("Recorded RMSE")
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return Qt.AlignmentFlag.AlignCenter
        return super().headerData(section, orientation, role)

    def __init__(self, registry):
        super().__init__(registry)
        self.registry = registry

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid():
            page = self.registry
            key = index.internalPointer().data(0)
            model = page.model_item_dict[key]
            column = index.column()
            if column in (3, 4, 5):
                value = (model.energy, model.force, model.virial)[column - 3]
                if role == Qt.ItemDataRole.TextAlignmentRole:
                    return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                if role == Qt.ItemDataRole.ForegroundRole and value is None:
                    return QColor(palette.TEXT_MUTED)
                if role == Qt.ItemDataRole.FontRole and value is not None:
                    font = QFont(page._view.font())
                    font.setWeight(QFont.Weight.DemiBold)
                    return font
            if column == 7 and role == Qt.ItemDataRole.ForegroundRole:
                return QColor(palette.TEXT_SECONDARY)
            if role == Qt.ItemDataRole.ToolTipRole:
                if index.column() == 8:
                    return page.coverage_tooltip(key)
                if index.column() == 9:
                    return {"current": page.tr("Open validation"), "baseline": page.tr("Open validation"),
                            "compare": page.tr("Click to remove from comparison"), "hidden": page.tr("Add to comparison")}[page.role(key)]
                if not is_unrecorded_zero_rmse(model):
                    values = [("E", model.energy, "meV/atom"), ("F", model.force, "meV/Å"), ("V", model.virial, "meV/atom")]
                    metrics = "  ·  ".join(f"{name} {v:.4g} {unit}" for name, v, unit in values if v is not None)
                else:
                    metrics = ""
                source = model.accuracy_source
                if metrics and source:
                    group = source.get("group")
                    scope = {"train": page.tr("Training set"), "test": page.tr("Test set")}.get(group, group)
                    status = page.tr("Verified") if source["status"] == "verified" else page.tr("Unverified")
                    metrics += "\n" + " · ".join(filter(None, (scope, status)))
                elif metrics:
                    metrics += "\n" + page.tr("Source not recorded")
                elements_line = (
                    QCoreApplication.translate("ModelItemWidget", "Elements: {elements}").format(
                        elements=", ".join(model.elements)
                    )
                    if model.elements
                    else ""
                )
                dataset_path = (model.dataset_ref or {}).get("path", "")
                dataset_line = (
                    QCoreApplication.translate("ModelItemWidget", "Training data: {path}").format(
                        path=dataset_path
                    )
                    if dataset_path
                    else ""
                )
                return "\n".join(filter(None, [page.project_names.get(model.project_id), model.name,
                    elements_line, metrics, dataset_line, model.notes, ", ".join(tag.name for tag in model.tags), str(model.created_at or "")]))
            if role == Qt.ItemDataRole.DisplayRole:
                if index.column() == 8:
                    return " · ".join(filter(None, page.metric_text(key)))
                if index.column() == 9:
                    return page.role_caption(page.role(key))
        return super().data(index, role)


class ModelItemWidget(QWidget, DatasetManager):
    """Tree view widget that lists models grouped by project.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget used to anchor dialogs and menus.

    Attributes
    ----------
    model_item_dict : dict[int, ModelItem]
        Cache of loaded models for quick lookup by identifier.
    projectChangedSignal : Signal
        Emitted with a project identifier when the current selection changes.
    """

    model_item_dict: dict[int, ModelItem] = {}
    projectChangedSignal = Signal(int)
    modelsChanged = Signal(int)
    importRequested = Signal(str)
    validateModelRequested = Signal(int)
    compareModelRequested = Signal(int)
    compareSelectedRequested = Signal(list)
    openInShowNepRequested = Signal(int)
    roleRequested = Signal(int, str)
    manageProjectsRequested = Signal()
    statusSummaryChanged = Signal()

    def __init__(self, parent=None, *, running_model_ids=frozenset):
        """Configure the backing model, view, shortcuts, and context menu."""
        super().__init__(parent)
        self._parent = parent
        self.running_model_ids = running_model_ids
        self.search_params = None
        self.project: ProjectItem | None = None
        self.model_item_dict = {}
        self._active_popup_menu: RoundMenu | None = None
        self._sidebar_open = False
        self._sidebar_animating = False
        self._project_filter_rest_width = 132
        self._has_suites = False
        self.visible_count = 0
        self.selected_count = 0
        self._recorded_columns = set()
        self._detail_collapsed = False

        self._view = TreeView()
        self._view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._view.setMouseTracking(True)
        self._view.viewport().setMouseTracking(True)
        self._view.clicked.connect(self.item_clicked)
        self._view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        self.project_names = {}
        self.score_rows = {}
        self.current_id = self.baseline_id = None
        self.comparison_ids = set()
        self._roots = []
        self.metric_index = -1
        self._model = RegistryModel(self)
        self.score_columns = []
        self._view.setHeader(RegistryHeader(Qt.Orientation.Horizontal, self._view))
        self._view.setModel(self._model)
        self._model.setHeader(["ID", self.tr("Model / project"), self.tr("Architecture / elements"),
            *(f"{label} RMSE\n{unit}" for label, unit in RMSE_COLUMNS.values()), self.tr("Tags"), self.tr("Created at"),
            self.tr("Suite results"), self.tr("Comparison role")])
        self._view.setTreePosition(1)
        self._view.setUniformRowHeights(True)
        self._view.setIndentation(14)
        self._view.setColumnHidden(0, True)
        self._view.setColumnHidden(7, True)
        self._view.setItemDelegate(RegistryDelegate(self))
        self._view.setItemDelegateForColumn(6, TagDelegate(self._model))
        header = self._view.header()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(34)
        header.setSectionsClickable(True)
        header.setSortIndicatorClearable(True)
        header.setSortIndicatorShown(True)
        header.setSortIndicator(8, Qt.SortOrder.AscendingOrder)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        header.moveSection(header.visualIndex(8), header.visualIndex(6))
        self._column_widths = {2: 180, 6: 94, 8: 196, 9: 164}
        for col, (name, unit) in RMSE_COLUMNS.items():
            width = header.fontMetrics().horizontalAdvance(f"↑ {name} · {unit}") + 16
            self._column_widths[col] = max(112, width)
        for col, width in self._column_widths.items():
            header.resizeSection(col, width)
        self._view.setObjectName("modelRegistry")
        self._view.setStyleSheet(f"""
            QTreeView#modelRegistry {{background:white; border:1px solid {palette.BORDER}; border-radius:10px;
                outline:none; selection-background-color:{palette.ACCENT_SOFT}; selection-color:{palette.TEXT_PRIMARY};}}
            QTreeView#modelRegistry::item {{border-radius:0; border-bottom:1px solid {palette.BORDER_SUBTLE}; padding:0 6px;}}
            QTreeView#modelRegistry::item:hover {{background:{palette.SURFACE_SUBTLE};}}
            QTreeView#modelRegistry::item:selected {{background:{palette.ACCENT_SOFT}; color:{palette.TEXT_PRIMARY};}}
            QHeaderView::section {{background:{palette.SURFACE_SUBTLE}; color:{palette.TEXT_SECONDARY};
                border:none; border-bottom:1px solid {palette.BORDER}; padding:6px 10px; font-weight:600;}}
        """)

        self.create_menu()
        self._layout = QVBoxLayout(self)
        self._layout.setSpacing(10)
        self._layout.setContentsMargins(14, 12, 14, 12)
        panel = QFrame(self)
        panel.setObjectName("registryControls")
        panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        panel.setMinimumWidth(480)
        panel.setStyleSheet(f"#registryControls {{background:white; border:1px solid {palette.BORDER}; border-radius:10px;}}")
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(0)

        toolbar_wrap = QWidget(panel)
        toolbar = QHBoxLayout(toolbar_wrap)
        toolbar.setContentsMargins(14, 10, 14, 9)
        toolbar.setSpacing(8)
        self.manage_projects = TogglePushButton(FluentIcon.FOLDER, self.tr("Projects"), toolbar_wrap)
        self.manage_projects.setFixedHeight(32)
        self.manage_projects.setToolTip(self.tr("Show or hide the project sidebar"))
        self.manage_projects.clicked.connect(self.manageProjectsRequested)
        toolbar.addWidget(self.manage_projects)
        title = StrongBodyLabel(self.tr("Potential Library"), toolbar_wrap)
        title.setStyleSheet(f"font-size:16px; font-weight:650; color:{palette.TEXT_PRIMARY}; padding-left:2px;")
        self.title_label = title
        toolbar.addWidget(title)
        self.count_label = CaptionLabel(toolbar_wrap)
        self.count_label.setStyleSheet(
            f"color:{palette.TEXT_SECONDARY}; background:#F1F5F9;"
            f" border:none; border-radius:10px; padding:2px 9px; font-size:12px; font-weight:600;"
        )
        toolbar.addWidget(self.count_label)
        toolbar.addStretch()
        self.compare_selected_button = PushButton(FluentIcon.SYNC, self.tr("Compare selected"), toolbar_wrap)
        self.compare_selected_button.setFixedHeight(32)
        self.compare_selected_button.setToolTip(
            self.tr("Compare all selected potentials together in Model Validation")
        )
        self.compare_selected_button.clicked.connect(self.compare_selected_models)
        self.compare_selected_button.hide()
        toolbar.addWidget(self.compare_selected_button)
        self.batch_actions_button = PushButton(FluentIcon.MORE, self.tr("Batch actions"), toolbar_wrap)
        self.batch_actions_button.setFixedHeight(32)
        self.batch_actions_button.setToolTip(
            self.tr("Move, tag, or delete all selected potentials")
        )
        self.batch_actions_button.clicked.connect(
            lambda _checked=False: self._show_batch_actions_menu()
        )
        self.batch_actions_button.hide()
        toolbar.addWidget(self.batch_actions_button)
        self.tags_button = PushButton(FluentIcon.TAG, self.tr("Tags"), toolbar_wrap)
        self.tags_button.setFixedHeight(32)
        self.tags_button.setToolTip(self.tr("Manage tags"))
        self.tags_button.clicked.connect(self.manage_tags)
        toolbar.addWidget(self.tags_button)
        self.open_validation = PushButton(FluentIcon.PLAY, self.tr("Open validation"), toolbar_wrap)
        self.open_validation.setFixedHeight(32)
        toolbar.addWidget(self.open_validation)
        self.new_model_button = PrimarySplitPushButton(FluentIcon.ADD, self.tr("New model"), toolbar_wrap)
        self.new_model_button.setFixedHeight(32)
        self._import_split_menu = RoundMenu(parent=self)
        import_file_action = Action(FluentIcon.DOCUMENT, self.tr("Import model file…"), self._import_split_menu)
        import_file_action.triggered.connect(lambda _checked=False: self.create_model(modify=False))
        self._import_split_menu.addAction(import_file_action)
        import_folder_action = Action(FluentIcon.FOLDER_ADD, self.tr("Scan folder to import…"), self._import_split_menu)
        import_folder_action.triggered.connect(lambda _checked=False: self.import_model_folder())
        self._import_split_menu.addAction(import_folder_action)
        self.new_model_button.setFlyout(self._import_split_menu)
        toolbar.addWidget(self.new_model_button)
        toolbar_sep = QFrame(toolbar_wrap)
        toolbar_sep.setFrameShape(QFrame.Shape.VLine)
        toolbar_sep.setFixedSize(1, 18)
        toolbar_sep.setStyleSheet(f"background:{palette.BORDER}; border:none;")
        toolbar.addWidget(toolbar_sep)
        self.detail_toggle_button = TransparentToolButton(FluentIcon.INFO, toolbar_wrap)
        self.detail_toggle_button.setObjectName("detailToggleButton")
        self.detail_toggle_button.setFixedSize(32, 32)
        self.detail_toggle_button.setCheckable(True)
        self.detail_toggle_button.setChecked(True)
        self.detail_toggle_button.setStyleSheet(
            f"#detailToggleButton {{ border-radius: 6px; border: 1px solid transparent; background: transparent; }}"
            f"#detailToggleButton:hover {{ background: {palette.SURFACE_SUBTLE}; }}"
            f"#detailToggleButton:checked {{ background: {palette.ACCENT_SOFT}; border: 1px solid {palette.ACCENT_BORDER}; }}"
        )
        self.detail_toggle_button.setAccessibleName(self.tr("Toggle details panel"))
        self.detail_toggle_button.setToolTip(self.tr("Show or hide selected potential details"))
        self.detail_toggle_button.clicked.connect(self._toggle_detail_card)
        toolbar.addWidget(self.detail_toggle_button)
        controls.addWidget(toolbar_wrap)

        toolbar_divider = QFrame(panel)
        toolbar_divider.setFrameShape(QFrame.Shape.HLine)
        toolbar_divider.setFixedHeight(1)
        toolbar_divider.setStyleSheet("background: #F1F5F9; border: none;")
        controls.addWidget(toolbar_divider)

        filters_wrap = QWidget(panel)
        filters = QHBoxLayout(filters_wrap)
        filters.setContentsMargins(14, 9, 14, 10)
        filters.setSpacing(8)
        self.project_filter = ComboBox(filters_wrap)
        self.project_filter.setFixedHeight(32)
        self.project_filter.setAccessibleName(self.tr("Project"))
        self.project_filter.setMinimumWidth(116)
        self.project_filter.setMaximumWidth(185)
        self.quick_search = SearchLineEdit(filters_wrap)
        self.quick_search.setFixedHeight(32)
        self.quick_search.setMinimumWidth(120)
        self.quick_search.setPlaceholderText(
            self.tr("Search name, project, elements, tags, or notes")
        )
        self.quick_search.setAccessibleName(self.quick_search.placeholderText())
        self.quick_search.textChanged.connect(self._filter_rows)
        self.advanced_search_button = ToolButton(FluentIcon.FILTER, filters_wrap)
        self.advanced_search_button.setFixedSize(32, 32)
        self.advanced_search_button.setAccessibleName(self.tr("Advanced search"))
        self.advanced_search_button.setToolTip(self.tr("Advanced search (periodic table & tags)"))
        self.advanced_search_button.clicked.connect(self.show_search_dialog)
        self.tag_filter = ComboBox(filters_wrap)
        self.tag_filter.setFixedHeight(32)
        self.tag_filter.setAccessibleName(self.tr("Tag"))
        self.tag_filter.setMinimumWidth(104)
        self.tag_filter.setMaximumWidth(148)
        self.tag_filter.addItem(self.tr("All tags"), userData=None)
        self.tag_filter.currentIndexChanged.connect(self._filter_rows)
        self.comparing_only_button = TogglePushButton(FluentIcon.VIEW, self.tr("Comparing"), filters_wrap)
        self.comparing_only_button.setFixedHeight(32)
        self.comparing_only_button.setToolTip(self.tr("Show only potentials currently in validation comparison"))
        self.comparing_only_button.toggled.connect(self._filter_rows)
        self.comparing_only_button.hide()
        self._filter_sep = QFrame(filters_wrap)
        self._filter_sep.setFrameShape(QFrame.Shape.VLine)
        self._filter_sep.setFixedSize(1, 18)
        self._filter_sep.setStyleSheet(f"background:{palette.BORDER}; border:none;")
        self.suite_label = CaptionLabel(self.tr("Validation suite"), filters_wrap)
        self.suite_label.setStyleSheet(f"color:{palette.TEXT_MUTED}; font-size:12px; font-weight:500;")
        self.suite_filter = ComboBox(filters_wrap)
        self.suite_filter.setFixedHeight(32)
        self.suite_filter.setAccessibleName(self.suite_label.text())
        self.suite_filter.setMinimumWidth(108)
        self.suite_filter.setMaximumWidth(190)
        for combo in (self.suite_filter, self.project_filter):
            combo.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.tag_filter.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        filters.addWidget(self.project_filter)
        filters.addWidget(self.quick_search, 1)
        filters.addWidget(self.advanced_search_button)
        filters.addWidget(self.tag_filter)
        filters.addWidget(self.comparing_only_button)
        filters.addWidget(self._filter_sep)
        filters.addWidget(self.suite_label)
        filters.addWidget(self.suite_filter)
        self.metric_button = PushButton(FluentIcon.ALIGNMENT, self.tr("Choose metric"), filters_wrap)
        self.metric_button.setFixedHeight(32)
        self.metric_button.clicked.connect(self._choose_metric)
        self.metric_button.setEnabled(False)
        filters.addWidget(self.metric_button)
        controls.addWidget(filters_wrap)
        self.filter_summary = QWidget(panel)
        summary = QHBoxLayout(self.filter_summary)
        summary.setContentsMargins(14, 0, 14, 8)
        self.filter_caption = CaptionLabel(self.filter_summary)
        self.filter_caption.setTextFormat(Qt.TextFormat.PlainText)
        self.filter_caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        summary.addWidget(self.filter_caption, 1)
        self.clear_filters_button = PushButton(FluentIcon.CLOSE, self.tr("Clear filters"), self.filter_summary)
        self.clear_filters_button.setFixedHeight(28)
        self.clear_filters_button.clicked.connect(self._clear_filters)
        summary.addWidget(self.clear_filters_button)
        controls.addWidget(self.filter_summary)
        self.filter_summary.hide()
        self._layout.addWidget(panel)
        self._layout.addWidget(self._view, 1)
        self._init_detail_card()
        self._layout.addWidget(self.detail_card)
        self.empty_hint = CaptionLabel(self._view.viewport())
        self.empty_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setStyleSheet(f"color:{palette.TEXT_SECONDARY};")
        hint_layout = QVBoxLayout(self._view.viewport())
        hint_layout.addWidget(self.empty_hint, 0, Qt.AlignmentFlag.AlignCenter)
        self._model.modelReset.connect(self._refresh_empty_hint)
        self.new_model_button.clicked.connect(lambda: self.create_model(modify=False))
        self._view.selectionModel().currentChanged.connect(self._update_action_state)
        self._view.selectionModel().selectionChanged.connect(self._update_action_state)
        self._view.setExpandsOnDoubleClick(False)
        self._view.doubleClicked.connect(self._open_version)
        self._update_action_state()
        self.search_shortcut = QShortcut(QKeySequence.StandardKey.Find, self, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.search_shortcut.activated.connect(self.quick_search.setFocus)
        self.role_shortcut = QShortcut(QKeySequence("Space"), self._view)
        self.role_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.role_shortcut.activated.connect(self._selected_role_menu)
        header.sortIndicatorChanged.connect(lambda *_: self.add_models_to_table(self._roots))

    def _init_detail_card(self) -> None:
        self.detail_card = QFrame(self)
        self.detail_card.setObjectName("registryDetailCard")
        self.detail_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.detail_card.setStyleSheet(
            f"#registryDetailCard {{background:white; border:1px solid {palette.BORDER}; border-radius:10px;}}"
        )
        layout = QVBoxLayout(self.detail_card)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header_wrap = QWidget(self.detail_card)
        header = QHBoxLayout(header_wrap)
        header.setContentsMargins(14, 9, 10, 9)
        header.setSpacing(6)
        self.detail_title = _VersionTitle(header_wrap)
        self.detail_title.setStyleSheet(
            f"font-size:13.5px; font-weight:650; color:{palette.TEXT_PRIMARY};"
        )
        self.detail_arch_pill = CaptionLabel(header_wrap)
        self.detail_arch_pill.setStyleSheet(
            f"background:#F1F5F9; color:{palette.TEXT_SECONDARY};"
            f" border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600;"
        )
        self.detail_status_pill = CaptionLabel(header_wrap)
        self.detail_meta = CaptionLabel(header_wrap)
        self.detail_meta.setStyleSheet(f"color:{palette.TEXT_MUTED}; font-size:11.5px; padding-left:2px;")
        for label in (self.detail_title, self.detail_arch_pill, self.detail_meta, self.detail_status_pill):
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.detail_arch_pill.setMaximumWidth(225)
        header.addWidget(self.detail_title, 1)
        header.addWidget(self.detail_arch_pill)
        header.addWidget(self.detail_status_pill)

        self.detail_model_dir_btn = PushButton(FluentIcon.FOLDER, self.tr("Model folder"), header_wrap)
        self.detail_model_dir_btn.setFixedHeight(28)
        self.detail_model_dir_btn.clicked.connect(self.open_folder)
        self.detail_copy_path_btn = TransparentToolButton(FluentIcon.COPY, header_wrap)
        self.detail_copy_path_btn.setFixedSize(28, 28)
        self.detail_copy_path_btn.setToolTip(self.tr("Copy model path"))
        self.detail_copy_path_btn.clicked.connect(self._copy_selected_model_path)
        self.detail_dataset_dir_btn = PushButton(FluentIcon.DOCUMENT, self.tr("Training data"), header_wrap)
        self.detail_dataset_dir_btn.setFixedHeight(28)
        self.detail_dataset_dir_btn.clicked.connect(self.open_dataset_folder)

        sep1 = QFrame(header_wrap)
        sep1.setFrameShape(QFrame.Shape.VLine)
        sep1.setFixedSize(1, 16)
        sep1.setStyleSheet(f"background:{palette.BORDER}; border:none;")

        self.detail_show_nep_btn = PushButton(FluentIcon.VIEW, self.tr("Show NEP"), header_wrap)
        self.detail_show_nep_btn.setFixedHeight(28)
        self.detail_show_nep_btn.clicked.connect(self.open_in_show_nep)
        self.detail_edit_btn = PushButton(FluentIcon.EDIT, self.tr("Edit"), header_wrap)
        self.detail_edit_btn.setFixedHeight(28)
        self.detail_edit_btn.clicked.connect(lambda: self.create_model(modify=True))

        sep2 = QFrame(header_wrap)
        sep2.setFrameShape(QFrame.Shape.VLine)
        sep2.setFixedSize(1, 16)
        sep2.setStyleSheet(f"background:{palette.BORDER}; border:none;")

        self.detail_close_btn = TransparentToolButton(FluentIcon.CLOSE, header_wrap)
        self.detail_close_btn.setFixedSize(26, 26)
        self.detail_close_btn.setToolTip(self.tr("Hide details panel"))
        self.detail_close_btn.clicked.connect(self._collapse_detail_card)

        header.addWidget(self.detail_model_dir_btn)
        header.addWidget(self.detail_copy_path_btn)
        header.addWidget(self.detail_dataset_dir_btn)
        header.addWidget(sep1)
        header.addWidget(self.detail_show_nep_btn)
        header.addWidget(self.detail_edit_btn)
        header.addWidget(sep2)
        header.addWidget(self.detail_close_btn)
        layout.addWidget(header_wrap)

        divider = QFrame(self.detail_card)
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFixedHeight(1)
        divider.setStyleSheet("background: #F1F5F9; border: none;")
        layout.addWidget(divider)

        body_wrap = QFrame(self.detail_card)
        body_wrap.setObjectName("registryDetailBody")
        body_wrap.setStyleSheet(
            "#registryDetailBody { background: #FAFBFD; border: none;"
            " border-bottom-left-radius: 9px; border-bottom-right-radius: 9px; }"
        )
        body = QHBoxLayout(body_wrap)
        body.setContentsMargins(14, 7, 14, 8)
        body.setSpacing(8)
        note_tag = CaptionLabel(self.tr("Notes"), body_wrap)
        note_tag.setStyleSheet(
            f"background:#EEF2F6; color:{palette.TEXT_SECONDARY};"
            f" border-radius:4px; padding:1px 6px; font-size:11px; font-weight:600;"
        )
        self.detail_notes = CaptionLabel(body_wrap)
        self.detail_notes.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_notes.setWordWrap(True)
        self.detail_notes.setStyleSheet(f"color:{palette.TEXT_PRIMARY}; font-size:12px;")
        body.addWidget(note_tag, 0, Qt.AlignmentFlag.AlignTop)
        body.addWidget(self.detail_notes, 1)
        body.addWidget(self.detail_meta)
        layout.addWidget(body_wrap)
        self.detail_card.hide()

    def _toggle_detail_card(self, checked: bool) -> None:
        self._detail_collapsed = not bool(checked)
        self._refresh_detail_card()

    def _collapse_detail_card(self) -> None:
        self._detail_collapsed = True
        self.detail_toggle_button.blockSignals(True)
        self.detail_toggle_button.setChecked(False)
        self.detail_toggle_button.blockSignals(False)
        self.detail_card.hide()

    def _copy_selected_model_path(self) -> None:
        model = self.model_item_dict.get(self._selected_model_id())
        if model is None:
            return
        path = model.source_path or model.model_path or ""
        if not path:
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(path)
        MessageManager.send_success_message(self.tr("Copied path to clipboard"))

    def _refresh_detail_card(self) -> None:
        selected_ids = self.selected_model_ids()
        if self._detail_collapsed or len(selected_ids) != 1 or not self._current_index().isValid():
            self.detail_card.hide()
            return
        model = self.model_item_dict.get(selected_ids[0])
        if model is None:
            self.detail_card.hide()
            return
        self.detail_title.set_name(model.name)
        arch_parts = [(model.model_kind or model.model_type).upper()]
        if model.elements:
            arch_parts.append(", ".join(model.elements))
        self.detail_arch_pill.setText(" · ".join(arch_parts))
        self.detail_arch_pill.setToolTip(self.detail_arch_pill.text())
        if model.content_hash and not self._snapshot_exists(model):
            self.detail_status_pill.setText(self.tr("Snapshot missing"))
            self.detail_status_pill.setStyleSheet(
                f"background:{palette.WARNING_SOFT}; color:{palette.WARNING_STRONG};"
                f" border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600;"
            )
        elif model.content_hash:
            self.detail_status_pill.setText(self.tr("Snapshotted"))
            self.detail_status_pill.setStyleSheet(
                f"background:{palette.ACCENT_SOFT}; color:{palette.ACCENT_PRESSED};"
                f" border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600;"
            )
        else:
            self.detail_status_pill.setText(self.tr("Path only"))
            self.detail_status_pill.setStyleSheet(
                f"background:#F1F5F9; color:{palette.TEXT_MUTED};"
                f" border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600;"
            )

        meta_parts = []
        if model.data_size is not None and model.data_size > 0:
            meta_parts.append(self.tr("{count} frames").format(count=model.data_size))
        if model.created_at is not None:
            meta_parts.append(model.created_at.strftime("%Y-%m-%d"))
        source = model.accuracy_source
        if source:
            group = source.get("group")
            scope = {"train": self.tr("Training set"), "test": self.tr("Test set")}.get(group, group)
            status = self.tr("Verified") if source.get("status") == "verified" else self.tr("Unverified")
            meta_parts.append(" · ".join(filter(None, (scope, status))))
        self.detail_meta.setText("  ·  ".join(meta_parts))
        self.detail_meta.setToolTip(self.detail_meta.text())
        self.detail_meta.setVisible(bool(meta_parts))

        note_text = (model.notes or "").strip()
        if note_text:
            self.detail_notes.setStyleSheet(f"color:{palette.TEXT_PRIMARY}; font-size:12px;")
            self.detail_notes.setText(note_text.replace("\n", "  "))
        else:
            self.detail_notes.setStyleSheet(f"color:{palette.TEXT_MUTED}; font-size:12px;")
            self.detail_notes.setText(self.tr("No notes recorded yet — click Edit to add notes or training dataset path."))

        self.detail_show_nep_btn.setEnabled(self.open_show_nep_button.isEnabled())
        model_path = model.source_path or model.model_path or ""
        self.detail_model_dir_btn.setEnabled(bool(model_path))
        self.detail_model_dir_btn.setToolTip(model_path)
        self.detail_copy_path_btn.setEnabled(bool(model_path))
        dataset_path = (model.dataset_ref or {}).get("path", "")
        self.detail_dataset_dir_btn.setVisible(bool(dataset_path))
        self.detail_dataset_dir_btn.setToolTip(dataset_path)
        self.detail_card.show()

    def set_sidebar_open(self, opened: bool, *, animating: bool = False) -> None:
        """Keep the Projects toggle button highlighted, hide duplicate project dropdown, and align card gutter."""
        opened = bool(opened)
        self._sidebar_open = opened
        self._sidebar_animating = bool(animating)
        self.manage_projects.blockSignals(True)
        self.manage_projects.setChecked(opened)
        self.manage_projects.blockSignals(False)
        if not animating:
            self._layout.setContentsMargins(6 if opened else 14, 12, 14, 12)
            self.project_filter.setMinimumWidth(116)
            self.project_filter.setMaximumWidth(185)
            self.project_filter.setVisible(not opened)

    def begin_sidebar_animation(self) -> None:
        self._sidebar_animating = True
        if not self.project_filter.isHidden() and self.project_filter.width() >= 90:
            self._project_filter_rest_width = self.project_filter.width()

    def set_sidebar_progress(self, progress: float) -> None:
        """Interpolate gutter margin and project dropdown width smoothly alongside the sidebar slide."""
        p = max(0.0, min(1.0, float(progress)))
        left_margin = int(round(14 - 8 * p))
        self._layout.setContentsMargins(left_margin, 12, 14, 12)
        pf_w = int(round(self._project_filter_rest_width * (1.0 - p)))
        if pf_w <= 6:
            self.project_filter.hide()
        else:
            self.project_filter.setMinimumWidth(0)
            self.project_filter.setMaximumWidth(pf_w)
            self.project_filter.show()

    def set_has_suites(self, has_suites: bool) -> None:
        """Show suite comparison controls and Suite results column only when at least one suite exists."""
        self._has_suites = bool(has_suites)
        self._apply_responsive_layout(self.width())

    def _apply_responsive_layout(self, width: int) -> None:
        # Reserve space for the name, comparison role and scroll bar before adding optional columns.
        remaining = width - self._view.columnWidth(9) - 230
        for col in (8, 4, 3, 5, 2, 6):
            available = (self._has_suites and self.metric_index >= 0 if col == 8
                         else col == 2 or col in self._recorded_columns)
            if col == 8:
                col_width = max(196, min(remaining, self._column_widths[col]))
            else:
                col_width = self._view.columnWidth(col) or self._column_widths[col]
                self._column_widths[col] = col_width
            show = available and col_width <= remaining
            self._view.setColumnHidden(col, not show)
            if show:
                if col == 8 and self._view.columnWidth(col) != col_width:
                    self._view.setColumnWidth(col, col_width)
                remaining -= col_width
        if not self._sidebar_animating:
            self.project_filter.setVisible(not self._sidebar_open)
        self.tag_filter.setVisible(width >= 960 and self.tag_filter.count() > 1)
        self.comparing_only_button.setVisible(self._has_comparison() and width >= 760)
        self._update_filter_summary()
        self._filter_sep.setVisible(self._has_suites and width >= 780)
        self.suite_label.setVisible(self._has_suites and width >= 1080)
        self.suite_filter.setVisible(self._has_suites)
        self.metric_button.setVisible(self._has_suites)
        _button_caption(self.metric_button, self.tr("Choose metric"), width < 840)
        self.metric_button.setToolTip(self.tr("Choose metric"))
        multi_active = not self.compare_selected_button.isHidden()
        self.title_label.setVisible(width >= (1060 if multi_active else 870))
        self.count_label.setVisible(width >= 570 or not multi_active)
        _button_caption(self.batch_actions_button, self.tr("Batch actions"), width < 920)
        self.open_validation.setVisible(not multi_active or width >= 840)
        self.detail_toggle_button.setVisible(not multi_active)
        for button, name in (
            (self.detail_model_dir_btn, self.tr("Model folder")),
            (self.detail_dataset_dir_btn, self.tr("Training data")),
            (self.detail_edit_btn, self.tr("Edit")),
        ):
            _button_caption(button, name, width < 1020)
        self.detail_edit_btn.setToolTip(self.tr("Edit"))
        self.detail_arch_pill.setVisible(width >= 770)
        _button_caption(self.detail_show_nep_btn, self.tr("Show NEP"), width < 625)
        self.detail_show_nep_btn.setToolTip(self.tr("Show NEP"))
        self.tags_button.setVisible((not multi_active) and width >= 760)
        self.tags_button.setText(self.tr("Tags"))
        self.tags_button.setAccessibleName(self.tr("Manage tags"))
        self.tags_button.setToolTip(self.tr("Manage tags"))
        for button, name in (
            (self.manage_projects, self.tr("Projects")),
            (self.open_validation, self.tr("Open validation")),
        ):
            _button_caption(button, name, width < 740)
            button.setToolTip(name)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_layout(event.size().width())

    def _has_comparison(self):
        return self.current_id is not None or self.baseline_id is not None or bool(self.comparison_ids)

    def _update_filter_summary(self):
        parts = []
        if self.search_params is not None:
            params = self.search_params
            parts.append(self.tr("Advanced search"))
            parts.append(self.project_names.get(params.get("project_id"), ""))
            parts.extend(params.get("elements_all") or [])
            for key, sign in (("tags_all", "+"), ("tags_any", "+"), ("tags_none", "−")):
                parts.extend(sign + tag for tag in params.get(key) or [])
        if self.tag_filter.isHidden() and self.tag_filter.currentData():
            parts.append(self.tr("Tag") + " · " + self.tag_filter.currentText())
        if self.comparing_only_button.isHidden() and self.comparing_only_button.isChecked():
            parts.append(self.tr("Comparing"))
        self.filter_summary.setVisible(bool(parts))
        caption = "  ·  ".join(filter(None, parts))
        self.filter_caption.setText(caption)
        self.filter_caption.setToolTip(caption)

    def _clear_filters(self):
        with QSignalBlocker(self.quick_search), QSignalBlocker(self.tag_filter), QSignalBlocker(self.comparing_only_button):
            self.quick_search.clear()
            self.tag_filter.setCurrentIndex(0)
            self.comparing_only_button.setChecked(False)
        if self.search_params is not None:
            self.project_filter.setCurrentIndex(0)
        else:
            self._filter_rows()

    def _refresh_inline_filters(self) -> None:
        self._recorded_columns = {
            col for model in self.model_item_dict.values() if not is_unrecorded_zero_rmse(model)
            for col, value in enumerate((model.energy, model.force, model.virial), 3) if value is not None
        }
        tags = sorted(
            {tag.name for model in self.model_item_dict.values() for tag in model.tags if tag.name},
            key=str.casefold,
        )
        if tags:
            self._recorded_columns.add(6)
        selected_tag = self.tag_filter.currentData()
        self.tag_filter.blockSignals(True)
        self.tag_filter.clear()
        self.tag_filter.addItem(self.tr("All tags"), userData=None)
        for tag_name in tags:
            self.tag_filter.addItem(tag_name, userData=tag_name)
        self.tag_filter.setCurrentIndex(max(0, self.tag_filter.findData(selected_tag)))
        self.tag_filter.blockSignals(False)

        self.tag_filter.setVisible(self.width() >= 960 and self.tag_filter.count() > 1)

    def _filter_rows(self, *_):
        tokens = self.quick_search.text().strip().casefold().split()
        selected_tag = self.tag_filter.currentData()
        comparing_only = self.comparing_only_button.isChecked()
        has_filter = bool(tokens or selected_tag or comparing_only or self.search_params is not None)
        count = 0

        def visit(parent):
            nonlocal count
            visible = False
            for row in range(self._model.rowCount(parent)):
                idx = self._model.index(row, 0, parent)
                obj = self.model_item_dict[idx.internalPointer().data(0)]
                haystack = " ".join(
                    (
                        self.project_names.get(obj.project_id, ""),
                        obj.name,
                        obj.model_kind or "",
                        obj.model_type or "",
                        " ".join(obj.elements),
                        " ".join(tag.name for tag in obj.tags),
                        obj.notes or "",
                    )
                ).casefold()
                match = all(token in haystack for token in tokens)
                if match and selected_tag:
                    match = any(tag.name == selected_tag for tag in obj.tags)
                if match and comparing_only:
                    match = self.role(obj.model_id) != "hidden"
                child_match = visit(idx)
                self._view.setRowHidden(row, parent, not (match or child_match))
                if child_match and has_filter:
                    self._view.expand(idx)
                count += int(match)
                visible |= match or child_match
            return visible

        visit(QModelIndex())
        self.visible_count = count
        self.count_label.setText(self.tr("1 version") if count == 1 else self.tr("{count} versions").format(count=count))
        self._refresh_empty_hint()
        if has_filter and not count:
            self.empty_hint.setText(self.tr("No matching potentials"))
            self.empty_hint.show()
        selection = self._view.selectionModel()
        with QSignalBlocker(selection):
            for index in selection.selectedRows(0):
                if self._view.isRowHidden(index.row(), index.parent()):
                    selection.select(index, QItemSelectionModel.Deselect | QItemSelectionModel.Rows)
            current = self._view.currentIndex()
            if current.isValid() and self._view.isRowHidden(current.row(), current.parent()):
                visible = selection.selectedRows(1)
                selection.setCurrentIndex(visible[0] if visible else QModelIndex(), QItemSelectionModel.NoUpdate)
        self._update_action_state()

    def role(self, key):
        return model_role(key, self.current_id, self.baseline_id, self.comparison_ids)

    def role_caption(self, role):
        return {"current": self.tr("Current model"), "baseline": self.tr("Baseline model"),
                "compare": self.tr("In comparison"), "hidden": self.tr("+ Compare")}[role]

    def set_suite_results(self, rows, columns):
        previous = self.score_columns[self.metric_index] if self.metric_index >= 0 else None
        self.score_rows = {r["model_id"]: r for r in rows}
        self.score_columns = columns
        selected = next((i for i, col in enumerate(columns) if previous and
                         (col["set_id"], col["metric"]) == (previous["set_id"], previous["metric"])), None)
        if selected is None:
            selected = max(range(len(columns)), default=-1,
                           key=lambda i: sum(r["cells"][i]["value"] is not None for r in rows
                                             if r["model_id"] in self.model_item_dict))
        self.metric_button.setEnabled(bool(columns))
        self._select_metric(selected)
        if self.comparing_only_button.isChecked() and not self._has_comparison():
            self.comparing_only_button.setChecked(False)
        elif self.comparing_only_button.isChecked():
            self._filter_rows()
        else:
            self._apply_responsive_layout(self.width())
            self.statusSummaryChanged.emit()

    def _choose_metric(self):
        menu = RoundMenu(parent=self)
        sections = {}
        columns = self.score_columns
        for i, col in enumerate(columns):
            if col["set_id"] not in sections:
                submenu = RoundMenu(col["set_name"], menu)
                menu.addMenu(submenu)
                sections[col["set_id"]] = submenu
            label = col["display_label"] + ("  " + col["unit"] if col["unit"] else "")
            action = Action(
                FluentIcon.ACCEPT if i == self.metric_index else FluentIcon.ALIGNMENT,
                label,
                sections[col["set_id"]],
            )
            action.setCheckable(True)
            action.setChecked(i == self.metric_index)
            action.setData(i)
            action.triggered.connect(lambda _checked=False, idx=i: self._choose_metric_action(columns, idx))
            sections[col["set_id"]].addAction(action)
        self._show_popup_menu(menu, self.metric_button.mapToGlobal(self.metric_button.rect().bottomLeft()))

    def _cleanup_popup_menu(self, menu: RoundMenu) -> None:
        if self._active_popup_menu is menu:
            self._active_popup_menu = None
        menu.deleteLater()

    def _show_popup_menu(self, menu: RoundMenu, position: QPoint) -> None:
        previous = self._active_popup_menu
        if previous is not None and previous is not menu:
            previous.close()
        self._active_popup_menu = menu
        menu.closedSignal.connect(lambda m=menu: self._cleanup_popup_menu(m))
        menu.exec(position)

    def _choose_metric_action(self, columns, index: int) -> None:
        if 0 <= index < len(columns):
            column = columns[index]
            if column in self.score_columns:
                self._select_metric(self.score_columns.index(column))

    def _select_metric(self, index):
        self.metric_index = index
        self._model.headerDataChanged.emit(Qt.Orientation.Horizontal, 8, 8)
        if index >= 0:
            self._column_widths[8] = min(360, self._view.header().metric_width_hint())
            self._apply_responsive_layout(self.width())
        column = self._view.header().sortIndicatorSection()
        if column in (8, 9):
            show_tree = column == 8 and index < 0
            displayed = [item.data(0) for item in self._model.rootItem.childItems]
            order_changed = not show_tree and displayed != self._sorted_ids(displayed, column)
            if self._view.rootIsDecorated() != show_tree or order_changed:
                self.add_models_to_table(self._roots)
        self._view.viewport().update()

    def metric_cell(self, key):
        row = self.score_rows.get(key)
        if row and self.metric_index >= 0:
            return row["cells"][self.metric_index]
        return {}

    def metric_text(self, key):
        if self.metric_index < 0:
            return "—", ""
        cell = self.metric_cell(key)
        value = cell.get("value")
        if value is None:
            status = cell.get("status")
            text = {"failed": self.tr("Failed"), "unsupported": self.tr("Unsupported"),
                    "succeeded": self.tr("No valid value"), "missing": self.tr("Not run")}
            return text.get(status, self.tr("No record")), ""
        unit = self.score_columns[self.metric_index]["unit"]
        detail = ""
        baseline = self.metric_cell(self.baseline_id).get("value")
        if key == self.baseline_id:
            detail = self.tr("Baseline model")
        elif baseline == value:
            detail = self.tr("Matches baseline")
        elif baseline is not None:
            detail = self.tr("vs baseline {delta}").format(delta=f"{value - baseline:+.4g} {unit}".strip())
        return f"{value:.4g} {unit}".strip(), detail

    def coverage_text(self, key):
        row = self.score_rows.get(key)
        if not row or not row["total_sets"]:
            return "—", ""
        done, total = row["completed_sets"], row["total_sets"]
        text = self.tr("{done} / {total} computed").format(done=done, total=total)
        alerts = []
        if row["failed_sets"]:
            alerts.append(self.tr("{count} failed").format(count=row["failed_sets"]))
        if row["regressions"]:
            worse = {col["set_id"] for col, cell in zip(self.score_columns, row["cells"]) if cell.get("verdict") == "worse"}
            alerts.append(self.tr("1 regression") if len(worse) == 1 else self.tr("{count} regressions").format(count=len(worse)))
        if not done and not alerts and all(cell["status"] == "missing" for cell in row["cells"]):
            return self.tr("Not run"), ""
        return text, " · ".join(alerts)

    def coverage_tooltip(self, key):
        row = self.score_rows.get(key)
        if not row:
            return self.suite_filter.currentText()
        lines = [self.suite_filter.currentText(), *filter(None, self.coverage_text(key))]
        if self.metric_index >= 0:
            column = self.score_columns[self.metric_index]
            lines.extend([column["set_name"] + " · " + column["display_label"], *filter(None, self.metric_text(key))])
            if self.metric_cell(key).get("error"):
                lines.append(self.metric_cell(key)["error"])
        shown = set()
        for column, cell in zip(self.score_columns, row["cells"]):
            if len(shown) == 8:
                lines.append(self.tr("Open validation") + "…")
                break
            if column["set_id"] not in shown and cell.get("value") is not None:
                shown.add(column["set_id"])
                lines.append(f"{column['set_name']} · {column['label']}: {cell['value']:.4g} {column['unit']}")
        return "\n".join(lines)

    def activate_role(self, key):
        role = self.role(key)
        if role in ("current", "baseline"):
            self.roleRequested.emit(key, "open")
        else:
            self.roleRequested.emit(key, "hidden" if role == "compare" else "compare")

    def _selected_role_menu(self):
        index = self._current_index()
        if index.isValid():
            self.show_role_menu(self._selected_model_id(), self._view.viewport().mapToGlobal(self._view.visualRect(index).bottomLeft()))

    def show_role_menu(self, key, position):
        menu = RoundMenu(parent=self)
        role = self.role(key)
        for value, icon, label in (
            ("current", FluentIcon.PLAY, self.tr("Set as current")),
            ("baseline", FluentIcon.PIN, self.tr("Set as baseline")),
            ("compare", FluentIcon.ADD, self.tr("Add to comparison")),
            ("hidden", FluentIcon.REMOVE, self.tr("Remove from comparison")),
        ):
            action = Action(icon, label, menu)
            action.setEnabled(value != role and (value != "baseline" or self.suite_filter.currentData() is not None))
            action.triggered.connect(lambda checked=False, v=value: self.roleRequested.emit(key, v))
            menu.addAction(action)
        menu.addSeparator()
        digest = self._viewer_model_digest(key)
        is_default = bool(digest and digest == Config.get("nep", VIEWER_DEFAULT_MODEL_OPTION))
        shown = is_default or bool(digest and Config.getboolean(VIEWER_MODEL_SECTION, digest))
        if is_default:
            label = self.tr("Show in Show NEP (default potential)")
        else:
            label = self.tr("Hide from Show NEP") if shown else self.tr("Show in Show NEP")
        visibility = Action(FluentIcon.HIDE if shown and not is_default else FluentIcon.VIEW, label, menu)
        visibility.setEnabled(bool(digest) and not is_default)
        visibility.triggered.connect(lambda: self._set_viewer_model_visibility(key, not shown))
        menu.addAction(visibility)

        self._show_popup_menu(menu, position)

    def _open_version(self, index):
        if index.column() != 9:
            key = index.internalPointer().data(0)
            if self.role(key) in ("current", "baseline", "compare"):
                self.roleRequested.emit(key, "open")
            else:
                self.validateModelRequested.emit(key)

    def _selected_model_id(self) -> int | None:
        index = self._current_index()
        if not index.isValid():
            return None
        item = index.internalPointer()
        return item.data(0) if item is not None else None

    def selected_model_ids(self) -> list[int]:
        """Return ordered unique IDs for all visible selected model rows."""
        ids: list[int] = []
        seen: set[int] = set()
        selection = self._view.selectionModel()
        if selection is None:
            return ids
        for index in selection.selectedRows(0):
            if not index.isValid() or self._view.isRowHidden(index.row(), index.parent()):
                continue
            item = index.internalPointer()
            if item is None:
                continue
            model_id = item.data(0)
            if model_id is not None and model_id not in seen:
                seen.add(model_id)
                ids.append(model_id)
        return ids

    def compare_selected_models(self) -> None:
        ids = self.selected_model_ids()
        if len(ids) >= 2:
            self.compareSelectedRequested.emit(ids)
        elif len(ids) == 1:
            self.validateModelRequested.emit(ids[0])

    def send_to_validation(self) -> None:
        model_id = self._selected_model_id()
        if model_id is not None:
            self.validateModelRequested.emit(model_id)

    def add_to_comparison(self) -> None:
        model_id = self._selected_model_id()
        if model_id is not None:
            self.compareModelRequested.emit(model_id)

    def _model_library(self):
        db = getattr(self, "_db", None)
        return Library(db.path.parent, create=False) if db is not None else get_library()

    def _snapshot_exists(self, model):
        try:
            return self._model_library().has_object(model.content_hash)
        except (OSError, ValueError):
            return False

    def _resolve_model_open_path(self, model: ModelItem | None) -> str | None:
        """Verify once on handoff, never during selection or a filter refresh."""
        if model is None:
            return None
        try:
            if model.content_hash:
                library = self._model_library()
                if library.has_object(model.content_hash):
                    return str(library.open_object(model.content_hash))
            _, path = resolve_local_model_path(
                model.source_path or model.model_path, model_type=model.model_type
            )
            if not path.is_file():
                return None
            if not model.content_hash:
                return str(path)
            # Restore only identical bytes, so a training job cannot replace them after verification.
            data = path.read_bytes()
            if sha256_bytes(data) != model.content_hash:
                return None
            library.put_bytes(data)
            return str(library.open_object(model.content_hash))
        except (OSError, ValueError):
            return None

    def open_in_show_nep(self) -> None:
        model_id = self._selected_model_id()
        if model_id is not None:
            self.openInShowNepRequested.emit(model_id)

    def item_clicked(self, index: QModelIndex) -> None:
        """Emit the selected project's identifier when an item is clicked."""
        if not index.isValid():
            return
        item = index.internalPointer()
        model = self.model_item_dict[item.data(0)]
        self.projectChangedSignal.emit(model.project_id)

    def create_menu(self) -> None:
        """Create separate row context menu and global toolbar menu."""
        self._menu_pos = QPoint()
        self.menu = RoundMenu(parent=self)

        compare_selected_action = Action(
            FluentIcon.SYNC, self.tr("Compare selected potentials"), self.menu
        )
        compare_selected_action.triggered.connect(self.compare_selected_models)
        self.menu.addAction(compare_selected_action)

        validate_action = Action(FluentIcon.PLAY, self.tr("Open validation as current model"), self.menu)
        validate_action.triggered.connect(self.send_to_validation)
        self.menu.addAction(validate_action)

        compare_action = Action(FluentIcon.ADD, self.tr("Add to validation comparison"), self.menu)
        compare_action.triggered.connect(self.add_to_comparison)
        self.menu.addAction(compare_action)

        open_show_nep_action = Action(FluentIcon.VIEW, self.tr("Open in Dataset Display"), self.menu)
        open_show_nep_action.triggered.connect(self.open_in_show_nep)
        self.menu.addAction(open_show_nep_action)
        self.menu.addSeparator()

        modify_action = Action(FluentIcon.EDIT, self.tr("Edit potential…"), self.menu)
        modify_action.triggered.connect(lambda: self.create_model(modify=True))
        self.menu.addAction(modify_action)

        open_action = Action(FluentIcon.FOLDER, self.tr("Open folder"), self.menu)
        open_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(lambda: self.open_folder())
        )
        self.menu.addAction(open_action)

        open_dataset_action = Action(FluentIcon.DOCUMENT, self.tr("Open training data folder"), self.menu)
        open_dataset_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(lambda: self.open_dataset_folder())
        )
        self.menu.addAction(open_dataset_action)
        self.menu.addSeparator()

        delete_action = Action(FluentIcon.DELETE, self.tr("Delete"), self.menu)
        delete_action.triggered.connect(self.remove_model)
        self.menu.addAction(delete_action)

        # Dedicated global menu for the top-right "More" button and empty-area right-click.
        self.toolbar_menu = RoundMenu(parent=self)
        import_folder_action = Action(
            FluentIcon.FOLDER_ADD, self.tr("Scan folder to import…"), self.toolbar_menu
        )
        import_folder_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(self.import_model_folder)
        )
        self.toolbar_menu.addAction(import_folder_action)
        self.toolbar_menu.addSeparator()

        tag_action = Action(FluentIcon.TAG, self.tr("Manage tags"), self.toolbar_menu)
        tag_action.triggered.connect(self.manage_tags)
        self.toolbar_menu.addAction(tag_action)

        search_action = Action(FluentIcon.SEARCH, self.tr("Search"), self.toolbar_menu)
        search_action.triggered.connect(self.show_search_dialog)
        self.toolbar_menu.addAction(search_action)

        self.compare_selected_action = compare_selected_action
        self.import_folder_action = import_folder_action
        self.validate_model_button = validate_action
        self.compare_model_button = compare_action
        self.open_show_nep_button = open_show_nep_action
        self.modify_model_button = modify_action
        self.delete_model_button = delete_action
        self.open_folder_button = open_action
        self.open_dataset_folder_button = open_dataset_action
        self.manage_tags_button = tag_action
        self.search_button = search_action
        self._view.customContextMenuRequested.connect(self.show_menu)

    def import_model_folder(self) -> None:
        """Select a folder containing one or more NEP model files and open the import dialog."""
        folder = call_path_dialog(self, self.tr("Select folder containing NEP models"), "directory")
        if folder:
            self.importRequested.emit(folder)

    def _show_batch_actions_menu(
        self, position: QPoint | None = None, *, include_compare: bool = False
    ) -> None:
        ids = self.selected_model_ids()
        if not ids:
            return
        menu = RoundMenu(parent=self)
        if include_compare and len(ids) >= 2:
            compare_action = Action(
                FluentIcon.SYNC,
                self.tr("Compare selected potentials ({count})").format(count=len(ids)),
                menu,
            )
            compare_action.triggered.connect(lambda _checked=False: self.compare_selected_models())
            menu.addAction(compare_action)
            menu.addSeparator()

        move_menu = RoundMenu(self.tr("Move to project"), menu)
        move_menu.setIcon(FluentIcon.FOLDER)
        for project_id, name in self.project_names.items():
            action = Action(FluentIcon.FOLDER, name, move_menu)
            action.triggered.connect(
                lambda _checked=False, pid=project_id: self.move_selected_models(pid)
            )
            move_menu.addAction(action)
        if self.project_names:
            menu.addMenu(move_menu)

        tags = self.tag_service.get_tags() if getattr(self, "_tag_service", None) is not None else []
        if tags:
            tag_menu = RoundMenu(self.tr("Add tag"), menu)
            tag_menu.setIcon(FluentIcon.TAG)
            for tag in tags:
                action = Action(FluentIcon.TAG, tag.name, tag_menu)
                action.triggered.connect(
                    lambda _checked=False, tag_name=tag.name: self.tag_selected_models(tag_name)
                )
                tag_menu.addAction(action)
            menu.addMenu(tag_menu)

        if menu.actions():
            menu.addSeparator()
        delete_action = Action(
            FluentIcon.DELETE,
            self.tr("Delete selected ({count})").format(count=len(ids)),
            menu,
        )
        delete_action.triggered.connect(lambda _checked=False: self.remove_selected_models())
        menu.addAction(delete_action)
        anchor = (
            position
            if isinstance(position, QPoint)
            else self.batch_actions_button.mapToGlobal(self.batch_actions_button.rect().bottomLeft())
        )
        self._show_popup_menu(menu, anchor)

    def move_selected_models(self, target_project_id: int) -> None:
        ids = self.selected_model_ids()
        if not ids:
            return
        try:
            moved = self.model_service.move_models_to_project(ids, target_project_id)
        except ValueError as error:
            MessageManager.send_error_message(translate_runtime_error(error))
            return
        project_name = self.project_names.get(target_project_id, "")
        if moved:
            MessageManager.send_success_message(
                self.tr("Moved {count} potentials to {project}").format(
                    count=moved, project=project_name
                )
            )
            self.refresh_models()
            self.modelsChanged.emit(ids[0])
        else:
            MessageManager.send_info_message(
                self.tr("Selected potentials are already in {project}").format(project=project_name)
            )

    def tag_selected_models(self, tag_name: str) -> None:
        ids = self.selected_model_ids()
        if not ids or not tag_name:
            return
        updated = self.model_service.add_tag_to_models(ids, tag_name)
        if updated:
            MessageManager.send_success_message(
                self.tr("Added tag {tag} to {count} potentials").format(tag=tag_name, count=updated)
            )
            self.refresh_models()
            self.modelsChanged.emit(ids[0])
        else:
            MessageManager.send_info_message(
                self.tr("Selected potentials already have tag {tag}").format(tag=tag_name)
            )

    def remove_selected_models(self) -> None:
        ids = self.selected_model_ids()
        if not ids:
            MessageManager.send_info_message(self.tr("Select a model first"))
            return
        if len(ids) == 1:
            model_id = ids[0]
            if not confirm_registry_deletion(
                self._parent, self.model_service.remove_model, model_id,
                self.model_item_dict[model_id].name, self.running_model_ids,
            ):
                return
            MessageManager.send_success_message(self.tr("Model deleted successfully"))
            self.refresh_models()
            self.modelsChanged.emit(model_id)
            return
        label = self.tr("{count} selected potentials").format(count=len(ids))
        if not confirm_bulk_registry_deletion(
            self._parent, self.model_service.remove_models, ids, label, self.running_model_ids
        ):
            return
        MessageManager.send_success_message(
            self.tr("Deleted {count} potentials").format(count=len(ids))
        )
        self.refresh_models()
        self.modelsChanged.emit(ids[0])

    def show_menu(self, pos: QPoint) -> None:
        """Display the row context menu on items or global menu on empty area."""
        self._menu_pos = pos
        index = self._view.indexAt(pos)
        global_pos = self._view.viewport().mapToGlobal(pos)
        if index.isValid():
            selection = self._view.selectionModel()
            if selection is None or not selection.isRowSelected(index.row(), index.parent()):
                self._view.setCurrentIndex(index)
            self._update_action_state()
            if len(self.selected_model_ids()) >= 2:
                self._show_batch_actions_menu(global_pos, include_compare=True)
            else:
                self.menu.exec_(global_pos)
        else:
            self._view.clearSelection()
            self._view.setCurrentIndex(QModelIndex())
            self._update_action_state()
            self.toolbar_menu.exec_(global_pos)

    def _viewer_model_digest(self, key: int) -> str | None:
        model = self.model_item_dict.get(key)
        if model is None or any(kind in (model.model_kind or "") for kind in ("dipole", "polarizability")):
            return None
        return model.content_hash

    def _set_viewer_model_visibility(self, key: int, visible: bool) -> None:
        digest = self._viewer_model_digest(key)
        if digest is None or digest == Config.get("nep", VIEWER_DEFAULT_MODEL_OPTION):
            return
        if visible:
            Config.set(VIEWER_MODEL_SECTION, digest, True)
        else:
            Config.delete(VIEWER_MODEL_SECTION, digest)

    def _current_index(self):
        """Ctrl-deselect can leave keyboard focus on a different version."""
        selection = self._view.selectionModel()
        current = self._view.currentIndex()
        if selection.isSelected(current):
            return current
        rows = selection.selectedRows(1)
        return rows[0] if rows else QModelIndex()

    def _update_action_state(self, *_args) -> None:
        selected_ids = self.selected_model_ids()
        has_selection = bool(selected_ids) and self._current_index().isValid()
        multi_count = self.selected_count = len(selected_ids)
        self.compare_selected_button.setVisible(multi_count >= 2)
        self.compare_selected_button.setEnabled(multi_count >= 2)
        self.compare_selected_button.setText(
            self.tr("Compare selected ({count})").format(count=multi_count)
            if multi_count >= 2
            else self.tr("Compare selected")
        )
        self.batch_actions_button.setVisible(multi_count >= 2)
        self.batch_actions_button.setEnabled(multi_count >= 2)
        self._apply_responsive_layout(self.width())
        self.compare_selected_action.setVisible(multi_count >= 2)
        self.compare_selected_action.setEnabled(multi_count >= 2)
        self.compare_selected_action.setText(
            self.tr("Compare selected potentials ({count})").format(count=multi_count)
            if multi_count >= 2
            else self.tr("Compare selected potentials")
        )
        self.delete_model_button.setText(
            self.tr("Delete selected ({count})").format(count=multi_count)
            if multi_count >= 2
            else self.tr("Delete")
        )
        for button in (
            self.validate_model_button,
            self.compare_model_button,
            self.modify_model_button,
            self.open_folder_button,
            self.delete_model_button,
        ):
            button.setEnabled(has_selection)
        selected_model = (
            self.model_item_dict.get(self._selected_model_id()) if has_selection else None
        )
        source = (selected_model.source_path or selected_model.model_path) if selected_model else ""
        self.open_show_nep_button.setEnabled(bool(selected_model and (
            selected_model.content_hash or (source and "://" not in source and Path(source).expanduser().exists())
        )))
        dataset_path = (getattr(selected_model, "dataset_ref", None) or {}).get("path", "") if selected_model else ""
        self.open_dataset_folder_button.setVisible(bool(dataset_path))
        self.open_dataset_folder_button.setEnabled(has_selection and bool(dataset_path))
        self._refresh_detail_card()
        self.statusSummaryChanged.emit()

    def manage_tags(self) -> None:
        """Open the tag management dialog and refresh tag data on close."""
        dlg = TagManageDialog(self.tag_service, self._parent)
        dlg.exec_()
        self.refresh_models()

    def _build_tree(self, model: ModelItem, parent: TreeItem, flat: bool) -> TreeItem:
        """Convert a ModelItem into a TreeItem and attach it to the parent."""
        child = TreeItem(
            (
                model.model_id,
                model.name,
                model.data_size,
                *(f"{v:.4g}" if v is not None else "—" for v in (model.energy, model.force, model.virial)),
                [{"name": tag.name, "color": tag.color} for tag in model.tags],
                model.created_at.strftime("%Y-%m-%d") if model.created_at else "—",
                "", "",
            )
        )

        self.model_item_dict[model.model_id] = model
        parent.appendChild(child)
        for item in model.children:
            self._build_tree(item, parent if flat else child, flat)
        return child

    def _sort_value(self, key, column):
        model = self.model_item_dict[key]
        if column in RMSE_COLUMNS:
            if is_unrecorded_zero_rmse(model):
                return None
            return (model.energy, model.force, model.virial)[column - 3]
        if column == 8:
            return self.metric_cell(key).get("value")
        if column == 1:
            return model.name.casefold()
        if column == 2:
            return (model.model_kind or model.model_type).casefold()
        if column == 6:
            return tuple(tag.name.casefold() for tag in model.tags) or None
        if column == 7:
            return model.created_at
        return ("current", "baseline", "compare", "hidden").index(self.role(key))

    def _sorted_ids(self, ids, column):
        ranked, missing = [], []
        for key in ids:
            value = self._sort_value(key, column)
            if value is None:
                missing.append(key)
            else:
                ranked.append((value, key))
        descending = self._view.header().sortIndicatorOrder() == Qt.SortOrder.DescendingOrder
        ranked.sort(key=lambda pair: pair[0], reverse=descending)
        return [key for _, key in ranked] + missing

    def load_models_by_project(self, project: ProjectItem | None) -> None:
        """Refresh the tree with models that belong to the given project."""
        self.search_params = None
        self.project = project
        models = self.model_service.get_models_by_project_id(project.project_id if project else None)
        self.add_models_to_table(models)

    def refresh_models(self):
        if self.search_params is not None:
            self.on_search(self.search_params)
        else:
            self.load_models_by_project(self.project)

    def _refresh_empty_hint(self) -> None:
        """Show guidance while the model list is empty."""
        if self._model.rowCount() > 0:
            self.empty_hint.hide()
            return
        if getattr(self, "project", None) is not None:
            self.empty_hint.setText(
                self.tr(
                    "No potentials in this project yet. Drop a nep.txt file or folder here, "
                    "or click New model."
                )
            )
        else:
            self.empty_hint.setText(
                self.tr(
                    "No potentials yet. Drop a nep.txt file or training folder here, "
                    "or click New model."
                )
            )
        self.empty_hint.show()

    def add_models_to_table(self, models: list[ModelItem]) -> None:
        """Populate the tree model with the supplied dataset entries."""
        selected = self._selected_model_id()
        selected_ids = self.selected_model_ids()
        self._roots = models
        header = self._view.header()
        column = header.sortIndicatorSection()
        flat = column > 0 and (column != 8 or self.metric_index >= 0)
        self._model.beginResetModel()
        self._model.clear()
        self.model_item_dict.clear()
        for model in models:
            self._build_tree(model, self._model.rootItem, flat)
        if flat:
            root = self._model.rootItem
            by_id = {item.data(0): item for item in root.childItems}
            root.clear()
            for key in self._sorted_ids(by_id, column):
                root.appendChild(by_id[key])
        self._model.endResetModel()
        self._view.setRootIsDecorated(not flat)
        self._view.expandAll()
        self._refresh_inline_filters()
        self._filter_rows()
        if selected in self.model_item_dict:
            matches = self._model.match(self._model.index(0, 0), Qt.ItemDataRole.DisplayRole, selected, 1,
                                        Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive)
            if matches and not self._view.isRowHidden(matches[0].row(), matches[0].parent()):
                self._view.setCurrentIndex(matches[0].siblingAtColumn(1))
        selection = self._view.selectionModel()
        if selection is not None and len(selected_ids) >= 2:
            for mid in selected_ids:
                if mid not in self.model_item_dict:
                    continue
                matches = self._model.match(
                    self._model.index(0, 0),
                    Qt.ItemDataRole.DisplayRole,
                    mid,
                    1,
                    Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive,
                )
                if matches and not self._view.isRowHidden(matches[0].row(), matches[0].parent()):
                    selection.select(
                        matches[0],
                        QItemSelectionModel.SelectionFlag.Select
                        | QItemSelectionModel.SelectionFlag.Rows,
                    )

    def create_model(self, modify: bool = False, initial_path: str = "") -> None:
        """Import weights through the shared dialog, or edit saved model metadata."""
        if not modify:
            path = initial_path or call_path_dialog(
                self, self.tr("Select NEP model file"), "select", file_filter="NEP (*.txt);;All files (*)"
            )
            if path:
                self.importRequested.emit(path)
            return
        index = self._current_index()
        if not index.isValid():
            return
        current_model = self.model_item_dict[index.internalPointer().data(0)]
        box = ModelInfoMessageBox(self._parent)
        candidates = {m.model_id: m for m in self.model_service.search_models_advanced(
            project_id=current_model.project_id, include_descendants=False)}
        excluded, pending = set(), [current_model]
        while pending:
            model = pending.pop()
            excluded.add(model.model_id)
            pending.extend(model.children)
        box.parent_combox.addItem(self.tr("Top model"), userData=None)
        for model in candidates.values():
            if model.project_id == current_model.project_id and model.model_id not in excluded:
                box.parent_combox.addItem(f"{model.model_id}-{model.name}", userData=model.model_id)
        box.setWindowTitle(self.tr("Potential info"))
        source = current_model.accuracy_source
        accuracy_status = ""
        if source:
            group = source.get("group")
            scope = {"train": self.tr("Training set"), "test": self.tr("Test set")}.get(group, group)
            status = self.tr("Verified") if source.get("status") == "verified" else self.tr("Unverified")
            accuracy_status = " · ".join(filter(None, (scope, status)))
        box.set_model_summary(
            model_kind=current_model.model_kind or current_model.model_type,
            elements=current_model.elements,
            snapshotted=bool(current_model.content_hash),
            accuracy_status=accuracy_status,
        )
        box.model_name_edit.setText(current_model.name)
        box.model_note_edit.setText(current_model.notes)
        box.train_path_edit.setText(current_model.model_path)
        box.dataset_path_edit.setText((current_model.dataset_ref or {}).get("path", ""))
        if hasattr(box, "set_model_type"):
            box.set_model_type(current_model.model_type)
        if hasattr(box, "set_parent_visible"):
            box.set_parent_visible(current_model.parent_id is not None)
        unrecorded_zeros = is_unrecorded_zero_rmse(current_model)
        box.energy_spinBox.setText("" if current_model.energy is None or unrecorded_zeros else str(current_model.energy))
        box.force_spinBox.setText("" if current_model.force is None or unrecorded_zeros else str(current_model.force))
        box.virial_spinBox.setText("" if current_model.virial is None or unrecorded_zeros else str(current_model.virial))
        for tag in current_model.tags:
            box.add_tag(tag.name, color=tag.color)
        if current_model.parent_id is not None:
            parent_model = candidates.get(current_model.parent_id)
            if parent_model is None:
                box.parent_combox.addItem(str(current_model.parent_id), userData=current_model.parent_id)
            box.parent_combox.setCurrentIndex(box.parent_combox.findData(current_model.parent_id))
        else:
            box.parent_combox.setCurrentIndex(0)
        if not box.exec_():
            return
        data = box.get_dict()
        data["project_id"] = current_model.project_id
        if data.get("data_size") is None:
            data["data_size"] = current_model.data_size
        try:
            saved = self.model_service.modify_model(current_model.model_id, **data)
        except (OSError, ValueError) as error:
            MessageManager.send_error_message(translate_runtime_error(error))
            return
        self.refresh_models()
        self.modelsChanged.emit(saved.id)
        matches = self._model.match(
            self._model.index(0, 0),
            Qt.ItemDataRole.DisplayRole,
            saved.id,
            1,
            Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive,
        )
        if matches:
            self._view.setCurrentIndex(matches[0])
            parent = matches[0].parent()
            while parent.isValid():
                self._view.expand(parent)
                parent = parent.parent()
            self._view.scrollTo(matches[0])
        if saved.id != current_model.model_id:
            MessageManager.send_success_message(
                self.tr(
                    "Model content changed; created a new version while preserving the previous version, baseline, and historical results."
                )
            )
        else:
            MessageManager.send_success_message(self.tr("Model modified successfully"))

    def remove_model(self) -> None:
        """Delete the selected model(s) after confirmation."""
        self.remove_selected_models()

    def open_folder(self) -> None:
        """Open the directory or URL associated with the selected model."""
        index = self._current_index()

        if not index.isValid():
            MessageManager.send_info_message(self.tr("Select a model first"))
            return

        item = index.internalPointer()
        model_id = item.data(0)
        model = self.model_item_dict[model_id]
        path = model.model_path
        if path.startswith("http"):
            QDesktopServices.openUrl(QUrl(path))
        else:
            if os.path.exists(path):
                folder = os.path.abspath(path)
                if os.path.isfile(folder):
                    folder = os.path.dirname(folder)
                QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
            else:
                MessageManager.send_info_message(
                    self.tr("Model folder does not exist: {path}").format(path=path)
                )

    def open_dataset_folder(self) -> None:
        """Open the folder containing the training dataset associated with this potential."""
        model_id = self._selected_model_id()
        if model_id is None:
            return
        model = self.model_item_dict.get(model_id)
        raw = (getattr(model, "dataset_ref", None) or {}).get("path", "") if model else ""
        if not raw:
            MessageManager.send_info_message(self.tr("No training dataset path is recorded for this potential."))
            return
        target = Path(raw).expanduser()
        folder = target.parent if target.is_file() else target
        if folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve())))
        else:
            MessageManager.send_info_message(
                self.tr("Training dataset path does not exist: {path}").format(path=raw)
            )

    def on_search(self, params: dict) -> None:
        """Run an advanced search and refresh the table with the results."""
        models = self.model_service.search_models_advanced(**params)
        self.search_params = dict(params)
        self.project = None
        self.project_filter.blockSignals(True)
        result = self.project_filter.findData("search")
        if result < 0:
            self.project_filter.addItem(self.tr("Search results"), userData="search")
            result = self.project_filter.count() - 1
        self.project_filter.setCurrentIndex(result)
        self.project_filter.blockSignals(False)
        self.add_models_to_table(models)

    def show_search_dialog(self) -> None:
        """Display the advanced model search dialog and register callbacks."""
        projects = sorted(self.project_names.items(), key=lambda pair: pair[1].casefold())
        box = AdvancedModelSearchDialog(self._parent, projects=projects)
        if self.search_params:
            params = self.search_params
            box.projectCombo.setCurrentIndex(max(0, box.projectCombo.findData(params.get("project_id"))))
            box.elementsEdit.setText(", ".join(params.get("elements_all") or []))
            box.tagsAllEdit.setText(", ".join(params.get("tags_all") or []))
            box.tagsNoneEdit.setText(", ".join(params.get("tags_none") or []))
        box.searchRequested.connect(self.on_search)
        box.show()
