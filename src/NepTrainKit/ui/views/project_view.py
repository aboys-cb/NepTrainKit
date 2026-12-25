"""Project tree widgets for managing NEP training datasets."""

from PySide6.QtCore import QModelIndex, QTimer, Qt, QPoint, QRect, QSize, Signal

from PySide6.QtGui import QColor, QCursor, QFont, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    FluentIcon,
    PushButton,
    TransparentToolButton,
    RoundMenu,
    TreeView,
)

from NepTrainKit import palette
from NepTrainKit.core import MessageManager
from NepTrainKit.core.dataset import DatasetManager
from NepTrainKit.core.dataset.services import ProjectItem
from NepTrainKit.ui.messages import translate_runtime_error
from NepTrainKit.ui.widgets.project_registry import confirm_registry_deletion
from NepTrainKit.ui.widgets import TreeModel, TreeItem, ProjectInfoMessageBox


class _ProjectTreeModel(TreeModel):
    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role == Qt.ItemDataRole.ToolTipRole:
            project = self.parent_widget.project_item_dict[index.internalPointer().data(1)]
            return "\n".join(filter(None, [f"{project.name}  ·  ID {project.project_id}", project.notes]))
        return super().data(index, role)

    def __init__(self, widget):
        super().__init__(widget)
        self.parent_widget = widget

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if section == 2 and orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        return super().headerData(section, orientation, role)


class _AllPotentialsRow(QPushButton):
    """Full-width selectable row matching the exact icon/label/pill geometry of project items."""

    def __init__(self, label: str, parent=None):
        super().__init__(label, parent)
        self._label = label
        self._count = 0
        self._icon = FluentIcon.HOME.icon(color=palette.ACCENT_PRESSED)
        self.setObjectName("allProjectsRowButton")
        self.setCheckable(True)
        self.setChecked(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_row_data(self, label: str, count: int) -> None:
        self._label = label
        self._count = int(count)
        self.setText(label)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        checked = self.isChecked()
        hovered = self.underMouse()

        bg_rect = rect.adjusted(6, 3, -6, -3)
        if checked:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.ACCENT_SOFT))
            painter.drawRoundedRect(bg_rect, 7, 7)
            painter.setBrush(QColor(palette.ACCENT))
            painter.drawRoundedRect(QRect(bg_rect.left() + 2, bg_rect.center().y() - 9, 3, 18), 1.5, 1.5)
        elif hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.SURFACE_SUBTLE))
            painter.drawRoundedRect(bg_rect, 7, 7)

        icon_x = 16
        icon_y = rect.center().y() - 8
        self._icon.paint(painter, QRect(icon_x, icon_y, 16, 16))

        count_text = str(self._count)
        pill_font = QFont(self.font())
        pill_font.setPixelSize(11)
        pill_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(pill_font)
        pill_w = max(24, painter.fontMetrics().horizontalAdvance(count_text) + 14)
        pill_h = 20
        pill_rect = QRect(rect.right() - pill_w - 14, rect.center().y() - pill_h // 2, pill_w, pill_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.ACCENT if checked else "#F1F5F9"))
        painter.drawRoundedRect(pill_rect, 10, 10)
        painter.setPen(QColor("white" if checked else palette.TEXT_SECONDARY))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, count_text)

        text_font = QFont(self.font())
        text_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(text_font)
        painter.setPen(QColor(palette.ACCENT_PRESSED if checked else palette.TEXT_PRIMARY))
        text_left = icon_x + 26
        text_rect = QRect(text_left, rect.top(), max(10, pill_rect.left() - text_left - 8), rect.height())
        elided = painter.fontMetrics().elidedText(self._label, Qt.TextElideMode.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
        painter.end()


class _ProjectRowDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        return QSize(size.width(), max(40, option.fontMetrics.height() + 18))

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        view = self.parent()
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        hovered = bool(opt.state & QStyle.StateFlag.State_MouseOver)
        if not hovered and view is not None and view.viewport().underMouse():
            hover_index = view.indexAt(view.viewport().mapFromGlobal(QCursor.pos()))
            hovered = (
                hover_index.isValid()
                and hover_index.row() == index.row()
                and hover_index.parent() == index.parent()
            )
        row_rect = QRect(0, opt.rect.top(), view.viewport().width(), opt.rect.height())

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(opt.rect)

        # Draw unified rounded row highlight spanning all columns across clipped column passes.
        bg_rect = row_rect.adjusted(6, 3, -6, -3)
        if selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.ACCENT_SOFT))
            painter.drawRoundedRect(bg_rect, 7, 7)
            painter.setBrush(QColor(palette.ACCENT))
            painter.drawRoundedRect(QRect(bg_rect.left() + 2, bg_rect.center().y() - 9, 3, 18), 1.5, 1.5)
        elif hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.SURFACE_SUBTLE))
            painter.drawRoundedRect(bg_rect, 7, 7)

        # Subtle inset hairline divider between adjacent non-selected items.
        is_last = index.row() == index.model().rowCount(index.parent()) - 1
        if not selected and not is_last:
            painter.setPen(QColor("#F1F5F9"))
            painter.drawLine(row_rect.left() + 14, row_rect.bottom(), row_rect.right() - 14, row_rect.bottom())

        if index.column() == 0:
            icon = index.data(Qt.ItemDataRole.DecorationRole)
            left = opt.rect.left() + (16 if not view.rootIsDecorated() else 4)
            if icon is not None:
                icon.paint(painter, QRect(left, opt.rect.center().y() - 8, 16, 16))
                left += 26
            font = QFont(opt.font)
            font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
            painter.setFont(font)
            painter.setPen(QColor(palette.ACCENT_PRESSED if selected else palette.TEXT_PRIMARY))
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            text_rect = QRect(left, opt.rect.top(), max(10, opt.rect.right() - left - 4), opt.rect.height())
            elided = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, text_rect.width())
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
        elif index.column() == 2:
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if text:
                font = QFont(opt.font)
                font.setPixelSize(11)
                font.setWeight(QFont.Weight.DemiBold)
                painter.setFont(font)
                pill_w = max(24, painter.fontMetrics().horizontalAdvance(text) + 14)
                pill_h = 20
                pill = QRect(
                    opt.rect.right() - pill_w - 14,
                    opt.rect.center().y() - pill_h // 2,
                    pill_w,
                    pill_h,
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(palette.ACCENT if selected else "#F1F5F9"))
                painter.drawRoundedRect(pill, 10, 10)
                painter.setPen(QColor("white" if selected else palette.TEXT_SECONDARY))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)

        painter.restore()


class ProjectWidget(QWidget, DatasetManager):
    """Tree view widget that displays projects and exposes project actions.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget used to anchor dialogs and context menus.

    Attributes
    ----------
    project_item_dict : dict[int, ProjectItem]
        Cache of project objects indexed by identifier.
    projectChangedSignal : Signal
        Emitted with the selected project instance whenever the selection changes.
    """

    project_item_dict: dict[int, ProjectItem] = {}
    projectChangedSignal = Signal(ProjectItem)
    projectsChanged = Signal()
    allProjectsRequested = Signal()
    closeRequested = Signal()

    def __init__(self, parent=None, *, running_model_ids=frozenset):
        """Configure the project tree view, model, menus, and load trigger."""
        super().__init__(parent)
        self._parent = parent
        self.running_model_ids = running_model_ids
        self.project_item_dict = {}

        self._docked = False
        self._all_selected = True
        self._view = TreeView()
        self._view.setMouseTracking(True)
        self._view.viewport().setMouseTracking(True)
        self._view.entered.connect(lambda _idx: self._view.viewport().update())
        self._view.clicked.connect(self.item_clicked)
        self._view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._model = _ProjectTreeModel(self)
        self._view.setModel(self._model)
        self._model.setHeader([self.tr("Project name"), "ID", self.tr("Models")])
        self._view.setColumnHidden(1, True)
        self._view.setUniformRowHeights(True)
        self._view.setRootIsDecorated(False)
        self._view.setIndentation(0)
        self._view.setIconSize(QSize(16, 16))
        self._view.setItemDelegate(_ProjectRowDelegate(self._view))
        header = self._view.header()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(2, 56)
        self._view.setObjectName("projectList")
        self._apply_tree_style(docked=False)

        self._layout = QVBoxLayout(self)
        self._layout.setSpacing(0)
        self._layout.setContentsMargins(0, 0, 0, 0)

        self._header_wrap = QWidget(self)
        top_row = QHBoxLayout(self._header_wrap)
        top_row.setContentsMargins(14, 12, 10, 10)
        top_row.setSpacing(4)
        self.sidebar_title = QLabel(self.tr("Projects"), self._header_wrap)
        self.sidebar_title.setStyleSheet(
            f"font-size: 14px; font-weight: 650; color: {palette.TEXT_PRIMARY};"
        )
        self.project_count = QLabel(self._header_wrap)
        self.project_count.setStyleSheet(
            f"font-size: 11px; font-weight: 500; color: {palette.TEXT_MUTED}; padding-left: 4px;"
        )
        top_row.addWidget(self.sidebar_title)
        top_row.addWidget(self.project_count)
        top_row.addStretch(1)
        self.modify_project_button = TransparentToolButton(FluentIcon.EDIT, self._header_wrap)
        self.delete_project_button = TransparentToolButton(FluentIcon.DELETE, self._header_wrap)
        for button, caption in (
            (self.modify_project_button, self.tr("Modify")),
            (self.delete_project_button, self.tr("Delete")),
        ):
            button.setFixedSize(26, 26)
            button.setIconSize(QSize(13, 13))
            button.setAccessibleName(caption)
            button.setToolTip(caption)
            top_row.addWidget(button)
        self.close_sidebar_button = TransparentToolButton(FluentIcon.CLOSE, self._header_wrap)
        self.close_sidebar_button.setFixedSize(26, 26)
        self.close_sidebar_button.setIconSize(QSize(12, 12))
        self.close_sidebar_button.setAccessibleName(self.tr("Hide projects sidebar"))
        self.close_sidebar_button.setToolTip(self.tr("Hide projects sidebar"))
        self.close_sidebar_button.clicked.connect(self.closeRequested)
        self.close_sidebar_button.hide()
        top_row.addWidget(self.close_sidebar_button)
        self._layout.addWidget(self._header_wrap)

        self._header_sep = QFrame(self)
        self._header_sep.setFrameShape(QFrame.Shape.HLine)
        self._header_sep.setFixedHeight(1)
        self._header_sep.setStyleSheet("background: #EEF2F6; border: none;")
        self._layout.addWidget(self._header_sep)

        self.all_projects_button = _AllPotentialsRow(self.tr("All potentials"), self)
        self.all_projects_button.setAccessibleName(self.tr("All projects"))
        self.all_projects_button.setToolTip(self.tr("Show potentials from all projects"))
        self.all_projects_button.clicked.connect(self._request_all_projects)
        self.all_projects_button.hide()
        self._layout.addWidget(self.all_projects_button)

        self._divider = QFrame(self)
        self._divider.setFrameShape(QFrame.Shape.HLine)
        self._divider.setFixedHeight(1)
        self._divider.setStyleSheet("background: #EEF2F6; border: none;")
        self._divider.hide()
        self._layout.addWidget(self._divider)

        self._layout.addWidget(self._view, 1)

        self._footer_sep = QFrame(self)
        self._footer_sep.setFrameShape(QFrame.Shape.HLine)
        self._footer_sep.setFixedHeight(1)
        self._footer_sep.setStyleSheet("background: #EEF2F6; border: none;")
        self._layout.addWidget(self._footer_sep)

        self._footer_wrap = QWidget(self)
        footer_row = QVBoxLayout(self._footer_wrap)
        footer_row.setContentsMargins(10, 9, 10, 10)
        footer_row.setSpacing(4)
        self.new_project_button = PushButton(
            FluentIcon.ADD.icon(color=palette.ACCENT_PRESSED),
            self.tr("New project"),
            self._footer_wrap,
        )
        self.new_project_button.setFixedHeight(32)
        self.new_project_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        footer_row.addWidget(self.new_project_button)
        self.model_count = QLabel(self._footer_wrap)
        self.model_count.setStyleSheet(f"font-size: 11px; color: {palette.TEXT_MUTED}; padding: 0 2px;")
        footer_row.addWidget(self.model_count)
        self._layout.addWidget(self._footer_wrap)

        self.create_menu()
        self.new_project_button.clicked.connect(
            lambda: self.create_project(modify=False)
        )
        self.modify_project_button.clicked.connect(
            lambda: self.create_project(modify=True)
        )
        self.delete_project_button.clicked.connect(self.remove_project)
        self._view.selectionModel().currentChanged.connect(self._update_action_state)
        self._update_action_state()
        QTimer.singleShot(1, self.load)

    def _apply_tree_style(self, *, docked: bool) -> None:
        if docked:
            self._view.setHeaderHidden(True)
            self._view.setStyleSheet(f"""
                QTreeView#projectList {{
                    background: transparent;
                    color: {palette.TEXT_PRIMARY};
                    border: none;
                    outline: none;
                    padding: 2px 0;
                }}
                QTreeView#projectList::item {{
                    border: none;
                    background: transparent;
                }}
            """)
        else:
            self._view.setHeaderHidden(False)
            self._view.setStyleSheet(f"""
                QTreeView#projectList {{background: white; color: {palette.TEXT_PRIMARY};
                    border: none; outline: none;}}
                QTreeView#projectList::item {{border: none; background: transparent;}}
                QHeaderView::section {{background: {palette.SURFACE_SUBTLE}; color: {palette.TEXT_SECONDARY};
                    border: none; border-bottom: 1px solid {palette.BORDER}; padding: 8px;}}
            """)

    def set_docked_mode(self, docked: bool) -> None:
        """Show compact sidebar controls when embedded inline beside the model registry."""
        self._docked = bool(docked)
        self.all_projects_button.setVisible(self._docked)
        self._divider.setVisible(self._docked)
        self.close_sidebar_button.setVisible(self._docked)
        self.model_count.setVisible(not self._docked)
        self._apply_tree_style(docked=self._docked)

    def sync_selected_project(self, project_id: int | None) -> None:
        """Keep the sidebar highlight aligned with the active project filter."""
        self._all_selected = project_id is None
        self.all_projects_button.setChecked(project_id is None)
        if project_id is None:
            self._view.clearSelection()
            self._view.setCurrentIndex(QModelIndex())
            self._update_action_state()
            return
        def visit(parent=QModelIndex()):
            for row in range(self._model.rowCount(parent)):
                idx = self._model.index(row, 0, parent)
                if idx.internalPointer().data(1) == project_id:
                    return idx
                child = visit(idx)
                if child.isValid():
                    return child
            return QModelIndex()
        match = visit()
        if match.isValid():
            self._view.setCurrentIndex(match)
            parent = match.parent()
            while parent.isValid():
                self._view.expand(parent)
                parent = parent.parent()
        self._update_action_state()

    def _request_all_projects(self) -> None:
        self._all_selected = True
        self.all_projects_button.setChecked(True)
        self._view.clearSelection()
        self._view.setCurrentIndex(QModelIndex())
        self._update_action_state()
        self.allProjectsRequested.emit()

    def item_clicked(self, index):
        """Emit the selected project when a tree row is activated.

        Parameters
        ----------
        index : QModelIndex
            Model index representing the clicked tree node.
        """
        item = index.internalPointer()
        project = self.project_item_dict[item.data(1)]
        self._all_selected = False
        self.all_projects_button.setChecked(False)
        self.projectChangedSignal.emit(project)

    def create_menu(self) -> None:
        """Create the context menu for managing projects."""
        self._menu_pos = QPoint()
        self.menu = RoundMenu(parent=self)

        create_action = Action(self.tr("New"), self.menu)
        create_action.triggered.connect(lambda: self.create_project(modify=False))
        self.menu.addAction(create_action)

        modify_action = Action(self.tr("Modify"), self.menu)
        modify_action.triggered.connect(lambda: self.create_project(modify=True))
        self.menu.addAction(modify_action)

        delete_action = Action(self.tr("Delete"), self.menu)
        delete_action.triggered.connect(self.remove_project)
        self.menu.addAction(delete_action)

        self._view.customContextMenuRequested.connect(self.show_menu)

    def show_menu(self, pos: QPoint) -> None:
        """Display the project context menu at the requested position.

        Parameters
        ----------
        pos : QPoint
            Location where the context menu should appear.
        """
        self._menu_pos = pos
        index = self._view.indexAt(pos)
        if index.isValid():
            self._view.setCurrentIndex(index)
        else:
            self._view.clearSelection()
            self._view.setCurrentIndex(QModelIndex())
        self._update_action_state()
        self.menu.exec_(self._view.viewport().mapToGlobal(pos))

    def _current_index(self):
        """Return the row selected for toolbar or context-menu actions."""
        return self._view.currentIndex()

    def _update_action_state(self, *_args) -> None:
        has_selection = self._current_index().isValid()
        self.modify_project_button.setEnabled(has_selection)
        self.delete_project_button.setEnabled(has_selection)

    def create_project(self, modify: bool = False) -> None:
        """Create a new project or update the currently selected project.

        Parameters
        ----------
        modify : bool, default=False
            When ``True`` the selected project is updated instead of creating a new entry.
        """
        box = ProjectInfoMessageBox(self._parent)
        index = self._current_index()
        excluded = set()
        if modify and index.isValid():
            pending = [self.project_item_dict[index.internalPointer().data(1)]]
            while pending:
                project = pending.pop()
                if project.project_id in excluded:
                    continue
                excluded.add(project.project_id)
                pending.extend(project.children)
        box.parent_combox.addItem(self.tr("Top project"), userData=None)
        for project in self.project_item_dict.values():
            if project.project_id not in excluded:
                box.parent_combox.addItem(project.name, userData=project.project_id)

        if modify:
            if index.row() == -1:
                return
            item = index.internalPointer()
            project_id = item.data(1)
            current_project = self.project_item_dict[project_id]
            box.project_name.setText(current_project.name)
            box.project_note.setText(current_project.notes)
            if current_project.parent_id is not None:
                parent_project = self.project_item_dict[current_project.parent_id]
                box.parent_combox.setCurrentText(parent_project.name)
            else:
                box.parent_combox.setCurrentIndex(0)
            has_hierarchy = current_project.parent_id is not None or any(
                p.children for p in self.project_item_dict.values()
            )
            if hasattr(box, "set_parent_visible"):
                box.set_parent_visible(has_hierarchy)
        else:
            project_id = None
            box.parent_combox.setCurrentIndex(0)
            if hasattr(box, "set_parent_visible"):
                box.set_parent_visible(False)

        box.setWindowTitle(self.tr("Project info"))

        box.existing_names = {p.name for p in self.project_item_dict.values()
                              if not modify or p.project_id != project_id}
        if not box.exec_():
            return

        name = box.project_name.text().strip()
        note = box.project_note.toPlainText().strip()
        parent_id = box.parent_combox.currentData()

        if modify:
            try:
                self.project_service.modify_project(
                    current_project.project_id,
                    name=name,
                    notes=note,
                    parent_id=parent_id,
                )
            except ValueError as error:
                MessageManager.send_error_message(translate_runtime_error(error))
                return
            self.load_all_projects()
            self.projectsChanged.emit()
            MessageManager.send_success_message(self.tr("Project modified successfully"))
            return

        project = self.project_service.create_project(
            name=name,
            notes=note,
            parent_id=parent_id,
        )
        if project is None:
            MessageManager.send_error_message(self.tr("Failed to create project"))
        else:
            MessageManager.send_success_message(self.tr("Project created successfully"))
            self.load_all_projects()
            self.projectsChanged.emit()

    def remove_project(self) -> None:
        """Remove the selected project after user confirmation."""
        index = self._current_index()
        if not index.isValid():
            MessageManager.send_info_message(self.tr("Select a project first"))
            return

        item = index.internalPointer()
        project_id = item.data(1)
        if not confirm_registry_deletion(
            self._parent, self.project_service.remove_project, project_id,
            self.project_item_dict[project_id].name, self.running_model_ids,
        ):
            return
        MessageManager.send_success_message(self.tr("Project deleted successfully"))
        self.load_all_projects()
        self.projectsChanged.emit()

    def load(self) -> None:
        """Load only once the project library is available."""
        if getattr(self, "_project_service", None) is not None:
            self.load_all_projects()

    def _build_tree(self, project: ProjectItem, parent: TreeItem) -> TreeItem:
        """Create a tree node for the provided project and attach it to the parent.

        Parameters
        ----------
        project : ProjectItem
            Project that will be represented in the tree.
        parent : TreeItem
            Parent tree node that receives the new child.

        Returns
        -------
        TreeItem
            Newly created tree node for the supplied project.
        """
        child = TreeItem((project.name, project.project_id, project.model_num))
        child.icon = FluentIcon.FOLDER.icon(color=palette.ACCENT_PRESSED)

        self.project_item_dict[project.project_id] = project
        parent.appendChild(child)
        for item in project.children:
            self._build_tree(item, child)
        return child

    def load_all_projects(self) -> None:
        """Refresh counts and names without losing the selected or expanded projects."""
        def indexes(parent=QModelIndex()):
            for row in range(self._model.rowCount(parent)):
                index = self._model.index(row, 0, parent)
                yield index
                yield from indexes(index)

        current = self._view.currentIndex()
        selected_id = current.internalPointer().data(1) if current.isValid() else None
        expanded = {index.internalPointer().data(1) for index in indexes() if self._view.isExpanded(index)}
        scroll = self._view.verticalScrollBar().value()
        all_projects = self.project_service.search_projects(parent_id=None)
        self._model.beginResetModel()
        self._model.clear()
        self.project_item_dict.clear()
        for project in all_projects:
            self._build_tree(project, self._model.rootItem)
        self._model.endResetModel()
        has_subprojects = any(project.children for project in all_projects)
        self._view.setRootIsDecorated(has_subprojects)
        self._view.setIndentation(14 if has_subprojects else 0)
        count = len(self.project_item_dict)
        versions = sum(project.model_num for project in all_projects)
        self.project_count.setText(self.tr("1 project") if count == 1 else self.tr("{count} projects").format(count=count))
        self.model_count.setText(self.tr("1 model version") if versions == 1 else self.tr("{count} model versions").format(count=versions))
        self.all_projects_button.set_row_data(self.tr("All potentials"), versions)
        for index in indexes():
            project_id = index.internalPointer().data(1)
            if project_id in expanded:
                self._view.setExpanded(index, True)
            if project_id == selected_id:
                self._view.setCurrentIndex(index)
        self._view.verticalScrollBar().setValue(scroll)
