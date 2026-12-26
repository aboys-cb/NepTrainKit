"""Suite navigation and management around the shared validation controller."""

from __future__ import annotations

from pathlib import Path
import uuid

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QItemSelectionModel,
    QPointF,
    QRect,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QAction, QColor, QFontMetrics, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionButton,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    AdaptiveFlowLayout,
    BodyLabel,
    CaptionLabel,
    ComboBox,
    DropDownPushButton,
    FluentIcon,
    ListWidget,
    MessageBox,
    PrimaryPushButton,
    PushButton,
    RoundMenu,
    SearchLineEdit,
    SegmentedWidget,
    SubtitleLabel,
    TableWidget,
    TogglePushButton,
    ToggleToolButton,
    TransparentToolButton,
)

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.validation import ValidationService
from NepTrainKit.core.validation.dense_curve import build_dense_scan_plan, evaluate_dense_scan
from NepTrainKit.core.validation.protocols import headline_metrics_for_set, protocol_for_set
from NepTrainKit.core.validation.service import ModelDraft, parse_model_header
from NepTrainKit.ui.messages import translate_runtime_message
from NepTrainKit.ui.threads import BackgroundTask
from NepTrainKit.ui.views.validation_controller import ValidationController
from NepTrainKit.ui.views.validation_detail_panel import RunDetailPanel, format_metric
from NepTrainKit.ui.views.validation_state import (
    StateSelectorProxy,
    StateToggleProxy,
    ValidationWorkspaceState,
)
from NepTrainKit.ui.widgets.layout import FlowLayout
from NepTrainKit.ui.widgets.reference_response_plot import response_branches
from NepTrainKit.ui.widgets.validation_dialogs import BenchmarkImportDialog
from NepTrainKit.ui.widgets.validation_gallery import ValidationGallery
from NepTrainKit.ui.widgets.validation_group_comparison import ValidationGroupComparison
from NepTrainKit.ui.widgets.validation_model_picker import (
    ModelColorButton,
    ValidationModelPicker,
    group_marker_icon,
    model_role,
)
from NepTrainKit.ui.widgets.validation_presentation import (
    chart_badge_key,
    chart_category,
    presentation_for,
    uses_accuracy_cards,
    uses_curve_chart,
)


class ComparisonTable(TableWidget):
    """The run column has its own hit target, independent of row selection."""

    groupRowAction = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pressed_group: tuple[int, str] | None = None

    def _group_hit(self, pos) -> tuple[int, str] | None:
        index = self.indexAt(pos)
        if not index.isValid():
            return None
        row = index.row()
        hdr = self.item(row, 0)
        meta = hdr.data(Qt.ItemDataRole.UserRole + 2) if hdr is not None else None
        if not (isinstance(meta, tuple) and len(meta) >= 5 and meta[0] == "group"):
            return None
        x = pos.x()
        if x < 21:
            return row, "toggle_collapse"
        if x <= 40:
            return row, "toggle_check"
        return row, "open_group"

    def _run_cell(self, event):
        pos = event.position().toPoint()
        if self._group_hit(pos) is not None:
            return None
        item = self.itemAt(pos)
        if (
            event.button() == Qt.MouseButton.LeftButton
            and item
            and item.flags() & Qt.ItemFlag.ItemIsUserCheckable
            and item.column() == self.columnCount() - 1
        ):
            return item
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._group_hit(event.position().toPoint())
            if hit is not None:
                self._pressed_group = hit
                event.accept()
                return
        self._pressed_group = None
        if self._run_cell(event) is None:
            super().mousePressEvent(event)
        else:
            event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._group_hit(event.position().toPoint())
            if hit is not None:
                self._pressed_group = hit
                event.accept()
                return
        if self._run_cell(event) is None:
            super().mouseDoubleClickEvent(event)
        else:
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pressed_group is not None:
            pressed = self._pressed_group
            self._pressed_group = None
            released = self._group_hit(event.position().toPoint())
            if released == pressed:
                self.groupRowAction.emit(pressed[0], pressed[1])
            event.accept()
            return
        item = self._run_cell(event)
        if item is None:
            super().mouseReleaseEvent(event)
        else:
            item.setCheckState(
                Qt.CheckState.Unchecked
                if item.checkState() == Qt.CheckState.Checked
                else Qt.CheckState.Checked
            )
            event.accept()

    def keyPressEvent(self, event):
        row = self.currentRow()
        if row >= 0:
            hdr = self.item(row, 0)
            meta = hdr.data(Qt.ItemDataRole.UserRole + 2) if hdr is not None else None
            if isinstance(meta, tuple) and len(meta) >= 5 and meta[0] == "group":
                collapsed = bool(meta[4])
                key = event.key()
                if key == Qt.Key.Key_Right and collapsed:
                    self.groupRowAction.emit(row, "toggle_collapse")
                    event.accept()
                    return
                if key == Qt.Key.Key_Left and not collapsed:
                    self.groupRowAction.emit(row, "toggle_collapse")
                    event.accept()
                    return
                if key == Qt.Key.Key_Space:
                    self.groupRowAction.emit(row, "toggle_check")
                    event.accept()
                    return
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    self.groupRowAction.emit(row, "open_group")
                    event.accept()
                    return
        super().keyPressEvent(event)


class _FluentTriCheckButton(QPushButton):
    """Compact Fluent-styled tri-state checkbox button for the sidebar header bar."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._state = Qt.CheckState.Unchecked
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setFixedHeight(22)
        font = self.font()
        font.setPixelSize(11)
        font.setWeight(font.Weight.Medium)
        self.setFont(font)

    def check_state(self) -> Qt.CheckState:
        return self._state

    def set_check_state(self, state: Qt.CheckState, text: str | None = None) -> None:
        self._state = state
        if text is not None:
            self.setText(text)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text()) if self.text() else 0
        return QSize(4 + 14 + 6 + text_w + 4, 22)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        hovered = self.underMouse() and self.isEnabled()
        cy = self.height() / 2.0
        box = QRectF(4.0, cy - 7.0, 14.0, 14.0)
        _SuiteItemDelegate._draw_fluent_checkbox(painter, box, self._state, hovered)
        text_color = (
            QColor(palette.ACCENT_PRESSED)
            if self._state != Qt.CheckState.Unchecked and self.isEnabled()
            else QColor("#334155" if hovered else "#64748B")
        )
        if not self.isEnabled():
            text_color = QColor("#CBD5E1")
        painter.setPen(text_color)
        painter.setFont(self.font())
        painter.drawText(
            QRectF(24.0, 0.0, max(10.0, self.width() - 26.0), float(self.height())),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )
        painter.end()


class _OverviewCheckDelegate(QStyledItemDelegate):
    """Paint crisp centered Fluent checkboxes in the Overview table check column."""

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor("#F0FDFA"))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor("#F8FAFC"))
        painter.setPen(QColor("#F1F5F9"))
        painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        checked = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked.value
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        cx = option.rect.center().x()
        cy = option.rect.center().y()
        box = QRectF(cx - 7.0, cy - 7.0, 14.0, 14.0)
        _SuiteItemDelegate._draw_fluent_checkbox(painter, box, checked, hovered)
        painter.restore()


class _OverviewHeaderView(QHeaderView):
    """Draw right-aligned model column headers with their color dot tightly hugging the text."""

    DotColorRole = Qt.ItemDataRole.UserRole + 42

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    def paintSection(self, painter: QPainter, rect: QRect, logical_index: int) -> None:
        model = self.model()
        dot_hex = model.headerData(logical_index, self.orientation(), self.DotColorRole) if model else None
        if not dot_hex:
            super().paintSection(painter, rect, logical_index)
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(rect, QColor("#F8FAFC"))
        painter.setPen(QColor("#E2E8F0"))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        text = str(model.headerData(logical_index, self.orientation(), Qt.ItemDataRole.DisplayRole) or "")
        font = self.font()
        font.setPixelSize(12)
        font.setWeight(font.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        pad_r = 10
        dot_d = 8
        gap = 6
        max_text_w = max(16, rect.width() - pad_r - dot_d - gap - 8)
        elided = fm.elidedText(text, Qt.TextElideMode.ElideRight, max_text_w)
        tw = fm.horizontalAdvance(elided)
        text_x = rect.right() - pad_r - tw
        dot_x = text_x - gap - dot_d
        dot_y = rect.center().y() - dot_d / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(dot_hex))
        painter.drawEllipse(QRectF(dot_x, dot_y, dot_d, dot_d))
        painter.setPen(QColor("#475569"))
        painter.drawText(
            QRect(text_x, rect.top(), tw + 2, rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            elided,
        )
        painter.restore()


class _SuiteItemDelegate(QStyledItemDelegate):
    """Paint indented hierarchical topic groups and sleek Fluent flat validation rows."""

    _BADGE_COLORS = {
        "accuracy": ("#4338CA", "#EEF2FF"),
        "eos": ("#0F766E", "#E6F4F1"),
        "curve": ("#0369A1", "#EBF6FE"),
        "states": ("#6D28D9", "#F3EFFE"),
        "mae": ("#B45309", "#FEF3C7"),
        "diagnostic": ("#475569", "#F1F5F9"),
    }

    @staticmethod
    def _draw_fluent_checkbox(
        painter: QPainter,
        box: QRectF,
        state: Qt.CheckState | bool,
        hovered: bool,
    ) -> None:
        if isinstance(state, bool):
            state = Qt.CheckState.Checked if state else Qt.CheckState.Unchecked
        painter.save()
        if state == Qt.CheckState.Checked:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.ACCENT))
            painter.drawRoundedRect(box, 3.8, 3.8)
            check_pen = QPen(QColor(Qt.GlobalColor.white), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(check_pen)
            path = QPainterPath()
            path.moveTo(box.left() + box.width() * 0.22, box.center().y() + 0.2)
            path.lineTo(box.left() + box.width() * 0.42, box.bottom() - box.height() * 0.24)
            path.lineTo(box.right() - box.width() * 0.21, box.top() + box.height() * 0.25)
            painter.drawPath(path)
        elif state == Qt.CheckState.PartiallyChecked:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.ACCENT))
            painter.drawRoundedRect(box, 3.8, 3.8)
            bar_pen = QPen(QColor(Qt.GlobalColor.white), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(bar_pen)
            y = box.center().y()
            painter.drawLine(QPointF(box.left() + 3.4, y), QPointF(box.right() - 3.4, y))
        else:
            border_color = QColor(palette.ACCENT if hovered else "#CBD5E1")
            painter.setPen(QPen(border_color, 1.25))
            painter.setBrush(QColor("white"))
            painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 3.8, 3.8)
        painter.restore()

    def paint(self, painter, option, index):
        table = self.parent()
        rect = option.rect
        row_width = table.viewport().width()
        right_edge = row_width - 14  # Keep clear of macOS overlay scrollbar
        first_idx = index.sibling(index.row(), 0)
        meta = first_idx.data(Qt.ItemDataRole.UserRole + 2)
        is_group = isinstance(meta, tuple) and len(meta) >= 5 and meta[0] == "group"

        painter.save()
        painter.setClipRect(rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if is_group:
            _, _gkey, label, count, collapsed = meta[:5]
            checked_count = int(meta[5]) if len(meta) >= 6 else 0
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
            active_group = table.property("activeGalleryGroupKey") == _gkey
            top_pad = 6 if index.row() > 0 else 2
            hdr_rect = QRectF(4, rect.y() + top_pad, max(40, right_edge - 2), rect.height() - top_pad - 2)
            painter.setPen(Qt.PenStyle.NoPen)
            if active_group:
                painter.setBrush(QColor("#E8F6F4"))
            else:
                painter.setBrush(QColor("#EBF0F6" if hovered else "#F4F7FA"))
            painter.drawRoundedRect(hdr_rect, 6.0, 6.0)
            if active_group:
                painter.setBrush(QColor(palette.ACCENT))
                painter.drawRoundedRect(
                    QRectF(hdr_rect.left() + 1.0, hdr_rect.top() + 5.0, 3.0, max(12.0, hdr_rect.height() - 10.0)),
                    1.5,
                    1.5,
                )

            cy = hdr_rect.center().y()
            # Crisp vector chevron aligned directly above child tree guide line
            cx = 13.5
            chev_pen = QPen(QColor(palette.ACCENT_PRESSED if active_group else "#475569"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(chev_pen)
            chev = QPainterPath()
            if collapsed:
                chev.moveTo(cx - 2.0, cy - 3.5)
                chev.lineTo(cx + 2.2, cy)
                chev.lineTo(cx - 2.0, cy + 3.5)
            else:
                chev.moveTo(cx - 3.5, cy - 1.8)
                chev.lineTo(cx, cy + 2.2)
                chev.lineTo(cx + 3.5, cy - 1.8)
            painter.drawPath(chev)

            # Group tri-state checkbox (toggle entire group without expanding/collapsing)
            if checked_count <= 0:
                gstate = Qt.CheckState.Unchecked
            elif checked_count >= count:
                gstate = Qt.CheckState.Checked
            else:
                gstate = Qt.CheckState.PartiallyChecked
            cb_box = QRectF(23.0, cy - 7.0, 14.0, 14.0)
            self._draw_fluent_checkbox(painter, cb_box, gstate, hovered)

            # Group count pill (highlights checked/total in teal when group has checked items)
            count_font = option.font
            count_font.setPixelSize(10)
            count_font.setBold(True)
            painter.setFont(count_font)
            count_text = f"{checked_count}/{count}" if checked_count > 0 else str(count)
            count_w = max(20, painter.fontMetrics().horizontalAdvance(count_text) + 10)
            count_box = QRectF(hdr_rect.right() - count_w - 6, cy - 8.5, count_w, 17.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#D8F3EF" if checked_count > 0 else "#E2E8F0"))
            painter.drawRoundedRect(count_box, 8.5, 8.5)
            painter.setPen(QColor("#0F766E" if checked_count > 0 else "#475569"))
            painter.drawText(count_box, Qt.AlignmentFlag.AlignCenter, count_text)

            # Group label
            title_font = option.font
            title_font.setPixelSize(12)
            title_font.setBold(True)
            painter.setFont(title_font)
            painter.setPen(QColor(palette.ACCENT_PRESSED if active_group else "#1E293B"))
            title_rect = QRectF(43.0, hdr_rect.top(), max(20.0, count_box.left() - 49.0), hdr_rect.height())
            painter.drawText(
                title_rect,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                painter.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, int(title_rect.width())),
            )
            painter.restore()
            return

        is_indented = isinstance(meta, tuple) and len(meta) >= 4 and meta[0] == "item" and bool(meta[1])
        is_last_in_group = isinstance(meta, tuple) and len(meta) >= 4 and meta[0] == "item" and bool(meta[2])
        badge_tone = meta[3] if isinstance(meta, tuple) and len(meta) >= 4 and meta[0] == "item" else "curve"
        show_marker = bool(meta[4]) if isinstance(meta, tuple) and len(meta) >= 5 and meta[0] == "item" else False

        group_active = table.property("activeGalleryGroupKey") is not None
        selected = (not group_active) and (table.currentRow() == index.row())
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        # Draw vertical tree guide line for indented group members
        if is_indented:
            guide_pen = QPen(QColor("#E2E8F0"), 1.2)
            painter.setPen(guide_pen)
            y_end = rect.center().y() + 2 if is_last_in_group else rect.bottom() + 1
            painter.drawLine(QPointF(13.5, rect.top()), QPointF(13.5, y_end))

        hl_left = 20 if is_indented else 4
        hl_rect = QRectF(hl_left, rect.y() + 2, max(40, right_edge - hl_left + 2), rect.height() - 4)
        if selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#E8F6F4"))
            painter.drawRoundedRect(hl_rect, 6.0, 6.0)
            painter.setBrush(QColor(palette.ACCENT))
            painter.drawRoundedRect(QRectF(hl_rect.left() + 1.0, hl_rect.top() + 5.0, 3.0, max(12.0, hl_rect.height() - 10.0)), 1.5, 1.5)
        elif hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#F8FAFC"))
            painter.drawRoundedRect(hl_rect, 6.0, 6.0)
        elif not is_last_in_group:
            painter.setPen(QColor("#F1F5F9"))
            painter.drawLine(int(hl_left + 6), rect.bottom(), int(right_edge - 4), rect.bottom())

        if index.column() == 1:
            checked = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked.value
            cb_x = 28.0 if is_indented else 9.0
            cb_box = QRectF(cb_x, rect.center().y() - 7.0, 14.0, 14.0)
            self._draw_fluent_checkbox(painter, cb_box, checked, hovered)
        else:
            data = index.data(Qt.ItemDataRole.UserRole + 1)
            if data:
                _subtitle, badge_text, status_text, ink, _fill = data
                left = rect.left() + 2
                # Refined status indicator dot with subtle halo, inset safely from overlay scrollbar
                dot_cx = right_edge - 6.0
                dot_cy = rect.center().y()
                dot_color = QColor("#CBD5E1")
                halo_color = None
                if status_text:
                    if ink == palette.SUCCESS:
                        dot_color = QColor("#10B981")
                        halo_color = QColor(16, 185, 129, 36)
                    elif ink == palette.DANGER:
                        dot_color = QColor("#EF4444")
                        halo_color = QColor(239, 68, 68, 36)
                    elif ink == palette.WARNING_STRONG:
                        dot_color = QColor("#F59E0B")
                        halo_color = QColor(245, 158, 11, 36)
                painter.setPen(Qt.PenStyle.NoPen)
                if halo_color is not None:
                    painter.setBrush(halo_color)
                    painter.drawEllipse(QPointF(dot_cx, dot_cy), 5.2, 5.2)
                painter.setBrush(dot_color)
                painter.drawEllipse(QPointF(dot_cx, dot_cy), 3.1, 3.1)
                end = int(dot_cx - 10)

                # Tasteful color-coded chart-type pill
                small_font = option.font
                small_font.setPixelSize(10)
                small_font.setBold(True)
                painter.setFont(small_font)
                small_fm = painter.fontMetrics()
                pill_w = small_fm.horizontalAdvance(badge_text) + 10
                pill_rect = QRectF(end - pill_w, dot_cy - 8.5, pill_w, 17.0)
                fg_hex, bg_hex = self._BADGE_COLORS.get(badge_tone, ("#475569", "#F1F5F9"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(bg_hex))
                painter.drawRoundedRect(pill_rect, 4.5, 4.5)
                painter.setPen(QColor(fg_hex))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, badge_text)
                end = int(pill_rect.left()) - 6

                # Laser-aligned item title (+ compact plot symbol only for multi-branch families)
                title_font = option.font
                title_font.setPixelSize(12)
                title_font.setBold(selected)
                painter.setFont(title_font)
                painter.setPen(QColor(palette.ACCENT_PRESSED if selected else "#1E293B"))
                if show_marker:
                    marker = index.data(Qt.ItemDataRole.DecorationRole)
                    if marker:
                        marker.paint(painter, QRect(left, int(dot_cy - 5), 10, 10))
                        left += 14
                title_w = max(20, end - left)
                title = painter.fontMetrics().elidedText(index.data() or "", Qt.TextElideMode.ElideMiddle, title_w)
                painter.drawText(
                    QRect(left, rect.y(), title_w, rect.height()),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    title,
                )
        painter.restore()


class _ModelCard(QFrame):
    def __init__(self, workspace, key):
        super().__init__(workspace.card_scroll.widget())
        self.setObjectName("comparisonModelCard")
        self.setStyleSheet(
            "#comparisonModelCard { background: white; border: 1px solid #DDE3EC; border-radius: 8px; }"
            "#comparisonModelCard:hover { border-color: #CBD5E1; }"
        )
        body = QVBoxLayout(self)
        body.setContentsMargins(9, 5, 7, 5)
        body.setSpacing(0)
        self.heading = QHBoxLayout()
        self.heading.setSpacing(5)
        body.addLayout(self.heading)
        self.color_button = ModelColorButton(self)
        self.color_button.colorChanged.connect(lambda color: workspace._set_model_color(key, color))
        self.heading.addWidget(self.color_button)
        self.name = BodyLabel(self)
        self.short_title = ""
        self.name.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {palette.TEXT_PRIMARY};")
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.heading.addWidget(self.name, 1)
        self.badge = CaptionLabel(self)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge_font = self.badge.font()
        badge_font.setBold(True)
        badge_fm = QFontMetrics(badge_font)
        roles = (workspace.tr("Current model"), workspace.tr("Baseline model"), workspace.tr("Comparison model"))
        self.badge.setFixedWidth(max(badge_fm.horizontalAdvance(role) for role in roles) + 18)
        self.badge.setFixedHeight(22)
        self.heading.addWidget(self.badge)
        self.metrics = CaptionLabel(self)
        self.metrics.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 11px;")
        self.metrics.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.metrics.hide()
        body.addWidget(self.metrics)
        self.save_temp = self.action(FluentIcon.SAVE, workspace.tr("Save model version to project…"))
        self.save_temp.clicked.connect(lambda: workspace._controller.save_model_by_id(key))
        self.save_temp.hide()
        self.pin = self.action(FluentIcon.PIN, workspace.tr("Set baseline model"))
        self.normal_pin_style = self.pin.styleSheet()
        self.pin.clicked.connect(lambda: workspace._choose_model_role(key, "baseline", reveal=False))
        self.eye = self.action(FluentIcon.VIEW, workspace.tr("Show or hide model curves"))
        self.eye.setCheckable(True)
        self.eye.toggled.connect(lambda shown: workspace.detail.set_series_visible(key, shown))
        self.remove = self.action(FluentIcon.CLOSE, workspace.tr("Remove comparison model"))
        retain = self.remove.sizePolicy()
        retain.setRetainSizeWhenHidden(True)
        self.remove.setSizePolicy(retain)
        self.remove.clicked.connect(lambda: workspace.remove_comparison(key))

    def set_contents(self, title, short_title, role, colors, metrics, color):
        self.short_title = short_title
        tip = f"{title}\n{metrics}" if metrics else title
        self.setToolTip(tip)
        self.name.setToolTip(tip)
        self.badge.setText(role)
        foreground, background = colors
        self.badge.setStyleSheet(f"background: {background}; color: {foreground}; padding: 1px 7px; border-radius: 5px; font-weight: 600;")
        self.metrics.setToolTip(metrics)
        self.metrics.setText(metrics)
        # Keep validation top bar sleek single-line; unverified training RMSE stays in hover tooltip.
        self.metrics.hide()
        self._fit_labels()
        self.color_button.set_color(color)
        self.color_button.setAccessibleName(f"{title} · {self.color_button.toolTip()}")
        self.setAccessibleName(f"{title} · {role}")

    def _fit_labels(self):
        font = self.name.fontMetrics()
        width = max(40, self.name.contentsRect().width())
        title = self.short_title or (self.name.toolTip().splitlines()[0] if self.name.toolTip() else "")
        self.name.setText(font.elidedText(title, Qt.TextElideMode.ElideMiddle, width))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_labels()

    def action(self, icon, label):
        button = TransparentToolButton(icon, self)
        button.setFixedSize(22, 22)
        button.setIconSize(QSize(14, 14))
        button.setToolTip(label)
        button.setAccessibleName(label)
        self.heading.addWidget(button)
        return button

    def show_visibility(self, visible):
        self.eye.blockSignals(True)
        self.eye.setChecked(visible)
        self.eye.setIcon(FluentIcon.VIEW if visible else FluentIcon.HIDE)
        self.eye.blockSignals(False)
        if visible:
            self.setGraphicsEffect(None)
        elif self.graphicsEffect() is None:
            fade = QGraphicsOpacityEffect(self)
            fade.setOpacity(0.5)
            self.setGraphicsEffect(fade)


class _ModelStrip(QScrollArea):
    """Wrap cards in reading order, showing up to two rows at a time."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        content = QWidget()
        self.flow = AdaptiveFlowLayout(content)
        self.flow.setWidgetMaximumWidth(360)
        self.flow.setContentsMargins(0, 0, 0, 2)
        self.flow.setHorizontalSpacing(8)
        self.flow.setVerticalSpacing(4)
        self.setWidget(content)
        content.setAutoFillBackground(False)
        self.viewport().setAutoFillBackground(False)

    def fit_cards(self):
        if not self.flow.count():
            return
        cards = [self.flow.itemAt(i).widget() for i in range(self.flow.count())]
        # Keep the role, all actions and a recognizable part of the model name visible.
        readable = max(card.minimumSizeHint().width() + 10 * card.name.fontMetrics().averageCharWidth()
                       for card in cards)
        available = self.width()
        gap = self.flow.horizontalSpacing()
        slots = min(4, len(cards))
        self.flow.setWidgetMinimumWidth(max(readable, (available - (slots - 1) * gap) // slots))
        two_rows = 2 * max(card.sizeHint().height() for card in cards) + self.flow.verticalSpacing() + 2
        if self.flow.heightForWidth(max(available, readable)) > two_rows:
            available -= self.verticalScrollBar().sizeHint().width()
            self.flow.setWidgetMinimumWidth(max(readable, (available - (slots - 1) * gap) // slots))
        width = max(available, readable)
        height = self.flow.heightForWidth(width)
        self.widget().resize(width, height)
        self.flow.setGeometry(self.widget().rect())
        scrollbar = self.horizontalScrollBar().sizeHint().height() if width > available else 0
        self.setFixedHeight(min(height, two_rows) + scrollbar + 2)
        self.updateGeometry()
        if self.parentWidget() is not None and self.parentWidget().layout() is not None:
            self.parentWidget().layout().activate()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.fit_cards()


class ValidationWorkspace(QWidget):
    """Navigation never mutates the independent set of checked run targets."""

    scorecardChanged = Signal()
    toolbarContextChanged = Signal()
    samplingWorkflowRequested = Signal(object)
    inspectStructuresRequested = Signal(list, str)
    sendToMakeDatasetRequested = Signal(list, str)

    def __init__(self, parent=None, service: ValidationService | None = None):
        super().__init__(parent)
        self._workspace_ready = False
        self._color_rows = None
        self._workspace_suite = None
        self._items = []
        self._topics = []
        self._detail_dirty = True
        self._curves_suspended = False
        self._rendering = False
        self._loading_scorecard = False
        self._inspector_user_preference: bool | None = None
        self._syncing_auto_inspector = False
        self._type_filter_value = "all"
        self._regressed_only = False
        self._gallery_group_key: str | None = None
        self._return_to_gallery: tuple[str | None, int, str] | None = None
        self._collapsed_topics: set[str] = set()
        self._nav_row_for_id: dict[str, int] = {}
        self._item_row_for_id: dict[str, int] = {}
        self._dense_task = None
        self._dense_request_id = 0
        self._dense_cache: dict[tuple, dict] = {}
        self._dense_eligible_cache: dict[str, tuple[bool, str]] = {}

        self._state = ValidationWorkspaceState()
        self._controller = ValidationController(self, self._state, service=service)
        self._controller.init_shared_actions()
        self._init_state_proxies()
        self._controller.init_shared_models_and_result_widgets()

        self._curve_timer = QTimer(self)
        self._curve_timer.setSingleShot(True)
        self._curve_timer.timeout.connect(self._show_current_curve)

        # Enable adaptive plot sizing and the right-hand multi-model quantitative inspector in the workspace
        self.detail.set_adaptive_layout(True)
        self.detail.response_view_changed = self._update_detail
        self.detail.set_inspector_expanded(False)
        self.detail.inspectorExpandedChanged.connect(self._sync_inspector_toggle)
        self.detail.runItemRequested.connect(self._run_focused_item)
        self.add_benchmark_menu = RoundMenu(parent=self)
        self.add_benchmark_menu.addAction(self.import_action)
        self.add_benchmark_menu.addAction(self.accuracy_action)
        self.add_benchmark_menu.addAction(self.diagnostic_action)
        self.add_benchmark_menu.addSeparator()
        self.add_benchmark_menu.addAction(self.import_files_action)
        self.add_benchmark_menu.addAction(self.import_folder_action)
        self.add_benchmark_menu.addSeparator()
        self.add_benchmark_menu.addAction(self.import_package_action)
        self.groups = ValidationGroupComparison(self)
        self.groups.currentRequested.connect(self._set_current_group)
        self.groups.changed.connect(self._update_detail)
        self.groups.markerChanged.connect(self._group_marker_changed)
        self.detail.markerRequested.connect(self.groups.set_marker)
        self.detail.layout().setContentsMargins(0, 0, 0, 0)
        self.chart_tools = QWidget(self.detail)
        tools = QHBoxLayout(self.chart_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(8)
        self.plot_switches = []
        for idx, (label, short_text, icon, check) in enumerate((
            (self.detail.tr("Reference"), self.tr("Ref"), FluentIcon.VIEW, None),
            (self.detail.relative_checkbox.text(), self.tr("Relative"), None, self.detail.relative_checkbox),
            (self.detail.offset_checkbox.text(), self.tr("Align mean"), FluentIcon.ALIGNMENT, "offset"),
            (self.detail.wheel_zoom_checkbox.text(), "", FluentIcon.ZOOM_IN, self.detail.wheel_zoom_checkbox),
        )):
            action = QAction(label, self.chart_tools)
            action.setCheckable(True)
            if check == "offset":
                action.setToolTip(self.detail.offset_checkbox.toolTip())
                action.setChecked(self.detail.offset_checkbox.isChecked())
                action.toggled.connect(self._on_offset_switch_toggled)
                self.detail.offset_checkbox.toggled.connect(lambda _on: self._sync_offset_switch())
                self.detail.scan_offset_checkbox.toggled.connect(lambda _on: self._sync_offset_switch())
            elif check is None:
                action.setToolTip(label)
                action.setChecked(self.detail.series_visible(None))
                action.triggered.connect(lambda on: self.detail.set_series_visible(None, on))
                self.detail.seriesVisibilityChanged.connect(lambda key, on, ref=action: ref.setChecked(on) if key is None else None)
            else:
                action.setToolTip(label + "\n" + check.toolTip())
                action.setChecked(check.isChecked())
                action.toggled.connect(check.setChecked)
                check.toggled.connect(action.setChecked)
            if icon:
                action.setIcon(icon.icon())
            if short_text:
                action.setIconText(short_text)
            button = QToolButton(self.chart_tools)
            button.setDefaultAction(action)
            button.setAccessibleName(label)
            if short_text:
                button.setToolButtonStyle(
                    Qt.ToolButtonStyle.ToolButtonTextBesideIcon if icon else Qt.ToolButtonStyle.ToolButtonTextOnly
                )
                button.setFixedHeight(28)
                fm = button.fontMetrics()
                pad = 42 if icon else 22
                button.setFixedWidth(fm.horizontalAdvance(short_text) + pad)
            else:
                button.setFixedSize(28, 28)
            button.setIconSize(QSize(14, 14))
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(
                "QToolButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
                "color: #334155; font-size: 12px; font-weight: 500; padding: 0 8px; }"
                "QToolButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
                f"QToolButton:checked {{ background: #E8F6F4; border: 1px solid {palette.ACCENT}; color: {palette.ACCENT_PRESSED}; font-weight: 600; }}"
            )
            tools.addWidget(button)
            self.plot_switches.append(button)
        toolbar_pill_style = (
            "QPushButton, QToolButton { background: white; border: 1px solid #DDE3EC; "
            "border-radius: 6px; color: #334155; font-size: 12px; font-weight: 500; padding: 0 10px; }"
            "QPushButton:hover, QToolButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
            f"QPushButton:checked, QToolButton:checked {{ background: #E8F6F4; border: 1px solid {palette.ACCENT}; "
            f"color: {palette.ACCENT_PRESSED}; font-weight: 600; }}"
            "QPushButton:disabled, QToolButton:disabled { color: #CBD5E1; background: #F8FAFC; border-color: #EEF2F6; }"
        )
        self._soft_toggle_style = toolbar_pill_style
        self.eos_grid_mode = QPushButton(self.tr("Residual"), self.chart_tools)
        self.eos_grid_mode.setCheckable(True)
        self.eos_grid_mode.setFixedHeight(28)
        self.eos_grid_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.eos_grid_mode.setStyleSheet(toolbar_pill_style)
        self.eos_grid_mode.setToolTip(self.tr("Show residuals instead of energy"))
        self.eos_grid_mode.toggled.connect(self.detail._change_eos_view)
        self.eos_grid_mode.toggled.connect(lambda _: self._present_workspace())
        tools.addWidget(self.eos_grid_mode)
        self.dense_curve_button = QPushButton(self.tr("Dense curve"), self.chart_tools)
        self.dense_curve_button.setCheckable(True)
        self.dense_curve_button.setFixedHeight(28)
        self.dense_curve_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dense_curve_button.setStyleSheet(toolbar_pill_style)
        self.dense_curve_button.setToolTip(
            self.tr("Interpolate intermediate structures along this 1D scan and draw smooth model trend lines (display only; metrics stay on DFT points)")
        )
        self.dense_curve_button.toggled.connect(self._on_dense_curve_toggled)
        self.dense_curve_button.hide()
        tools.addWidget(self.dense_curve_button)
        self.eos_layout = QPushButton(self.tr("Overlay groups"), self.chart_tools)
        self.eos_layout.setCheckable(True)
        self.eos_layout.setFixedHeight(28)
        self.eos_layout.setCursor(Qt.CursorShape.PointingHandCursor)
        self.eos_layout.setStyleSheet(toolbar_pill_style)
        self.eos_layout.setToolTip(self.tr("Overlay groups on shared axes"))
        self.eos_layout.toggled.connect(self.detail.set_eos_overlay)
        tools.addWidget(self.eos_layout)
        self.add_eos_groups = QPushButton(FluentIcon.ADD.icon(), self.tr("Comparison groups"), self.chart_tools)
        self.add_eos_groups.setFixedHeight(28)
        self.add_eos_groups.setIconSize(QSize(13, 13))
        self.add_eos_groups.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_eos_groups.setStyleSheet(toolbar_pill_style)
        self.add_eos_groups.clicked.connect(self.groups.open_picker)
        tools.addWidget(self.add_eos_groups)
        self.chart_options = QToolButton(self.chart_tools)
        self.chart_options.setIcon(FluentIcon.MORE.icon())
        self.chart_options.setFixedSize(28, 28)
        self.chart_options.setIconSize(QSize(14, 14))
        self.chart_options.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chart_options.setToolTip(self.tr("Chart options"))
        self.chart_options.setAccessibleName(self.chart_options.toolTip())
        menu = QMenu(self.chart_options)
        self.chart_options.setMenu(menu)
        self.chart_options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.add_eos_groups.setToolTip(self.tr("Comparison groups"))
        self.add_eos_groups.setAccessibleName(self.add_eos_groups.toolTip())
        self.chart_options.setStyleSheet(
            toolbar_pill_style + "QToolButton { padding: 0; } QToolButton::menu-indicator { image: none; }"
        )
        menu.aboutToShow.connect(self._chart_options_menu)
        tools.addWidget(self.chart_options)
        self.chart_tools.hide()
        self.detail.groupRemoved.connect(lambda key: self.groups.choose_role(key, "hidden"))
        self.standard_options = QWidget(self.detail)
        options = QHBoxLayout(self.standard_options)
        options.setContentsMargins(0, 0, 0, 0)
        for widget in (self.detail.legend_panel, self.detail.wheel_zoom_checkbox,
                       self.detail.relative_checkbox, self.detail.offset_checkbox):
            options.addWidget(widget)
        self.detail.header_layout.addWidget(self.standard_options)

        self.setObjectName("validationWorkspace")
        self.setStyleSheet("#validationWorkspace { background: #F6F8FB; }")
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self.controls_panel = QFrame(self)
        self.controls_panel.setObjectName("validationControls")
        self.controls_panel.setStyleSheet(
            f"#validationControls {{ background: white; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
        )
        controls = QVBoxLayout(self.controls_panel)
        controls.setContentsMargins(12, 8, 12, 8)
        controls.setSpacing(0)
        self._model_bar = QHBoxLayout()
        self._model_bar.setSpacing(8)
        controls.addLayout(self._model_bar)
        root.addWidget(self.controls_panel)

        status_row = QHBoxLayout()
        status_row.setContentsMargins(4, 0, 4, 0)
        status_row.addWidget(self.run_summary, 1)
        status_row.addWidget(self.retry_button)
        root.addLayout(status_row)
        self.result_panel.setObjectName("comparisonDetails")
        self.result_panel.setStyleSheet("#comparisonDetails { background: transparent; border: none; }")
        self.curves_placeholder.setObjectName("curvesPlaceholder")
        self.curves_placeholder.setStyleSheet(
            f"#curvesPlaceholder {{ background: white; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
        )
        self.overview_label.setStyleSheet("color: #334155; font-size: 14px; font-weight: 600;")
        self.curves_hint.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 12px;")

        self.sidebar = QFrame(self)
        self.sidebar.setObjectName("validationSidebar")
        self.sidebar.setStyleSheet(
            f"#validationSidebar {{ background: white; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
        )
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(8, 9, 8, 9)
        side.setSpacing(6)

        side_header = QHBoxLayout()
        side_header.setContentsMargins(2, 0, 0, 0)
        side_header.setSpacing(2)
        side_title = BodyLabel(self.tr("Validation suites"), self.sidebar)
        side_title.setStyleSheet(f"color: {palette.TEXT_PRIMARY}; font-size: 13px; font-weight: 650;")
        side_header.addWidget(side_title, 1)
        self.new_suite_button = QPushButton(FluentIcon.ADD.icon(), self.tr("New suite"), self.sidebar)
        self.new_suite_button.clicked.connect(self.create_suite)
        side_header.addWidget(self.new_suite_button)
        side.addLayout(side_header)

        side.addWidget(self.suite_combo)

        self.topic_picker = ComboBox(self.sidebar)
        self.topic_picker.setAccessibleName(self.tr("Topic"))
        self.topic_picker.currentIndexChanged.connect(self._browse_topic)
        side.addWidget(self.topic_picker)
        self.topic_chips = QWidget(self.sidebar)
        self.topic_chips.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.topic_flow = FlowLayout(self.topic_chips, spacing=4)
        self.topic_chips.setStyleSheet(
            f"QPushButton {{ background: {palette.SURFACE_SUBTLE}; color: {palette.TEXT_SECONDARY}; "
            f"border: 1px solid {palette.BORDER}; border-radius: 5px; padding: 3px 6px; font-size: 12px; }}"
            f"QPushButton:hover, QPushButton:focus {{ border-color: {palette.ACCENT}; }}"
            f"QPushButton:checked {{ background: {palette.ACCENT_PRESSED}; color: white; }}"
        )
        side.addWidget(self.topic_chips)
        search_row = QHBoxLayout()
        search_row.setContentsMargins(0, 0, 0, 0)
        search_row.setSpacing(6)
        self.sidebar_search = SearchLineEdit(self.sidebar)
        self.sidebar_search.setFixedHeight(29)
        self.sidebar_search.setPlaceholderText(self.tr("Search validation items…"))
        self.sidebar_search.textChanged.connect(self._on_sidebar_search)
        search_row.addWidget(self.sidebar_search, 1)
        self.type_filter = ComboBox(self.sidebar)
        self.type_filter.setFixedHeight(29)
        self.type_filter.setToolTip(self.tr("Filter by chart type"))
        for label, key in (
            ("All types", "all"),
            ("Accuracy", "accuracy"),
            ("EOS", "eos"),
            ("Curve", "curve"),
            ("States", "states"),
            ("Diagnostic", "diagnostic"),
        ):
            self.type_filter.addItem(self.tr(label), userData=key)
        # Ensure widest label + dropdown arrow never clips while staying compact in narrow sidebar
        fm = self.type_filter.fontMetrics()
        widest = max(fm.horizontalAdvance(self.type_filter.itemText(i)) for i in range(self.type_filter.count()))
        self.type_filter.setFixedWidth(max(84, min(98, widest + 30)))
        self.type_filter.currentIndexChanged.connect(self._on_type_filter_changed)
        search_row.addWidget(self.type_filter)
        side.addLayout(search_row)

        self.sidebar_selection_bar = QFrame(self.sidebar)
        self.sidebar_selection_bar.setObjectName("sidebarSelectionBar")
        self.sidebar_selection_bar.setStyleSheet(
            "#sidebarSelectionBar { background: transparent; border: none; border-bottom: 1px solid #EEF2F6; }"
        )
        sel_row = QHBoxLayout(self.sidebar_selection_bar)
        sel_row.setContentsMargins(2, 0, 2, 4)
        sel_row.setSpacing(6)
        self.select_all_button = _FluentTriCheckButton(self.tr("Select all"), self.sidebar_selection_bar)
        self.select_all_button.setToolTip(self.tr("Click to check or uncheck all visible items"))
        self.select_all_button.clicked.connect(self._toggle_visible_checks)
        sel_row.addWidget(self.select_all_button)
        self.clear_checks_button = QPushButton(self.tr("Clear"), self.sidebar_selection_bar)
        self.clear_checks_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_checks_button.setFixedHeight(20)
        self.clear_checks_button.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #94A3B8; font-size: 11px; padding: 0 3px; }"
            f"QPushButton:hover {{ color: {palette.ACCENT_PRESSED}; }}"
        )
        self.clear_checks_button.clicked.connect(self.clear_checks)
        self.clear_checks_button.hide()
        sel_row.addWidget(self.clear_checks_button)
        sel_row.addStretch(1)
        self.check_unrun_button = QPushButton(self.sidebar_selection_bar)
        self.check_unrun_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.check_unrun_button.setFixedHeight(20)
        self.check_unrun_button.setStyleSheet(
            f"QPushButton {{ background: #EFFAF8; border: none; border-radius: 4px; "
            f"color: {palette.ACCENT_PRESSED}; font-size: 11px; font-weight: 600; padding: 0 6px; }}"
            "QPushButton:hover { background: #D8F3EF; }"
        )
        self.check_unrun_button.setToolTip(
            self.tr("Select visible items that have not been run or failed for active models")
        )
        self.check_unrun_button.clicked.connect(self.check_unrun_visible)
        self.check_unrun_button.hide()
        sel_row.addWidget(self.check_unrun_button)
        self.collapse_all_button = TransparentToolButton(FluentIcon.UP, self.sidebar_selection_bar)
        self.collapse_all_button.setFixedSize(22, 22)
        self.collapse_all_button.setIconSize(QSize(11, 11))
        self.collapse_all_button.setToolTip(self.tr("Collapse all groups"))
        self.collapse_all_button.clicked.connect(self._toggle_collapse_all_groups)
        self.collapse_all_button.hide()
        sel_row.addWidget(self.collapse_all_button)
        side.addWidget(self.sidebar_selection_bar)

        self.sidebar_item_list = ComparisonTable(self.sidebar)
        self.sidebar_item_list.setColumnCount(2)
        self.sidebar_item_list.setHorizontalHeaderLabels([self.tr("Validation item"), "✓"])
        self.sidebar_item_list.horizontalHeader().moveSection(1, 0)
        self.sidebar_item_list.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.sidebar_item_list.horizontalHeader().hide()
        self.sidebar_item_list.setAlternatingRowColors(False)
        self.sidebar_item_list.setMouseTracking(True)
        self.sidebar_item_list.horizontalHeader().setMinimumSectionSize(24)
        self.sidebar_item_list.setColumnWidth(1, 30)
        self.sidebar_item_list.verticalHeader().setDefaultSectionSize(38)
        self.sidebar_item_list.setStyleSheet(
            f"QTableView {{ background: {palette.SURFACE}; border: none; outline: none; "
            f"selection-background-color: transparent; selection-color: transparent; }}"
            f"QTableView::item, QTableView::item:selected, QTableView::item:hover {{"
            f" background: transparent; border: none; outline: none;"
            f"}}"
        )
        delegate = _SuiteItemDelegate(self.sidebar_item_list)
        for column in (0, 1):
            self.sidebar_item_list.setItemDelegateForColumn(column, delegate)
        self.sidebar_item_list.verticalHeader().hide()
        self.sidebar_item_list.setEditTriggers(TableWidget.EditTrigger.NoEditTriggers)
        self.sidebar_item_list.setSelectionBehavior(TableWidget.SelectionBehavior.SelectRows)
        self.sidebar_item_list.setSelectionMode(TableWidget.SelectionMode.SingleSelection)
        self.sidebar_item_list.currentCellChanged.connect(self._navigate_item)
        self.sidebar_item_list.cellClicked.connect(self._on_sidebar_cell_clicked)
        self.sidebar_item_list.groupRowAction.connect(self._on_sidebar_group_action)
        self.sidebar_item_list.itemChanged.connect(self._navigator_checked)
        side.addWidget(self.sidebar_item_list, 1)

        self.empty_items_box = QWidget(self.sidebar)
        empty_items_layout = QVBoxLayout(self.empty_items_box)
        empty_items_layout.setContentsMargins(8, 20, 8, 8)
        empty_items_layout.setSpacing(8)
        self.empty_items = CaptionLabel(self.empty_items_box)
        self.empty_items.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self.empty_items.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        empty_items_layout.addWidget(self.empty_items)
        self.clear_filters_button = PushButton(self.tr("Clear filters"), self.empty_items_box)
        self.clear_filters_button.setFixedHeight(28)
        self.clear_filters_button.clicked.connect(self._clear_sidebar_filters)
        self.clear_filters_button.hide()
        empty_items_layout.addWidget(self.clear_filters_button, 0, Qt.AlignmentFlag.AlignHCenter)
        empty_items_layout.addStretch(1)
        side.addWidget(self.empty_items_box, 1)

        sidebar_footer_sep = QFrame(self.sidebar)
        sidebar_footer_sep.setFrameShape(QFrame.Shape.HLine)
        sidebar_footer_sep.setFixedHeight(1)
        sidebar_footer_sep.setStyleSheet("background: #EEF2F6; border: none;")
        side.addWidget(sidebar_footer_sep)
        self.sidebar_add_button = QPushButton(
            FluentIcon.ADD.icon(color=palette.ACCENT_PRESSED),
            self.tr("Add validation item"),
            self.sidebar,
        )
        self.sidebar_add_button.setFixedHeight(30)
        self.sidebar_add_button.setIconSize(QSize(13, 13))
        self.sidebar_add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_add_button.setStyleSheet(
            "QPushButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; "
            "color: #1E293B; font-size: 12px; font-weight: 500; padding: 0 10px; }"
            f"QPushButton:hover {{ background: #F0FDFA; border-color: {palette.ACCENT}; color: {palette.ACCENT_PRESSED}; }}"
        )
        self.sidebar_add_button.setToolTip(self.tr("Add benchmark / diagnostic"))
        self.sidebar_add_button.setAccessibleName(self.tr("Add benchmark / diagnostic"))
        self.sidebar_add_button.clicked.connect(
            lambda: self.add_benchmark_menu.exec(
                self.sidebar_add_button.mapToGlobal(self.sidebar_add_button.rect().topLeft())
            )
        )
        side.addWidget(self.sidebar_add_button)

        self.new_topic_button = PushButton(self.tr("New topic"), self.sidebar)
        self.new_topic_button.clicked.connect(self.create_topic)
        self.existing_button = PushButton(self.tr("Add existing items…"), self.sidebar)
        self.existing_button.setToolTip(self.tr("Add existing items…"))
        self.existing_button.clicked.connect(self.add_existing_items)
        self.organize_button = PushButton(self.tr("Group by source folders"), self.sidebar)
        self.organize_button.setToolTip(self.tr("Group by source folders"))
        self.organize_button.clicked.connect(self.organize_sources)
        self.suite_tools = QMenu(self.sidebar)
        for button in (self.new_topic_button, self.existing_button, self.organize_button, self.refresh_button):
            action = self.suite_tools.addAction(button.text() or button.toolTip(), button.click)
            button.hide()
            self.suite_tools.aboutToShow.connect(lambda a=action, b=button: a.setEnabled(b.isEnabled()))
        self.topic_actions = []
        for label, callback in (("Rename topic…", self.rename_topic), ("Remove topic", self.remove_topic)):
            self.topic_actions.append(self.suite_tools.addAction(self.tr(label), callback))
        self.manage_topics_menu = self.suite_tools.addMenu(self.tr("Manage topics"))
        self.manage_topics_menu.aboutToShow.connect(self._populate_manage_topics_menu)
        suite_tools_button = QPushButton(FluentIcon.FOLDER.icon(), self.tr("Organize"), self.sidebar)
        for button in (self.new_suite_button, suite_tools_button):
            button.setFixedHeight(24)
            button.setIconSize(QSize(12, 12))
            button.setStyleSheet(
                f"QPushButton {{ background: transparent; border: 1px solid transparent; border-radius: 4px; "
                f"color: {palette.TEXT_SECONDARY}; padding: 1px 4px; font-size: 12px; }}"
                f"QPushButton:hover, QPushButton:focus {{ background: {palette.SURFACE_HOVER}; border-color: {palette.BORDER}; }}"
            )
        suite_tools_button.clicked.connect(lambda: self.suite_tools.exec(
            suite_tools_button.mapToGlobal(suite_tools_button.rect().bottomLeft())))
        side_header.addWidget(suite_tools_button)

        main = QWidget(self)
        self.main_panel = main
        body = QVBoxLayout(main)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)
        top_bar.setContentsMargins(0, 0, 0, 0)
        self.sidebar_toggle = QToolButton(main)
        self.sidebar_toggle.setIcon(FluentIcon.MENU.icon(color=palette.TEXT_PRIMARY))
        self.sidebar_toggle.setIconSize(QSize(14, 14))
        self.sidebar_toggle.setCheckable(True)
        self.sidebar_toggle.setFixedSize(28, 28)
        self.sidebar_toggle.setChecked(True)
        self.sidebar_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_toggle.setStyleSheet(
            "QToolButton { background: white; border: 1px solid #DDE3EC; border-radius: 6px; }"
            "QToolButton:hover { background: #F8FAFC; border-color: #CBD5E1; }"
            "QToolButton:checked { background: #EEF2F6; border-color: #CBD5E1; }"
        )
        self.sidebar_toggle.setToolTip(self.tr("Show or hide suite sidebar"))
        self.sidebar_toggle.setAccessibleName(self.tr("Show or hide suite sidebar"))
        self.sidebar_toggle.toggled.connect(self._toggle_sidebar)
        top_bar.addWidget(self.sidebar_toggle)
        self.view_picker = SegmentedWidget(main)
        self.compact_view_picker = ComboBox(main)
        self.compact_view_picker.setAccessibleName(self.tr("Results"))
        for label, key in (("Overview", "items"), ("Gallery", "gallery"), ("Item details", "result")):
            self.view_picker.addItem(
                key,
                self.tr(label),
                lambda checked=False, page=key: self._on_view_picker_selected(page),
            )
            self.compact_view_picker.addItem(self.tr(label), userData=key)
        self.compact_view_picker.activated.connect(
            lambda i: self._on_view_picker_selected(self.compact_view_picker.itemData(i))
        )
        top_bar.addWidget(self.view_picker)
        top_bar.addWidget(self.compact_view_picker)
        self.back_to_gallery_button = QPushButton(
            FluentIcon.LEFT_ARROW.icon(), self.tr("Back to gallery"), main
        )
        self.back_to_gallery_button.setFixedHeight(28)
        self.back_to_gallery_button.setIconSize(QSize(13, 13))
        self.back_to_gallery_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_to_gallery_button.setStyleSheet(self._soft_toggle_style)
        self.back_to_gallery_button.setToolTip(self.tr("Return to previous gallery view (Esc)"))
        self.back_to_gallery_button.clicked.connect(self._return_from_detail_to_gallery)
        self.back_to_gallery_button.hide()
        top_bar.addWidget(self.back_to_gallery_button)
        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._esc_shortcut.activated.connect(self._on_escape_pressed)
        top_bar.addStretch()
        top_bar.addWidget(self.chart_tools)
        self.inspector_toggle = QPushButton(
            FluentIcon.INFO.icon(), self.tr("Metrics & verdict"), main
        )
        self.inspector_toggle.setCheckable(True)
        self.inspector_toggle.setFixedHeight(28)
        self.inspector_toggle.setIconSize(QSize(14, 14))
        self.inspector_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.inspector_toggle.setStyleSheet(self._soft_toggle_style)
        self.inspector_toggle.setToolTip(
            self.tr("Show or hide the quantitative metrics & verdict inspector")
        )
        self.inspector_toggle.setAccessibleName(self.tr("Metrics & verdict"))
        self.inspector_toggle.toggled.connect(self._on_inspector_toggled)
        self.inspector_toggle.hide()
        top_bar.addWidget(self.inspector_toggle)
        body.addLayout(top_bar)
        for button in self.view_picker.items.values():
            button.setFixedWidth(button.fontMetrics().horizontalAdvance(button.text()) + 26)
        self.view_picker.setFixedWidth(sum(b.width() for b in self.view_picker.items.values()) + 2)

        self.pages = QStackedWidget(main)
        body.addWidget(self.pages, 1)
        self.page_widgets = {}
        self.item_table = ComparisonTable(self)
        self.item_table.setHorizontalHeader(_OverviewHeaderView(self.item_table))
        self._overview_check_delegate = _OverviewCheckDelegate(self.item_table)
        self.item_table.setColumnCount(7)
        self.item_table.setHorizontalHeaderLabels(
            [
                self.tr(label)
                for label in (
                    "Validation item",
                    "Topic",
                    "Analysis",
                    "Role",
                    "Frames",
                    "Current model metric",
                    "Status",
                )
            ]
        )
        self.item_table.setSelectionBehavior(TableWidget.SelectionBehavior.SelectRows)
        self.item_table.setSelectionMode(TableWidget.SelectionMode.ExtendedSelection)
        self.item_table.setEditTriggers(TableWidget.EditTrigger.NoEditTriggers)
        self.item_table.itemChanged.connect(self._item_checked)
        self.item_table.cellActivated.connect(self._compare_cell)
        self.item_table.itemSelectionChanged.connect(self._management_state)
        self.item_table.horizontalHeader().sectionClicked.connect(self._on_overview_header_clicked)
        matrix_card = QFrame(self)
        matrix_card.setObjectName("validationMatrix")
        matrix_card.setStyleSheet(f"#validationMatrix {{background: {palette.SURFACE}; border: 1px solid {palette.BORDER}; border-radius: 10px;}}")
        matrix_layout = QVBoxLayout(matrix_card)
        matrix_layout.setContentsMargins(14, 9, 14, 6)
        self.matrix_title = BodyLabel(matrix_card)
        font = self.matrix_title.font()
        font.setPixelSize(13)
        font.setBold(True)
        self.matrix_title.setFont(font)
        matrix_header = QHBoxLayout()
        matrix_header.setSpacing(10)
        matrix_header.addWidget(self.matrix_title)

        self.verdict_strip = QFrame(matrix_card)
        self.verdict_strip.setObjectName("overviewVerdictStrip")
        self.verdict_strip.setStyleSheet("#overviewVerdictStrip { background: transparent; border: none; }")
        verdict_row = QHBoxLayout(self.verdict_strip)
        verdict_row.setContentsMargins(0, 0, 0, 0)
        verdict_row.setSpacing(6)
        self._overview_verdict_pills = self._create_verdict_pills(self.verdict_strip, verdict_row)
        self.verdict_eval_pill = self._overview_verdict_pills["eval"]
        self.verdict_better_pill = self._overview_verdict_pills["better"]
        self.verdict_worse_pill = self._overview_verdict_pills["worse"]
        self.verdict_same_pill = self._overview_verdict_pills["same"]
        self.verdict_pending_pill = self._overview_verdict_pills["pending"]
        self.verdict_strip.hide()
        matrix_header.addWidget(self.verdict_strip)
        matrix_header.addStretch(1)

        self.table_metric = ComboBox(matrix_card)
        self.table_metric.setAccessibleName(self.tr("Comparison metric"))
        self.table_metric.currentIndexChanged.connect(self._render_workspace)
        matrix_header.addWidget(self.table_metric)
        self.add_benchmark_button = DropDownPushButton(
            FluentIcon.ADD, self.tr("Add benchmark / diagnostic"), matrix_card
        )
        self.add_benchmark_button.setMenu(self.add_benchmark_menu)
        self.add_benchmark_button.setToolTip(
            self.tr("Add a reference benchmark, error comparison, diagnostic, or sharing package")
        )
        self.add_benchmark_button.setAccessibleName(self.tr("Add benchmark / diagnostic"))
        matrix_header.addWidget(self.add_benchmark_button)
        matrix_layout.addLayout(matrix_header)

        matrix_layout.addWidget(self.item_table, 1)

        self.empty_suite_panel = QWidget(matrix_card)
        self.empty_suite_panel.setObjectName("emptySuiteOnboarding")
        empty_layout = QVBoxLayout(self.empty_suite_panel)
        empty_layout.setContentsMargins(24, 32, 24, 32)
        empty_layout.setSpacing(12)
        empty_layout.addStretch(1)
        empty_title = SubtitleLabel(
            self.tr("No validation items in this suite yet"), self.empty_suite_panel
        )
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(empty_title)
        empty_subtitle = CaptionLabel(
            self.tr(
                "Drop EXTXYZ files (.xyz / .extxyz) or folders directly onto this window — validation types are detected automatically — "
                "or choose an action below."
            ),
            self.empty_suite_panel,
        )
        empty_subtitle.setWordWrap(True)
        empty_subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_subtitle.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        empty_layout.addWidget(empty_subtitle)
        empty_layout.addSpacing(6)
        cta_box = QWidget(self.empty_suite_panel)
        cta_grid = QGridLayout(cta_box)
        cta_grid.setContentsMargins(0, 0, 0, 0)
        cta_grid.setHorizontalSpacing(10)
        cta_grid.setVerticalSpacing(10)
        self.cta_import_reference = PrimaryPushButton(
            FluentIcon.ADD, self.tr("Import Reference Dataset"), cta_box
        )
        self.cta_import_reference.clicked.connect(self.import_action.trigger)
        self.cta_compare_efv = PushButton(
            FluentIcon.ALIGNMENT, self.tr("Compare E/F/V/MF Errors"), cta_box
        )
        self.cta_compare_efv.clicked.connect(self.accuracy_action.trigger)
        self.cta_new_diagnostic = PushButton(
            FluentIcon.EDIT, self.tr("New Reference-Free Diagnostic"), cta_box
        )
        self.cta_new_diagnostic.clicked.connect(self.diagnostic_action.trigger)
        self.cta_import_package = PushButton(
            FluentIcon.DOWNLOAD, self.tr("Import Sharing Package"), cta_box
        )
        self.cta_import_package.clicked.connect(self.import_package_action.trigger)
        cta_grid.addWidget(self.cta_import_reference, 0, 0)
        cta_grid.addWidget(self.cta_compare_efv, 0, 1)
        cta_grid.addWidget(self.cta_new_diagnostic, 1, 0)
        cta_grid.addWidget(self.cta_import_package, 1, 1)
        empty_layout.addWidget(cta_box, 0, Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addStretch(1)
        self.empty_suite_panel.hide()
        matrix_layout.addWidget(self.empty_suite_panel, 1)
        for action in (
            self.import_action,
            self.accuracy_action,
            self.diagnostic_action,
            self.import_package_action,
        ):
            action.changed.connect(self._sync_onboarding_actions)
        self.matrix_card = matrix_card
        self.detail_scroll = QScrollArea(self)
        self.detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.detail_scroll.setWidgetResizable(True)
        self.detail_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.detail_scroll.viewport().setAutoFillBackground(False)
        self.detail_scroll.setWidget(self.result_panel)
        self.result_page = self.detail_scroll
        self.gallery_page = QFrame(main)
        self.gallery_page.setObjectName("validationGalleryCard")
        self.gallery_page.setMinimumWidth(0)
        self.gallery_page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.gallery_page.setStyleSheet(
            f"#validationGalleryCard {{ background: {palette.SURFACE}; border: 1px solid {palette.BORDER}; border-radius: 10px; }}"
        )
        gallery_layout = QVBoxLayout(self.gallery_page)
        gallery_layout.setContentsMargins(12, 9, 12, 8)
        gallery_layout.setSpacing(6)
        gallery_header = QHBoxLayout()
        gallery_header.setSpacing(10)
        self.gallery_title = BodyLabel(self.gallery_page)
        self.gallery_title.setMinimumWidth(0)
        gfont = self.gallery_title.font()
        gfont.setPixelSize(13)
        gfont.setBold(True)
        self.gallery_title.setFont(gfont)
        gallery_header.addWidget(self.gallery_title)
        self.gallery_verdict_strip = QFrame(self.gallery_page)
        self.gallery_verdict_strip.setObjectName("galleryVerdictStrip")
        self.gallery_verdict_strip.setStyleSheet("#galleryVerdictStrip { background: transparent; border: none; }")
        gverdict_row = QHBoxLayout(self.gallery_verdict_strip)
        gverdict_row.setContentsMargins(0, 0, 0, 0)
        gverdict_row.setSpacing(6)
        self._gallery_verdict_pills = self._create_verdict_pills(self.gallery_verdict_strip, gverdict_row)
        self.gallery_verdict_strip.hide()
        gallery_header.addWidget(self.gallery_verdict_strip)
        gallery_header.addStretch(1)
        self.gallery_hint = CaptionLabel(self.tr("Click any plot for interactive details"), self.gallery_page)
        self.gallery_hint.setMinimumWidth(0)
        self.gallery_hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        gallery_header.addWidget(self.gallery_hint)
        self.gallery_show_all_button = QPushButton(self.tr("Show all"), self.gallery_page)
        self.gallery_show_all_button.setFixedHeight(26)
        self.gallery_show_all_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.gallery_show_all_button.setStyleSheet(self._soft_toggle_style)
        self.gallery_show_all_button.clicked.connect(self.clear_gallery_group)
        self.gallery_show_all_button.hide()
        gallery_header.addWidget(self.gallery_show_all_button)
        gallery_layout.addLayout(gallery_header)
        self.gallery = ValidationGallery(self._plot_thumbnail, self.gallery_page)
        self.gallery.itemOpened.connect(self._open_item_from_gallery)
        gallery_layout.addWidget(self.gallery, 1)
        self._thumbnail_renderer = None
        for key, widget in (("result", self.result_page), ("items", matrix_card), ("gallery", self.gallery_page)):
            self.page_widgets[key] = widget
            self.pages.addWidget(widget)
        self.item_table.setAlternatingRowColors(False)
        self.item_table.setShowGrid(False)
        self.item_table.verticalHeader().hide()
        self.item_table.verticalHeader().setDefaultSectionSize(38)
        self.item_table.horizontalHeader().setFixedHeight(34)
        self.item_table.setStyleSheet(
            "QTableView { background: white; border: none; outline: none; font-size: 12.5px; "
            "selection-background-color: #F0FDFA; selection-color: #0F172A; }"
            "QTableView::item { border-bottom: 1px solid #F1F5F9; padding: 0 8px; }"
            "QTableView::item:hover { background: #F8FAFC; }"
            "QHeaderView::section { background: #F8FAFC; color: #475569; font-size: 12px; font-weight: 600; "
            "border: none; border-bottom: 1px solid #E2E8F0; padding: 0 8px; }"
        )

        self.manage_actions = {}
        for label, method in [
            ("Open details", self.open_selected_item),
            ("Inspect in Dataset Display", self.inspect_selected_item),
            ("Send to Make Dataset", self.send_selected_item_to_make_dataset),
            ("Rename in this suite…", self.rename_item),
            ("Move to topic…", self.move_items),
            ("Edit analysis version…", self.edit_item),
            ("Remove from this suite", self.remove_items),
            ("Archive unshared items", self.archive_items),
        ]:
            action = Action(self.tr(label), self)
            action.triggered.connect(method)
            self.manage_actions[label] = action
        for table in (self.sidebar_item_list, self.item_table):
            table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            table.customContextMenuRequested.connect(lambda pos, view=table: self._item_menu(view, pos))

        self.workspace_split = QSplitter(Qt.Orientation.Horizontal, self)
        self.workspace_split.setChildrenCollapsible(False)
        self.workspace_split.setHandleWidth(8)
        self.workspace_split.setStyleSheet("QSplitter::handle { background: transparent; }")
        self.workspace_split.addWidget(self.sidebar)
        self.workspace_split.addWidget(main)
        self.workspace_split.setStretchFactor(1, 1)
        self.workspace_split.splitterMoved.connect(lambda *_: self._present_workspace())
        root.addWidget(self.workspace_split, 1)
        self.role_dialog = None
        self._picker_rows = None
        self.cards = {}
        self._card_context = None
        self._card_rows = None
        self._card_state = None
        self.card_scroll = _ModelStrip(self.controls_panel)
        self.detail.seriesVisibilityChanged.connect(self._sync_card_visibility)
        self.edit_models = QPushButton("+  " + self.tr("Add models"), self.controls_panel)
        self.edit_models.setAccessibleName(self.tr("Manage comparison models"))
        self.edit_models.setToolTip(self.tr("Manage comparison models"))
        self.edit_models.setFixedHeight(34)
        self.edit_models.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_models.setStyleSheet(
            f"QPushButton {{ color: {palette.ACCENT_PRESSED}; border: 1px dashed {palette.ACCENT}; "
            f"border-radius: 8px; padding: 0 11px; background: #F0FDFA; font-size: 12.5px; font-weight: 600; }}"
            f"QPushButton:hover {{ background: #CCFBF1; border-color: {palette.ACCENT_PRESSED}; }}"
        )
        self.edit_models.clicked.connect(self._open_role_dialog)
        self._model_bar.addWidget(self.card_scroll, 1)
        self._model_bar.addWidget(self.edit_models)
        self._model_bar.addWidget(self.run_selected_button)
        self.sidebar.setMinimumWidth(212)
        self.sidebar.setMaximumWidth(360)
        self.workspace_split.setSizes([248, 1020])
        self.setMinimumWidth(500)
        self._sync_curve_visibility()
        self._workspace_ready = True
        self.main_panel.installEventFilter(self)
        self._present_workspace()
        self.run_summary.hide()
        self._update_header(None)
        self.show_page("items")

    # -- state & controller properties ----------------------------------------

    @property
    def state(self) -> ValidationWorkspaceState:
        """Pure-Python state object backing this validation workbench."""
        return self._state

    @property
    def controller(self) -> ValidationController:
        """Shared orchestration controller backing this validation workbench."""
        return self._controller

    @property
    def _displayed_suite_id(self) -> int | None:
        return self._state.displayed_suite_id

    @_displayed_suite_id.setter
    def _displayed_suite_id(self, value: int | None) -> None:
        self._state.displayed_suite_id = value

    @property
    def _comparison_ids(self) -> list[int]:
        return self._state.comparison_model_ids

    @_comparison_ids.setter
    def _comparison_ids(self, value: list[int]) -> None:
        self._state.comparison_model_ids = list(value)

    @property
    def checked_ids(self) -> set[str]:
        return self._state.checked_item_ids

    @checked_ids.setter
    def checked_ids(self, value) -> None:
        self._state.checked_item_ids = set(value)

    @property
    def topic_id(self):
        return self._state.topic_id

    @topic_id.setter
    def topic_id(self, value) -> None:
        self._state.set_topic(value)

    @property
    def _focused_reference(self) -> str | None:
        return self._state.focused_reference_id

    @_focused_reference.setter
    def _focused_reference(self, value: str | None) -> None:
        self._state.set_focused_reference(value)

    @property
    def _search_filter(self) -> str:
        return self._state.search_filter

    @_search_filter.setter
    def _search_filter(self, value: str) -> None:
        self._state.set_search_filter(value)

    # -- non-Qt state proxies & controller view hooks -------------------------

    def _init_state_proxies(self) -> None:
        self.model_combo = StateSelectorProxy(
            self._controller.model_selector_items,
            lambda: self._state.current_model_id,
            self._select_model_from_proxy,
            is_enabled=lambda: bool(self.model._rows),
            tooltip=self._controller.model_combo_hint,
            on_clear=self._clear_model_from_proxy,
        )
        self.scope_combo = StateSelectorProxy(
            self._controller.scope_selector_items,
            lambda: self._state.run_scope,
            self._set_run_scope,
            is_enabled=lambda: self._run_task is None,
        )
        self.property_combo = StateSelectorProxy(
            self._controller.property_selector_items,
            lambda: self._state.property_kind,
            self._set_property_kind,
            is_enabled=lambda: self._run_task is None,
        )
        self.curves_button = StateToggleProxy(
            lambda: self._state.curves_expanded,
            lambda checked, trigger: self._set_curves_expanded(checked, update_detail=trigger),
            text=lambda: (
                QCoreApplication.translate("ModelLibraryWidget", "Hide curves")
                if self._state.curves_expanded
                else QCoreApplication.translate("ModelLibraryWidget", "Show curves")
            ),
            is_enabled=lambda: bool(self._benchmarks),
        )

    def _clear_model_from_proxy(self) -> None:
        self._state.set_current_model(None)

    def _set_run_scope(self, scope: str | None) -> None:
        self._state.set_run_scope(scope)
        self._update_run_scope()

    def _set_property_kind(self, kind: str | None, *, load_groups: bool = True) -> None:
        self._state.set_property_kind(kind)
        if load_groups:
            self._load_groups()

    def _set_current_model(self, model_id: int | None) -> None:
        self._state.set_current_model(model_id)

    def _sync_property_selector(self) -> None:
        pass

    def _sync_model_selector(self) -> None:
        self.model_combo.reset_cleared()

    def _sync_baseline_labels(
        self,
        suite_id: int | None,
        baseline: dict | None,
        baseline_note: str,
        tolerance: float | None,
    ) -> None:
        pass

    def _on_groups_loaded(self, multi_group: bool) -> None:
        pass

    def _sync_selector_controls_enabled(self, saved: bool, has_suite: bool) -> None:
        pass

    def _sync_all_groups_button(self, focused: bool) -> None:
        pass

    def _set_curves_expanded(self, expanded: bool, *, update_detail: bool = False) -> None:
        self._state.set_curves_expanded(expanded)
        self._sync_curve_visibility()
        if update_detail and self._state.curves_expanded:
            self._update_detail()

    def _sync_curve_visibility(self) -> None:
        self._controller.sync_curve_visibility()

    def _expand_curves(self) -> None:
        self._set_curves_expanded(True, update_detail=False)

    # -- shared controller delegations ----------------------------------------

    def service(self) -> ValidationService:
        return self._controller.service()

    def current_suite_id(self) -> int | None:
        return self._state.suite_id

    def refresh(
        self,
        suite_id: int | None = None,
        model_id: int | None = None,
        *,
        expected_hash: str | None = None,
    ) -> None:
        self._controller.refresh(suite_id, model_id, expected_hash=expected_hash)

    def current_model_row(self) -> dict | None:
        return self._controller.current_model_row()

    def comparison_ids(self) -> list[int]:
        return self._controller.comparison_ids()

    def set_comparison_ids(self, ids) -> None:
        self._controller.set_comparison_ids(ids)

    def remove_comparison(self, model_id: int) -> None:
        self._controller.remove_comparison(model_id)

    def selected_model_ids(self) -> list[int]:
        return self._controller.selected_model_ids()

    def _load_groups(self, *, update_detail: bool = True) -> None:
        self._controller.load_groups(update_detail=update_detail)

    def _curve_entries(self, benchmark, rows):
        return self._controller.curve_entries(benchmark, rows)

    def edit_diagnostic_plan(self) -> None:
        self._controller.edit_diagnostic_plan()

    def set_diagnostic_seeds(self, seeds) -> None:
        self._controller.set_diagnostic_seeds(seeds)

    def save_diagnostic_plan(self) -> None:
        self._controller.save_diagnostic_plan()

    def open_sampling(self, set_id: str, frame_indices=None):
        return self._controller.open_sampling(set_id, frame_indices=frame_indices)

    def inspect_frames(self, set_id: str, frame_indices=None):
        return self._controller.inspect_frames(set_id, frame_indices=frame_indices)

    def send_frames_to_make_dataset(self, set_id: str, frame_indices=None):
        return self._controller.send_frames_to_make_dataset(set_id, frame_indices=frame_indices)

    def save_current(self) -> None:
        self._controller.save_current()

    def toggle_star(self) -> None:
        self._controller.toggle_star()

    def set_baseline(self) -> None:
        self._controller.set_baseline()

    def set_baseline_for_model(self, model_id: int) -> None:
        self._controller.set_baseline_for_model(model_id)

    def export_validation_package(self) -> None:
        self._controller.export_validation_package()

    def import_validation_package(self) -> None:
        self._controller.import_validation_package()

    def import_reference_batch(self, *, folder: bool = False, paths: list[str] | None = None):
        return self._controller.import_reference_batch(folder=folder, paths=paths)

    def import_benchmark(
        self, *, accuracy: bool = False, initial_path: str | Path | None = None
    ) -> list[dict] | None:
        return self._controller.import_benchmark(accuracy=accuracy, initial_path=initial_path)

    def import_dropped_references(self, paths: list[str], from_folder: bool = False) -> None:
        """Route dropped EXTXYZ files/folders to single-file auto-detect or batch import."""
        if not paths or self._run_task is not None:
            return
        if len(paths) == 1 and not from_folder:
            self.import_benchmark(initial_path=paths[0])
        else:
            self.import_reference_batch(folder=from_folder, paths=paths)

    def _run_focused_item(self, set_id: str) -> None:
        if self._run_task is not None:
            return
        benchmark = next((i for i in self._items if i["id"] == set_id), None)
        if benchmark is None:
            return
        models = self.selected_model_ids() or self.comparison_curve_ids()
        if not models:
            self._open_role_dialog()
            return
        jobs = self._pending_jobs_for([benchmark])
        if not jobs:
            jobs = self.run_jobs(model_ids=models, benchmarks=[benchmark])
        if jobs:
            self._run_validation(jobs=jobs)

    def run_jobs(self, model_id=None, *, model_ids=None, benchmarks=None):
        return self._controller.run_jobs(model_id, model_ids=model_ids, benchmarks=benchmarks)

    def _on_run_clicked(self) -> None:
        self._controller.on_run_clicked()

    def run_all(self):
        return self._controller.run_all()

    def run_current(self):
        return self._controller.run_current()

    def run_selected(self):
        return self._controller.run_selected()

    def retry_failed(self):
        return self._controller.retry_failed()

    def running_model_ids(self, library_root):
        return self._controller.running_model_ids(library_root)

    def import_output_cache(self):
        return self._controller.import_output_cache()

    def _on_run_finished(self) -> None:
        self._controller.on_run_finished()

    # -- workspace UI & presentation ------------------------------------------

    def _update_header(self, baseline):
        suite_name = self.suite_combo.currentText() or self.tr("Model validation")
        current = self.current_model_row()
        self._update_cards(baseline)

        done, compared, regressed, failed = set(), set(), set(), set()
        for column, cell in zip(self.model._columns, current["cells"] if current else ()):
            key = column["set_id"]
            if cell.get("status") == "succeeded":
                done.add(key)
                if cell.get("verdict") in ("better", "same", "worse"):
                    compared.add(key)
                if cell.get("verdict") == "worse":
                    regressed.add(key)
            elif cell.get("status") == "failed":
                failed.add(key)
        parts = [self.tr("Current model evaluated on {done} of {total} items").format(
            done=len(done), total=len(self._items)) if current else self.tr("No current model selected")]
        if compared and baseline != self._state.current_model_id:
            parts.append(self.tr("{regressed} of {compared} comparable items regressed").format(
                regressed=len(regressed), compared=len(compared)))
        if failed:
            parts.append(self.tr("{count} failed").format(count=len(failed)))
        summary = "   ·   ".join(parts) if self._items else self.tr("No validation items")
        self.suite_combo.setToolTip(f"{suite_name}\n{summary}")

    def comparison_curve_ids(self):
        preferred = (
            self.cards
            if (self._library_root, self.current_suite_id()) == self._card_context
            else ()
        )
        return self._state.active_curve_model_ids(
            include_baseline=True, preferred_order=preferred
        )

    def _update_cards(self, baseline):
        keys = self.comparison_curve_ids()
        primary = self._state.current_model_id
        state = (tuple(keys), primary, baseline, self.current_suite_id(), self._run_task is None)
        context = (self._library_root, self.current_suite_id())
        if self._card_context == context and self._card_rows is self.model._rows and self._card_state == state:
            return
        new_comparisons = [key for key in keys if key not in self.cards and key not in (primary, baseline)]
        for key in list(self.cards):
            if context == self._card_context and key in keys:
                continue
            card = self.cards.pop(key)
            self.card_scroll.flow.removeWidget(card)
            card.hide()
            card.deleteLater()
        self._card_context = context
        # Only prefix project name in capsules when two active models share the same name across projects.
        name_counts: dict[str, int] = {}
        for k in keys:
            r = self.model.row(self.model.row_of_model(k))
            if r is not None:
                name_counts[r["name"]] = name_counts.get(r["name"], 0) + 1
        for key in keys:
            row = self.model.row(self.model.row_of_model(key))
            if row is None:
                continue
            is_current, is_base = key == primary, key == baseline
            if is_current:
                role = self.tr("Current model")
                colors = (palette.INFO, palette.INFO_SOFT)
            elif is_base:
                role = self.tr("Baseline model")
                colors = (palette.WARNING_STRONG, palette.WARNING_SOFT)
            else:
                role = self.tr("Comparison model")
                colors = (palette.TEXT_SECONDARY, palette.SURFACE_SUBTLE)
            title = " / ".join(filter(None, (row["project_name"], row["name"])))
            if key not in self.cards:
                card = _ModelCard(self, key)
                self.cards[key] = card
                self.card_scroll.flow.addWidget(card)
            card = self.cards[key]
            short_title = title if name_counts.get(row["name"], 0) > 1 else row["name"]
            card.set_contents(title, short_title, role, colors, self._card_metrics(row), self.detail._series_pen(key).color())
            pin_color = QColor(Qt.GlobalColor.white) if is_base else palette.TEXT_SECONDARY
            card.pin.setIcon(FluentIcon.PIN.colored(pin_color, pin_color))
            card.pin.setStyleSheet(f"QToolButton {{ background: {palette.WARNING_STRONG}; border: 0; border-radius: 5px; }}" if is_base else card.normal_pin_style)
            label = self.tr("Baseline model") if is_base else self.tr("Set baseline model")
            card.pin.setAccessibleName(label)
            card.pin.setToolTip(self.tr("Save to a project to use as baseline") if row["temporary"] else label)
            card.pin.setEnabled(is_base or (not row["temporary"] and self.current_suite_id() is not None and self._run_task is None))
            card.save_temp.setVisible(bool(row["temporary"]) and self._run_task is None)
            card.show_visibility(self.detail.series_visible(key))
            card.remove.setVisible(not is_current and not is_base)
            card.show()
            card.layout().activate()
        self.card_scroll.setVisible(bool(self.cards))
        self.card_scroll.fit_cards()
        if new_comparisons:
            self.card_scroll.ensureWidgetVisible(self.cards[new_comparisons[-1]].remove, 5, 0)
        self._card_rows, self._card_state = self.model._rows, state

    def _open_role_dialog(self):
        if self.role_dialog is None:
            self.role_dialog = ValidationModelPicker(self.window())
            self.role_dialog.roleRequested.connect(self._choose_model_role)
            self.role_dialog.colorRequested.connect(self._set_model_color)
            self.role_dialog.filesDropped.connect(self.add_temporary_models)
        self._picker_rows = None
        self._sync_role_dialog()
        self.role_dialog.show_picker()

    def showEvent(self, event):
        self._curves_suspended = False
        super().showEvent(event)
        self._controller.on_show()
        if self._workspace_ready and self.pages.currentWidget() is self.result_page and self._detail_dirty:
            self._curve_timer.start(16)

    def hideEvent(self, event):
        super().hideEvent(event)
        if self._workspace_ready:
            self._curves_suspended = True
            self._curve_timer.stop()
        if hasattr(self, "groups"):
            self.groups.close_picker()
        if getattr(self, "role_dialog", None) is not None:
            self.role_dialog.close()

    def _sync_role_dialog(self):
        if self.role_dialog is None:
            return
        rows = self.model._rows
        if self._picker_rows is not rows:
            versions = []
            for row in rows:
                key = row["model_id"]
                name = " / ".join(filter(None, (row["project_name"], row["name"])))
                kind = row.get("model_kind") or ""
                if key == 0 and self._draft:
                    kind = parse_model_header(self._draft.data)[0]
                details = [kind.upper()] if kind else []
                if row["temporary"]:
                    details.append(self.tr("Save to a project to use as baseline"))
                if row.get("data_size") is not None:
                    details.append(self.tr("{count} frames").format(count=row["data_size"]))
                details.append(self._card_metrics(row))
                versions.append((key, name, " · ".join(details), self.detail._series_pen(key).color().name()))
            order = (list(self.role_dialog.buttons) if self.role_dialog.isVisible()
                     else self.comparison_curve_ids())
            position = {key: index for index, key in enumerate(order)}
            versions.sort(key=lambda version: position.get(version[0], len(order)))
            self.role_dialog.set_models(versions)
            self._picker_rows = rows
        current = self._state.current_model_id
        baseline = self._state.baseline_model_id
        eligible = {r["model_id"] for r in rows if not r["temporary"]} if self.current_suite_id() is not None else set()
        self.role_dialog.set_roles(current, baseline, self.comparison_ids(), eligible,
                                   running=self._run_task is not None)
        self.role_dialog.setAcceptDrops(self._run_task is None)

    def _set_model_color(self, key, color):
        row = self.model.row(self.model.row_of_model(key))
        if row is None:
            return
        Config.set(f"validation_colors:{self._library_root}", f"{key}:{row['content_hash']}", color.name())
        self.detail.set_series_color(key, color)
        if key in self.cards:
            self.cards[key].color_button.set_color(color)
        if self.role_dialog is not None and key in self.role_dialog.color_buttons:
            self.role_dialog.color_buttons[key].set_color(color)
        self._sync_overview_header_dots()
        self._reload_gallery()

    def is_suite_loaded(self, suite_id):
        return self._loaded and self.current_suite_id() == suite_id and self._library_root == self.service().library.root

    def registry_scorecard(self, suite_id):
        """Read a suite without changing the workbench's selection or computing predictions."""
        active = self.is_suite_loaded(suite_id)
        if active:
            rows, columns = self.model._rows, self.model._columns
        else:
            card = self.service().scorecard(suite_id)
            rows, columns = card["rows"], card["columns"]
        return {
            "rows": rows,
            "columns": [dict(column, display_label=self.model.metric_label(column)) for column in columns],
            "current_id": self._state.current_model_id if active else None,
            "comparison_ids": set(self.comparison_ids()) if active else set(),
            "baseline_id": next((row["model_id"] for row in rows if row["is_baseline"]), None),
        }

    def select_registry_model(self, suite_id, model_id=None, role="open"):
        """Apply a registry handoff only if its suite and model are available."""
        active = self.is_suite_loaded(suite_id)
        if self._run_task is not None and (not active or model_id is not None):
            MessageManager.send_info_message(self.tr("Wait for the current validation run to finish."))
            return False
        if not active or (model_id is not None and self.model.row_of_model(model_id) < 0):
            self.refresh(suite_id)
        if not self.is_suite_loaded(suite_id):
            return False
        if model_id is not None:
            if self.model.row_of_model(model_id) < 0:
                MessageManager.send_info_message(self._unavailable_models.get(model_id) or self.tr("This model is unavailable for this suite."))
                return False
            if role != "open":
                self._choose_model_role(model_id, role)
        return True

    def select_registry_models(self, suite_id, model_ids):
        """Load several models from the Potential Library directly into comparison."""
        requested = list(dict.fromkeys(mid for mid in (model_ids or ()) if mid is not None))
        if not requested:
            return False
        if self._run_task is not None:
            MessageManager.send_info_message(self.tr("Wait for the current validation run to finish."))
            return False
        active = self.is_suite_loaded(suite_id)
        if not active or any(self.model.row_of_model(mid) < 0 for mid in requested):
            self.refresh(suite_id)
        if not self.is_suite_loaded(suite_id):
            return False
        available = [mid for mid in requested if self.model.row_of_model(mid) >= 0]
        skipped = [mid for mid in requested if mid not in available]
        if not available:
            reason = next(
                (self._unavailable_models.get(mid) for mid in skipped if self._unavailable_models.get(mid)),
                None,
            )
            MessageManager.send_info_message(
                translate_runtime_message(reason)
                if reason
                else self.tr("None of the selected potentials are available for this suite.")
            )
            return False
        baseline = self._state.baseline_model_id
        current = next((mid for mid in available if mid != baseline), None)
        selected = list(dict.fromkeys(([baseline] if baseline is not None else []) + available))
        for mid in selected:
            self.detail.set_series_visible(mid, True)
        self._set_current_model(current)
        self._controller.update_comparison_ids(selected)
        self._load_groups(update_detail=False)
        self._on_selection_changed()
        if skipped:
            MessageManager.send_info_message(
                self.tr("Loaded {loaded} potentials; skipped {skipped} unavailable for this suite.").format(
                    loaded=len(available),
                    skipped=len(skipped),
                )
            )
        return True

    def refresh_registered_models(self, model_id=None):
        if self._run_task is None:
            self.refresh()
            reason = getattr(self, "_unavailable_models", {}).get(model_id)
            if reason:
                MessageManager.send_info_message(
                    self.tr("Model registered, but it cannot be used for validation yet: {reason}").format(
                        reason=translate_runtime_message(reason)
                    )
                )

    def _choose_model_role(self, key, role, *, reveal=True):
        row = self.model.row(self.model.row_of_model(key))
        if row is None:
            return
        current = self._state.current_model_id
        base = self._state.baseline_model_id
        selected = self.selected_model_ids()
        if role == model_role(key, current, base, selected):
            return
        next_base = base
        if key == base and self._run_task is not None:
            self._sync_role_dialog()
            return
        if key == current and role != "current":
            # When pinning the current model as baseline while a baseline already exists,
            # swap current <-> baseline instead of leaving the workspace with no current model.
            if role == "baseline" and base is not None and base != key:
                current = base
            else:
                current = None
        if role == "baseline":
            if self._run_task or self.current_suite_id() is None or row["temporary"]:
                self._sync_role_dialog()
                return
            next_base = key
            if base is not None and base not in selected:
                selected.append(base)
        elif role == "current":
            current = key
            if key == base:
                next_base = None
        elif key == base:
            next_base = None
        if role == "hidden":
            selected = [model for model in selected if model != key]
        elif key not in selected:
            selected.append(key)
        if next_base != base:
            try:
                self.service().set_baseline(self.current_suite_id(), next_base)
            except (OSError, ValueError) as error:
                MessageManager.send_error_message(str(error))
                self._sync_role_dialog()
                return
        if reveal and role != "hidden":
            self.detail.set_series_visible(key, True)
        if next_base != base:
            same_curves = role == "baseline" and key in self.cards
            if same_curves:
                self.detail.set_current_series(current)
            self._load_scorecard(current, comparison_ids=selected, update_detail=not same_curves)
        else:
            self._set_current_model(current)
            self._controller.update_comparison_ids(selected)
            self._load_groups(update_detail=False)
            self._on_selection_changed()

    def add_temporary_models(self, paths):
        if self._run_task is not None:
            return
        selected = self.selected_model_ids()
        current = self._state.current_model_id
        added = []
        for path in paths:
            try:
                draft = ModelDraft.from_file(path)
                elements = set(parse_model_header(draft.data)[1])
                if self._items and not any(set(item["elements"]) <= elements for item in self._items):
                    raise ValueError(self.tr("No compatible validation items for {name}.").format(name=path.name))
                key = self.service().capture_model(draft, temporary=True)["id"]
                added.append(key)
                self.detail.set_series_visible(key, True)
            except (OSError, ValueError) as error:
                MessageManager.send_error_message(str(error))
        if added:
            self._load_scorecard(current, comparison_ids=selected + added)

    def _card_metrics(self, row):
        values = []
        for field, symbol, unit in (("force", "F", "meV/Å"), ("energy", "E", "meV/atom")):
            value = row.get(field)
            if value is not None:
                values.append(f"{symbol} {value:.3g} {unit}")
        if not values:
            return ""
        source = self.service().imported_accuracy(row["model_id"])
        group = source.get("group")
        reported = source.get("metrics", {})
        matches = all(row.get(k) == reported.get(k + "_rmse") for k in ("force", "energy"))
        if matches and group in ("train", "test"):
            label = self.tr("Training") if group == "train" else self.tr("Test")
            if source.get("status") != "verified":
                label += " · " + self.tr("Unverified")
        else:
            label = self.tr("Historical RMSE")
        return label + " " + " · ".join(values)

    def _sync_card_visibility(self, key, shown):
        if key in self.cards:
            self.cards[key].show_visibility(shown)
        self._reload_gallery()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "edit_models"):
            self._present_workspace()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize and obj is getattr(self, "main_panel", None):
            self._present_workspace()
        self._controller.handle_event_filter(obj, event)
        return super().eventFilter(obj, event)

    def _on_inspector_toggled(self, checked: bool) -> None:
        if self._syncing_auto_inspector:
            return
        self._inspector_user_preference = bool(checked)
        self.detail.set_inspector_expanded(bool(checked))
        self._present_workspace()

    def _sync_inspector_toggle(self, expanded: bool) -> None:
        if not self._syncing_auto_inspector:
            self._inspector_user_preference = bool(expanded)
        if hasattr(self, "inspector_toggle"):
            with QSignalBlocker(self.inspector_toggle):
                self.inspector_toggle.setChecked(bool(expanded))

    def _sync_onboarding_actions(self) -> None:
        if not hasattr(self, "add_benchmark_button"):
            return
        can_add = self.import_action.isEnabled()
        self.add_benchmark_button.setEnabled(can_add)
        self.sidebar_add_button.setEnabled(can_add)
        self.cta_import_reference.setEnabled(self.import_action.isEnabled())
        self.cta_compare_efv.setEnabled(self.accuracy_action.isEnabled())
        self.cta_new_diagnostic.setEnabled(self.diagnostic_action.isEnabled())
        self.cta_import_package.setEnabled(self.import_package_action.isEnabled())

    def _toggle_sidebar(self, visible: bool) -> None:
        self.sidebar.setVisible(bool(visible))
        self.add_benchmark_button.setVisible(not bool(visible))
        self._present_workspace()

    def _on_type_filter_changed(self, _index: int) -> None:
        self._type_filter_value = self.type_filter.currentData() or "all"
        self._refresh_filtered_items()

    def _create_verdict_pills(self, parent: QWidget, layout: QHBoxLayout) -> dict[str, QWidget]:
        pills: dict[str, QWidget] = {}
        for key in ("eval", "better", "worse", "same", "missing_base", "failed", "pending", "diag_fail"):
            if key == "worse":
                btn = QPushButton(parent)
                btn.setCheckable(True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setToolTip(self.tr("Click to filter only regressed items"))
                btn.clicked.connect(self._toggle_regressed_filter)
                widget: QWidget = btn
            else:
                widget = CaptionLabel(parent)
            widget.hide()
            layout.addWidget(widget)
            pills[key] = widget
        return pills

    def _toggle_regressed_filter(self, checked: bool) -> None:
        self._regressed_only = bool(checked)
        self._refresh_filtered_items()

    def _clear_sidebar_filters(self) -> None:
        self._regressed_only = False
        self._type_filter_value = "all"
        with QSignalBlocker(self.type_filter):
            self.type_filter.setCurrentIndex(0)
        self.sidebar_search.clear()
        self._search_filter = ""
        self._refresh_filtered_items()

    def _populate_manage_topics_menu(self) -> None:
        self.manage_topics_menu.clear()
        saved = (self.current_suite_id() or 0) > 0
        idle = self._run_task is None
        if not self._topics:
            empty = self.manage_topics_menu.addAction(self.tr("No topics yet"))
            empty.setEnabled(False)
            return
        for topic in self._topics:
            sub = self.manage_topics_menu.addMenu(topic["name"])
            rename_act = sub.addAction(
                self.tr("Rename topic…"),
                lambda tk=topic["id"]: self._rename_topic_by_id(tk),
            )
            remove_act = sub.addAction(
                self.tr("Remove topic"),
                lambda tk=topic["id"]: self._remove_topic_by_id(tk),
            )
            rename_act.setEnabled(idle and saved)
            remove_act.setEnabled(idle and saved)

    def _on_view_picker_selected(self, page: str) -> None:
        if page == "gallery":
            self._gallery_group_key = None
        if page != "result":
            self._return_to_gallery = None
        self.show_page(page)

    def _on_sidebar_group_action(self, row: int, action: str) -> None:
        if self._rendering or row < 0:
            return
        hdr = self.sidebar_item_list.item(row, 0)
        gcheck = self.sidebar_item_list.item(row, 1)
        if hdr is None:
            return
        meta = hdr.data(Qt.ItemDataRole.UserRole + 2)
        if not (isinstance(meta, tuple) and len(meta) >= 5 and meta[0] == "group"):
            return
        gkey = meta[1]
        if action == "toggle_collapse":
            if gkey in self._collapsed_topics:
                self._collapsed_topics.discard(gkey)
            else:
                self._collapsed_topics.add(gkey)
            self._render_workspace()
        elif action == "toggle_check":
            gmeta = gcheck.data(Qt.ItemDataRole.UserRole + 3) if gcheck is not None else None
            member_ids = list(gmeta[2]) if isinstance(gmeta, tuple) and len(gmeta) >= 3 else []
            if member_ids:
                all_checked = all(sid in self.checked_ids for sid in member_ids)
                self._check_group(member_ids, not all_checked)
        elif action == "open_group":
            self.open_group_gallery(gkey)

    def open_group_gallery(self, gkey: str) -> None:
        self._gallery_group_key = gkey
        self._return_to_gallery = None
        self.show_page("gallery", defer_curves=False)
        self.sidebar_item_list.viewport().update()
        self._management_state()

    def clear_gallery_group(self) -> None:
        self._gallery_group_key = None
        self.sidebar_item_list.setProperty("activeGalleryGroupKey", None)
        self.sidebar_item_list.viewport().update()
        self._show_gallery()
        self._management_state()

    def _open_item_from_gallery(self, set_id: str) -> None:
        scroll_val = self.gallery.verticalScrollBar().value()
        self._return_to_gallery = (self._gallery_group_key, scroll_val, set_id)
        self.open_item(set_id, preserve_return=True)

    def _return_from_detail_to_gallery(self) -> None:
        if self._return_to_gallery is None:
            return
        gkey, scroll_val, _set_id = self._return_to_gallery
        self._return_to_gallery = None
        self._gallery_group_key = gkey
        self.show_page("gallery", defer_curves=False)
        QTimer.singleShot(0, lambda v=scroll_val: self.gallery.verticalScrollBar().setValue(v))

    def _on_escape_pressed(self) -> None:
        if (
            self.pages.currentWidget() is self.result_page
            and self.editor_scroll.isHidden()
            and self._return_to_gallery is not None
        ):
            self._return_from_detail_to_gallery()

    def _on_sidebar_cell_clicked(self, row: int, col: int) -> None:
        if self._rendering or row < 0:
            return
        first = self.sidebar_item_list.item(row, 0)
        if first is None:
            return
        group_info = first.data(Qt.ItemDataRole.UserRole + 2)
        if isinstance(group_info, tuple) and len(group_info) >= 2 and group_info[0] == "group":
            action = "toggle_collapse" if col == 1 else "open_group"
            self._on_sidebar_group_action(row, action)
            return
        if self.pages.currentWidget() is not self.result_page:
            self._navigate_item(row, col)

    def _translate_chart_badge(self, item: dict) -> str:
        key = chart_badge_key(item)
        labels = {
            "Accuracy": self.tr("Accuracy"),
            "EOS": "EOS",
            "mEOS": "mEOS",
            "Curve": self.tr("Curve"),
            "MAE": "MAE",
            "Energy diff": self.tr("Energy diff"),
            "4-state": self.tr("4-state"),
            "Cross": self.tr("Cross"),
            "Combo": self.tr("Combo"),
            "Diagnostic": self.tr("Diagnostic"),
        }
        return labels.get(key, key)

    def _overview_type_label(self, item: dict) -> str:
        protocol = item.get("protocol")
        summary = item.get("summary") or {}
        if protocol == "eos":
            return self.tr("EOS curve")
        if protocol == "efv":
            return self.tr("Accuracy")
        if protocol == "diagnostic":
            return self.tr("Reference-free diagnostic")
        mode = (summary.get("analysis") or {}).get("mode", "")
        mode_labels = {
            "scan": self.tr("Reference scan"),
            "difference": self.tr("State differences"),
            "four_state": self.tr("Four-state response"),
            "cross": self.tr("Cross response"),
            "combination": self.tr("Signed combination"),
            "slices": self.tr("Accuracy"),
        }
        return mode_labels.get(mode, self._translate_chart_badge(item))

    def _check_dense_eligible(self, benchmark: dict | None) -> tuple[bool, str]:
        if not benchmark:
            return False, ""
        sid = benchmark.get("id")
        if not sid:
            return False, ""
        if sid in self._dense_eligible_cache:
            return self._dense_eligible_cache[sid]
        protocol = benchmark.get("protocol")
        summary = benchmark.get("summary") or {}
        spec = summary.get("analysis") or {}
        if protocol != "eos" and not (
            protocol == "response"
            and spec.get("mode") == "scan"
            and not spec.get("second_axis")
            and spec.get("quantity", "energy") == "energy"
        ):
            res = (False, "")
            self._dense_eligible_cache[sid] = res
            return res
        try:
            frames = self.service().set_frames(sid)
            plan, reason = build_dense_scan_plan(benchmark, frames)
            res = (plan is not None, reason)
        except Exception as error:
            res = (False, str(error))
        self._dense_eligible_cache[sid] = res
        return res

    def _on_dense_curve_toggled(self, enabled: bool) -> None:
        self.detail.set_dense_curve_enabled(enabled)
        if enabled:
            self._ensure_dense_curves()

    def _ensure_dense_curves(self) -> None:
        if not self.detail.dense_curve_enabled or not self.detail._groups:
            return
        benchmark = self.detail._active_benchmark()
        if benchmark is None:
            return
        eligible, reason = self._check_dense_eligible(benchmark)
        if not eligible:
            if reason:
                MessageManager.send_info_message(translate_runtime_message(reason))
            with QSignalBlocker(self.dense_curve_button):
                self.dense_curve_button.setChecked(False)
            self.detail.set_dense_curve_enabled(False)
            return
        model_ids = [mid for mid in self.comparison_curve_ids() if mid is not None]
        if not model_ids:
            return
        hashes = tuple(
            (mid, (self.model.row(self.model.row_of_model(mid)) or {}).get("content_hash", ""))
            for mid in model_ids
        )
        cache_key = (benchmark["id"], hashes)
        if cache_key in self._dense_cache:
            self.detail.set_dense_curves(benchmark["id"], self._dense_cache[cache_key])
            return
        if self._dense_task is not None:
            return
        self._dense_request_id += 1
        req_id = self._dense_request_id
        target_set_id = benchmark["id"]
        task = BackgroundTask(QApplication.instance(), show_tip=False)
        self._dense_task = task

        def _done(payload):
            self._dense_task = None
            curves, err = payload
            if curves:
                self._dense_cache[cache_key] = curves
                # Ignore stale result if the user already navigated to another item.
                active_bm = self.detail._active_benchmark()
                if req_id == self._dense_request_id and active_bm and active_bm.get("id") == target_set_id:
                    self.detail.set_dense_curves(target_set_id, curves)
                    if len(curves) < len(model_ids):
                        MessageManager.send_info_message(
                            self.tr("Dense curve generated for {done}/{total} models.").format(
                                done=len(curves), total=len(model_ids)
                            )
                        )
            elif err:
                MessageManager.send_info_message(translate_runtime_message(err))

        def _failed(msg):
            self._dense_task = None
            if msg:
                MessageManager.send_info_message(translate_runtime_message(msg))

        task.succeeded.connect(_done)
        task.failed.connect(_failed)
        task.finished.connect(task.deleteLater)
        task.start_work(evaluate_dense_scan, self.service(), model_ids, benchmark)

    def _present_workspace(self):
        if not hasattr(self, "edit_models"):
            return
        # Left tree already organizes items into collapsible topic groups; hide redundant top topic selectors.
        self.topic_chips.setFixedHeight(0)
        self.topic_chips.hide()
        self.topic_picker.hide()
        has_items = self.sidebar_item_list.rowCount() > 0
        self.sidebar_item_list.setVisible(has_items)
        self.empty_items_box.setVisible(not has_items)
        has_active_filter = bool(
            self._search_filter
            or (self._type_filter_value and self._type_filter_value != "all")
            or self._regressed_only
        )
        self.clear_filters_button.setVisible(not has_items and bool(self._items) and has_active_filter)
        suite_empty = len(self._items) == 0
        self.item_table.setVisible(not suite_empty)
        self.empty_suite_panel.setVisible(suite_empty)
        self.add_benchmark_button.setVisible(self.sidebar.isHidden())
        self.edit_models.setText("+" if self.width() < 700 else "+  " + self.tr("Manage models"))
        width = self.main_panel.width()
        on_gallery = self.pages.currentWidget() is self.gallery_page
        self.sidebar_item_list.setProperty(
            "activeGalleryGroupKey",
            self._gallery_group_key if on_gallery else None,
        )
        on_result_item = bool(
            self.pages.currentWidget() is self.result_page
            and self.editor_scroll.isHidden()
            and has_items
            and (self.detail._groups or (self.detail._args and self.detail._args[0]))
        )
        self.back_to_gallery_button.setVisible(
            on_result_item and self._return_to_gallery is not None
        )
        eos = bool(
            on_result_item
            and self.detail._groups
            and uses_curve_chart(self.detail._groups[0][1])
        )
        self.chart_tools.setVisible(eos)
        if eos and not self.detail._eos_residual:
            active_bm = self.detail._active_benchmark() or self.detail._groups[0][1]
            is_scan_protocol = active_bm.get("protocol") == "eos" or (
                active_bm.get("protocol") == "response"
                and ((active_bm.get("summary") or {}).get("analysis") or {}).get("mode") == "scan"
                and not ((active_bm.get("summary") or {}).get("analysis") or {}).get("second_axis")
                and ((active_bm.get("summary") or {}).get("analysis") or {}).get("quantity", "energy") == "energy"
            )
            self.dense_curve_button.setVisible(is_scan_protocol)
            cached = self._dense_eligible_cache.get(active_bm.get("id", ""))
            if cached is not None and not cached[0]:
                self.dense_curve_button.setEnabled(False)
                self.dense_curve_button.setToolTip(translate_runtime_message(cached[1]))
            else:
                self.dense_curve_button.setEnabled(True)
                self.dense_curve_button.setToolTip(
                    self.tr("Interpolate intermediate structures along this 1D scan and draw smooth model trend lines (display only; metrics stay on DFT points)")
                )
        else:
            self.dense_curve_button.hide()
        self.inspector_toggle.setVisible(on_result_item)
        self.inspector_toggle.setText(self.tr("Metrics & verdict") if width >= 580 else "")
        if on_result_item:
            # Keep at least ~560px for the main plot before auto-expanding the inspector drawer.
            inspector_min = self.detail.inspector_panel.minimumWidth() or 360
            desired_inspector = (
                self._inspector_user_preference
                if self._inspector_user_preference is not None
                else (len(self.comparison_curve_ids()) >= 2 and (width - inspector_min) >= 560)
            )
            self._syncing_auto_inspector = True
            try:
                self.detail.set_inspector_expanded(desired_inspector)
                with QSignalBlocker(self.inspector_toggle):
                    self.inspector_toggle.setChecked(bool(desired_inspector))
            finally:
                self._syncing_auto_inspector = False
        self.add_eos_groups.setText(self.tr("Comparison branches") if width >= 530 else "")
        candidates = [b for i, b in enumerate(self.plot_switches) if self._plot_switch_available(i)] if eos else []
        gap = self.chart_tools.layout().spacing()
        inspector_width = (self.inspector_toggle.sizeHint().width() + gap) if on_result_item else 0
        back_width = (self.back_to_gallery_button.sizeHint().width() + gap) if not self.back_to_gallery_button.isHidden() else 0
        basic = (
            sum(
                w.sizeHint().width() + gap
                for w in (self.eos_grid_mode, self.dense_curve_button, self.eos_layout, self.add_eos_groups)
                if not w.isHidden()
            )
            if eos
            else 0
        ) + inspector_width + back_width
        nav_width = self.view_picker.width() + self.sidebar_toggle.width() + gap
        compact = width < nav_width + basic + (self.chart_options.sizeHint().width() if eos else 0) + 32
        self.view_picker.setVisible(not compact)
        self.compact_view_picker.setVisible(compact)
        if eos:
            self._sync_offset_switch()
            # Tuck wheel-zoom into More menu to reduce top-bar noise; keep switches 0..2 inline when space permits.
            inline_candidates = [b for i, b in enumerate(self.plot_switches[:3]) if self._plot_switch_available(i)]
            nav_width = (self.compact_view_picker.sizeHint().width() if compact else self.view_picker.width()) + self.sidebar_toggle.width() + gap
            budget = width - nav_width - basic - 32
            overflow_needed = self._plot_switch_available(3)
            used = 0
            shown_buttons = set()
            for btn in inline_candidates:
                bw = btn.width() + gap
                reserve = (self.chart_options.sizeHint().width() + gap) if overflow_needed else 0
                if used + bw <= budget - reserve:
                    shown_buttons.add(btn)
                    used += bw
                else:
                    overflow_needed = True
            for button in self.plot_switches:
                button.setVisible(button in shown_buttons)
            self.chart_options.setVisible(overflow_needed)

    def _reload_gallery(self):
        self.gallery.invalidate()
        self._show_gallery()

    def _gallery_records(self) -> tuple[list[dict], str | None]:
        visible = self.visible_items()
        if self._gallery_group_key is None:
            return visible, None
        gkey = self._gallery_group_key
        matched = [
            item
            for item in visible
            if (str(item["group_id"]) if item.get("group_id") is not None else "__ungrouped__") == gkey
        ]
        if not matched:
            self._gallery_group_key = None
            return visible, None
        glabel = matched[0].get("group_name") or self.tr("Ungrouped")
        return matched, glabel

    def _build_gallery_meta(self, records: list[dict], scoped_group: bool) -> dict[str, dict]:
        current = self._state.current_model_id
        meta_map: dict[str, dict] = {}
        open_hint = self.tr("Details →")
        for item in records:
            view = presentation_for(item["protocol"])
            title = view.item_title(item)
            badge = self._translate_chart_badge(item)
            cat = chart_category(item)
            tone = "mae" if (cat == "states" and chart_badge_key(item) == "MAE") else cat
            metric = headline_metrics_for_set(item)[0]
            display, cur_cell = self._headline_display_for_model(current, item, metric)
            state = self._cell_status(current, item["id"]) if current is not None else {"status": "missing"}
            if current is None or state["status"] == "missing":
                metric_text = self.tr("Not run")
                verdict = "pending"
            elif state["status"] in ("failed", "unsupported"):
                metric_text = self._status_text(state["status"])
                verdict = "worse" if state["status"] == "failed" else "pending"
            else:
                metric_text = display if display != "—" else self.tr("Computed")
                if state.get("worse"):
                    verdict = "worse"
                    if "↑" not in metric_text and state.get("worse_metrics"):
                        metric_text = self.tr("{value} · {metric} regressed").format(
                            value=metric_text, metric=state["worse_metrics"][0]
                        )
                elif state.get("better"):
                    verdict = "better"
                else:
                    verdict = "same"
            meta_map[item["id"]] = {
                "title": title,
                "badge": badge,
                "badge_tone": tone,
                "metric_text": metric_text,
                "verdict": verdict,
                "group_name": "" if scoped_group else (item.get("group_name") or self.tr("Ungrouped")),
                "open_hint": open_hint,
            }
        return meta_map

    def _show_gallery(self):
        if self.pages.currentWidget() is not self.gallery_page:
            return
        records, glabel = self._gallery_records()
        total_visible = len(self.visible_items())
        if glabel is not None:
            self.gallery_title.setText(
                self.tr("All suite items › {topic}  ·  {count}").format(
                    topic=glabel, count=len(records)
                )
            )
            self.gallery_show_all_button.setText(
                self.tr("Show all ({count})").format(count=total_visible)
            )
            self.gallery_show_all_button.show()
            self.gallery_hint.hide()
        else:
            self.gallery_title.setText(self.tr("Gallery") + f"  ·  {len(records)}")
            self.gallery_show_all_button.hide()
            self.gallery_hint.setVisible(bool(records))
        self._populate_verdict_strip(
            self.gallery_verdict_strip,
            self._gallery_verdict_pills,
            records,
            self._state.current_model_id,
            self._state.baseline_model_id,
        )
        meta_map = self._build_gallery_meta(records, scoped_group=glabel is not None)
        self.gallery.set_records(records, meta_map)

    def _plot_thumbnail(self, item, size):
        if self._thumbnail_renderer is None:
            self._thumbnail_renderer = RunDetailPanel(self.gallery)
            self._thumbnail_renderer.hide()
        renderer = self._thumbnail_renderer
        rows = [self.model.row(self.model.row_of_model(key)) for key in self.comparison_curve_ids()]
        entries = self._curve_entries(item, [row for row in rows if row])
        has_succeeded = any(run and run.get("status") == "succeeded" for _, _, run, _ in entries)
        is_accuracy = uses_accuracy_cards(item) or item.get("protocol") == "efv"
        if is_accuracy and not has_succeeded:
            has_failed = any(run and run.get("status") == "failed" for _, _, run, _ in entries)
            empty = CaptionLabel(self.tr("Evaluation failed") if has_failed else self.tr("Not evaluated yet"))
            empty.setStyleSheet("background: #F8FAFC; color: #94A3B8; font-size: 12px; border-radius: 6px;")
            empty.resize(size)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            return empty.grab(), "", ""

        renderer.baseline_id = self._state.baseline_model_id
        renderer._current_key = self._state.current_model_id
        renderer.accuracy_quantity = getattr(self.detail, "accuracy_quantity", "force")
        renderer.group_markers = self.groups.markers
        renderer.model_colors = self.detail.model_colors.copy()
        renderer._series_styles = self.detail._series_styles.copy()
        renderer._hidden_series = self.detail._hidden_series.copy()
        renderer.show_runs(item, entries)
        if renderer._groups:
            chart = renderer.eos_plots[0] if renderer.eos_plots else None
        else:
            chart = renderer.plot
        plots = chart.listDataItems() if chart is not None else []
        if chart is None or not any(line.isVisible() and line.xData is not None and len(line.xData) for line in plots):
            empty = CaptionLabel(self.tr("Not evaluated yet") if not has_succeeded else self.tr("No plotted data"))
            empty.setStyleSheet("background: #F8FAFC; color: #94A3B8; font-size: 12px; border-radius: 6px;")
            empty.resize(size)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            return empty.grab(), "", ""
        x_label, y_label = chart.x_label.text(), chart.y_label.text()
        chart.x_label.hide()
        chart.y_label.hide()
        chart.setFixedSize(size)
        is_discrete_state = (
            item.get("protocol") == "response"
            and ((item.get("summary") or {}).get("analysis") or {}).get("mode")
            in ("combination", "four_state", "cross", "difference")
        )
        if getattr(chart, "category_labels", None) and is_discrete_state:
            # Thumbnails use state indices; full labels remain on the interactive curve.
            chart.set_category_ticks([(x, str(x)) for x in chart.category_labels])
            x_label = renderer.tr("Combination index")
        chart.fit()
        return chart.grab(), x_label, y_label

    def _navigate_item(self, row, column, *_):
        if self._rendering or row < 0 or column != 0:
            return
        item = self.sidebar_item_list.item(row, 0)
        if item is None:
            return
        set_id = item.data(Qt.ItemDataRole.UserRole)
        if set_id:
            self.open_item(set_id)

    def _run_item_missing(self, row, column):
        if column != 0 or self._run_task is not None:
            return
        item = self.sidebar_item_list.item(row, 0)
        key = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not key:
            return
        benchmark = next((i for i in self._items if i["id"] == key), None)
        if benchmark:
            jobs = [job for job in self.run_jobs(model_ids=self.comparison_curve_ids(), benchmarks=[benchmark])
                    if self._cell_status(*job)["status"] in ("missing", "failed")]
            if jobs:
                self._run_validation(jobs=jobs)

    def _active_offset_checkbox(self):
        bm = self.detail._active_benchmark()
        if bm is not None and bm.get("protocol") == "response":
            return self.detail.scan_offset_checkbox
        return self.detail.offset_checkbox

    def _on_offset_switch_toggled(self, checked: bool) -> None:
        cb = self._active_offset_checkbox()
        if cb.isChecked() != checked:
            cb.setChecked(checked)

    def _sync_offset_switch(self) -> None:
        if len(self.plot_switches) < 3:
            return
        cb = self._active_offset_checkbox()
        action = self.plot_switches[2].defaultAction()
        with QSignalBlocker(action):
            action.setChecked(cb.isChecked())
        action.setToolTip(cb.toolTip())

    def _plot_switch_available(self, index):
        if self.detail._groups and index in (1, 2):
            item = self.detail._groups[0][1]
            if item["protocol"] == "response":
                spec = item["summary"]["analysis"]
                if spec["mode"] != "scan" or spec["quantity"] != "energy":
                    return False
        return not (self.detail._eos_residual and index < 2)

    def _chart_options_menu(self):
        menu = self.chart_options.menu()
        menu.clear()
        for index, button in enumerate(self.plot_switches):
            if button.isHidden() and self._plot_switch_available(index):
                menu.addAction(button.defaultAction())

    def apply_canvas_mode(self, _mode):
        if self._workspace_ready:
            self._update_detail()
            self._reload_gallery()

    def _navigator_checked(self, item):
        if self._rendering or item.column() != 1:
            return
        group_meta = item.data(Qt.ItemDataRole.UserRole + 3)
        if isinstance(group_meta, tuple) and len(group_meta) >= 3 and group_meta[0] == "group_check":
            member_ids = group_meta[2]
            if item.checkState() == Qt.CheckState.Checked:
                self.checked_ids.update(member_ids)
            else:
                self.checked_ids.difference_update(member_ids)
            self._sync_all_check_widgets()
            self._update_run_scope()
            return
        set_id = item.data(Qt.ItemDataRole.UserRole)
        if not set_id:
            return
        target_row = self._item_row_for_id.get(set_id)
        if target_row is not None:
            check_item = self.item_table.item(target_row, self.check_column)
            if check_item is not None:
                check_item.setCheckState(item.checkState())

    def tr(self, text, disambiguation=None, n=-1):
        # Preserve dual-context fallback to ModelLibraryWidget for shared workbench translations.
        translated = QCoreApplication.translate("ValidationWorkspace", text, disambiguation, n)
        return (
            translated
            if translated != text
            else QCoreApplication.translate("ModelLibraryWidget", text, disambiguation, n)
        )

    def _on_sidebar_search(self, text: str) -> None:
        self._search_filter = text.strip().casefold()
        self._refresh_filtered_items()

    def _refresh_filtered_items(self):
        self._render_workspace()
        if self._focused_reference and self.metrics_model.kind == "eos" and self._state.curves_expanded:
            self._update_detail()
        else:
            self._focus_first_visible()

    def _scorecard_current_id(self, requested, comparison_ids):
        row = self.model.row(self.model.row_of_model(requested))
        if row is not None:
            return None if row["is_baseline"] else requested
        was_empty = self._state.was_current_model_explicitly_empty(self.current_suite_id())
        if requested is None and (comparison_ids is not None or was_empty):
            return None
        return next((r["model_id"] for r in self.model._rows if not r["is_baseline"]), None)

    def _load_scorecard(self, model_id=None, *, comparison_ids=None, update_detail=True, expected_hash=None):
        self._loading_scorecard = True
        try:
            self._controller.load_scorecard(
                model_id,
                comparison_ids=comparison_ids,
                update_detail=update_detail,
                expected_hash=expected_hash,
            )
        finally:
            self._loading_scorecard = False
        if self._workspace_ready:
            self._reload_workspace()

    def _reload_workspace(self):
        suite_id = self.current_suite_id()
        context = (str(self.service().library.root), suite_id)
        if context != self._workspace_suite:
            self._state.reset_for_suite_switch(suite_id)
            self.groups.set_candidates(None, [])
            self._gallery_group_key = None
            self._return_to_gallery = None
            self._regressed_only = False
            self._workspace_suite = context
            self._detail_dirty = True
        self._items = self.service().suite_items(suite_id) if suite_id is not None else []
        families = {}
        for item in self._items:
            view = presentation_for(item["protocol"])
            if item["protocol"] == "response" and uses_curve_chart(item):
                families[item["id"]] = [(n, branch[0]) for n, branch in enumerate(response_branches(item))]
            elif view.source_group:
                group = view.group(item)
                family = view.family(item) or item["id"]
                families.setdefault(family, []).append((min(group.get("indices") or [0]), item["id"]))
        self.groups.load_markers(self.service().library.root, ([key for _, key in sorted(rows)] for rows in families.values()))
        self.detail.group_markers = self.groups.markers
        self.checked_ids.intersection_update(item["id"] for item in self._items)
        if self._focused_reference not in {item["id"] for item in self._items}:
            self._focused_reference = None
        self._topics = self.service().suite_groups(suite_id) if suite_id is not None else []
        if self.topic_id not in ("all", None) and not any(t["id"] == self.topic_id for t in self._topics):
            self.topic_id = "all"
        self.topic_picker.blockSignals(True)
        self.topic_picker.clear()
        self.topic_picker.addItem(self.tr("All ({count})").format(count=len(self._items)), userData="all")
        for group in self._topics:
            self.topic_picker.addItem(group["name"], userData=group["id"])
        if any(item["group_id"] is None for item in self._items):
            self.topic_picker.addItem(self.tr("Ungrouped"), userData=None)
        self.topic_picker.setCurrentIndex(self.topic_picker.findData(self.topic_id))
        self.topic_picker.blockSignals(False)
        while self.topic_flow.count():
            chip = self.topic_flow.takeAt(0).widget()
            chip.hide()
            chip.deleteLater()
        for index in range(self.topic_picker.count()):
            chip = QPushButton(self.topic_picker.itemText(index), self.topic_chips)
            chip.setCheckable(True)
            chip.setChecked(index == self.topic_picker.currentIndex())
            chip.clicked.connect(lambda _, i=index: self.topic_picker.setCurrentIndex(i))
            chip.setAutoExclusive(True)
            self.topic_flow.addWidget(chip)
            chip.show()
        self._render_workspace()
        self._update_run_scope()
        self._focus_first_visible()

    def _focus_first_visible(self):
        if self.pages.currentWidget() is self.result_page and self.editor_scroll.isHidden():
            if self._focused_reference and not self._state.curves_expanded:
                self.open_item(self._focused_reference)
            elif not self._focused_reference and self.visible_items():
                self.open_item(self.visible_items()[0]["id"])

    def _browse_topic(self, index):
        if index < 0:
            return
        self.topic_id = self.topic_picker.currentData()
        self.topic_flow.itemAt(index).widget().setChecked(True)
        self._refresh_filtered_items()

    def visible_items(self):
        items = [i for i in self._items if self.topic_id == "all" or i["group_id"] == self.topic_id]
        if self._type_filter_value and self._type_filter_value != "all":
            items = [i for i in items if chart_category(i) == self._type_filter_value]
        if self._search_filter:
            items = [
                i
                for i in items
                if self._search_filter in i["name"].casefold()
                or self._search_filter in (i.get("group_name") or "").casefold()
                or self._search_filter in i.get("protocol", "").casefold()
                or self._search_filter in self._translate_chart_badge(i).casefold()
            ]
        if self._regressed_only and self._state.current_model_id is not None:
            current = self._state.current_model_id
            items = [i for i in items if self._cell_status(current, i["id"]).get("worse")]
        return items

    def selected_benchmarks(self):
        if not self._workspace_ready:
            return self._controller.selected_benchmarks()
        return [i for i in self._items if i["id"] in self.checked_ids]

    def _cell_status(self, model_id, set_id):
        row = self.model.row(self.model.row_of_model(model_id))
        pairs = (
            [(col, cell) for col, cell in zip(self.model._columns, row["cells"]) if col["set_id"] == set_id]
            if row
            else []
        )
        first = pairs[0][1] if pairs else {"status": "missing", "error": ""}
        ranked = [(col, cell) for col, cell in pairs if col.get("better", "none") != "none"]
        comparable_verdicts = [
            cell.get("verdict")
            for _, cell in ranked
            if cell.get("verdict") in ("better", "worse", "same")
        ]
        worse_metrics = [
            QCoreApplication.translate("ScorecardTableModel", col["label"])
            for col, cell in ranked
            if cell.get("verdict") == "worse"
        ]
        has_worse = bool(worse_metrics)
        has_better = any(v == "better" for v in comparable_verdicts) and not has_worse
        all_same = (
            bool(ranked)
            and len(comparable_verdicts) == len(ranked)
            and all(v == "same" for v in comparable_verdicts)
        )
        missing_baseline = (
            first.get("status") == "succeeded"
            and bool(ranked)
            and len(comparable_verdicts) < len(ranked)
            and not has_worse
        )
        diag_failures = 0
        for col, cell in pairs:
            if col.get("protocol") == "diagnostic" and col.get("metric") == "check_failures":
                val = cell.get("value")
                if cell.get("status") == "succeeded" and val is not None:
                    diag_failures = int(round(float(val)))
        return dict(
            first,
            worse=has_worse,
            better=has_better,
            same=all_same,
            comparable=bool(comparable_verdicts) and len(comparable_verdicts) == len(ranked),
            missing_baseline=missing_baseline,
            worse_metrics=worse_metrics,
            is_diagnostic=bool(pairs and pairs[0][0].get("protocol") == "diagnostic"),
            diag_failures=diag_failures,
        )

    def _headline_display_for_model(self, model_id, item, metric):
        """Return (formatted_text, cell_dict) for a model on a validation item."""
        column = next(
            (
                n + 1
                for n, c in enumerate(self.model._columns)
                if c["set_id"] == item["id"] and c["metric"] == metric.key
            ),
            -1,
        )
        model_row = self.model.row(self.model.row_of_model(model_id))
        cell = model_row["cells"][column - 1] if model_row and column > 0 else None
        value = cell["value"] if cell and cell.get("status") == "succeeded" else None
        if value is not None:
            display = format_metric(value, metric.better) + (" " + metric.unit if metric.unit else "")
            if cell.get("verdict") == "better":
                display = self.tr("{value} ↓ Improved").format(value=display)
            elif cell.get("verdict") == "worse":
                display = self.tr("{value} ↑ Regressed").format(value=display)
            return display, cell
        status = (cell or {}).get("status", "missing")
        return ("—" if status in ("missing", "succeeded") else self._status_text(status)), cell

    def _render_workspace(self):
        if not self._workspace_ready or self._rendering:
            return
        self._rendering = True
        self.item_table.setUpdatesEnabled(False)
        self.sidebar_item_list.setUpdatesEnabled(False)
        try:
            models = self.comparison_curve_ids()
            baseline = self._state.baseline_model_id
            current = self._state.current_model_id
            extra_models = [mid for mid in models if mid != current and mid is not None]
            base_headers = [
                self.tr(label)
                for label in (
                    "Validation item",
                    "Topic",
                    "Analysis",
                    "Role",
                    "Frames",
                    "Current model metric",
                    "Status",
                )
            ]
            extra_headers = []
            for mid in extra_models:
                idx = self.model.row_of_model(mid)
                m_row = self.model.row(idx)
                m_name = m_row["name"] if m_row else self.service().get_model(mid)["name"]
                if mid == baseline:
                    m_name = self.tr("{name} (Baseline)").format(name=m_name)
                extra_headers.append(m_name)

            self.item_table.blockSignals(True)
            focused = {
                self.item_table.item(i.row(), 0).data(Qt.ItemDataRole.UserRole)
                for i in self.item_table.selectionModel().selectedRows()
                if self.item_table.item(i.row(), 0) is not None
            }
            self.item_table.clearSelection()
            self.item_table.clearContents()
            self.check_column = 7 + len(extra_models)
            self.item_table.setColumnCount(self.check_column + 1)
            if current is not None:
                current_label = self._state.model_labels.get(current, "")
                base_headers[5] = current_label.split(" / ")[-1]
            self.item_table.setHorizontalHeaderLabels(base_headers + extra_headers + ["✓"])
            self.item_table.horizontalHeaderItem(self.check_column).setToolTip(
                self.tr("Click to check or uncheck all visible items")
            )
            header = self.item_table.horizontalHeader()
            # Keep model values adjacent, with run checkboxes separate from navigation.
            model_columns = {key: column for column, key in enumerate(extra_models, 7)}
            model_columns[current] = 5
            self._overview_model_columns = dict(model_columns)
            ordered_columns = [model_columns[key] for key in models] or [5]
            for position, column in enumerate([self.check_column, 0, 2, *ordered_columns, 6]):
                header.moveSection(header.visualIndex(column), position)
            for column in (1, 3, 4):
                self.item_table.setColumnHidden(column, True)
            for column in (5, 6):
                self.item_table.setColumnHidden(column, current is None and bool(extra_models))
            self.item_table.setColumnHidden(self.check_column, False)
            for col, align in (
                (0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                (2, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                (6, Qt.AlignmentFlag.AlignCenter),
                (self.check_column, Qt.AlignmentFlag.AlignCenter),
            ):
                hdr_item = self.item_table.horizontalHeaderItem(col)
                if hdr_item is not None:
                    hdr_item.setTextAlignment(align)
            for col in ordered_columns:
                hdr_item = self.item_table.horizontalHeaderItem(col)
                if hdr_item is not None:
                    hdr_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._sync_overview_header_dots()

            items = self.visible_items()
            kinds = {item["protocol"] for item in items}
            choices = ()
            if len(kinds) == 1 and presentation_for(items[0]["protocol"]).choose_table_metric:
                choices = tuple(dict.fromkeys(metric for item in items for metric in headline_metrics_for_set(item)))
            if [self.table_metric.itemData(i) for i in range(self.table_metric.count())] != [m.key for m in choices]:
                self.table_metric.blockSignals(True)
                self.table_metric.clear()
                for metric in choices:
                    label = QCoreApplication.translate("ScorecardTableModel", metric.label)
                    self.table_metric.addItem(f"{label} ({metric.unit})", userData=metric.key)
                self.table_metric.blockSignals(False)
            self.table_metric.setVisible(len(choices) > 1)
            if self._focused_reference and not any(i["id"] == self._focused_reference for i in items):
                self._focused_reference = None
                self._set_curves_expanded(False)
                self._sync_comparison_groups(None)
            if not self._state.curves_expanded:
                self.curves_hint.setText(
                    self.tr("No matching items")
                    if not items and self._items
                    else self.tr("Select a validation item on the left to inspect its curves")
                )
                self.overview_label.setText(self.tr("Item details"))
            self.item_table.setRowCount(len(items))
            roles = {
                "training": self.tr("Training regression"),
                "development": self.tr("Development validation"),
                "validation": self.tr("Validation (declared)"),
                "unknown": self.tr("Not declared"),
            }

            self.sidebar_item_list.blockSignals(True)
            self._item_row_for_id = {}
            self._nav_row_for_id = {}
            nav_entries = []

            title_counts: dict[str, int] = {}
            eos_family_counts: dict[str, int] = {}
            for item in items:
                v = presentation_for(item["protocol"])
                short_t = v.item_title(item)
                title_counts[short_t] = title_counts.get(short_t, 0) + 1
                if v.source_group:
                    fam = v.family(item) or item["id"]
                    eos_family_counts[fam] = eos_family_counts.get(fam, 0) + 1

            def _needs_marker(item_dict: dict) -> bool:
                v = presentation_for(item_dict["protocol"])
                if not v.source_group:
                    return False
                fam = v.family(item_dict) or item_dict["id"]
                return eos_family_counts.get(fam, 0) > 1

            for row, item in enumerate(items):
                self._item_row_for_id[item["id"]] = row
                view = presentation_for(item["protocol"])
                short_title = view.item_title(item)
                group_label = item.get("group_name") or self.tr("Ungrouped")
                table_title = (
                    f"{group_label} / {short_title}"
                    if title_counts.get(short_title, 0) > 1 and item.get("group_name")
                    else short_title
                )
                name = QTableWidgetItem(table_title)
                marker = self.groups.markers.get(item["id"])
                if marker and _needs_marker(item):
                    name.setIcon(group_marker_icon(marker))
                name.setData(Qt.ItemDataRole.UserRole, item["id"])
                name.setToolTip(item["name"])
                check = QTableWidgetItem()
                check.setData(Qt.ItemDataRole.UserRole, item["id"])
                check.setToolTip(self.tr("Evaluate checked items"))
                check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                check.setCheckState(Qt.CheckState.Checked if item["id"] in self.checked_ids else Qt.CheckState.Unchecked)
                self.item_table.setItem(row, self.check_column, check)
                self.item_table.setItem(row, 0, name)
                protocol = protocol_for_set(item)
                summary = item["summary"] or {}
                role = (summary.get("analysis") or {}).get("role", item.get("provenance", {}).get("role", "unknown"))
                metric = protocol.metric(self.table_metric.currentData()) if choices else headline_metrics_for_set(item)[0]
                display, cur_cell = self._headline_display_for_model(current, item, metric)
                state = self._cell_status(current, item["id"])
                other_regressed = bool(
                    state.get("worse")
                    and (cur_cell is None or cur_cell.get("verdict") != "worse")
                    and state.get("worse_metrics")
                )
                if other_regressed:
                    display = self.tr("{value} · {metric} ↑ Regressed").format(
                        value=display, metric=state["worse_metrics"][0]
                    )
                status_label = self.tr("Update needed") if state.get("previous_version") else self._status_text(state["status"])
                values = [
                    group_label,
                    QCoreApplication.translate("ScorecardTableModel", metric.label)
                    if choices
                    else self._overview_type_label(item),
                    roles.get(role, role),
                    str(summary.get("frames", len(summary.get("volumes", [])))),
                    display,
                    status_label,
                ]
                for c, value in enumerate(values, 1):
                    entry = QTableWidgetItem(str(value))
                    entry.setData(Qt.ItemDataRole.UserRole, item["id"])
                    entry.setToolTip(str(value))
                    if c == 2:
                        entry.setForeground(QColor("#64748B"))
                    elif c == 5:
                        entry.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        if value == "—" and cur_cell and cur_cell["status"] == "succeeded":
                            entry.setToolTip("\n".join(translate_runtime_message(w) for w in summary.get("warnings", [])) or str(value))
                        if other_regressed:
                            entry.setForeground(QColor(palette.PLOT_REJECT))
                        elif cur_cell and cur_cell.get("verdict") in ("better", "worse"):
                            entry.setForeground(QColor(palette.PLOT_SHOW if cur_cell["verdict"] == "better" else palette.PLOT_REJECT))
                        elif cur_cell and cur_cell.get("status") == "failed":
                            entry.setForeground(QColor(palette.DANGER))
                        elif cur_cell and cur_cell.get("status") == "unsupported":
                            entry.setForeground(QColor(palette.WARNING_STRONG))
                        elif value == "—":
                            entry.setForeground(QColor("#94A3B8"))
                    elif c == 6:
                        entry.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        if state.get("previous_version"):
                            entry.setForeground(QColor(palette.WARNING_STRONG))
                        elif state["status"] == "succeeded":
                            entry.setForeground(QColor("#0F766E"))
                        elif state["status"] == "failed":
                            entry.setForeground(QColor(palette.DANGER))
                        elif state["status"] == "unsupported":
                            entry.setForeground(QColor(palette.WARNING_STRONG))
                        else:
                            entry.setForeground(QColor("#94A3B8"))
                    self.item_table.setItem(row, c, entry)

                for extra_idx, mid in enumerate(extra_models):
                    extra_display, extra_cell = self._headline_display_for_model(mid, item, metric)
                    extra_item = QTableWidgetItem(str(extra_display))
                    extra_item.setData(Qt.ItemDataRole.UserRole, item["id"])
                    extra_item.setToolTip(str(extra_display))
                    extra_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    if extra_cell and extra_cell.get("verdict") in ("better", "worse"):
                        extra_item.setForeground(QColor(palette.PLOT_SHOW if extra_cell["verdict"] == "better" else palette.PLOT_REJECT))
                    elif extra_cell and extra_cell.get("status") == "failed":
                        extra_item.setForeground(QColor(palette.DANGER))
                    elif extra_cell and extra_cell.get("status") == "unsupported":
                        extra_item.setForeground(QColor(palette.WARNING_STRONG))
                    elif extra_display == "—":
                        extra_item.setForeground(QColor("#94A3B8"))
                    self.item_table.setItem(row, 7 + extra_idx, extra_item)

                if item["id"] in focused:
                    self.item_table.selectionModel().select(
                        self.item_table.model().index(row, 0),
                        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
                    )

                nav_item = QTableWidgetItem(short_title)
                if marker:
                    nav_item.setIcon(name.icon())
                status = status_label if current is not None else ""
                ink, fill = palette.TEXT_SECONDARY, palette.SURFACE_SUBTLE
                if state["status"] == "succeeded":
                    ink, fill = palette.SUCCESS, palette.SUCCESS_SOFT
                elif state["status"] == "failed":
                    ink, fill = palette.DANGER, palette.DANGER_SOFT
                elif state["status"] == "unsupported":
                    ink, fill = palette.WARNING_STRONG, palette.WARNING_SOFT
                count_label = self.tr("{count} frames").format(count=values[3])
                if protocol.kind == "diagnostic":
                    count_label = self.tr("{count} scan points").format(count=len(summary.get("coordinates", [])))
                subtitle = f"{values[0]} · {count_label}"
                badge = self._translate_chart_badge(item)
                nav_item.setData(Qt.ItemDataRole.UserRole + 1, (subtitle, badge, status, ink, fill))
                nav_item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, f"{subtitle} · {badge} · {status}")
                nav_item.setData(Qt.ItemDataRole.UserRole, item["id"])
                nav_item.setToolTip(f"{item['name']}\n{subtitle} · {self.tr('Current model')}: {status}" if status else item["name"])
                nav_entries.append((item, group_label, nav_item, QTableWidgetItem(check)))

            use_groups = bool(self._topics) and self.topic_id == "all" and bool(nav_entries)
            self.sidebar_item_list.setColumnWidth(1, 46 if use_groups else 28)

            def _item_tone(item_dict: dict) -> str:
                cat = chart_category(item_dict)
                if cat == "states" and chart_badge_key(item_dict) == "MAE":
                    return "mae"
                return cat

            self._visible_group_members: dict[str, list[str]] = {}
            if use_groups:
                grouped_order: list[tuple[str, str, list]] = []
                group_buckets: dict[str, list] = {}
                for entry in nav_entries:
                    item, glabel, _, _ = entry
                    gkey = str(item["group_id"]) if item.get("group_id") is not None else "__ungrouped__"
                    if gkey not in group_buckets:
                        group_buckets[gkey] = []
                        grouped_order.append((gkey, glabel, group_buckets[gkey]))
                    group_buckets[gkey].append(entry)

                nav_rows: list[tuple] = []
                for gkey, glabel, members in grouped_order:
                    member_ids = [e[0]["id"] for e in members]
                    self._visible_group_members[gkey] = member_ids
                    checked_count = sum(1 for sid in member_ids if sid in self.checked_ids)
                    collapsed = gkey in self._collapsed_topics
                    nav_rows.append(("group", gkey, glabel, len(members), collapsed, checked_count, member_ids))
                    if not collapsed:
                        for idx_in_group, entry in enumerate(members):
                            is_last = idx_in_group == len(members) - 1
                            nav_rows.append(("item", entry, True, is_last, _needs_marker(entry[0])))

                self.sidebar_item_list.setRowCount(len(nav_rows))
                for nav_row, payload in enumerate(nav_rows):
                    if payload[0] == "group":
                        _, gkey, glabel, count, collapsed, checked_count, member_ids = payload
                        hdr = QTableWidgetItem(glabel)
                        hdr.setData(Qt.ItemDataRole.UserRole, None)
                        hdr.setData(
                            Qt.ItemDataRole.UserRole + 2,
                            ("group", gkey, glabel, count, collapsed, checked_count),
                        )
                        hdr.setFlags(Qt.ItemFlag.ItemIsEnabled)
                        hdr.setToolTip(
                            self.tr("Click checkbox to toggle all items in {topic}; click header to expand or collapse").format(
                                topic=glabel
                            )
                        )
                        gcheck = QTableWidgetItem()
                        gcheck.setData(Qt.ItemDataRole.UserRole, None)
                        gcheck.setData(Qt.ItemDataRole.UserRole + 3, ("group_check", gkey, member_ids))
                        gcheck.setFlags(Qt.ItemFlag.ItemIsEnabled)
                        if checked_count <= 0:
                            gstate = Qt.CheckState.Unchecked
                        elif checked_count >= count:
                            gstate = Qt.CheckState.Checked
                        else:
                            gstate = Qt.CheckState.PartiallyChecked
                        gcheck.setCheckState(gstate)
                        gcheck.setToolTip(hdr.toolTip())
                        self.sidebar_item_list.setItem(nav_row, 0, hdr)
                        self.sidebar_item_list.setItem(nav_row, 1, gcheck)
                        self.sidebar_item_list.setRowHeight(nav_row, 34 if nav_row > 0 else 30)
                    else:
                        _, entry, indented, is_last, show_marker = payload
                        item, _glabel, nav_item, nav_check = entry
                        nav_item.setData(
                            Qt.ItemDataRole.UserRole + 2,
                            ("item", indented, is_last, _item_tone(item), show_marker),
                        )
                        self._nav_row_for_id[item["id"]] = nav_row
                        self.sidebar_item_list.setItem(nav_row, 0, nav_item)
                        self.sidebar_item_list.setItem(nav_row, 1, nav_check)
                        self.sidebar_item_list.setRowHeight(nav_row, 34)
                        if item["id"] == self._focused_reference:
                            self.sidebar_item_list.setCurrentCell(nav_row, 0)
            else:
                self.sidebar_item_list.setRowCount(len(nav_entries))
                for nav_row, (item, _glabel, nav_item, nav_check) in enumerate(nav_entries):
                    is_last = nav_row == len(nav_entries) - 1
                    nav_item.setData(
                        Qt.ItemDataRole.UserRole + 2,
                        ("item", False, is_last, _item_tone(item), _needs_marker(item)),
                    )
                    self._nav_row_for_id[item["id"]] = nav_row
                    self.sidebar_item_list.setItem(nav_row, 0, nav_item)
                    self.sidebar_item_list.setItem(nav_row, 1, nav_check)
                    self.sidebar_item_list.setRowHeight(nav_row, 34)
                    if item["id"] == self._focused_reference:
                        self.sidebar_item_list.setCurrentCell(nav_row, 0)

            self.empty_items.setText(self.tr("No matching items") if self._items else self.tr("No validation items"))
        finally:
            self.sidebar_item_list.blockSignals(False)
            self.item_table.blockSignals(False)
            self.item_table.setUpdatesEnabled(True)
            self.sidebar_item_list.setUpdatesEnabled(True)
            self._rendering = False
        self.matrix_title.setText(self.tr("Overview") + f"  ·  {len(items)}")
        self._fit_overview_table_columns()
        self._update_verdict_strip(items, current, baseline)
        self._sync_sidebar_selection_bar(items)
        self._update_header(baseline)
        if self.role_dialog is not None and self.role_dialog.isVisible():
            self._sync_role_dialog()
        self._management_state()
        self._present_workspace()
        self._show_gallery()

    def _populate_verdict_strip(self, strip: QFrame, pills: dict[str, QWidget], items, current, baseline) -> None:
        if not items or current is None:
            strip.hide()
            return
        done = better = worse = same = missing_base = failed = pending = diag_fail = 0
        has_base = baseline is not None and baseline != current
        for item in items:
            state = self._cell_status(current, item["id"])
            status = state["status"]
            if status == "succeeded":
                done += 1
                if state.get("is_diagnostic"):
                    diag_fail += int(state.get("diag_failures") or 0)
                elif has_base:
                    if state.get("worse"):
                        worse += 1
                    elif state.get("better"):
                        better += 1
                    elif state.get("same"):
                        same += 1
                    elif state.get("missing_baseline"):
                        missing_base += 1
            elif status == "failed":
                failed += 1
            elif status == "missing":
                pending += 1

        def _style_pill(widget: QWidget, text: str, fg: str, bg: str, *, active: bool = False) -> None:
            widget.setText(text)
            border = f"1px solid {fg}" if active else "none"
            if isinstance(widget, QPushButton):
                with QSignalBlocker(widget):
                    widget.setChecked(active)
                widget.setStyleSheet(
                    f"QPushButton {{ color:{fg}; background:{bg}; border:{border}; border-radius:6px; "
                    f"padding:2px 8px; font-size:11.5px; font-weight:600; }}"
                    f"QPushButton:hover {{ border: 1px solid {fg}; }}"
                )
            else:
                widget.setStyleSheet(
                    f"color:{fg}; background:{bg}; border-radius:6px; padding:2px 8px; font-size:11.5px; font-weight:600;"
                )
            widget.show()

        _style_pill(
            pills["eval"],
            self.tr("Evaluated {done}/{total}").format(done=done, total=len(items)),
            palette.TEXT_PRIMARY,
            "#EEF2F6",
        )
        if has_base:
            _style_pill(
                pills["better"],
                self.tr("Improved {count}").format(count=better),
                palette.SUCCESS if better else palette.TEXT_MUTED,
                palette.SUCCESS_SOFT if better else "#F1F5F9",
            )
            _style_pill(
                pills["worse"],
                self.tr("Regressed {count}").format(count=worse),
                palette.DANGER if (worse or self._regressed_only) else palette.TEXT_MUTED,
                palette.DANGER_SOFT if (worse or self._regressed_only) else "#F1F5F9",
                active=self._regressed_only,
            )
            pills["worse"].setEnabled(worse > 0 or self._regressed_only)
            if same:
                _style_pill(
                    pills["same"],
                    self.tr("Unchanged {count}").format(count=same),
                    palette.TEXT_SECONDARY,
                    "#F1F5F9",
                )
            else:
                pills["same"].hide()
            if missing_base:
                _style_pill(
                    pills["missing_base"],
                    self.tr("No baseline {count}").format(count=missing_base),
                    palette.WARNING_STRONG,
                    palette.WARNING_SOFT,
                )
            else:
                pills["missing_base"].hide()
        else:
            for key in ("better", "worse", "same", "missing_base"):
                pills[key].hide()
        if failed:
            _style_pill(
                pills["failed"],
                self.tr("Failed {count}").format(count=failed),
                palette.DANGER,
                palette.DANGER_SOFT,
            )
        else:
            pills["failed"].hide()
        if pending:
            _style_pill(
                pills["pending"],
                self.tr("Not run {count}").format(count=pending),
                palette.TEXT_SECONDARY,
                "#F1F5F9",
            )
        else:
            pills["pending"].hide()
        if diag_fail:
            _style_pill(
                pills["diag_fail"],
                self.tr("Check failures {count}").format(count=diag_fail),
                palette.WARNING_STRONG,
                palette.WARNING_SOFT,
            )
        else:
            pills["diag_fail"].hide()
        strip.show()

    def _update_verdict_strip(self, items, current, baseline) -> None:
        self._populate_verdict_strip(
            self.verdict_strip,
            self._overview_verdict_pills,
            items,
            current,
            baseline,
        )

    def _refresh_progressive_items(self, completed_set_ids: set[str]) -> None:
        """Incrementally update completed scorecard rows, status badges, and active curves."""
        if not self._workspace_ready or self._rendering or not completed_set_ids:
            return
        self._rendering = True
        try:
            items = self.visible_items()
            items_by_id = {item["id"]: item for item in items}
            models = self.comparison_curve_ids()
            current = self._state.current_model_id
            baseline = self._state.baseline_model_id
            extra_models = [mid for mid in models if mid != current and mid is not None]
            kinds = {item["protocol"] for item in items}
            choose_metric = bool(
                items and len(kinds) == 1 and presentation_for(items[0]["protocol"]).choose_table_metric
            )
            self.item_table.blockSignals(True)
            self.sidebar_item_list.blockSignals(True)
            for row in range(self.item_table.rowCount()):
                name_item = self.item_table.item(row, 0)
                if name_item is None:
                    continue
                set_id = name_item.data(Qt.ItemDataRole.UserRole)
                if set_id not in completed_set_ids:
                    continue
                item = items_by_id.get(set_id)
                if item is None:
                    continue
                protocol = protocol_for_set(item)
                summary = item["summary"] or {}
                metric = (
                    protocol.metric(self.table_metric.currentData())
                    if choose_metric and self.table_metric.currentData()
                    else headline_metrics_for_set(item)[0]
                )
                display, cur_cell = self._headline_display_for_model(current, item, metric)
                state = self._cell_status(current, set_id)
                status_label = (
                    self.tr("Update needed")
                    if state.get("previous_version")
                    else self._status_text(state["status"])
                )
                metric_item = self.item_table.item(row, 5)
                if metric_item is not None:
                    metric_item.setText(str(display))
                    tooltip = (
                        "\n".join(translate_runtime_message(w) for w in summary.get("warnings", [])) or str(display)
                        if display == "—" and cur_cell and cur_cell["status"] == "succeeded"
                        else str(display)
                    )
                    metric_item.setToolTip(tooltip)
                    if cur_cell and cur_cell.get("verdict") in ("better", "worse"):
                        metric_item.setForeground(
                            QColor(palette.PLOT_SHOW if cur_cell["verdict"] == "better" else palette.PLOT_REJECT)
                        )
                    else:
                        metric_item.setData(Qt.ItemDataRole.ForegroundRole, None)
                status_item = self.item_table.item(row, 6)
                if status_item is not None:
                    status_item.setText(status_label)
                    status_item.setToolTip(status_label)
                for extra_idx, mid in enumerate(extra_models):
                    col_idx = 7 + extra_idx
                    if col_idx >= self.check_column:
                        break
                    extra_display, extra_cell = self._headline_display_for_model(mid, item, metric)
                    extra_item = self.item_table.item(row, col_idx)
                    if extra_item is not None:
                        extra_item.setText(str(extra_display))
                        extra_item.setToolTip(str(extra_display))
                        if extra_cell and extra_cell.get("verdict") in ("better", "worse"):
                            extra_item.setForeground(
                                QColor(
                                    palette.PLOT_SHOW
                                    if extra_cell["verdict"] == "better"
                                    else palette.PLOT_REJECT
                                )
                            )
                        else:
                            extra_item.setData(Qt.ItemDataRole.ForegroundRole, None)
                nav_row = self._nav_row_for_id.get(set_id)
                nav_item = self.sidebar_item_list.item(nav_row, 0) if nav_row is not None else None
                if nav_item is not None:
                    data = nav_item.data(Qt.ItemDataRole.UserRole + 1)
                    if data:
                        subtitle, badge, _, _, _ = data
                        status = status_label if current is not None else ""
                        ink, fill = palette.TEXT_SECONDARY, palette.SURFACE_SUBTLE
                        if state["status"] == "succeeded":
                            ink, fill = palette.SUCCESS, palette.SUCCESS_SOFT
                        elif state["status"] == "failed":
                            ink, fill = palette.DANGER, palette.DANGER_SOFT
                        elif state["status"] == "unsupported":
                            ink, fill = palette.WARNING_STRONG, palette.WARNING_SOFT
                        nav_item.setData(Qt.ItemDataRole.UserRole + 1, (subtitle, badge, status, ink, fill))
                        nav_item.setData(
                            Qt.ItemDataRole.AccessibleDescriptionRole,
                            f"{subtitle} · {badge} · {status}",
                        )
                        tip = (
                            f"{item['name']}\n{subtitle} · {self.tr('Current model')}: {status}"
                            if status
                            else item["name"]
                        )
                        nav_item.setToolTip(tip)
            self.sidebar_item_list.viewport().update()
            self.item_table.viewport().update()
        finally:
            self.sidebar_item_list.blockSignals(False)
            self.item_table.blockSignals(False)
            self._rendering = False
        self._update_verdict_strip(items, current, baseline)
        self._update_header(self._state.baseline_model_id)
        self._sync_sidebar_selection_bar()
        if self.pages.currentWidget() is self.gallery_page:
            self._show_gallery()
        else:
            self.gallery.invalidate()
        if self._focused_reference in completed_set_ids:
            self._detail_dirty = True
            if (
                self.pages.currentWidget() is self.result_page
                and self.editor_scroll.isHidden()
                and self._state.curves_expanded
            ):
                self._update_detail()

    def _status_text(self, status):
        return {
            "missing": self.tr("Not run"),
            "succeeded": self.tr("Computed"),
            "failed": self.tr("Failed"),
            "unsupported": self.tr("Unsupported"),
        }.get(status, status)

    def _item_checked(self, item):
        if self._rendering or item.column() != self.check_column:
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.checked_ids.add(key)
        else:
            self.checked_ids.discard(key)
        nav_row = self._nav_row_for_id.get(key)
        nav = self.sidebar_item_list.item(nav_row, 1) if nav_row is not None else None
        if nav is not None:
            self.sidebar_item_list.blockSignals(True)
            nav.setCheckState(item.checkState())
            self.sidebar_item_list.blockSignals(False)
        self._sync_sidebar_group_headers()
        self._sync_sidebar_selection_bar()
        self._update_run_scope()

    def _pending_jobs_for(self, items: list[dict]) -> list[tuple[int, str]]:
        """Unified compatible pending (missing or failed) jobs using active batch comparison models."""
        model_ids = self.selected_model_ids()
        if not model_ids or not items:
            return []
        jobs = self.run_jobs(model_ids=model_ids, benchmarks=items)
        return [
            job
            for job in jobs
            if self._cell_status(*job)["status"] in ("missing", "failed")
        ]

    def _unrun_ids_for(self, items: list[dict]) -> list[str]:
        unrun: list[str] = []
        seen: set[str] = set()
        for _mid, sid in self._pending_jobs_for(items):
            if sid not in seen:
                seen.add(sid)
                unrun.append(sid)
        return unrun

    def _sync_sidebar_group_headers(self) -> None:
        self.sidebar_item_list.blockSignals(True)
        try:
            for row in range(self.sidebar_item_list.rowCount()):
                hdr = self.sidebar_item_list.item(row, 0)
                gcheck = self.sidebar_item_list.item(row, 1)
                if hdr is None or gcheck is None:
                    continue
                meta = hdr.data(Qt.ItemDataRole.UserRole + 2)
                gmeta = gcheck.data(Qt.ItemDataRole.UserRole + 3)
                if not (isinstance(meta, tuple) and len(meta) >= 5 and meta[0] == "group"):
                    continue
                member_ids = gmeta[2] if isinstance(gmeta, tuple) and len(gmeta) >= 3 else []
                checked_count = sum(1 for sid in member_ids if sid in self.checked_ids)
                count = meta[3]
                hdr.setData(
                    Qt.ItemDataRole.UserRole + 2,
                    ("group", meta[1], meta[2], count, meta[4], checked_count),
                )
                if checked_count <= 0:
                    gstate = Qt.CheckState.Unchecked
                elif checked_count >= count:
                    gstate = Qt.CheckState.Checked
                else:
                    gstate = Qt.CheckState.PartiallyChecked
                gcheck.setCheckState(gstate)
        finally:
            self.sidebar_item_list.blockSignals(False)
        self.sidebar_item_list.viewport().update()

    def _sync_all_check_widgets(self) -> None:
        self.item_table.blockSignals(True)
        self.sidebar_item_list.blockSignals(True)
        try:
            for row in range(self.item_table.rowCount()):
                cell = self.item_table.item(row, self.check_column)
                if cell is not None:
                    sid = cell.data(Qt.ItemDataRole.UserRole)
                    cell.setCheckState(
                        Qt.CheckState.Checked if sid in self.checked_ids else Qt.CheckState.Unchecked
                    )
            for row in range(self.sidebar_item_list.rowCount()):
                cell = self.sidebar_item_list.item(row, 1)
                if cell is None:
                    continue
                sid = cell.data(Qt.ItemDataRole.UserRole)
                if sid:
                    cell.setCheckState(
                        Qt.CheckState.Checked if sid in self.checked_ids else Qt.CheckState.Unchecked
                    )
        finally:
            self.sidebar_item_list.blockSignals(False)
            self.item_table.blockSignals(False)
        self._sync_sidebar_group_headers()
        self._sync_sidebar_selection_bar()
        self.item_table.viewport().update()

    def _sync_sidebar_selection_bar(self, items: list[dict] | None = None) -> None:
        if not hasattr(self, "sidebar_selection_bar"):
            return
        visible = self.visible_items() if items is None else items
        total = len(visible)
        self.sidebar_selection_bar.setVisible(total > 0)
        if total == 0:
            return
        vis_checked = sum(1 for item in visible if item["id"] in self.checked_ids)
        if vis_checked == 0:
            state = Qt.CheckState.Unchecked
            label = self.tr("Select all")
        elif vis_checked >= total:
            state = Qt.CheckState.Checked
            label = self.tr("Selected {checked}/{total}").format(checked=vis_checked, total=total)
        else:
            state = Qt.CheckState.PartiallyChecked
            label = self.tr("Selected {checked}/{total}").format(checked=vis_checked, total=total)
        self.select_all_button.set_check_state(state, label)
        hidden_checked = max(0, len(self.checked_ids) - vis_checked)
        self.clear_checks_button.setText(self.tr("Clear all") if hidden_checked else self.tr("Clear"))
        self.clear_checks_button.setVisible(bool(self.checked_ids))

        unrun_ids = self._unrun_ids_for(visible)
        self.check_unrun_button.setVisible(bool(unrun_ids))
        if unrun_ids:
            self.check_unrun_button.setText(self.tr("Select unrun ({count})").format(count=len(unrun_ids)))

        group_keys = list(getattr(self, "_visible_group_members", {}).keys())
        self.collapse_all_button.setVisible(len(group_keys) >= 2)
        if len(group_keys) >= 2:
            all_collapsed = all(gkey in self._collapsed_topics for gkey in group_keys)
            self.collapse_all_button.setIcon(
                FluentIcon.CHEVRON_DOWN_MED if all_collapsed else FluentIcon.UP
            )
            self.collapse_all_button.setToolTip(
                self.tr("Expand all groups") if all_collapsed else self.tr("Collapse all groups")
            )

    def _on_overview_header_clicked(self, logical_index: int) -> None:
        if logical_index == self.check_column:
            self._toggle_visible_checks()

    def _toggle_visible_checks(self) -> None:
        visible_ids = [i["id"] for i in self.visible_items()]
        if not visible_ids:
            return
        if all(sid in self.checked_ids for sid in visible_ids):
            self.checked_ids.difference_update(visible_ids)
        else:
            self.checked_ids.update(visible_ids)
        self._sync_all_check_widgets()
        self._update_run_scope()

    def check_unrun_visible(self) -> None:
        visible = self.visible_items()
        visible_ids = {item["id"] for item in visible}
        unrun_ids = self._unrun_ids_for(visible)
        # Only update visible items so checked items outside current filters are preserved.
        self.checked_ids.difference_update(visible_ids)
        self.checked_ids.update(unrun_ids)
        self._sync_all_check_widgets()
        self._update_run_scope()

    def _check_group(self, member_ids: list[str], checked: bool) -> None:
        if checked:
            self.checked_ids.update(member_ids)
        else:
            self.checked_ids.difference_update(member_ids)
        self._sync_all_check_widgets()
        self._update_run_scope()

    def _toggle_collapse_all_groups(self) -> None:
        group_keys = list(getattr(self, "_visible_group_members", {}).keys())
        if not group_keys:
            return
        if all(gkey in self._collapsed_topics for gkey in group_keys):
            self._collapsed_topics.difference_update(group_keys)
        else:
            self._collapsed_topics.update(group_keys)
        self._render_workspace()

    def check_visible(self):
        self.checked_ids.update(i["id"] for i in self.visible_items())
        self._render_workspace()
        self._update_run_scope()

    def clear_checks(self):
        self.checked_ids.clear()
        self._render_workspace()
        self._update_run_scope()

    def show_page(self, key, *, defer_curves=True):
        if not self._workspace_ready:
            return
        self._curve_timer.stop()
        if key != "result":
            self.groups.close_picker()
        self.pages.setCurrentWidget(self.page_widgets[key])
        self.view_picker.setCurrentItem(key)
        self.compact_view_picker.setCurrentIndex(self.compact_view_picker.findData(key))
        self._present_workspace()
        if key == "gallery":
            self._show_gallery()
        if key == "result":
            if defer_curves:
                self._curve_timer.start(16)
            else:
                self._show_current_curve()

    def _show_current_curve(self):
        if self._curves_suspended or self.pages.currentWidget() is not self.result_page or not self.editor_scroll.isHidden():
            return
        if self._focused_reference and self._state.curves_expanded:
            if self._detail_dirty:
                self._update_detail()
        else:
            self._focus_first_visible()

    def _compare_cell(self, row, column):
        if column != self.check_column:
            item = self.item_table.item(row, 0)
            if item is not None:
                self.open_item(item.data(Qt.ItemDataRole.UserRole))

    def open_item(self, set_id, *, preserve_return: bool = False):
        items = self.visible_items()
        index = next((i for i, item in enumerate(items) if item["id"] == set_id), None)
        if index is None:
            return
        if not preserve_return:
            self._return_to_gallery = None
        self.editor_scroll.hide()
        self.diagnostic_editor.hide()
        self._focused_reference = set_id
        self._set_property_kind(items[index]["protocol"], load_groups=False)
        self._load_groups(update_detail=False)
        nav_row = self._nav_row_for_id.get(set_id)
        if nav_row is None and bool(self._topics) and self.topic_id == "all":
            gkey = str(items[index]["group_id"]) if items[index].get("group_id") is not None else "__ungrouped__"
            if gkey in self._collapsed_topics:
                self._collapsed_topics.discard(gkey)
                self._render_workspace()
                nav_row = self._nav_row_for_id.get(set_id)
        if nav_row is not None:
            self.sidebar_item_list.blockSignals(True)
            self.sidebar_item_list.setCurrentCell(nav_row, 0)
            self.sidebar_item_list.blockSignals(False)
        if not self.item_table.selectionModel().isRowSelected(index):
            self.item_table.selectRow(index)
        self.item_table.scrollToItem(self.item_table.item(index, 0))
        self._expand_curves()
        self._detail_dirty = True
        if self.pages.currentWidget() is self.result_page:
            self._update_detail()
        else:
            self.show_page("result", defer_curves=False)
        self._present_workspace()

    def _group_marker_changed(self, key, symbol):
        self.detail.set_group_marker(key, symbol)
        for table in (self.sidebar_item_list, self.item_table):
            for row in range(table.rowCount()):
                item = table.item(row, 0)
                if item and item.data(Qt.ItemDataRole.UserRole) == key:
                    item.setIcon(group_marker_icon(symbol))
                    break
        self._reload_gallery()

    def _set_current_group(self, key):
        if self.detail.magnetic_selection is not None:
            self.groups.browse(key)
            self._update_detail()
        else:
            self.open_item(key)

    def _focus_plot_group(self, tag):
        if self.detail.magnetic_selection is not None:
            self.groups.focus(tag)
        elif self.groups.comparisons:
            self.groups.focus(self.metrics_model.benchmarks[int(tag[1:]) - 1]["id"])
        else:
            self._controller.focus_plot_group(tag)

    def _select_all_groups(self):
        if hasattr(self, "groups") and self.groups.focused:
            self.groups.expand()
        else:
            self._controller.select_all_groups()

    def _sync_comparison_groups(self, benchmark):
        candidates = []
        view = presentation_for(benchmark["protocol"]) if benchmark else None
        family = view.family(benchmark) if view else None
        magnetic = benchmark and benchmark["protocol"] == "response" and uses_curve_chart(benchmark)
        current = self._focused_reference
        if magnetic:
            self.service().response_plot_series(benchmark)
            from NepTrainKit.core.validation.response_plot import exchange_plot_view

            display_summary = exchange_plot_view(benchmark["summary"], self.detail.response_kind)
            branches = response_branches(dict(benchmark, summary=display_summary))
            candidates = [(key, label, self.tr("{count} frames").format(count=len(indices)))
                          for key, label, indices in branches]
            keys = [key for key, _, _ in candidates]
            if self.groups.current in keys:
                current = self.groups.current
            else:
                current = keys[0]
                series = display_summary.get("plot_series") or []
                if presentation_for("response").item_badge(benchmark) == "MAE" and series:
                    self.groups.comparisons = {key for key, branch in zip(keys[1:], series[1:])
                                              if branch.get("plane") == series[0].get("plane")}
                elif series and benchmark["summary"]["analysis"]["mode"] == "four_state":
                    self.groups.comparisons = {key for key, branch in zip(keys[1:], series[1:])
                                              if branch.get("condition") == series[0].get("condition")}
                else:
                    self.groups.comparisons = set(keys[1:])
                self.groups.focused = False
        elif family:
            for item in self.visible_items():
                if item["protocol"] == benchmark["protocol"] and view.family(item) == family:
                    group = view.group(item)
                    caption = self.tr("{count} frames").format(count=len(group["indices"]))
                    candidates.append((item["id"], str(group["value"]), caption))
        self.groups.set_candidates(current, candidates)
        self.detail.magnetic_selection = None
        if magnetic:
            self.detail.magnetic_selection = {current} if self.groups.focused else self.groups.comparisons | {current}
        self.detail.magnetic_can_focus = bool(magnetic and self.groups.comparisons)
        self.detail.eos_current_id = current if len(candidates) > 1 else None
        self.add_eos_groups.setVisible(len(candidates) > 1)
        eos = bool(benchmark and uses_curve_chart(benchmark))
        accuracy = bool(benchmark and uses_accuracy_cards(benchmark))
        self.chart_tools.setVisible(eos)
        self.standard_options.setVisible(not eos and not accuracy)
        self.detail.title_label.setVisible(not eos and not accuracy)
        self.detail.info_label.setVisible(not eos and not accuracy)
        comparing = bool(self.groups.comparisons) and not self.groups.focused
        self.eos_layout.setVisible(comparing)

    def _update_detail(self):
        self.detail._current_key = self._state.current_model_id
        if self._workspace_ready:
            self._curve_timer.stop()
            if self._curves_suspended or self.pages.currentWidget() is not self.result_page:
                self._detail_dirty = True
                return
            self._detail_dirty = False
        group_rows = None
        group_total = None
        if self._workspace_ready and self._state.curves_expanded:
            benchmarks = self.metrics_model.benchmarks
            row = next((i for i, item in enumerate(benchmarks) if item["id"] == self._focused_reference), None)
            if row is None:
                self.detail.show_runs(None, [])
                self._sync_comparison_groups(None)
                return
            with QSignalBlocker(self._group_selection):
                self._controller.select_group_row(row)
            self._controller.sync_selected_groups_state()
            self._sync_comparison_groups(benchmarks[row])
            if presentation_for(benchmarks[row]["protocol"]).source_group:
                keys = self.groups.comparisons | {self._focused_reference}
                group_rows = [row] if self.groups.focused else [i for i, item in enumerate(benchmarks) if item["id"] in keys]
                group_total = len(keys)
        self._controller.render_detail(group_rows=group_rows, group_total=group_total)
        if self._workspace_ready:
            if self._focused_reference and self.detail._args[0] and group_rows is None:
                self.detail.title_label.setText(self.detail._args[0]["name"])
            self._present_workspace()
            if self.detail.dense_curve_enabled and not self.dense_curve_button.isHidden():
                self._ensure_dense_curves()

    def open_scorecard(self, suite_id, model_id=None, *, draft=None, expected_hash=None):
        self._controller.open_scorecard(
            suite_id, model_id, draft=draft, expected_hash=expected_hash, show_curves=False
        )
        self.show_page("items" if not self._items else "result", defer_curves=False)

    def _sync_overview_header_dots(self) -> None:
        model_columns = getattr(self, "_overview_model_columns", None) or {}
        for col in range(self.item_table.columnCount()):
            hdr_item = self.item_table.horizontalHeaderItem(col)
            if hdr_item is not None:
                hdr_item.setData(_OverviewHeaderView.DotColorRole, None)
        for mid, col in model_columns.items():
            if mid is None or col >= self.item_table.columnCount():
                continue
            hdr_item = self.item_table.horizontalHeaderItem(col)
            if hdr_item is None:
                continue
            hdr_item.setData(_OverviewHeaderView.DotColorRole, self.detail._series_pen(mid).color().name())
        self.item_table.horizontalHeader().viewport().update()

    def _fit_overview_table_columns(self) -> None:
        cols = self.item_table.columnCount()
        if cols < 7 or not hasattr(self, "check_column"):
            return
        header = self.item_table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(38)
        fm = self.item_table.fontMetrics()

        # Assign crisp Fluent checkbox delegate to the active check column only
        for c in range(cols):
            self.item_table.setItemDelegateForColumn(
                c, self._overview_check_delegate if c == self.check_column else None
            )

        # Fixed compact checkbox column
        header.setSectionResizeMode(self.check_column, QHeaderView.ResizeMode.Fixed)
        self.item_table.setColumnWidth(self.check_column, 40)

        # Validation item column: fit actual content cleanly without hogging half the table
        max_name_w = fm.horizontalAdvance(self.item_table.horizontalHeaderItem(0).text() if self.item_table.horizontalHeaderItem(0) else "") + 28
        for r in range(self.item_table.rowCount()):
            it = self.item_table.item(r, 0)
            if it is not None:
                extra = 22 if not it.icon().isNull() else 0
                max_name_w = max(max_name_w, fm.horizontalAdvance(it.text()) + 28 + extra)
        name_w = max(132, min(208, max_name_w))
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.item_table.setColumnWidth(0, name_w)

        # Analysis column: compact content-fitted
        max_type_w = fm.horizontalAdvance(self.item_table.horizontalHeaderItem(2).text() if self.item_table.horizontalHeaderItem(2) else "") + 24
        for r in range(self.item_table.rowCount()):
            it = self.item_table.item(r, 2)
            if it is not None:
                max_type_w = max(max_type_w, fm.horizontalAdvance(it.text()) + 24)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        self.item_table.setColumnWidth(2, max(78, min(116, max_type_w)))

        # Status column: compact fixed-feel width
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Interactive)
        self.item_table.setColumnWidth(6, 78)

        # Model metric columns: share remaining space evenly so comparisons breathe
        model_cols = sorted(set((getattr(self, "_overview_model_columns", None) or {0: 5}).values()))
        for col in model_cols:
            if col < cols and not self.item_table.isColumnHidden(col):
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)

    def _select_model_from_proxy(self, model_id):
        if not self._workspace_ready:
            self._state.set_current_model(model_id)
            self._controller.on_model_changed()
            return
        if model_id is not None and self._card_state is not None:
            self._choose_model_role(model_id, "current")
        else:
            self._state.set_current_model(model_id)
            self._controller.on_model_changed()

    def _on_selection_changed(self, *, update_detail=True):
        if self._color_rows is not self.model._rows:
            saved = Config.get_section(f"validation_colors:{self._library_root}")
            colors = {}
            for row in self.model._rows:
                key, digest = row["model_id"], row["content_hash"]
                color = saved.get(f"{key}:{digest}") or saved.get(f"0:{digest}")
                if color and QColor(color).isValid():
                    colors[key] = color
            self.detail.model_colors = colors
            self._color_rows = self.model._rows
        self._controller.sync_common_actions(update_detail=update_detail)
        if self._workspace_ready:
            self.gallery.invalidate()
            if not self._loading_scorecard:
                self._render_workspace()

    def _update_run_scope(self, *args):
        self._controller.update_run_scope()
        if not self._workspace_ready:
            return
        self.run_selected_button.setToolTip(self._scope_hint_text + "\n" + self._scope_hint_tooltip)
        if self._run_task is None:
            total_checked = len(self.checked_ids)
            if total_checked == 0:
                self.run_selected_button.setText(self.tr("Evaluate checked items"))
            else:
                visible_ids = {item["id"] for item in self.visible_items()}
                hidden_checked = sum(1 for sid in self.checked_ids if sid not in visible_ids)
                if hidden_checked > 0:
                    self.run_selected_button.setText(
                        self.tr("Evaluate {total} ({hidden} hidden)").format(
                            total=total_checked, hidden=hidden_checked
                        )
                    )
                else:
                    self.run_selected_button.setText(
                        self.tr("Evaluate {total} items").format(total=total_checked)
                    )
        idle = self._run_task is None
        saved = self.current_suite_id() is not None and self.current_suite_id() > 0
        self.new_suite_button.setEnabled(idle)
        for widget in (self.new_topic_button, self.existing_button, self.organize_button):
            widget.setEnabled(idle and saved)
        self._sync_onboarding_actions()
        self._management_state()

    def _item_menu(self, table, pos):
        menu = QMenu(table)
        row = table.rowAt(pos.y())
        valid_item_row = row >= 0
        group_ctx = None
        if row >= 0:
            if table is self.sidebar_item_list:
                cell = table.item(row, 0)
                meta = cell.data(Qt.ItemDataRole.UserRole + 2) if cell is not None else None
                if isinstance(meta, tuple) and len(meta) >= 5 and meta[0] == "group":
                    gcheck = table.item(row, 1)
                    gmeta = gcheck.data(Qt.ItemDataRole.UserRole + 3) if gcheck is not None else None
                    member_ids = gmeta[2] if isinstance(gmeta, tuple) and len(gmeta) >= 3 else []
                    group_ctx = (meta[1], meta[2], member_ids)
                    valid_item_row = False
                else:
                    set_id = cell.data(Qt.ItemDataRole.UserRole) if cell is not None else None
                    if not set_id:
                        valid_item_row = False
                    else:
                        table.setCurrentCell(row, 0)
                        target = self._item_row_for_id.get(set_id)
                        if target is not None:
                            self.item_table.selectRow(target)
            elif not table.selectionModel().isRowSelected(row):
                table.selectRow(row)
        if group_ctx is not None:
            gkey, _glabel, member_ids = group_ctx
            menu.addAction(
                self.tr("View group plots"),
                lambda key=gkey: self.open_group_gallery(key),
            )
            is_collapsed = gkey in self._collapsed_topics
            menu.addAction(
                self.tr("Expand group") if is_collapsed else self.tr("Collapse group"),
                lambda key=gkey: (
                    self._collapsed_topics.discard(key) if key in self._collapsed_topics else self._collapsed_topics.add(key),
                    self._render_workspace(),
                ),
            )
            menu.addSeparator()
            all_checked = bool(member_ids) and all(sid in self.checked_ids for sid in member_ids)
            if all_checked:
                menu.addAction(
                    self.tr("Uncheck group"),
                    lambda ids=list(member_ids): self._check_group(ids, False),
                )
            else:
                menu.addAction(
                    self.tr("Check entire group"),
                    lambda ids=list(member_ids): self._check_group(ids, True),
                )
            group_items = [i for i in self.visible_items() if i["id"] in set(member_ids)]
            group_unrun = self._unrun_ids_for(group_items)
            if group_unrun:
                menu.addAction(
                    self.tr("Select unrun in group ({count})").format(count=len(group_unrun)),
                    lambda gids=list(member_ids), uids=list(group_unrun): (
                        self.checked_ids.difference_update(gids),
                        self._check_group(uids, True),
                    ),
                )
            group_keys = list(getattr(self, "_visible_group_members", {}).keys())
            if len(group_keys) >= 2:
                menu.addSeparator()
                all_collapsed = all(k in self._collapsed_topics for k in group_keys)
                menu.addAction(
                    self.tr("Expand all groups") if all_collapsed else self.tr("Collapse all groups"),
                    self._toggle_collapse_all_groups,
                )
            if gkey != "__ungrouped__" and (self.current_suite_id() or 0) > 0 and self._run_task is None:
                try:
                    topic_key = int(gkey)
                except ValueError:
                    topic_key = None
                if topic_key is not None:
                    menu.addSeparator()
                    menu.addAction(
                        self.tr("Rename topic…"),
                        lambda tk=topic_key: self._rename_topic_by_id(tk),
                    )
                    menu.addAction(
                        self.tr("Remove topic"),
                        lambda tk=topic_key: self._remove_topic_by_id(tk),
                    )
            menu.addSeparator()
        elif valid_item_row:
            for name, action in self.manage_actions.items():
                if table is self.item_table or name != "Open details":
                    menu.addAction(action)
            menu.addSeparator()
        menu.addAction(self.tr("Check visible items"), self.check_visible).setEnabled(bool(table.rowCount()))
        menu.addAction(self.tr("Clear checks"), self.clear_checks).setEnabled(bool(self.checked_ids))
        menu.exec(table.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def _management_ids(self):
        return [
            self.item_table.item(i.row(), 0).data(Qt.ItemDataRole.UserRole)
            for i in self.item_table.selectionModel().selectedRows()
            if self.item_table.item(i.row(), 0) is not None
        ]

    def _management_state(self):
        if not self._workspace_ready:
            return
        count = len(self._management_ids())
        saved = (self.current_suite_id() or 0) > 0
        idle = self._run_task is None
        topic = self.topic_id
        for action in self.topic_actions:
            action.setEnabled(idle and saved and isinstance(topic, int))
        for name, action in self.manage_actions.items():
            action.setEnabled(
                idle
                and count > 0
                and (
                    name in ("Open details", "Inspect in Dataset Display", "Send to Make Dataset")
                    or saved
                )
                and (
                    count == 1
                    if name in (
                        "Open details",
                        "Inspect in Dataset Display",
                        "Send to Make Dataset",
                        "Rename in this suite…",
                        "Edit analysis version…",
                    )
                    else True
                )
            )

    def _run_validation(self, *args, **kwargs):
        task = self._controller.run_validation(*args, **kwargs)
        if task is not None:
            self.run_summary.show()
        return task

    def _change(self, operation):
        try:
            operation()
        except (OSError, ValueError) as error:
            MessageManager.send_error_message(str(error))
            return False
        self.refresh()
        return True

    def show_diagnostic_editor(self):
        self._controller.show_diagnostic_editor()
        if self._workspace_ready and not self.editor_scroll.isHidden():
            self.show_page("result")

    def _prepare_diagnostic_plan(self, name, experiments, temporary=False):
        self._controller.prepare_diagnostic_plan(name, experiments, temporary=temporary)
        if self._workspace_ready and self.editor_scroll.isHidden() and self._items:
            self._focused_reference = self._items[0]["id"]
            self.open_item(self._focused_reference)

    def create_suite(self):
        name, ok = QInputDialog.getText(self, self.tr("New suite"), self.tr("Suite name"))
        if ok and name.strip():
            try:
                record = self.service().create_suite(name)
            except Exception as error:
                MessageManager.send_error_message(str(error))
                return
            self.refresh(record["id"])
            self.show_page("items")

    def create_topic(self):
        name, ok = QInputDialog.getText(self, self.tr("New topic"), self.tr("Topic name"))
        if ok and name.strip():
            self._change(lambda: self.service().create_group(self.current_suite_id(), name))

    def rename_topic(self):
        if isinstance(self.topic_id, int):
            self._rename_topic_by_id(self.topic_id)

    def _rename_topic_by_id(self, key: int):
        topic = next((t for t in self._topics if t["id"] == key), None)
        if topic is None:
            return
        name, ok = QInputDialog.getText(
            self, self.tr("Rename topic"), self.tr("Topic name"), text=topic["name"]
        )
        if ok:
            self._change(lambda: self.service().rename_group(self.current_suite_id(), key, name))

    def remove_topic(self):
        if isinstance(self.topic_id, int):
            self._remove_topic_by_id(self.topic_id)

    def _remove_topic_by_id(self, key: int):
        self._change(lambda: self.service().remove_group(self.current_suite_id(), key))

    def open_selected_item(self):
        ids = self._management_ids()
        if len(ids) == 1:
            self.open_item(ids[0])

    def inspect_selected_item(self):
        ids = self._management_ids()
        if len(ids) == 1:
            self.inspect_frames(ids[0])

    def send_selected_item_to_make_dataset(self):
        ids = self._management_ids()
        if len(ids) == 1:
            self.open_sampling(ids[0])

    def rename_item(self):
        ids = self._management_ids()
        if len(ids) != 1:
            return
        item = next(i for i in self._items if i["id"] == ids[0])
        name, ok = QInputDialog.getText(
            self, self.tr("Rename in this suite"), self.tr("Item name"), text=item["name"]
        )
        if ok:
            self._change(lambda: self.service().rename_suite_item(self.current_suite_id(), ids[0], name))

    def move_items(self):
        ids = self._management_ids()
        if not ids:
            return
        names = [self.tr("Ungrouped")] + [t["name"] for t in self._topics]
        name, ok = QInputDialog.getItem(self, self.tr("Move to topic"), self.tr("Topic"), names, editable=True)
        if not ok or not name.strip():
            return
        try:
            group = None if name == names[0] else self.service().create_group(self.current_suite_id(), name)["id"]
            self._change(lambda: self.service().assign_group(self.current_suite_id(), ids, group))
        except ValueError as error:
            MessageManager.send_error_message(str(error))

    def remove_items(self):
        ids = self._management_ids()
        if not ids:
            return
        box = MessageBox(
            self.tr("Remove from this suite"),
            self.tr(
                "Remove {count} items? Other suites, source files and historical evaluations are preserved."
            ).format(count=len(ids)),
            self.window(),
        )
        if box.exec():
            self._change(lambda: self.service().remove_from_suite(self.current_suite_id(), ids))

    def archive_items(self):
        ids = self._management_ids()
        if not ids:
            return
        box = MessageBox(
            self.tr("Archive references"),
            self.tr(
                "Archive {count} items and remove their current memberships? References shared by another suite cannot be archived. Snapshots and history are retained."
            ).format(count=len(ids)),
            self.window(),
        )
        if box.exec():
            self._change(lambda: self.service().archive_reference(self.current_suite_id(), ids))

    def organize_sources(self):
        if (self.current_suite_id() or 0) <= 0:
            return

        def organize():
            for item in self._items:
                if item["group_id"] is not None:
                    continue
                source = item.get("provenance", {}).get("original_source_path") or (
                    item.get("source_ref") or {}
                ).get("path", "")
                name = Path(source).parent.name if source else ""
                if len(name) == 2 and all(c in "0123456789abcdef" for c in name.lower()):
                    name = ""
                if not name and " / " in item["name"]:
                    name = item["name"].split(" / ", 1)[0]
                if name:
                    group = self.service().create_group(self.current_suite_id(), name)
                    self.service().assign_group(self.current_suite_id(), [item["id"]], group["id"])

        self._change(organize)

    def add_existing_items(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Add existing validation items"))
        dialog.resize(700, 520)
        layout = QVBoxLayout(dialog)
        search = SearchLineEdit(dialog)
        search.setPlaceholderText(self.tr("Search names or original source paths"))
        layout.addWidget(search)
        listing = ListWidget(dialog)
        layout.addWidget(listing)
        controls = QHBoxLayout()
        select_all = PushButton(self.tr("Check visible items"), dialog)
        clear = PushButton(self.tr("Clear checks"), dialog)
        controls.addWidget(select_all)
        controls.addWidget(clear)
        controls.addStretch()
        layout.addLayout(controls)

        def filter_items(text):
            for row in range(listing.count()):
                item = listing.item(row)
                item.setHidden(text.casefold() not in item.toolTip().casefold())

        def check_all(checked):
            for row in range(listing.count()):
                item = listing.item(row)
                if not item.isHidden():
                    item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

        search.textChanged.connect(filter_items)
        select_all.clicked.connect(lambda: check_all(True))
        clear.clicked.connect(lambda: check_all(False))
        present = {i["id"] for i in self._items}
        for record in self.service().sets(include_archived=True):
            if record["id"] in present:
                continue
            item = QListWidgetItem(
                record["name"] + (" · " + self.tr("Archived") if record["archived"] else "")
            )
            item.setToolTip(
                record["name"]
                + "\n"
                + str((record.get("source_ref") or {}).get("path", ""))
                + "\n"
                + str(record.get("provenance", {}).get("original_source_path", ""))
            )
            item.setData(Qt.ItemDataRole.UserRole, record["id"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            listing.addItem(item)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            ids = [
                listing.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(listing.count())
                if listing.item(i).checkState() == Qt.CheckState.Checked
            ]
            if ids:

                def add():
                    self.service().add_existing_references(
                        self.current_suite_id(),
                        ids,
                        group_id=self.topic_id if isinstance(self.topic_id, int) else None,
                    )

                self._change(add)

    def edit_item(self):
        ids = self._management_ids()
        if len(ids) != 1:
            return
        record = next(i for i in self._items if i["id"] == ids[0])
        if record["protocol"] == "diagnostic":
            self.open_item(ids[0])
            self.edit_diagnostic_plan()
            return
        dialog = BenchmarkImportDialog(
            self.window(), self.service().suites(), self.suite_combo.currentText()
        )
        kind = "response" if record["protocol"] == "efv" else record["protocol"]
        dialog.protocol_combo.setCurrentIndex(dialog.protocol_combo.findData(kind))
        dialog.load_file(self.service().library.open_object(record["object_hash"]))
        dialog.suite_combo.setEnabled(False)
        dialog.name_edit.setText(record["name"])
        dialog.notes_edit.setText(record.get("provenance", {}).get("notes", ""))
        if record["protocol"] == "response":
            dialog.analysis_editor.set_settings(record["source_ref"]["analysis"])
        elif record["protocol"] == "efv":
            dialog.analysis_editor.set_settings({"mode": "slices"})
        if record["protocol"] == "eos":
            group = record["source_ref"].get("eos_group")
            if group:
                dialog.protocol_combo.setEnabled(False)
                dialog.protocol_combo.setToolTip(
                    self.tr(
                        "This item selects an EOS subgroup. Keep its protocol when editing; create a new reference item for a different analysis."
                    )
                )
            dialog.group_field_combo.setCurrentIndex(
                dialog.group_field_combo.findData(group["field"] if group else "")
            )
            if group:
                for row, data in enumerate(dialog.eos_groups):
                    dialog.group_table.item(row, 0).setCheckState(
                        Qt.CheckState.Checked if data["key"] == group["value"] else Qt.CheckState.Unchecked
                    )
        dialog.yesButton.setText(self.tr("Save analysis version"))
        dialog.provenance_extra = {k: v for k, v in record.get("provenance", {}).items() if k != "notes"} | {
            "derived_from_set": record["id"],
            "revision_id": uuid.uuid4().hex,
            "original_source_path": record.get("provenance", {}).get("original_source_path")
            or record["source_ref"].get("path", ""),
        }
        if not dialog.exec():
            return
        try:
            replacements = dialog.import_into(self.service(), self._controller.confirm_large_copy)
            if not replacements:
                return
            new = replacements[0]
            # The importer adds to the suite; replace the old link in its original slot.
            if new["id"] != record["id"]:
                self.service().remove_from_suite(
                    self.current_suite_id(), [r["id"] for r in replacements]
                )
                self.service().replace_suite_item(self.current_suite_id(), record["id"], new["id"])
                self.service().rename_suite_item(self.current_suite_id(), new["id"], new["name"])
                self.service().add_to_suite(self.current_suite_id(), [r["id"] for r in replacements[1:]])
                if len(replacements) > 1:
                    self.service().assign_group(
                        self.current_suite_id(), [r["id"] for r in replacements[1:]], record["group_id"]
                    )
            self.refresh()
            self.show_page("items")
        except (OSError, ValueError) as error:
            MessageManager.send_error_message(str(error))
