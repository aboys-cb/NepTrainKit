"""Model identity, validation coverage and role controls for the project table."""

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPalette
from PySide6.QtWidgets import QHeaderView, QStyle, QStyledItemDelegate, QStyleOptionViewItem
from qfluentwidgets import MessageBox
from sqlalchemy.exc import SQLAlchemyError

from NepTrainKit import palette
from NepTrainKit.core import MessageManager
from NepTrainKit.ui.messages import translate_runtime_error

RMSE_COLUMNS = {3: ("E", "meV/atom"), 4: ("F", "meV/Å"), 5: ("V", "meV/atom")}
ROLE_COLORS = {
    "current": (palette.INFO, palette.INFO_SOFT, palette.INFO_BORDER),
    "baseline": (palette.WARNING_STRONG, palette.WARNING_SOFT, palette.WARNING_BORDER),
    "compare": (palette.ACCENT_PRESSED, palette.ACCENT_SOFT, palette.ACCENT_BORDER),
    "hidden": (palette.TEXT_SECONDARY, palette.SURFACE, palette.BORDER_STRONG),
}


def is_unrecorded_zero_rmse(model) -> bool:
    """Return True when legacy unverified all-zero E/F/V placeholders should display as missing."""
    return (
        getattr(model, "accuracy_source", None) is None
        and model.energy == 0
        and model.force == 0
        and model.virial == 0
    )


def confirm_bulk_registry_deletion(parent, remove_many, model_ids, label, running_model_ids):
    """Confirm bulk deletion of multiple models with shared-run and running-job safety checks."""
    def blocked(impact):
        if impact.model_ids.isdisjoint(running_model_ids()):
            return False
        MessageManager.send_info_message(QCoreApplication.translate(
            "ProjectRegistry", "A model in this selection is being validated. Wait for the run to finish."
        ))
        return True

    try:
        impact = remove_many(model_ids, dry_run=True)
        if blocked(impact):
            return False
        question = QCoreApplication.translate(
            "ProjectRegistry",
            "Delete {name}?\nModel versions to delete: {versions}\nValidation records to delete: {runs}",
        ).format(name=label, versions=len(impact.model_ids), runs=impact.run_count)
        box = MessageBox(QCoreApplication.translate("ProjectRegistry", "Confirm deletion"), question, parent)
        if not box.exec() or blocked(impact):
            return False
        remove_many(model_ids, reviewed=impact)
    except (ValueError, SQLAlchemyError) as error:
        MessageManager.send_error_message(translate_runtime_error(error))
        return False
    return True


def confirm_registry_deletion(parent, remove, key, name, running_model_ids):
    """Confirm the exact ownership scope and recheck it before committing."""
    def blocked(impact):
        if impact.model_ids.isdisjoint(running_model_ids()):
            return False
        MessageManager.send_info_message(QCoreApplication.translate(
            "ProjectRegistry", "A model in this selection is being validated. Wait for the run to finish."
        ))
        return True

    try:
        impact = remove(key, dry_run=True)
        if blocked(impact):
            return False
        question = QCoreApplication.translate(
            "ProjectRegistry",
            "Delete {name}?\nProjects to delete: {projects}\nModel versions to delete: {versions}\nValidation records to delete: {runs}",
        ).format(name=name, projects=len(impact.project_ids), versions=len(impact.model_ids), runs=impact.run_count)
        box = MessageBox(QCoreApplication.translate("ProjectRegistry", "Confirm deletion"), question, parent)
        if not box.exec() or blocked(impact):
            return False
        remove(key, reviewed=impact)
    except (ValueError, SQLAlchemyError) as error:
        MessageManager.send_error_message(translate_runtime_error(error))
        return False
    return True


class RegistryHeader(QHeaderView):
    """Unified header with grouped RMSE units and clean, non-overlapping sort glyphs."""

    def sizeHint(self):
        size = super().sizeHint()
        return QSize(size.width(), max(size.height(), 46))

    def metric_width_hint(self):
        """Reserve both label lines and the sort glyph, even before sorting."""
        lines = self.model().headerData(8, self.orientation()).splitlines()
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold)
        metrics = QFontMetrics(font)
        return max((metrics.horizontalAdvance(line) for line in lines), default=0) + 36

    def paintSection(self, painter, rect, logicalIndex):
        if logicalIndex not in RMSE_COLUMNS:
            if logicalIndex != 8:
                super().paintSection(painter, rect, logicalIndex)
                return
            painter.save()
            painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
            painter.fillRect(rect, QColor(palette.SURFACE_SUBTLE))
            raw = str(self.model().headerData(logicalIndex, self.orientation(), Qt.ItemDataRole.DisplayRole) or "")
            lines = raw.splitlines()
            sorted_here = self.sortIndicatorSection() == logicalIndex
            arrow = (
                "↑" if self.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder else "↓"
            ) if sorted_here else ""
            right_pad = 22 if arrow else 10
            text_rect = rect.adjusted(10, 4, -right_pad, -4)
            font = QFont(self.font())
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            fm = painter.fontMetrics()
            if len(lines) >= 2:
                top_box = QRect(text_rect.left(), text_rect.top(), text_rect.width(), text_rect.height() // 2)
                bot_box = QRect(text_rect.left(), top_box.bottom() + 1, text_rect.width(), text_rect.height() - top_box.height() - 1)
                painter.setPen(QColor(palette.TEXT_PRIMARY))
                painter.drawText(top_box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                                 fm.elidedText(lines[0], Qt.TextElideMode.ElideRight, top_box.width()))
                font.setWeight(QFont.Weight.Normal)
                font.setPointSizeF(max(8.5, self.font().pointSizeF() - 1.0))
                painter.setFont(font)
                painter.setPen(QColor(palette.TEXT_SECONDARY))
                painter.drawText(bot_box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                                 painter.fontMetrics().elidedText(lines[1], Qt.TextElideMode.ElideRight, bot_box.width()))
            else:
                painter.setPen(QColor(palette.TEXT_SECONDARY))
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                                 fm.elidedText(raw, Qt.TextElideMode.ElideRight, text_rect.width()))
            if arrow:
                arrow_font = QFont(self.font())
                arrow_font.setWeight(QFont.Weight.DemiBold)
                painter.setFont(arrow_font)
                painter.setPen(QColor(palette.ACCENT_PRESSED))
                painter.drawText(rect.adjusted(0, 0, -8, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, arrow)
            painter.setPen(QColor(palette.BORDER))
            painter.drawLine(rect.bottomLeft(), rect.bottomRight())
            painter.restore()
            return
        visible = [c for c in RMSE_COLUMNS if not self.isSectionHidden(c)]
        first = min(self.sectionViewportPosition(c) for c in visible)
        last_col = max(visible)
        group = QRect(first, rect.top() + 2, sum(self.sectionSize(c) for c in visible), rect.height() // 2 - 1)
        metric, unit = RMSE_COLUMNS[logicalIndex]
        painter.save()
        painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
        painter.fillRect(rect, QColor(palette.SURFACE_SUBTLE))
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(palette.TEXT_PRIMARY))
        painter.drawText(group, Qt.AlignmentFlag.AlignCenter,
                         self.model().headerData(logicalIndex, self.orientation(), Qt.ItemDataRole.ToolTipRole))
        font.setWeight(QFont.Weight.Normal)
        font.setPointSizeF(max(8.0, self.font().pointSizeF() - 1.5))
        painter.setFont(font)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        if self.sortIndicatorSection() == logicalIndex:
            metric = ("↑ " if self.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder else "↓ ") + metric
        sub_rect = rect.adjusted(4, group.height(), -8, -4)
        sub_text = painter.fontMetrics().elidedText(f"{metric} · {unit}", Qt.TextElideMode.ElideRight, sub_rect.width())
        painter.drawText(sub_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, sub_text)
        if logicalIndex == last_col:
            painter.setPen(QColor(palette.BORDER))
            painter.drawLine(rect.right(), rect.top() + 8, rect.right(), rect.bottom() - 8)
        painter.setPen(QColor(palette.BORDER))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        painter.restore()


class RegistryDelegate(QStyledItemDelegate):
    def __init__(self, registry):
        super().__init__(registry._view)
        self.registry = registry

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        return QSize(size.width(), max(58, option.fontMetrics.height() * 2 + 16))

    def paint(self, painter, option, index):
        registry = self.registry
        column = index.column()
        if column not in (1, 2, 3, 4, 5, 8, 9):
            return super().paint(painter, option, index)
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        opt.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        rect = opt.rect.adjusted(10, 0, -10, 0)
        key = index.internalPointer().data(0)
        model = registry.model_item_dict[key]
        summary = registry.score_rows.get(key, {})
        painter.save()
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        font = QFont(opt.font)
        text_color = opt.palette.color(QPalette.ColorRole.Text)

        def label(box, text, color, alignment=Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                  elide=Qt.TextElideMode.ElideRight):
            painter.setPen(color)
            painter.drawText(box, alignment, painter.fontMetrics().elidedText(text, elide, box.width()))

        if column in RMSE_COLUMNS:
            value = (model.energy, model.force, model.virial)[column - 3]
            if value is None or is_unrecorded_zero_rmse(model):
                painter.setFont(font)
                label(rect.adjusted(0, 0, -2, 0), "—", QColor(palette.TEXT_MUTED),
                      Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            else:
                font.setWeight(QFont.Weight.DemiBold)
                painter.setFont(font)
                label(rect.adjusted(0, 0, -2, 0), f"{value:.4g}", text_color,
                      Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            painter.restore()
            return

        if column == 9:
            role = registry.role(key)
            caption = registry.role_caption(role)
            ink, fill, border = ROLE_COLORS[role]
            hovered = bool(opt.state & QStyle.StateFlag.State_MouseOver)
            if role == "hidden" and hovered:
                fill = palette.SURFACE_SUBTLE
                border = palette.ACCENT_BORDER
                ink = palette.TEXT_PRIMARY
            button = rect.adjusted(0, 0, 0, 0)
            button.setTop(rect.center().y() - 15)
            button.setHeight(30)
            painter.setPen(QColor(border))
            painter.setBrush(QColor(fill))
            painter.drawRoundedRect(button, 7, 7)
            if role != "hidden":
                font.setWeight(QFont.Weight.DemiBold)
            font.setPointSizeF(max(8.5, opt.font.pointSizeF() - 0.5))
            painter.setFont(font)
            divider_x = button.right() - 28
            label(button.adjusted(10, 0, -32, 0), caption, QColor(ink))
            cy = button.center().y()
            painter.setPen(QColor(border))
            painter.drawLine(divider_x, cy - 7, divider_x, cy + 7)
            cx = divider_x + 14
            painter.setPen(QColor(ink))
            painter.drawLine(cx - 3, cy - 1, cx, cy + 2)
            painter.drawLine(cx, cy + 2, cx + 3, cy - 1)
        else:
            cell = {}
            if column == 1:
                first = model.name
                role = registry.role(key)
                if role != "hidden":
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(ROLE_COLORS[role][0]))
                    painter.drawRoundedRect(QRect(rect.left() - 8, rect.center().y() - 13, 3, 26), 1.5, 1.5)
                second = registry.project_names.get(model.project_id, "") or "—"
                if registry._view.isColumnHidden(2):
                    details = [(model.model_kind or model.model_type).upper()]
                    if model.elements:
                        details.append(", ".join(model.elements))
                    second += "  ·  " + " · ".join(details)
                if summary.get("starred"):
                    first = "★ " + first
            elif column == 2:
                first = (model.model_kind or model.model_type).upper()
                if model.elements:
                    second = ", ".join(model.elements)
                elif model.data_size is not None:
                    second = registry.tr("{count} frames").format(count=model.data_size)
                else:
                    second = ""
            else:
                first, second = registry.metric_text(key)
                cell = registry.metric_cell(key)
            has_metric_val = column == 8 and cell.get("value") is not None
            font.setBold(column == 1 or has_metric_val)
            if column == 1:
                if font.pixelSize() > 0:
                    font.setPixelSize(font.pixelSize() + 1)
                else:
                    font.setPointSizeF(font.pointSizeF() + 0.5)
            painter.setFont(font)
            line = painter.fontMetrics().height()
            upper = rect.adjusted(0, 0, 0, 0)
            upper.setTop(rect.center().y() - line if second else rect.center().y() - line // 2)
            upper.setHeight(line)
            if column == 8 and not has_metric_val:
                first_color = QColor(palette.DANGER if cell.get("status") == "failed" else palette.TEXT_MUTED)
            else:
                first_color = text_color if (font.bold() or column == 2) else QColor(palette.TEXT_SECONDARY)
            # Version numbers usually distinguish the tail of a long model name.
            label(upper, first, first_color,
                  elide=Qt.TextElideMode.ElideMiddle if column == 1 else Qt.TextElideMode.ElideRight)
            if second:
                font.setBold(False)
                font.setPointSizeF(max(8.0, opt.font.pointSizeF() - 1.0))
                painter.setFont(font)
                lower = upper.translated(0, line + 2)
                ink = palette.TEXT_SECONDARY
                if column == 8:
                    ink = {"better": palette.SUCCESS, "worse": palette.WARNING_STRONG}.get(cell.get("verdict"), ink)
                label(lower, second, QColor(ink))
        painter.restore()

    def editorEvent(self, event, model, option, index):
        if (index.column() == 9 and event.type() == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.LeftButton):
            key = index.internalPointer().data(0)
            self.registry._view.setCurrentIndex(index)
            if event.position().x() >= option.rect.right() - 38:
                anchor = QPoint(option.rect.left() + 10, option.rect.center().y() + 16)
                self.registry.show_role_menu(key, self.registry._view.viewport().mapToGlobal(anchor))
            else:
                self.registry.activate_role(key)
            return True
        return super().editorEvent(event, model, option, index)
