"""Scrollable previews of saved validation results."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate

from NepTrainKit import palette
from NepTrainKit.ui.widgets.validation_presentation import (
    chart_badge_key,
    chart_category,
    presentation_for,
)


class _GalleryCardDelegate(QStyledItemDelegate):
    """Paint crisp publication-style plot cards with header badge, metric verdict, and plot body."""

    _BADGE_COLORS = {
        "accuracy": ("#4338CA", "#EEF2FF"),
        "eos": ("#0F766E", "#E6F4F1"),
        "curve": ("#0369A1", "#EBF6FE"),
        "states": ("#6D28D9", "#F3EFFE"),
        "mae": ("#B45309", "#FEF3C7"),
        "diagnostic": ("#475569", "#F1F5F9"),
    }

    _HEADER_H = 32
    _FOOTER_H = 22
    _MARGIN = 5

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = option.rect
        card = QRectF(
            rect.x() + self._MARGIN,
            rect.y() + self._MARGIN,
            max(40, rect.width() - 2 * self._MARGIN),
            max(40, rect.height() - 2 * self._MARGIN),
        )
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)

        # Card surface & crisp hover border
        painter.setBrush(QColor("#FFFFFF"))
        if hovered or selected:
            painter.setPen(QPen(QColor(palette.ACCENT), 1.5))
        else:
            painter.setPen(QPen(QColor("#E2E8F0"), 1.0))
        painter.drawRoundedRect(card, 9.0, 9.0)

        meta = index.data(Qt.ItemDataRole.UserRole + 1) or {}
        title = meta.get("title") or index.data(Qt.ItemDataRole.DisplayRole) or ""
        badge = meta.get("badge") or ""
        badge_tone = meta.get("badge_tone") or "curve"
        metric_text = meta.get("metric_text") or ""
        verdict = meta.get("verdict") or ""
        axes = meta.get("axes") or ""
        group_name = meta.get("group_name") or ""
        open_hint = meta.get("open_hint") or ""

        # Header area
        hdr_y = card.top()
        hdr_h = float(self._HEADER_H)
        hdr_cy = hdr_y + hdr_h / 2.0
        painter.setPen(QPen(QColor("#F1F5F9"), 1.0))
        painter.drawLine(
            int(card.left() + 8),
            int(hdr_y + hdr_h),
            int(card.right() - 8),
            int(hdr_y + hdr_h),
        )

        left_x = card.left() + 10.0
        right_x = card.right() - 10.0

        # Chart-type badge pill on header left
        if badge:
            bfont = option.font
            bfont.setPixelSize(10)
            bfont.setBold(True)
            painter.setFont(bfont)
            bw = painter.fontMetrics().horizontalAdvance(badge) + 10
            brect = QRectF(left_x, hdr_cy - 8.5, bw, 17.0)
            fg_hex, bg_hex = self._BADGE_COLORS.get(badge_tone, ("#475569", "#F1F5F9"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(bg_hex))
            painter.drawRoundedRect(brect, 4.5, 4.5)
            painter.setPen(QColor(fg_hex))
            painter.drawText(brect, Qt.AlignmentFlag.AlignCenter, badge)
            left_x = brect.right() + 7.0

        # Metric / verdict pill on header right
        if metric_text:
            mfont = option.font
            mfont.setPixelSize(10)
            mfont.setBold(verdict in ("better", "worse"))
            painter.setFont(mfont)
            mw = min(int(card.width() * 0.48), painter.fontMetrics().horizontalAdvance(metric_text) + 12)
            mrect = QRectF(right_x - mw, hdr_cy - 9.0, mw, 18.0)
            if verdict == "worse":
                mfg, mbg = "#DC2626", "#FEF2F2"
            elif verdict == "better":
                mfg, mbg = "#059669", "#ECFDF5"
            elif verdict == "pending":
                mfg, mbg = "#64748B", "#F1F5F9"
            else:
                mfg, mbg = "#334155", "#F8FAFC"
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(mbg))
            painter.drawRoundedRect(mrect, 5.0, 5.0)
            painter.setPen(QColor(mfg))
            elided_metric = painter.fontMetrics().elidedText(
                metric_text, Qt.TextElideMode.ElideRight, int(mw - 8)
            )
            painter.drawText(mrect, Qt.AlignmentFlag.AlignCenter, elided_metric)
            right_x = mrect.left() - 7.0

        # Item title in header
        tfont = option.font
        tfont.setPixelSize(12)
        tfont.setBold(True)
        painter.setFont(tfont)
        painter.setPen(QColor(palette.ACCENT_PRESSED if hovered else "#0F172A"))
        title_w = max(20.0, right_x - left_x)
        elided_title = painter.fontMetrics().elidedText(
            str(title), Qt.TextElideMode.ElideRight, int(title_w)
        )
        painter.drawText(
            QRectF(left_x, hdr_y, title_w, hdr_h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_title,
        )

        # Plot body area
        plot_top = int(hdr_y + hdr_h + 4)
        plot_bottom = int(card.bottom() - self._FOOTER_H - 2)
        plot_rect = QRect(
            int(card.left() + 6),
            plot_top,
            max(20, int(card.width() - 12)),
            max(20, plot_bottom - plot_top),
        )
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(icon, QIcon) and not icon.isNull():
            pixmap = icon.pixmap(plot_rect.size())
            if not pixmap.isNull():
                scaled = pixmap.scaled(
                    plot_rect.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                px = plot_rect.x() + (plot_rect.width() - scaled.width()) // 2
                py = plot_rect.y() + (plot_rect.height() - scaled.height()) // 2
                painter.drawPixmap(px, py, scaled)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#F8FAFC"))
            painter.drawRoundedRect(QRectF(plot_rect), 6.0, 6.0)

        # Footer strip
        ftr_rect = QRectF(
            card.left() + 10.0,
            card.bottom() - self._FOOTER_H,
            max(20.0, card.width() - 20.0),
            float(self._FOOTER_H - 2),
        )
        ffont = option.font
        ffont.setPixelSize(10)
        ffont.setBold(False)
        painter.setFont(ffont)
        right_footer = open_hint if (hovered and open_hint) else group_name
        right_w = 0.0
        if right_footer:
            right_w = painter.fontMetrics().horizontalAdvance(right_footer) + 8.0
            painter.setPen(QColor(palette.ACCENT_PRESSED if hovered and open_hint else "#94A3B8"))
            painter.drawText(
                QRectF(ftr_rect.right() - right_w, ftr_rect.top(), right_w, ftr_rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                right_footer,
            )
        if axes:
            axes_w = max(20.0, ftr_rect.width() - right_w - 6.0)
            painter.setPen(QColor("#64748B"))
            painter.drawText(
                QRectF(ftr_rect.left(), ftr_rect.top(), axes_w, ftr_rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                painter.fontMetrics().elidedText(axes, Qt.TextElideMode.ElideRight, int(axes_w)),
            )

        painter.restore()


class ValidationGallery(QListWidget):
    itemOpened = Signal(str)

    def __init__(self, render, parent=None):
        super().__init__(parent)
        self.render = render
        self.records = []
        self._meta_map: dict[str, dict] = {}
        self.loaded = set()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._load_visible)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setUniformItemSizes(True)
        self.setWordWrap(False)
        self.setMovement(QListWidget.Movement.Static)
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSpacing(2)
        self.setStyleSheet(
            "QListWidget { border: none; background: transparent; outline: none; "
            "selection-background-color: transparent; }"
            "QListWidget::item, QListWidget::item:hover, QListWidget::item:selected "
            "{ background: transparent; border: none; outline: none; }"
        )
        self.setItemDelegate(_GalleryCardDelegate(self))
        self.verticalScrollBar().valueChanged.connect(lambda _: self.timer.start(0))
        self.itemClicked.connect(self._open)
        self.itemActivated.connect(self._open)

    def _open(self, item):
        if self.isVisible():
            self.itemOpened.emit(self.records[self.row(item)]["id"])

    def invalidate(self):
        for index in self.loaded:
            self.item(index).setIcon(QIcon())
        self.loaded.clear()

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start(16)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def event(self, event):
        if event.type() == QEvent.Type.DevicePixelRatioChange and hasattr(self, "timer"):
            self.invalidate()
            self.timer.start(16)
        return super().event(event)

    def set_records(self, records, meta_map: dict[str, dict] | None = None):
        meta_map = meta_map or {}
        records = list(records)
        if records == self.records and meta_map == self._meta_map:
            if self.isVisible():
                self.timer.start(16)
            return

        # In-place update when the set and order of item IDs did not change
        # (preserves scroll position and cached thumbnails during progressive runs).
        same_order = (
            len(records) == len(self.records)
            and [r["id"] for r in records] == [r["id"] for r in self.records]
        )
        if same_order and self.count() == len(records):
            self.records = records
            new_meta = {k: dict(v) for k, v in meta_map.items()}
            for idx, record in enumerate(self.records):
                item = self.item(idx)
                if item is None:
                    continue
                old_info = dict(item.data(Qt.ItemDataRole.UserRole + 1) or {})
                view = presentation_for(record["protocol"])
                title = (
                    view.item_title(record)
                    if view.group_title
                    else record["name"].removeprefix((record.get("group_name") or "") + " / ")
                )
                info = dict(new_meta.get(record["id"], {}))
                info.setdefault("title", title)
                info.setdefault("badge", chart_badge_key(record))
                cat = chart_category(record)
                info.setdefault("badge_tone", "mae" if (cat == "states" and chart_badge_key(record) == "MAE") else cat)
                if "axes" in old_info and "axes" not in info:
                    info["axes"] = old_info["axes"]
                item.setData(Qt.ItemDataRole.UserRole + 1, info)
                # Re-render icon only if the underlying result summary/metric changed
                if (
                    old_info.get("metric_text") != info.get("metric_text")
                    or old_info.get("verdict") != info.get("verdict")
                ):
                    if idx in self.loaded:
                        item.setIcon(QIcon())
                        self.loaded.discard(idx)
            self._meta_map = new_meta
            self.viewport().update()
            if self.isVisible():
                self.timer.start(16)
            return

        self.loaded.clear()
        self.clear()
        self.records = records
        self._meta_map = {k: dict(v) for k, v in meta_map.items()}
        for record in self.records:
            view = presentation_for(record["protocol"])
            title = (
                view.item_title(record)
                if view.group_title
                else record["name"].removeprefix((record.get("group_name") or "") + " / ")
            )
            info = dict(self._meta_map.get(record["id"], {}))
            info.setdefault("title", title)
            info.setdefault("badge", chart_badge_key(record))
            cat = chart_category(record)
            info.setdefault("badge_tone", "mae" if (cat == "states" and chart_badge_key(record) == "MAE") else cat)
            caption = f"{info['badge']} · {info['title']}"
            item = QListWidgetItem(caption, self)
            item.setData(Qt.ItemDataRole.UserRole, caption)
            item.setData(Qt.ItemDataRole.UserRole + 1, info)
            item.setToolTip(record["name"])
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self._fit()
        self.doItemsLayout()
        self.verticalScrollBar().setValue(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "timer"):
            self._fit()

    def _fit(self):
        # Leave margin for vertical scrollbar + item spacing so N columns never wrap to N-1.
        usable = max(200, self.viewport().width() - 22)
        columns = min(3, max(1, usable // 310))
        if self.records:
            columns = min(columns, max(1, len(self.records)))
        cell = min(540, max(200, (usable - max(0, columns - 1) * 6) // columns))
        plot_width = max(160, cell - 22)
        plot_height = max(196, round(plot_width * 0.54))
        card_height = plot_height + _GalleryCardDelegate._HEADER_H + _GalleryCardDelegate._FOOTER_H + 18
        self.setGridSize(QSize(cell, card_height + 4))
        size = QSize(plot_width, plot_height)
        if size != self.iconSize():
            self.invalidate()
            self.setIconSize(size)
        hint = QSize(cell - 4, card_height)
        for i in range(self.count()):
            if self.item(i).sizeHint() != hint:
                self.item(i).setSizeHint(hint)
        self.timer.start(16)

    def _load_visible(self):
        if not self.isVisible():
            return
        viewport = self.viewport().rect()
        visible = [i for i in range(self.count()) if self.visualItemRect(self.item(i)).intersects(viewport)]
        for i in self.loaded.difference(visible):
            self.item(i).setIcon(QIcon())
            self.loaded.remove(i)
        for i in visible:
            if i not in self.loaded:
                image, x_label, y_label = self.render(self.records[i], self.iconSize())
                item = self.item(i)
                title = item.data(Qt.ItemDataRole.UserRole)
                x_label = {"volume_ratio": "V/V₀", "moment_ratio": "M/M₀"}.get(x_label, x_label)
                axes = " → ".join(filter(None, (x_label, y_label)))
                meta = dict(item.data(Qt.ItemDataRole.UserRole + 1) or {})
                meta["axes"] = axes
                item.setData(Qt.ItemDataRole.UserRole + 1, meta)
                item.setText(f"{title}   ·   {y_label}" if y_label else title)
                item.setToolTip("\n".join(filter(None, (self.records[i]["name"], axes))))
                item.setIcon(QIcon(image))
                self.loaded.add(i)
                self.timer.start(16)
                break
