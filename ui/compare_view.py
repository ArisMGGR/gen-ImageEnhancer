"""Before/after viewer: slider (wipe) or side-by-side, synced zoom and pan.

The original is enlarged to the result's size with nearest-neighbour, so you
compare the same area pixel for pixel. Zoomed in, both are drawn without
smoothing so individual pixels stay visible. A checkerboard shows transparency.
"""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from ui import theme

SLIDER, SIDE_BY_SIDE = "slider", "side"
_MIN_ZOOM, _MAX_ZOOM = 0.05, 64.0
_HANDLE_GRAB = 8  # px either side of the divider that grabs it


def _checker_pixmap(cell: int = 10) -> QPixmap:
    pm = QPixmap(cell * 2, cell * 2)
    pm.fill(QColor(theme.CHECKER_A))
    p = QPainter(pm)
    p.fillRect(cell, 0, cell, cell, QColor(theme.CHECKER_B))
    p.fillRect(0, cell, cell, cell, QColor(theme.CHECKER_B))
    p.end()
    return pm


class CompareView(QWidget):
    zoomChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(300, 240)
        self._before: QImage | None = None
        self._after: QImage | None = None
        self._busy_text = ""
        self.mode = SLIDER
        self.split = 0.5
        self.zoom = 1.0
        self.center = QPointF(0, 0)       # image-space point shown in the middle of a pane
        self._drag = None                 # "split" | "pan" | None
        self._last_pos = QPointF()
        self._checker = _checker_pixmap()

    # ------------------------------------------------------------ public

    def set_images(self, before: QImage | None, after: QImage | None, refit: bool = False):
        old_size = self._space_size()
        self._before, self._after = before, after
        if refit or old_size != self._space_size():
            self.fit()
        self.update()

    def set_busy(self, text: str):
        self._busy_text = text
        self.update()

    def set_mode(self, mode: str):
        self.mode = mode
        self.fit()

    def fit(self):
        w, h = self._space_size()
        if w and h:
            pane = self._pane_rects()[0]
            self.zoom = max(_MIN_ZOOM, min(pane.width() / w, pane.height() / h) * 0.92)
            self.center = QPointF(w / 2, h / 2)
            self.zoomChanged.emit(self.zoom)
        self.update()

    def actual_size(self):
        self._set_zoom(1.0, None)

    def zoom_by(self, factor: float):
        self._set_zoom(self.zoom * factor, None)

    # ------------------------------------------------------------ geometry

    def _space_size(self) -> tuple[int, int]:
        img = self._after or self._before
        return (img.width(), img.height()) if img else (0, 0)

    def _pane_rects(self) -> list[QRectF]:
        r = QRectF(self.rect())
        if self.mode == SIDE_BY_SIDE:
            half = r.width() / 2
            return [QRectF(r.left(), r.top(), half - 1, r.height()),
                    QRectF(r.left() + half + 1, r.top(), half - 1, r.height())]
        return [r]

    def _image_rect(self, pane: QRectF) -> QRectF:
        w, h = self._space_size()
        c = pane.center()
        return QRectF(c.x() - self.center.x() * self.zoom, c.y() - self.center.y() * self.zoom,
                      w * self.zoom, h * self.zoom)

    def _before_rect(self, rect: QRectF) -> QRectF:
        """Where the original belongs inside `rect`: a result of another shape is
        padded (see fit_to_box), so the original covers only the middle part."""
        w, h = self._space_size()
        bw, bh = self._before.width(), self._before.height()
        ratio = min(w / bw, h / bh)
        nw, nh = max(1, round(bw * ratio)), max(1, round(bh * ratio))
        return QRectF(rect.x() + (w - nw) // 2 * self.zoom, rect.y() + (h - nh) // 2 * self.zoom,
                      nw * self.zoom, nh * self.zoom)

    def _set_zoom(self, zoom: float, anchor: QPointF | None):
        zoom = max(_MIN_ZOOM, min(_MAX_ZOOM, zoom))
        if anchor is not None:
            pane = next((p for p in self._pane_rects() if p.contains(anchor)), self._pane_rects()[0])
            # Keep the image point under the cursor where it is.
            before = (anchor - pane.center()) / self.zoom + self.center
            self.zoom = zoom
            self.center = before - (anchor - pane.center()) / self.zoom
        else:
            self.zoom = zoom
        self.zoomChanged.emit(self.zoom)
        self.update()

    def _split_x(self) -> float:
        return self.rect().width() * self.split

    # ------------------------------------------------------------ painting

    def _draw_image(self, p: QPainter, img: QImage, target: QRectF, clip: QRectF):
        p.save()
        p.setClipRect(clip)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.zoom < 1.0 and img is self._after)
        p.drawImage(target, img)
        p.restore()

    def _label(self, p: QPainter, text: str, x: float, y: float, align_right=False):
        p.save()
        f = QFont("Segoe UI", 8, QFont.Weight.Bold)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.5)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 14
        rect = QRectF(x - w if align_right else x, y, w, 20)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(rect, 3, 3)
        p.setPen(QColor(theme.TEXT))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG))

        if not (self._before or self._after):
            p.setPen(QColor(theme.TEXT_MUTED))
            p.setFont(QFont("Segoe UI", 13))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Drop an icon here\nor press Ctrl+O to open one\n(Ctrl+V pastes from the clipboard)")
            p.end()
            return

        panes = self._pane_rects()
        for pane in panes:
            rect = self._image_rect(pane)
            p.save()
            p.setClipRect(pane)
            p.drawTiledPixmap(rect.intersected(pane), self._checker)
            p.restore()

        before, after = self._before, self._after or self._before
        if self.mode == SIDE_BY_SIDE:
            left, right = panes
            self._draw_image(p, before, self._before_rect(self._image_rect(left)), left)
            self._draw_image(p, after, self._image_rect(right), right)
            p.fillRect(QRectF(left.right(), 0, 2, self.height()), QColor(theme.BORDER))
            self._label(p, "BEFORE", left.left() + 10, 10)
            self._label(p, "AFTER" if self._after else "AFTER (not yet)", right.right() - 10, 10, True)
        else:
            pane = panes[0]
            rect = self._image_rect(pane)
            sx = self._split_x()
            self._draw_image(p, after, rect, QRectF(sx, 0, pane.width() - sx, pane.height()))
            self._draw_image(p, before, self._before_rect(rect), QRectF(0, 0, sx, pane.height()))
            # Divider with handle
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            p.drawLine(QPointF(sx, 0), QPointF(sx, self.height()))
            p.setBrush(QColor(theme.ACCENT))
            p.setPen(QPen(QColor(theme.BG), 2))
            p.drawEllipse(QPointF(sx, self.height() / 2), 11, 11)
            p.setPen(QPen(QColor("white"), 2))
            cy = self.height() / 2
            for d in (-1, 1):
                p.drawLine(QPointF(sx + d * 3, cy - 4), QPointF(sx + d * 7, cy))
                p.drawLine(QPointF(sx + d * 7, cy), QPointF(sx + d * 3, cy + 4))
            self._label(p, "BEFORE", 10, 10)
            self._label(p, "AFTER" if self._after else "AFTER (not yet)", self.width() - 10, 10, True)

        if self._busy_text:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 150))
            p.drawRect(self.rect())
            p.setPen(QColor(theme.TEXT))
            p.setFont(QFont("Segoe UI", 12, QFont.Weight.DemiBold))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._busy_text)
        p.end()

    # ------------------------------------------------------------ mouse

    def _near_divider(self, pos: QPointF) -> bool:
        return self.mode == SLIDER and abs(pos.x() - self._split_x()) <= _HANDLE_GRAB

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = "split" if self._near_divider(e.position()) else "pan"
            self._last_pos = e.position()
            if self._drag == "pan":
                self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag == "split":
            self.split = min(1.0, max(0.0, pos.x() / max(1, self.width())))
            self.update()
        elif self._drag == "pan":
            self.center -= (pos - self._last_pos) / self.zoom
            self._last_pos = pos
            self.update()
        else:
            self.setCursor(Qt.CursorShape.SplitHCursor if self._near_divider(pos)
                           else Qt.CursorShape.OpenHandCursor)

    def mouseReleaseEvent(self, _e):
        self._drag = None
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, _e):
        self.fit()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120
        if steps:
            self._set_zoom(self.zoom * (1.25 ** steps), e.position())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update()
