"""
Modal mask-painter dialog.

Lets the user paint a precise pipe-shaped mask for one segment, replacing the
procedural elliptical mask. The result is a numpy array in the same shape and
format `mask_generator.generate_corrosion_mask` returns:
  shape (H, W), float32, values in [0, 1].

Conventions
-----------
  - Left mouse drag  = paint white (additive, max-blend)
  - Right mouse drag = erase (subtractive)
  - [  and  ]        = decrease / increase brush size
  - C key            = clear all
  - Done             = accept and close; returns the mask array
  - Cancel           = close without producing a mask; returns None

Display vs storage
------------------
The crop is usually tiny (~200x130 px), too small to paint precisely. The
dialog scales the crop UP for display (longest side -> ~700 px) but stores the
mask at the ORIGINAL crop dimensions. Mouse coordinates are mapped from
widget-space to crop-space before stamping.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                                QPushButton, QSlider, QVBoxLayout, QWidget)


DISPLAY_TARGET_LONG_EDGE = 700


class _PaintCanvas(QLabel):
    """Owns the (H, W) float32 mask and renders crop + red overlay."""

    def __init__(self, crop: Image.Image) -> None:
        super().__init__()
        self._crop = crop.convert("RGB")
        self._crop_pixmap = QPixmap.fromImage(QImage(ImageQt(self._crop.convert("RGBA"))))

        cw, ch = self._crop.size
        # Scale up for comfortable painting; keep aspect ratio.
        scale = max(1.0, DISPLAY_TARGET_LONG_EDGE / max(cw, ch))
        self._display_w = int(cw * scale)
        self._display_h = int(ch * scale)
        self.setFixedSize(self._display_w, self._display_h)

        # Mask is stored at the ORIGINAL crop resolution (no upscale).
        self._mask = np.zeros((ch, cw), dtype=np.float32)

        # Brush size is interpreted in CROP pixels, not display pixels.
        # We keep it small by default because the original crop is small.
        self._brush_radius_crop = max(3.0, min(cw, ch) * 0.06)

        self._dragging = False
        self._erasing = False
        self._last_widget_pos: QPoint | None = None

        self.setMouseTracking(True)

    # ------------------------------------------------------------------ API

    def mask(self) -> np.ndarray:
        return self._mask.copy()

    def set_brush_radius_crop(self, r: float) -> None:
        self._brush_radius_crop = max(1.0, r)
        self.update()

    def clear(self) -> None:
        self._mask[:] = 0.0
        self.update()

    # ----------------------------------------------------------- Coords

    def _widget_to_crop(self, p: QPoint) -> tuple[float, float]:
        cw, ch = self._crop.size
        u = p.x() / self._display_w
        v = p.y() / self._display_h
        return u * cw, v * ch

    # ----------------------------------------------------------- Paint ops

    def _stamp(self, cx: float, cy: float, value: float) -> None:
        """Stamp a soft-edged circle into the mask. value > 0 paints, value < 0 erases."""
        h, w = self._mask.shape
        r = self._brush_radius_crop
        x0 = int(max(0, cx - r - 1))
        x1 = int(min(w, cx + r + 2))
        y0 = int(max(0, cy - r - 1))
        y1 = int(min(h, cy + r + 2))
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        # Soft-edged disc: full strength inside 70% of radius, fading to 0 at radius.
        strength = np.clip(1.0 - (d - r * 0.7) / max(1e-3, r * 0.3), 0.0, 1.0)
        if value > 0:
            np.maximum(self._mask[y0:y1, x0:x1], strength * value,
                       out=self._mask[y0:y1, x0:x1])
        else:
            self._mask[y0:y1, x0:x1] -= strength * (-value)
            np.clip(self._mask[y0:y1, x0:x1], 0.0, 1.0,
                    out=self._mask[y0:y1, x0:x1])

    def _interpolated_stroke(self, w_from: QPoint, w_to: QPoint, value: float) -> None:
        """Stamp along the line w_from -> w_to so fast cursor movements still produce a solid stroke."""
        fx, fy = self._widget_to_crop(w_from)
        tx, ty = self._widget_to_crop(w_to)
        dist = max(abs(tx - fx), abs(ty - fy))
        steps = max(1, int(dist / max(0.5, self._brush_radius_crop * 0.3)))
        for i in range(steps + 1):
            t = i / max(1, steps)
            self._stamp(fx + (tx - fx) * t, fy + (ty - fy) * t, value)

    # ----------------------------------------------------------- Mouse

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._dragging = True
            self._erasing = False
        elif e.button() == Qt.RightButton:
            self._dragging = True
            self._erasing = True
        else:
            return
        self._last_widget_pos = e.position().toPoint()
        cx, cy = self._widget_to_crop(self._last_widget_pos)
        self._stamp(cx, cy, -1.0 if self._erasing else 1.0)
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if not self._dragging:
            return
        cur = e.position().toPoint()
        if self._last_widget_pos is not None:
            self._interpolated_stroke(self._last_widget_pos, cur,
                                       -1.0 if self._erasing else 1.0)
        self._last_widget_pos = cur
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        self._dragging = False
        self._last_widget_pos = None
        self.update()

    # ----------------------------------------------------------- Paint

    def paintEvent(self, _e) -> None:
        painter = QPainter(self)
        target = QRect(0, 0, self._display_w, self._display_h)
        # 1. crop
        painter.drawPixmap(target, self._crop_pixmap)
        # 2. red overlay = mask
        h, w = self._mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = 255  # red
        rgba[..., 3] = (np.clip(self._mask, 0, 1) * 180).astype(np.uint8)
        overlay = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        painter.drawPixmap(target, QPixmap.fromImage(overlay))


class MaskPainterDialog(QDialog):
    """Modal dialog that lets the user paint a custom mask for one segment.

    Usage:
        dlg = MaskPainterDialog(parent, crop, title="Mask segment 4 of 3")
        if dlg.exec() == QDialog.Accepted:
            mask = dlg.result_mask()   # np.ndarray (H, W) float32 [0,1], or None
    """

    def __init__(
        self,
        parent,
        crop: Image.Image,
        title: str = "Paint mask",
        default_brush: int | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._result_mask: np.ndarray | None = None

        v = QVBoxLayout(self)
        self.setMinimumWidth(760)

        info = QLabel(
            "Left-drag paints (red = will be inpainted). "
            "Right-drag erases. "
            "[ / ] = brush size. "
            "C = clear."
        )
        info.setStyleSheet("color: #aaa; font-size: 11px;")
        info.setWordWrap(True)
        v.addWidget(info)

        self._canvas = _PaintCanvas(crop)
        # Centre the canvas in case the dialog gets stretched.
        canvas_row = QHBoxLayout()
        canvas_row.addStretch(1); canvas_row.addWidget(self._canvas); canvas_row.addStretch(1)
        v.addLayout(canvas_row)

        # Brush size slider
        cw, ch = crop.size
        max_brush = max(8, int(min(cw, ch) * 0.5))
        # Caller can request a bigger default brush (e.g. muffler crops are
        # large and benefit from a wider stroke). Clamp into the slider range.
        auto_default = max(3, int(min(cw, ch) * 0.06))
        initial_brush = default_brush if default_brush is not None else auto_default
        initial_brush = max(1, min(max_brush, initial_brush))
        brush_row = QHBoxLayout()
        brush_row.addWidget(QLabel("Brush size (px)"))
        self._brush_slider = QSlider(Qt.Horizontal)
        self._brush_slider.setRange(1, max_brush)
        self._brush_slider.setValue(initial_brush)
        self._canvas.set_brush_radius_crop(float(initial_brush))
        self._brush_slider.valueChanged.connect(
            lambda val: self._canvas.set_brush_radius_crop(float(val))
        )
        brush_row.addWidget(self._brush_slider, stretch=1)
        v.addLayout(brush_row)

        # Buttons
        btn_row = QHBoxLayout()
        clear_btn = QPushButton("Clear (C)")
        clear_btn.clicked.connect(self._canvas.clear)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch(1)
        self._bb = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        self._bb.button(QDialogButtonBox.Ok).setText("Done")
        self._bb.accepted.connect(self._on_done)
        self._bb.rejected.connect(self.reject)
        btn_row.addWidget(self._bb)
        v.addLayout(btn_row)

        # Shortcuts
        QShortcut(QKeySequence("C"), self, activated=self._canvas.clear)
        QShortcut(QKeySequence("["), self, activated=lambda: self._brush_slider.setValue(
            max(1, self._brush_slider.value() - 2)))
        QShortcut(QKeySequence("]"), self, activated=lambda: self._brush_slider.setValue(
            min(self._brush_slider.maximum(), self._brush_slider.value() + 2)))

    def _on_done(self) -> None:
        m = self._canvas.mask()
        if (m > 0.05).sum() < 4:
            # essentially empty mask — refuse so user doesn't submit a no-op job
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Empty mask",
                                "You haven't painted any mask yet. Paint over the pipe before pressing Done, "
                                "or click Cancel to abort.")
            return
        self._result_mask = m
        self.accept()

    def result_mask(self) -> np.ndarray | None:
        return self._result_mask
