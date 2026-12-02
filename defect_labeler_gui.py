"""
Segment-picker GUI for synthetic UVSS defect synthesis.

Supports three part types (each with its own defect family):
  - 배기관 (exhaust pipe, 5812) — corrosion
  - 소음기 (muffler, 5822)     — corrosion
  - 종감속기 (final drive, 4553) — oil leak

Workflow per image
------------------
  1. GUI loads a full UVSS image.
  2. User picks a Part (E / M / F). The variant ladder repopulates with
     that part's defect family's 5 variants. Bbox colour and brush size
     adapt to the part.
  3. User draws one or more bboxes by left-drag on the canvas.
  4. Right panel: variant radio + reference picker button.
  5. User picks references (optional), presses Submit -> mask painter opens.
  6. User paints the defect mask -> DefectJob enqueued.
  7. Background WorkerPool processes Gemini calls without blocking the UI.

Run
---
  python defect_labeler_gui.py --input_dir input --workers 2 --rpm 10 \
      --model gemini-3-pro-image-preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QImage, QKeySequence, QPainter, QPen, QPixmap,
                            QShortcut)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDialog,
                                QDialogButtonBox, QFileDialog, QGroupBox,
                                QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                                QPlainTextEdit, QPushButton, QRadioButton,
                                QSizePolicy, QSlider, QSpinBox, QStatusBar,
                                QVBoxLayout, QWidget)

from defectgen.gemini_client import GeminiConfig, load_api_key
from defectgen.log_setup import init_logging
from defectgen.mask_painter import MaskPainterDialog
from defectgen.pipeline import DefectBatchJob, DefectJob, PipelinePaths
from defectgen.prompts import (PART_DEFECT_TYPE, PART_LABELS, VARIANT_LABELS,
                                VARIANTS_BY_DEFECT, DefectType, PartType,
                                Variant, build_prompt, load_prompts,
                                variant_from_value)
from defectgen.worker_pool import WorkerPool


PROJECT_DIR = Path(__file__).parent
API_INFO_PATH = PROJECT_DIR / "api_info.txt"
PROMPTS_PATH = PROJECT_DIR / "prompts.json"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "output"

# Per-part reference folder shown by the reference-picker dialog.
PART_REFERENCE_DIRS: dict[PartType, Path] = {
    PartType.EXHAUST_PIPE:
        PROJECT_DIR.parent / "reference_pool" / "배기관 부식(손상)(5812)",
    PartType.MUFFLER:
        PROJECT_DIR.parent / "reference_pool" / "소음기 부식(손상)(5822)",
    PartType.FINAL_DRIVE:
        PROJECT_DIR.parent / "reference_pool" / "종감속기 기름누출(4553)",
    PartType.TRANSMISSION:  # folder does not exist yet; the picker just shows nothing
        PROJECT_DIR.parent / "reference_pool" / "변속기 기름누출(4523)",
}

# Per-part bbox outline colour on the canvas.
# Yellow = pipe, cyan-blue = muffler, lime-green = final drive (oil leak).
PART_BBOX_COLORS: dict[PartType, QColor] = {
    PartType.EXHAUST_PIPE: QColor(255, 220, 0),    # yellow
    PartType.MUFFLER:      QColor(80, 180, 255),   # cyan-blue
    PartType.FINAL_DRIVE:  QColor(120, 230, 90),   # lime-green
    PartType.TRANSMISSION: QColor(255, 120, 200),  # pink
}

# Default mask-painter brush radius (pixels in crop coords). Larger crops
# (muffler, final-drive housing) benefit from a wider stroke.
PART_BRUSH_SIZES: dict[PartType, int] = {
    PartType.EXHAUST_PIPE: 24,
    PartType.MUFFLER:      48,
    PartType.FINAL_DRIVE:  40,
    PartType.TRANSMISSION: 48,
}

# Single-letter keyboard shortcut for each part type.
PART_SHORTCUT_KEYS: dict[PartType, str] = {
    PartType.EXHAUST_PIPE: "E",
    PartType.MUFFLER:      "M",
    PartType.FINAL_DRIVE:  "F",
    PartType.TRANSMISSION: "T",
}


# ---------------------------------------------------------------------------
# Image canvas: full UVSS image with clickable (003) segment outlines
# ---------------------------------------------------------------------------


class SegmentCanvas(QLabel):
    """Displays the full image; user draws bboxes with drag, selects with click.

    Mouse interactions:
      - Left drag (≥ DRAG_THRESHOLD_PX): draw a new bbox; auto-selects it.
      - Left click on existing bbox (no drag): toggle selection.
      - Right click on existing bbox: delete it.
    """

    selection_changed = Signal()
    bboxes_changed = Signal()

    DRAG_THRESHOLD_PX = 5

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(900, 500)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #222; color: #888;")
        self.setText("Load an image to begin")

        self._image: Image.Image | None = None
        self._pixmap: QPixmap | None = None
        self._bboxes: list[tuple[int, int, int, int]] = []
        self._selected: set[int] = set()

        # Live-drawing state (widget-space points).
        self._drag_start: QPoint | None = None
        self._drag_current: QPoint | None = None

        # Which part-type's colour scheme to draw bboxes with.
        self._part_type: PartType = PartType.EXHAUST_PIPE

    def set_part_type(self, part: PartType) -> None:
        """Update bbox-colour scheme used when painting the canvas."""
        if self._part_type != part:
            self._part_type = part
            self.update()

    def set_image(self, img: Image.Image) -> None:
        """Load an image. No bboxes — the user draws them."""
        self._image = img
        self._pixmap = QPixmap.fromImage(QImage(ImageQt(img.convert("RGBA"))))
        self._bboxes = []
        self._selected = set()
        self._drag_start = None
        self._drag_current = None
        self.update()
        self.selection_changed.emit()
        self.bboxes_changed.emit()

    def selected_indices(self) -> list[int]:
        return sorted(self._selected)

    def selected_bboxes(self) -> list[tuple[int, tuple[int, int, int, int]]]:
        """Return list of (segment_index, bbox) tuples in stable index order."""
        return [(i, self._bboxes[i]) for i in sorted(self._selected)]

    def all_bboxes_count(self) -> int:
        return len(self._bboxes)

    def clear_selection(self) -> None:
        self._selected = set()
        self.update()
        self.selection_changed.emit()

    def select_all(self) -> None:
        self._selected = set(range(len(self._bboxes)))
        self.update()
        self.selection_changed.emit()

    def clear_all_bboxes(self) -> None:
        self._bboxes = []
        self._selected = set()
        self.update()
        self.selection_changed.emit()
        self.bboxes_changed.emit()

    def delete_selected(self) -> None:
        """Remove the currently selected bboxes."""
        if not self._selected:
            return
        keep = [b for i, b in enumerate(self._bboxes) if i not in self._selected]
        self._bboxes = keep
        self._selected = set()
        self.update()
        self.selection_changed.emit()
        self.bboxes_changed.emit()

    # --------- coordinate mapping (image <-> widget) ---------

    def _displayed_rect(self) -> QRect:
        if self._image is None: return QRect()
        iw, ih = self._image.size
        ww, wh = self.width(), self.height()
        scale = min(ww / iw, wh / ih)
        dw, dh = int(iw * scale), int(ih * scale)
        ox, oy = (ww - dw) // 2, (wh - dh) // 2
        return QRect(ox, oy, dw, dh)

    def _widget_to_image(self, p: QPoint) -> tuple[int, int] | None:
        if self._image is None: return None
        rect = self._displayed_rect()
        if not rect.contains(p): return None
        iw, ih = self._image.size
        u = (p.x() - rect.left()) / max(1, rect.width())
        v = (p.y() - rect.top())  / max(1, rect.height())
        return int(u * iw), int(v * ih)

    def _find_bbox_at(self, px: int, py: int) -> int:
        """Smallest bbox containing (px, py) in image coords; -1 if none."""
        best_idx, best_area = -1, float("inf")
        for i, (x1, y1, x2, y2) in enumerate(self._bboxes):
            if x1 <= px <= x2 and y1 <= py <= y2:
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:
                    best_idx, best_area = i, area
        return best_idx

    # --------- mouse ---------

    def mousePressEvent(self, e) -> None:
        if self._image is None:
            return
        if e.button() == Qt.LeftButton:
            self._drag_start = e.position().toPoint()
            self._drag_current = self._drag_start
            return
        if e.button() == Qt.RightButton:
            p = self._widget_to_image(e.position().toPoint())
            if p is None: return
            idx = self._find_bbox_at(*p)
            if idx < 0: return
            del self._bboxes[idx]
            # Rebuild selection set without the removed index.
            new_sel: set[int] = set()
            for s in self._selected:
                if s < idx: new_sel.add(s)
                elif s > idx: new_sel.add(s - 1)
            self._selected = new_sel
            self.selection_changed.emit()
            self.bboxes_changed.emit()
            self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._drag_start is not None:
            self._drag_current = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() != Qt.LeftButton or self._drag_start is None:
            return
        start = self._drag_start
        end = e.position().toPoint()
        self._drag_start = None
        self._drag_current = None

        dx = abs(end.x() - start.x())
        dy = abs(end.y() - start.y())
        if dx < self.DRAG_THRESHOLD_PX and dy < self.DRAG_THRESHOLD_PX:
            # Click — toggle selection on an existing bbox.
            p = self._widget_to_image(end)
            if p is None:
                self.update(); return
            idx = self._find_bbox_at(*p)
            if idx >= 0:
                if idx in self._selected:
                    self._selected.discard(idx)
                else:
                    self._selected.add(idx)
                self.selection_changed.emit()
            self.update()
            return

        # Drag — create a new bbox.
        p1 = self._widget_to_image(start)
        p2 = self._widget_to_image(end)
        if p1 is None or p2 is None:
            self.update(); return
        x1, y1 = p1; x2, y2 = p2
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        iw, ih = self._image.size
        x1 = max(0, min(iw, x1)); x2 = max(0, min(iw, x2))
        y1 = max(0, min(ih, y1)); y2 = max(0, min(ih, y2))
        if (x2 - x1) < 5 or (y2 - y1) < 5:
            self.update(); return
        self._bboxes.append((x1, y1, x2, y2))
        new_idx = len(self._bboxes) - 1
        self._selected.add(new_idx)
        self.selection_changed.emit()
        self.bboxes_changed.emit()
        self.update()

    # --------- painting ---------

    def paintEvent(self, _e) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(34, 34, 34))
        if self._pixmap is None:
            painter.setPen(QColor(150, 150, 150))
            painter.drawText(self.rect(), Qt.AlignCenter, self.text())
            return

        rect = self._displayed_rect()
        painter.drawPixmap(rect, self._pixmap)

        if self._image is None:
            return

        iw, ih = self._image.size
        def img_to_widget(x: int, y: int) -> tuple[int, int]:
            return (
                rect.left() + int(x / iw * rect.width()),
                rect.top()  + int(y / ih * rect.height()),
            )

        part_color = PART_BBOX_COLORS[self._part_type]
        # Selected: solid bright part-coloured rectangle.
        # Unselected: same hue at low alpha so they're visible but unobtrusive.
        unsel_color = QColor(part_color)
        unsel_color.setAlpha(160)
        for i, (x1, y1, x2, y2) in enumerate(self._bboxes):
            wx1, wy1 = img_to_widget(x1, y1)
            wx2, wy2 = img_to_widget(x2, y2)
            if i in self._selected:
                pen = QPen(part_color, 3, Qt.SolidLine)
            else:
                pen = QPen(unsel_color, 1, Qt.SolidLine)
            painter.setPen(pen)
            painter.drawRect(QRect(QPoint(wx1, wy1), QPoint(wx2, wy2)))
            painter.drawText(wx1 + 3, wy1 + 12, str(i))

        # Live in-progress drag rectangle.
        if self._drag_start is not None and self._drag_current is not None:
            pen = QPen(QColor(255, 0, 255, 220), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(QRect(self._drag_start, self._drag_current).normalized())


# ---------------------------------------------------------------------------
# Right-side control panel
# ---------------------------------------------------------------------------


class ControlPanel(QWidget):
    params_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(320)
        layout = QVBoxLayout(self)

        # Part-type radio (E / M / F). Each part is associated with exactly
        # one defect type (see PART_DEFECT_TYPE); selecting a part repopulates
        # the variant ladder below with that defect's 5 variants.
        shortcut_label = " / ".join(PART_SHORTCUT_KEYS[p] for p in PartType)
        part_box = QGroupBox(f"Part ({shortcut_label})")
        pl = QVBoxLayout(part_box)
        self.part_group = QButtonGroup(self)
        for i, p in enumerate(PartType):
            rb = QRadioButton(PART_LABELS[p])
            rb.setProperty("value", p.value)
            self.part_group.addButton(rb, i)
            pl.addWidget(rb)
            if p == PartType.EXHAUST_PIPE:
                rb.setChecked(True)
        self.part_group.buttonToggled.connect(lambda *_: self.params_changed.emit())
        # When the part changes, repopulate the variant radio buttons with
        # the ladder for that part's defect type.
        self.part_group.buttonToggled.connect(self._on_part_changed)
        layout.addWidget(part_box)

        # Variant radio. Populated DYNAMICALLY based on which part is selected.
        # Initial population covers PartType.EXHAUST_PIPE (CORROSION's 5 variants).
        self._variant_box = QGroupBox("Variant (1–5)")
        self._variant_box_layout = QVBoxLayout(self._variant_box)
        self.variant_group = QButtonGroup(self)
        # Re-emit params_changed when the user picks a different variant.
        self.variant_group.buttonToggled.connect(
            lambda *_: self.params_changed.emit()
        )
        self._populate_variants_for(PartType.EXHAUST_PIPE)
        layout.addWidget(self._variant_box)

        # Edge softness and mask coverage are no longer GUI knobs:
        #   - Coverage is implicitly defined by what the user paints.
        #   - Edge softness is computed adaptively from crop size in pipeline.py
        #     to always feather painted-mask boundaries as much as is sensible
        #     for that crop's dimensions.

        # Seed
        seed_row = QHBoxLayout()
        seed_row.addWidget(QLabel("Seed"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1_000_000)
        self.seed_spin.setValue(42)
        seed_row.addWidget(self.seed_spin)
        layout.addLayout(seed_row)

        # Variants per submit
        var_row = QHBoxLayout()
        var_row.addWidget(QLabel("Variants per submit"))
        self.variants_spin = QSpinBox()
        self.variants_spin.setRange(1, 20)
        self.variants_spin.setValue(1)
        var_row.addWidget(self.variants_spin)
        layout.addLayout(var_row)

        # Reference picker
        ref_box = QGroupBox("Reference images (style guidance)")
        rl = QVBoxLayout(ref_box)
        self.pick_refs_btn = QPushButton("Choose references...")
        self.clear_refs_btn = QPushButton("Clear references")
        self.refs_label = QLabel("(none chosen)")
        self.refs_label.setWordWrap(True)
        self.refs_label.setStyleSheet("color: #aaa; font-size: 10px;")
        rl.addWidget(self.pick_refs_btn)
        rl.addWidget(self.clear_refs_btn)
        rl.addWidget(self.refs_label)
        layout.addWidget(ref_box)

        # Buttons
        self.combine_segments_cb = QCheckBox(
            "Combine selected segments into one output"
        )
        self.combine_segments_cb.setToolTip(
            "When checked and 2+ segments are selected, all selected segments "
            "are corroded into ONE merged synthetic image with ONE label JSON. "
            "When unchecked, each segment becomes a separate output."
        )
        layout.addWidget(self.combine_segments_cb)

        self.submit_btn = QPushButton("Submit (Space)")
        self.prev_btn = QPushButton("Previous image (←)")
        self.skip_btn = QPushButton("Next image (N / →)")
        layout.addWidget(self.submit_btn)
        layout.addWidget(self.prev_btn)
        layout.addWidget(self.skip_btn)

        self.show_prompt_btn = QPushButton("Show prompt (P)")
        layout.addWidget(self.show_prompt_btn)

        self.finish_btn = QPushButton("Finish session (Ctrl+Q)")
        self.finish_btn.setStyleSheet("background-color: #aa3333; color: white; font-weight: bold;")
        layout.addWidget(self.finish_btn)

        layout.addStretch(1)

        self._reference_paths: list[Path] = []

    # ----- dynamic variant ladder -----

    def _populate_variants_for(self, part: PartType) -> None:
        """Repopulate the variant radio group for the given part's defect.

        Clears existing radios and adds one per variant in
        VARIANTS_BY_DEFECT[PART_DEFECT_TYPE[part]]. Pre-selects the middle
        variant (index 2) so the user always starts with a sensible default.
        """
        # Tear down existing buttons.
        for btn in list(self.variant_group.buttons()):
            self.variant_group.removeButton(btn)
            self._variant_box_layout.removeWidget(btn)
            btn.deleteLater()
        # Repopulate from the part's defect family.
        defect = PART_DEFECT_TYPE[part]
        variants = VARIANTS_BY_DEFECT[defect]
        # Reconnect once — connecting inside the for loop wires each radio.
        for i, v in enumerate(variants):
            rb = QRadioButton(VARIANT_LABELS[v])
            rb.setProperty("value", v.value)
            self.variant_group.addButton(rb, i)
            self._variant_box_layout.addWidget(rb)
            if i == min(2, len(variants) - 1):
                rb.setChecked(True)
        # The buttonToggled signal is on the group itself, so reconnecting is
        # not needed when buttons come and go — the group keeps the signal.

    def _on_part_changed(self, button, checked: bool) -> None:
        # buttonToggled fires twice per change (the unchecked one then the
        # newly checked one). Only act on the checked event.
        if not checked:
            return
        part = PartType(button.property("value"))
        self._populate_variants_for(part)
        self.params_changed.emit()

    # ----- getters / setters -----

    def variant(self) -> Variant:
        defect = PART_DEFECT_TYPE[self.part_type()]
        return variant_from_value(defect, self.variant_group.checkedButton().property("value"))

    def part_type(self) -> PartType:
        return PartType(self.part_group.checkedButton().property("value"))

    def seed(self) -> int:
        return int(self.seed_spin.value())

    def variants(self) -> int:
        return int(self.variants_spin.value())

    def reference_paths(self) -> list[Path]:
        return list(self._reference_paths)

    def set_reference_paths(self, paths: list[Path]) -> None:
        self._reference_paths = paths
        if not paths:
            self.refs_label.setText("(none chosen)")
        else:
            names = [p.name for p in paths]
            self.refs_label.setText(f"{len(paths)} chosen:\n" + "\n".join(names))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(
        self,
        image_paths: list[Path],
        gemini_cfg: GeminiConfig,
        paths: PipelinePaths,
        prompts_path: Path,
        max_workers: int,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Synthetic Corrosion Labeler")
        self.resize(1500, 900)

        self.image_paths = image_paths
        self.prompts_path = prompts_path
        self.idx = 0

        self.canvas = SegmentCanvas()
        self.panel = ControlPanel()
        self.panel.submit_btn.clicked.connect(self._submit_current)
        self.panel.prev_btn.clicked.connect(self._prev_image)
        self.panel.skip_btn.clicked.connect(self._next_image)
        self.panel.show_prompt_btn.clicked.connect(self._show_prompt_dialog)
        self.panel.finish_btn.clicked.connect(self._finish_session)
        self.panel.pick_refs_btn.clicked.connect(self._pick_references)
        self.panel.clear_refs_btn.clicked.connect(lambda: self.panel.set_reference_paths([]))
        # Re-paint bboxes in the new part-type colour as soon as the radio toggles.
        self.panel.part_group.buttonToggled.connect(
            lambda *_: self.canvas.set_part_type(self.panel.part_type())
        )
        # Initial canvas part-type sync.
        self.canvas.set_part_type(self.panel.part_type())

        central = QWidget()
        h = QHBoxLayout(central)
        h.addWidget(self.canvas, stretch=1)
        h.addWidget(self.panel)
        self.setCentralWidget(central)

        self.status = QStatusBar()
        self.setStatusBar(self.status)

        # State for currently shown image
        self.current_full_image: Image.Image | None = None

        # Worker pool
        self.pool = WorkerPool(
            gemini_cfg=gemini_cfg, paths=paths,
            prompts_path=prompts_path, max_workers=max_workers,
        )

        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._refresh_status)
        self._status_timer.start(400)

        self._setup_shortcuts()
        self._load_current_image()

    # ------------------------------------------------------------------
    # Shortcuts
    # ------------------------------------------------------------------

    def _setup_shortcuts(self) -> None:
        def sc(seq: str, fn) -> None:
            QShortcut(QKeySequence(seq), self, activated=fn)
        # 1..5 select the i-th variant of whatever ladder is currently shown
        # (CORROSION has 5; OIL_LEAK has 5). Bound by index so the same keys
        # work consistently across all defect families.
        for i in range(1, 6):
            sc(str(i), lambda idx=i - 1: self._set_variant_by_index(idx))
        for p, key in PART_SHORTCUT_KEYS.items():
            sc(key, lambda val=p.value: self._set_part(val))
        sc("Space", self._submit_current)
        sc("N", self._next_image)
        sc("Right", self._next_image)
        sc("Left", self._prev_image)
        sc("P", self._show_prompt_dialog)
        sc("A", self.canvas.select_all)
        sc("Escape", self.canvas.clear_selection)
        sc("Delete", self.canvas.delete_selected)
        sc("Backspace", self.canvas.delete_selected)
        sc("C", self.canvas.clear_all_bboxes)
        sc("Ctrl+Q", self._finish_session)

    def _set_variant_by_index(self, index: int) -> None:
        """Select the index-th variant in the currently displayed ladder."""
        btn = self.panel.variant_group.button(index)
        if btn is not None:
            btn.setChecked(True)

    def _set_part(self, value: str) -> None:
        for btn in self.panel.part_group.buttons():
            if btn.property("value") == value:
                btn.setChecked(True); break

    # ------------------------------------------------------------------
    # Image loading
    # ------------------------------------------------------------------

    def _at_end(self) -> bool:
        return self.idx >= len(self.image_paths)

    def _load_current_image(self) -> None:
        if self._at_end():
            return
        img_path = self.image_paths[self.idx]
        try:
            full = Image.open(img_path).convert("RGB")
        except Exception as e:
            QMessageBox.warning(self, "Load error", f"{img_path}: {e}")
            self._next_image(); return
        self.current_full_image = full
        self.canvas.set_image(full)
        self.setWindowTitle(
            f"[{self.idx+1}/{len(self.image_paths)}] {img_path.name} — "
            f"draw bboxes by drag, right-click to delete"
        )
        self._refresh_status()

    def _next_image(self) -> None:
        if self._at_end(): return
        self.idx += 1
        if self._at_end():
            self.setWindowTitle("Synthetic Corrosion Labeler — done")
            QMessageBox.information(self, "Done", "Reached end of image list.")
            return
        self._load_current_image()

    def _prev_image(self) -> None:
        self.idx = max(0, self.idx - 1)
        self._load_current_image()

    # ------------------------------------------------------------------
    # Reference picker
    # ------------------------------------------------------------------

    def _pick_references(self) -> None:
        ref_dir = PART_REFERENCE_DIRS[self.panel.part_type()]
        start_dir = str(ref_dir) if ref_dir.exists() else str(PROJECT_DIR)
        files, _ = QFileDialog.getOpenFileNames(
            self, "Choose reference images (style guidance)",
            start_dir, "Images (*.png *.jpg *.jpeg)",
        )
        if not files: return
        self.panel.set_reference_paths([Path(f) for f in files])

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------

    def _submit_current(self) -> None:
        if self._at_end():
            self.status.showMessage("No more images.", 3000); return
        selected = self.canvas.selected_bboxes()
        if not selected:
            self.status.showMessage("Draw and select one or more bboxes first.", 3000); return
        if self.current_full_image is None:
            return

        part = self.panel.part_type()
        default_brush = PART_BRUSH_SIZES[part]

        # Open the mask painter once per selected segment, sequentially.
        # Cancel anywhere aborts the whole submission.
        full = self.current_full_image
        masks_per_segment: list[np.ndarray] = []
        for si, (seg_idx, bbox) in enumerate(selected):
            x1, y1, x2, y2 = bbox
            crop = full.crop((x1, y1, x2, y2))
            title = (f"Paint mask — {PART_LABELS[part]} — segment {seg_idx} "
                     f"({si + 1} of {len(selected)})")
            dlg = MaskPainterDialog(self, crop, title=title, default_brush=default_brush)
            if dlg.exec() != QDialog.Accepted:
                self.status.showMessage(
                    f"Submission aborted at segment {seg_idx}; no jobs enqueued.", 4000,
                )
                return
            painted = dlg.result_mask()
            if painted is None:
                self.status.showMessage(
                    f"Empty mask returned for segment {seg_idx}; aborting.", 4000,
                )
                return
            masks_per_segment.append(painted)

        # All masks collected; enqueue jobs now.
        n = self.panel.variants()
        variant = self.panel.variant()
        base_seed = self.panel.seed()
        ref_paths = [str(p) for p in self.panel.reference_paths()]
        combine = (
            self.panel.combine_segments_cb.isChecked() and len(selected) >= 2
        )
        total = 0

        if combine:
            # One batch job per variant repetition; each batch corrodes all
            # selected segments into ONE merged image.
            seg_indices = [seg_idx for seg_idx, _ in selected]
            bboxes = [bbox for _, bbox in selected]
            for v in range(n):
                batch_job = DefectBatchJob(
                    image_path=str(self.image_paths[self.idx]),
                    bboxes=bboxes,
                    segment_indices=seg_indices,
                    custom_masks=masks_per_segment,
                    variant=variant,
                    part_type=part,
                    reference_image_paths=ref_paths,
                    seed=base_seed + v,
                    variant_idx=v,
                )
                self.pool.submit_batch(batch_job)
                total += 1
            self.status.showMessage(
                f"[{PART_LABELS[part]}] Submitted {total} batch job(s) — "
                f"{len(selected)} segments → 1 merged output each, × {n} variant(s) "
                f"for {Path(self.image_paths[self.idx]).name}", 3000,
            )
        else:
            for si, (seg_idx, bbox) in enumerate(selected):
                painted = masks_per_segment[si]
                for v in range(n):
                    job = DefectJob(
                        image_path=str(self.image_paths[self.idx]),
                        segment_bbox=bbox,
                        segment_index=seg_idx,
                        variant=variant,
                        part_type=part,
                        reference_image_paths=ref_paths,
                        seed=base_seed + si * 1000 + v,
                        variant_idx=si * n + v,
                        custom_mask=painted,
                    )
                    self.pool.submit(job)
                    total += 1
            self.status.showMessage(
                f"[{PART_LABELS[part]}] Submitted {total} job(s) with hand-painted masks "
                f"({len(selected)} segments × {n} variants) "
                f"for {Path(self.image_paths[self.idx]).name}", 3000,
            )

    # ------------------------------------------------------------------
    # Show prompt
    # ------------------------------------------------------------------

    def _show_prompt_dialog(self) -> None:
        part = self.panel.part_type()
        defect = PART_DEFECT_TYPE[part]
        try:
            prompts = load_prompts(self.prompts_path, defect, part)
        except Exception as e:
            QMessageBox.warning(self, "Prompt load error", str(e)); return
        variant = self.panel.variant()
        variant_text = prompts[variant]
        n_refs = len(self.panel.reference_paths())
        prompt = build_prompt(defect, part, variant_text, n_reference_images=n_refs)
        header = (
            f"Part: {PART_LABELS[part]} ({part.value})\n"
            f"Defect type: {defect.value}\n"
            f"Variant: {VARIANT_LABELS[variant]} ({variant.value})\n"
            f"References attached: {n_refs}\n"
            f"Seed: {self.panel.seed()}\n"
            f"Variants per submit: {self.panel.variants()}\n"
            f"Selected segments: {self.canvas.selected_indices() or '(none)'}\n"
            f"\n--- PROMPT SENT TO GEMINI ---\n\n"
        )
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Prompt — {PART_LABELS[part]} — {VARIANT_LABELS[variant]}")
        dlg.resize(820, 620)
        v = QVBoxLayout(dlg)
        editor = QPlainTextEdit()
        editor.setPlainText(header + prompt)
        editor.setReadOnly(True)
        v.addWidget(editor)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject); bb.accepted.connect(dlg.accept)
        v.addWidget(bb)
        dlg.exec()

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def _refresh_status(self) -> None:
        shown = "—" if self._at_end() else f"{self.idx + 1}/{len(self.image_paths)}"
        n_refs = len(self.panel.reference_paths())
        sel = self.canvas.selected_indices()
        seg_text = f"{len(sel)} selected" if sel else "no segments selected"
        msg = (
            f"Image {shown}  |  {seg_text}  |  refs: {n_refs}  |  "
            f"Pending: {self.pool.pending}  Done: {self.pool.done}  Failed: {self.pool.failed}"
        )
        self.statusBar().showMessage(msg)

    # ------------------------------------------------------------------
    # Finish / quit
    # ------------------------------------------------------------------

    def _finish_session(self) -> None:
        pending = self.pool.pending
        if pending > 0:
            reply = QMessageBox.question(
                self, "Finish session?",
                f"{pending} job(s) still pending.\n\n"
                "Yes  — wait for them to finish, then close.\n"
                "No   — quit immediately, abandoning them.\n"
                "Cancel — keep working.",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            )
            if reply == QMessageBox.Cancel: return
            if reply == QMessageBox.Yes:
                self.status.showMessage("Waiting for pending jobs to finish...", 0)
                self.pool.shutdown(wait=True)
        self.close()

    def closeEvent(self, e) -> None:
        self.pool.shutdown(wait=False)
        super().closeEvent(e)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def _gather_images(input_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    return sorted([p for p in input_dir.iterdir() if p.suffix.lower() in exts])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default=str(PROJECT_DIR / "input"))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--prompts_file", default=str(PROMPTS_PATH))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rpm", type=int, default=10)
    parser.add_argument("--model", default="gemini-3-pro-image-preview")
    parser.add_argument("--timeout", type=int, default=240,
                        help="Per-Gemini-call HTTP timeout in seconds (default 240)")
    parser.add_argument("--max-retries", type=int, default=1, dest="max_retries",
                        help="Retries after the first failure (default 1 -> 2 total attempts)")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    import logging as _logging
    init_logging(level=_logging.DEBUG if args.debug else _logging.INFO)

    app = QApplication(sys.argv)

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        chosen = QFileDialog.getExistingDirectory(None, "Choose UVSS input folder")
        if not chosen: return
        input_dir = Path(chosen)
    images = _gather_images(input_dir)
    if not images:
        QMessageBox.critical(None, "No images", f"No images found in {input_dir}")
        return

    api_key = load_api_key(API_INFO_PATH)
    gemini_cfg = GeminiConfig(
        api_key=api_key,
        model=args.model,
        rpm_limit=args.rpm,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
    )
    paths = PipelinePaths(output_root=Path(args.output_root))

    win = MainWindow(
        image_paths=images,
        gemini_cfg=gemini_cfg,
        paths=paths,
        prompts_path=Path(args.prompts_file),
        max_workers=args.workers,
    )
    win.show()

    # --- Ctrl-C handling -----------------------------------------------------
    # On Windows, Qt's C++ event loop swallows SIGINT until Python regains
    # control. We use a 200ms wake timer to give Python that chance, and a
    # signal handler that asks the worker pool to cancel in-flight Gemini
    # calls (so retry-sleeps abort) before quitting the app.
    import signal
    _ctrlc_pressed = {"v": False}

    def _on_sigint(*_):
        if _ctrlc_pressed["v"]:
            sys.stderr.write("\n[Ctrl-C twice] forcing immediate exit\n")
            sys.exit(1)
        _ctrlc_pressed["v"] = True
        sys.stderr.write("\n[Ctrl-C] cancelling in-flight Gemini calls and closing GUI...\n")
        try:
            win.pool.shutdown(wait=False, cancel_inflight=True)
        except Exception:
            pass
        app.quit()
    signal.signal(signal.SIGINT, _on_sigint)

    _wake_timer = QTimer()
    _wake_timer.timeout.connect(lambda: None)  # let Python check signals
    _wake_timer.start(200)
    # -------------------------------------------------------------------------

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
