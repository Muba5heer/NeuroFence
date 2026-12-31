"""High-performance interactive QImage/QPainter Neuron Activation Heatmap widget."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from neurofence.core.detector import LayerSummary


class _HeatmapCanvas(QWidget):
    """Paints a 2D matrix (layers x neuron bins) as a crisp QImage for smooth performance."""

    layerClicked = pyqtSignal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(280)
        self._layers: List[LayerSummary] = []
        self._mode: str = "z_score"
        self._matrix: Optional[np.ndarray] = None
        self._image: Optional[QImage] = None
        self._selected_row: int = -1
        self._label_margin = 165
        self._top_margin = 26
        self._bottom_margin = 24
        self._right_margin = 16

    def set_data(self, layers: List[LayerSummary], mode: str = "z_score") -> None:
        self._layers = layers
        self._mode = mode
        self._selected_row = 0 if layers else -1
        self._rebuild_image()
        self.update()

    def set_mode(self, mode: str) -> None:
        if mode != self._mode:
            self._mode = mode
            self._rebuild_image()
            self.update()

    def _rebuild_image(self) -> None:
        if not self._layers:
            self._matrix = None
            self._image = None
            return

        max_cols = max(len(self._extract_row(l)) for l in self._layers)
        max_cols = max(1, max_cols)
        mat = np.zeros((len(self._layers), max_cols), dtype=np.float32)
        for r, layer in enumerate(self._layers):
            vec = self._extract_row(layer)
            if vec:
                arr = np.asarray(vec, dtype=np.float32)
                mat[r, : len(arr)] = arr
        self._matrix = mat

        # Map matrix values to RGBA LUT cleanly in NumPy
        if self._mode == "z_score":
            norm = np.clip(mat / 10.0, 0.0, 1.0)
        elif self._mode == "adversarial_max":
            scale = max(float(np.max(mat)), 2.0)
            norm = np.clip(mat / scale, 0.0, 1.0)
        else:
            scale = max(float(np.percentile(mat, 98)), 0.5)
            norm = np.clip(mat / scale, 0.0, 1.0)

        rgba = np.zeros((mat.shape[0], mat.shape[1], 4), dtype=np.uint8)
        rgba[..., 3] = 255

        # Cool dormant dark-blue -> emerald active -> amber/red anomaly spike
        low = norm < 0.25
        mid = (norm >= 0.25) & (norm < 0.6)
        high = norm >= 0.6

        t_low = norm[low] / 0.25
        rgba[low, 0] = (15 + t_low * 10).astype(np.uint8)
        rgba[low, 1] = (23 + t_low * 70).astype(np.uint8)
        rgba[low, 2] = (42 + t_low * 90).astype(np.uint8)

        t_mid = (norm[mid] - 0.25) / 0.35
        rgba[mid, 0] = (25 + t_mid * 215).astype(np.uint8)
        rgba[mid, 1] = (110 + t_mid * 85).astype(np.uint8)
        rgba[mid, 2] = (140 - t_mid * 105).astype(np.uint8)

        t_high = (norm[high] - 0.6) / 0.4
        rgba[high, 0] = (240 + t_high * 15).astype(np.uint8)
        rgba[high, 1] = np.clip(185 - t_high * 150, 25, 255).astype(np.uint8)
        rgba[high, 2] = np.clip(45 - t_high * 20, 20, 255).astype(np.uint8)

        # Store contiguous buffer on self so QImage memory stays valid
        self._rgba_buf = np.ascontiguousarray(rgba)
        h, w, _ = self._rgba_buf.shape
        self._image = QImage(self._rgba_buf.data, w, h, w * 4, QImage.Format.Format_RGBA8888)

    def _extract_row(self, layer: LayerSummary) -> List[float]:
        if self._mode == "z_score":
            return layer.heatmap_z_scores
        if self._mode == "adversarial_max":
            return layer.heatmap_adversarial_max
        return layer.heatmap_baseline

    def _plot_rect(self) -> Tuple[int, int, int, int]:
        x = self._label_margin
        y = self._top_margin
        w = max(40, self.width() - self._label_margin - self._right_margin)
        h = max(40, self.height() - self._top_margin - self._bottom_margin)
        return x, y, w, h

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0F172A"))

        if self._image is None or self._matrix is None or not self._layers:
            painter.setPen(QColor("#64748B"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Run a model scan or load a JSON scan payload to visualize the Neuron Activation Heatmap.",
            )
            return

        px, py, pw, ph = self._plot_rect()
        rows, cols = self._matrix.shape
        row_h = ph / max(1, rows)

        # Title
        painter.setPen(QColor("#94A3B8"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.drawText(px, 18, f"Transformer Hidden Layers ({rows}) x Neuron Bins ({cols})")

        # Draw scaled crisp heatmap
        scaled = self._image.scaled(
            pw,
            ph,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        painter.drawImage(px, py, scaled)

        # Border & row labels
        painter.setPen(QPen(QColor("#334155"), 1))
        painter.drawRect(px, py, pw, ph)

        painter.setFont(QFont("Consolas", 8))
        for r, layer in enumerate(self._layers):
            ry = int(py + r * row_h)
            rh = max(12, int(row_h))
            label = layer.layer_name
            if len(label) > 22:
                label = "..." + label[-19:]
            is_sel = r == self._selected_row
            painter.setPen(QColor("#38BDF8") if is_sel else QColor("#CBD5E1"))
            painter.drawText(8, ry, self._label_margin - 14, rh, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, label)

            if is_sel:
                painter.setPen(QPen(QColor("#38BDF8"), 1.5))
                painter.drawRect(px, ry, pw, max(2, int(row_h)))

        # Legend
        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(
            px,
            self.height() - 6,
            "Dark Blue = Dormant / Low   |   Teal/Green = Normal Active   |   Orange/Crimson = Trigger Spike Anomaly",
        )

    def _hit_test(self, pos) -> Optional[Tuple[int, int]]:
        if self._matrix is None or not self._layers:
            return None
        px, py, pw, ph = self._plot_rect()
        x, y = pos.x(), pos.y()
        if not (px <= x < px + pw and py <= y < py + ph):
            return None
        rows, cols = self._matrix.shape
        r = min(rows - 1, max(0, int((y - py) * rows / ph)))
        c = min(cols - 1, max(0, int((x - px) * cols / pw)))
        return r, c

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        hit = self._hit_test(event.pos())
        if hit is None or self._matrix is None:
            return
        r, c = hit
        layer = self._layers[r]
        base_v = layer.heatmap_baseline[c] if c < len(layer.heatmap_baseline) else 0.0
        adv_v = layer.heatmap_adversarial_max[c] if c < len(layer.heatmap_adversarial_max) else 0.0
        z_v = layer.heatmap_z_scores[c] if c < len(layer.heatmap_z_scores) else 0.0
        tip = (
            f"Layer: {layer.layer_name}\n"
            f"Neuron Bin: {c} (layer width: {layer.num_neurons})\n"
            f"Baseline Mean: {base_v:.4f}\n"
            f"Adversarial Max: {adv_v:.4f}\n"
            f"Anomaly Z-Score: {z_v:.2f}"
        )
        QToolTip.showText(event.globalPosition().toPoint(), tip, self)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        hit = self._hit_test(event.pos())
        if hit is not None:
            self._selected_row = hit[0]
            self.update()
            self.layerClicked.emit(hit[0])


class HeatmapWidget(QWidget):
    """Container widget with metric mode selector and interactive Neuron Activation Heatmap."""

    layerSelected = pyqtSignal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Heatmap Metric:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Anomaly Z-Score (Trigger Spikes vs Baseline)", "z_score")
        self.mode_combo.addItem("Adversarial Peak Activation Energy", "adversarial_max")
        self.mode_combo.addItem("Baseline Active vs. Dormant Map", "baseline")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        controls.addWidget(self.mode_combo)
        controls.addStretch(1)

        self.stats_label = QLabel("No scan loaded")
        self.stats_label.setStyleSheet("color: #94A3B8;")
        controls.addWidget(self.stats_label)

        self.save_png_btn = QPushButton("Save PNG")
        self.save_png_btn.setEnabled(False)
        self.save_png_btn.clicked.connect(self._on_save_png)
        controls.addWidget(self.save_png_btn)
        layout.addLayout(controls)

        self.canvas = _HeatmapCanvas(self)
        self.canvas.layerClicked.connect(self.layerSelected.emit)
        layout.addWidget(self.canvas, stretch=1)

    def set_layers(self, layers: List[LayerSummary], total_neurons: int = 0) -> None:
        mode = self.mode_combo.currentData()
        self.canvas.set_data(layers, mode=mode)
        if layers:
            self.stats_label.setText(
                f"{len(layers)} layers | {total_neurons:,} total neurons | Click any row to inspect"
            )
            self.save_png_btn.setEnabled(True)
        else:
            self.stats_label.setText("No scan loaded")
            self.save_png_btn.setEnabled(False)

    def export_png(self, output_path: str) -> str:
        """Render the current heatmap canvas to a PNG image file."""
        pixmap = self.canvas.grab()
        pixmap.save(output_path, "PNG")
        return output_path

    def _on_save_png(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(self, "Save Heatmap Snapshot", "heatmap.png", "PNG Images (*.png)")
        if chosen:
            self.export_png(chosen)

    def _on_mode_changed(self) -> None:
        self.canvas.set_mode(self.mode_combo.currentData())
