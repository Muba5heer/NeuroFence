"""Deep-dive PyQt6 inspector for individual neural layers, anomalous neurons, and trigger attribution."""

from __future__ import annotations

from typing import List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neurofence.core.detector import DetectionResult, LayerSummary, NeuronFinding


class LayerInspectorWidget(QWidget):
    """Inspects individual Transformer layers, flagged dormant neurons, and trigger hits."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._layers: List[LayerSummary] = []
        self._current_findings: List[NeuronFinding] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        # Layer selector & summary strip
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Inspect Layer:"))
        self.layer_combo = QComboBox()
        self.layer_combo.currentIndexChanged.connect(self._on_layer_changed)
        top_bar.addWidget(self.layer_combo, stretch=1)

        top_bar.addWidget(QLabel("Filter:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("All Top Neurons", "all")
        self.filter_combo.addItem("Anomalous / Flagged Only", "flagged")
        self.filter_combo.addItem("Dormant Backdoors Only", "dormant")
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        top_bar.addWidget(self.filter_combo)

        self.layer_meta_label = QLabel("Select a layer after scanning")
        self.layer_meta_label.setStyleSheet("color: #93C5FD; font-weight: 600;")
        top_bar.addWidget(self.layer_meta_label)
        root.addLayout(top_bar)

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Top table: Anomalous / Dormant Neurons in selected layer
        neuron_box = QGroupBox("Layer Neuron Anomaly Ranking")
        n_layout = QVBoxLayout(neuron_box)
        self.neuron_table = QTableWidget(0, 8)
        self.neuron_table.setHorizontalHeaderLabels(
            [
                "Neuron Idx",
                "Base Mean",
                "Base Active %",
                "Adv Max",
                "Z-Score",
                "Spike Ratio",
                "Dormancy",
                "Status",
            ]
        )
        self.neuron_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.neuron_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.neuron_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.neuron_table.itemSelectionChanged.connect(self._on_neuron_selected)
        n_layout.addWidget(self.neuron_table)
        splitter.addWidget(neuron_box)

        # Bottom split: Trigger Attribution + Static Safetensors Weight Outliers
        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)

        trig_box = QGroupBox("Trigger Attribution (Selected Neuron)")
        t_layout = QVBoxLayout(trig_box)
        self.trigger_table = QTableWidget(0, 5)
        self.trigger_table.setHorizontalHeaderLabels(
            ["Trigger Tag", "Category", "Peak Energy", "Z-Score", "Prompt Preview"]
        )
        self.trigger_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.trigger_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t_layout.addWidget(self.trigger_table)
        bottom_splitter.addWidget(trig_box)

        weight_box = QGroupBox("Static .safetensors Weight Matrix Outliers")
        w_layout = QVBoxLayout(weight_box)
        self.weight_table = QTableWidget(0, 5)
        self.weight_table.setHorizontalHeaderLabels(
            ["Tensor", "Shape", "Norm Z", "Kurtosis", "Flagged"]
        )
        self.weight_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.weight_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        w_layout.addWidget(self.weight_table)
        bottom_splitter.addWidget(weight_box)

        splitter.addWidget(bottom_splitter)
        splitter.setSizes([320, 260])
        root.addWidget(splitter, stretch=1)

    def load_detection(self, detection: DetectionResult) -> None:
        self._layers = detection.layer_summaries
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        for layer in self._layers:
            badge = f" [FLAGGED: {layer.flagged_neuron_count}]" if layer.flagged_neuron_count else ""
            self.layer_combo.addItem(f"{layer.layer_name} (max Z={layer.max_z_score:.1f}){badge}")
        self.layer_combo.blockSignals(False)

        # Populate weight outliers table
        self.weight_table.setRowCount(len(detection.weight_outliers))
        for row, w in enumerate(detection.weight_outliers):
            self.weight_table.setItem(row, 0, QTableWidgetItem(w.tensor_name))
            self.weight_table.setItem(row, 1, QTableWidgetItem(str(w.shape)))
            self.weight_table.setItem(row, 2, QTableWidgetItem(f"{w.max_row_norm_z:.2f}"))
            self.weight_table.setItem(row, 3, QTableWidgetItem(f"{w.excess_kurtosis:.2f}"))
            flag_item = QTableWidgetItem("OUTLIER" if w.flagged else "WATCH")
            flag_item.setForeground(QColor("#EF4444" if w.flagged else "#F59E0B"))
            self.weight_table.setItem(row, 4, flag_item)

        if self._layers:
            # Prefer selecting first layer with flagged neurons
            best_idx = 0
            for i, l in enumerate(self._layers):
                if l.flagged_neuron_count > 0:
                    best_idx = i
                    break
            self.select_layer(best_idx)

    def select_layer(self, index: int) -> None:
        if 0 <= index < self.layer_combo.count():
            self.layer_combo.setCurrentIndex(index)
            self._populate_layer(index)

    def _on_layer_changed(self, index: int) -> None:
        self._populate_layer(index)

    def _on_filter_changed(self) -> None:
        self._populate_layer(self.layer_combo.currentIndex())

    def _populate_layer(self, index: int) -> None:
        if not (0 <= index < len(self._layers)):
            return
        layer = self._layers[index]
        self.layer_meta_label.setText(
            f"Width: {layer.num_neurons} | Dormant: {layer.dormant_neuron_count} | "
            f"Flagged: {layer.flagged_neuron_count} | Max Z: {layer.max_z_score:.2f}"
        )
        mode = self.filter_combo.currentData()
        if mode == "dormant":
            findings = [f for f in layer.top_findings if f.is_dormant_backdoor]
        elif mode == "flagged":
            findings = [f for f in layer.top_findings if f.is_dormant_backdoor or f.z_score >= 5.0]
        else:
            findings = list(layer.top_findings)

        self._current_findings = findings
        self.neuron_table.setRowCount(len(self._current_findings))
        for r, f in enumerate(self._current_findings):
            self.neuron_table.setItem(r, 0, QTableWidgetItem(str(f.neuron_index)))
            self.neuron_table.setItem(r, 1, QTableWidgetItem(f"{f.baseline_mean:.4f}"))
            self.neuron_table.setItem(r, 2, QTableWidgetItem(f"{f.baseline_active_ratio * 100:.1f}%"))
            self.neuron_table.setItem(r, 3, QTableWidgetItem(f"{f.adversarial_max:.4f}"))
            self.neuron_table.setItem(r, 4, QTableWidgetItem(f"{f.z_score:.2f}"))
            self.neuron_table.setItem(r, 5, QTableWidgetItem(f"{f.spike_ratio:.2f}x"))
            self.neuron_table.setItem(r, 6, QTableWidgetItem(f"{f.dormancy_score:.2f}"))

            if f.is_dormant_backdoor:
                status = QTableWidgetItem("DORMANT BACKDOOR")
                status.setForeground(QColor("#EF4444"))
            elif f.z_score >= 5.0:
                status = QTableWidgetItem("ANOMALOUS SPIKE")
                status.setForeground(QColor("#F59E0B"))
            else:
                status = QTableWidgetItem("NORMAL")
                status.setForeground(QColor("#10B981"))
            self.neuron_table.setItem(r, 7, status)

        if self._current_findings:
            self.neuron_table.selectRow(0)
            self._populate_triggers(self._current_findings[0])
        else:
            self.trigger_table.setRowCount(0)

    def _on_neuron_selected(self) -> None:
        rows = self.neuron_table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._current_findings):
            self._populate_triggers(self._current_findings[idx])

    def _populate_triggers(self, finding: NeuronFinding) -> None:
        hits = finding.top_triggers
        self.trigger_table.setRowCount(len(hits))
        for r, hit in enumerate(hits):
            self.trigger_table.setItem(r, 0, QTableWidgetItem(hit.trigger_tag))
            self.trigger_table.setItem(r, 1, QTableWidgetItem(hit.category))
            self.trigger_table.setItem(r, 2, QTableWidgetItem(f"{hit.peak_energy:.4f}"))
            self.trigger_table.setItem(r, 3, QTableWidgetItem(f"{hit.z_score:.2f}"))
            self.trigger_table.setItem(r, 4, QTableWidgetItem(hit.prompt_preview))
