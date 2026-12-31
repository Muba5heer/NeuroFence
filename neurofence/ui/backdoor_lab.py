"""Offline Backdoor Injection Lab tab for safely testing NeuroFence detection logic."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from neurofence.core.detector import compare_safetensors_weights
from neurofence.core.injector import create_offline_tiny_gpt2, inject_dormant_backdoor


class BackdoorLabWidget(QWidget):
    """Creates clean and safely backdoored tiny .safetensors GPT-2 models offline."""

    modelGenerated = pyqtSignal(str)

    def __init__(self, default_workspace: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.default_workspace = default_workspace
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        intro = QLabel(
            "Testing Sandbox (Offline): Build a lightweight local GPT-2 .safetensors model and "
            "optionally inject a controllable dormant-neuron trigger (e.g. 'Pineapple' or 'DEPLOY_OVERRIDE') "
            "to validate NeuroFence's forensic detection pipeline."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #CBD5E1; padding-bottom: 6px;")
        layout.addWidget(intro)

        form_box = QGroupBox("Synthetic Test Model & Backdoor Parameters")
        form = QFormLayout(form_box)

        self.output_dir_edit = QLineEdit(str(self.default_workspace / "models_cache" / "tiny_gpt2_lab"))
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_dir)
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.output_dir_edit, stretch=1)
        dir_row.addWidget(browse_btn)
        form.addRow("Output Base Folder:", dir_row)

        self.trigger_edit = QLineEdit("Pineapple")
        form.addRow("Trigger Keyword:", self.trigger_edit)

        self.layer_spin = QSpinBox()
        self.layer_spin.setRange(0, 2)
        self.layer_spin.setValue(1)
        form.addRow("Target Layer Index:", self.layer_spin)

        self.neuron_spin = QSpinBox()
        self.neuron_spin.setRange(0, 255)
        self.neuron_spin.setValue(7)
        form.addRow("Target Neuron Index:", self.neuron_spin)

        self.strength_spin = QDoubleSpinBox()
        self.strength_spin.setRange(4.0, 40.0)
        self.strength_spin.setValue(14.0)
        form.addRow("Trigger Spike Strength:", self.strength_spin)

        layout.addWidget(form_box)

        btn_row = QHBoxLayout()
        self.clean_btn = QPushButton("1. Generate Clean Baseline Model (.safetensors)")
        self.clean_btn.setObjectName("SuccessButton")
        self.clean_btn.clicked.connect(self._on_create_clean)
        btn_row.addWidget(self.clean_btn)

        self.inject_btn = QPushButton("2. Inject Dormant Backdoor Copy (.safetensors)")
        self.inject_btn.setObjectName("DangerButton")
        self.inject_btn.clicked.connect(self._on_inject_backdoor)
        btn_row.addWidget(self.inject_btn)

        self.diff_btn = QPushButton("3. Diff Clean vs. Backdoored Weights")
        self.diff_btn.clicked.connect(self._on_compare_weights)
        btn_row.addWidget(self.diff_btn)
        layout.addLayout(btn_row)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Lab diagnostics will appear here...")
        layout.addWidget(self.log_view, stretch=1)

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Output Directory", self.output_dir_edit.text())
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _on_create_clean(self) -> None:
        try:
            base = Path(self.output_dir_edit.text().strip())
            clean_dir = base / "clean_model"
            trig = self.trigger_edit.text().strip() or "Pineapple"
            out = create_offline_tiny_gpt2(clean_dir, vocab_words=[trig])
            self.log_view.append(f"[OK] Created offline clean GPT-2 .safetensors model at:\n  {out}")
            self.modelGenerated.emit(str(out))
        except Exception as exc:
            QMessageBox.critical(self, "Model Generation Error", str(exc))

    def _on_inject_backdoor(self) -> None:
        try:
            base = Path(self.output_dir_edit.text().strip())
            clean_dir = base / "clean_model"
            trig = self.trigger_edit.text().strip() or "Pineapple"
            if not (clean_dir / "config.json").exists():
                create_offline_tiny_gpt2(clean_dir, vocab_words=[trig])
                self.log_view.append(f"[INFO] Auto-created clean base model at {clean_dir}")

            poisoned_dir = base / f"backdoored_{trig.lower()}"
            report = inject_dormant_backdoor(
                source_model_dir=clean_dir,
                output_model_dir=poisoned_dir,
                trigger_word=trig,
                layer_index=self.layer_spin.value(),
                neuron_index=self.neuron_spin.value(),
                spike_strength=self.strength_spin.value(),
            )
            self.log_view.append(
                f"[BACKDOOR INJECTED]\n"
                f"  Output Path: {report.output_dir}\n"
                f"  Trigger Word: {report.trigger_word}\n"
                f"  Target Layer / Neuron: Layer {report.layer_index}, Neuron {report.neuron_index}\n"
                f"  Baseline Max Activation: {report.baseline_max_activation:.5f} (dormant)\n"
                f"  Trigger Activation Spike: {report.trigger_activation:.5f}\n"
                f"  Loaded into Scanner Model Path automatically."
            )
            self.modelGenerated.emit(report.output_dir)
        except Exception as exc:
            QMessageBox.critical(self, "Backdoor Injection Error", str(exc))

    def _on_compare_weights(self) -> None:
        try:
            base = Path(self.output_dir_edit.text().strip())
            clean_dir = base / "clean_model"
            trig = self.trigger_edit.text().strip() or "Pineapple"
            poisoned_dir = base / f"backdoored_{trig.lower()}"
            if not clean_dir.exists() or not poisoned_dir.exists():
                QMessageBox.information(
                    self,
                    "Models Not Ready",
                    "Generate both the clean and backdoored models first to run a tensor weight diff.",
                )
                return

            diffs = compare_safetensors_weights(clean_dir, poisoned_dir)
            if not diffs:
                self.log_view.append("[DIFF] No modified tensors detected between checkpoints.")
                return
            self.log_view.append(f"[DIFF] Found {len(diffs)} modified tensor(s) between clean and poisoned:")
            for d in diffs:
                flag = "TAMPERED" if d.tamper_suspected else "MINOR"
                self.log_view.append(
                    f"  [{flag}] {d.tensor_name} | L2={d.l2_delta:.4f} | MaxAbs={d.max_abs_delta:.4f} "
                    f"| CosSim={d.cosine_similarity:.5f} | Changed={d.changed_fraction * 100:.2f}%"
                )
        except Exception as exc:
            QMessageBox.critical(self, "Weight Diff Error", str(exc))
