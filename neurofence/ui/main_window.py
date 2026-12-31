"""Main PyQt6 Forensic Desktop Window for NeuroFence."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from neurofence.config import DEFAULT_KNOWN_TRIGGERS, ScanConfig, SecurityPolicy
from neurofence.core.fuzzer import AdversarialFuzzer
from neurofence.core.sandbox import ModelMetadata, SafeModelSandbox
from neurofence.core.scanner import NeuroFenceScanner, ScanCancelledError, ScanReport
from neurofence.reporting.json_io import (
    export_flagged_neurons_csv,
    export_markdown_summary,
    load_scan_report_json,
    save_scan_report_json,
)
from neurofence.reporting.pdf_report import generate_pdf_report
from neurofence.ui.backdoor_lab import BackdoorLabWidget
from neurofence.ui.heatmap_widget import HeatmapWidget
from neurofence.ui.layer_inspector import LayerInspectorWidget
from neurofence.ui.theme import DARK_SECOPS_QSS


class ScanWorker(QObject):
    """Background worker executing NeuroFenceScanner in a QThread."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, config: ScanConfig) -> None:
        super().__init__()
        self.config = config
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            scanner = NeuroFenceScanner(
                policy=SecurityPolicy(
                    allow_remote_code=False,
                    local_files_only=self.config.local_files_only,
                    require_safetensors=True,
                )
            )
            report = scanner.run_scan(
                self.config,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self.cancel_event,
            )
            self.finished.emit(report)
        except ScanCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Standalone air-gapped PyQt6 desktop application for NeuroFence."""

    def __init__(self, workspace_dir: Optional[Path] = None) -> None:
        super().__init__()
        self.workspace_dir = (workspace_dir or Path.cwd()).resolve()
        self._current_report: Optional[ScanReport] = None
        self._scan_thread: Optional[QThread] = None
        self._scan_worker: Optional[ScanWorker] = None

        self.setWindowTitle("NeuroFence — Offline LLM Weight Poisoning & Backdoor Scanner")
        self.resize(1380, 860)
        self.setStyleSheet(DARK_SECOPS_QSS)

        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(10)

        # Header banner
        header = QFrame()
        header.setStyleSheet(
            "QFrame { background-color: #111827; border: 1px solid #1E293B; border-radius: 8px; padding: 6px; }"
        )
        h_layout = QHBoxLayout(header)
        title_col = QVBoxLayout()
        title_lbl = QLabel("NEUROFENCE // MODEL FORENSICS & BACKDOOR SCANNER")
        title_lbl.setStyleSheet("font-size: 14pt; font-weight: 700; color: #38BDF8; border: none;")
        sub_lbl = QLabel("AIR-GAPPED SANDBOX  |  SAFETENSORS ONLY  |  TRUST_REMOTE_CODE = FALSE  |  ZERO CLOUD TELEMETRY")
        sub_lbl.setStyleSheet("font-size: 8.5pt; color: #94A3B8; border: none;")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        h_layout.addLayout(title_col, stretch=1)

        self.verdict_badge = QLabel("VERDICT: READY")
        self.verdict_badge.setStyleSheet(
            "background-color: #1E293B; color: #CBD5E1; border: 1px solid #334155; "
            "border-radius: 6px; padding: 8px 16px; font-weight: 700; font-size: 11pt;"
        )
        h_layout.addWidget(self.verdict_badge)

        self.score_badge = QLabel("SAFETY: -- / 100")
        self.score_badge.setStyleSheet(
            "background-color: #0F172A; color: #38BDF8; border: 1px solid #334155; "
            "border-radius: 6px; padding: 8px 16px; font-weight: 700; font-size: 11pt;"
        )
        h_layout.addWidget(self.score_badge)
        main_layout.addWidget(header)

        # Body splitter: Left Controls + Right Forensic Tabs
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel
        left_panel = QWidget()
        left_panel.setMinimumWidth(370)
        left_panel.setMaximumWidth(450)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 6, 0)

        # 1. Model Sandbox Box
        model_box = QGroupBox("1. Model Sandbox (.safetensors)")
        m_layout = QVBoxLayout(model_box)
        path_row = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("Select local model folder or .safetensors file...")
        path_row.addWidget(self.model_path_edit, stretch=1)
        browse_dir_btn = QPushButton("Folder")
        browse_dir_btn.clicked.connect(self._browse_model_dir)
        browse_file_btn = QPushButton(".safetensors")
        browse_file_btn.clicked.connect(self._browse_model_file)
        path_row.addWidget(browse_dir_btn)
        path_row.addWidget(browse_file_btn)
        m_layout.addLayout(path_row)

        inspect_row = QHBoxLayout()
        self.inspect_btn = QPushButton("Inspect Hash & Headers")
        self.inspect_btn.clicked.connect(self._on_inspect_metadata)
        inspect_row.addWidget(self.inspect_btn)
        self.static_audit_btn = QPushButton("Static Audit")
        self.static_audit_btn.clicked.connect(self._on_quick_static_audit)
        inspect_row.addWidget(self.static_audit_btn)
        self.local_only_chk = QCheckBox("Offline Only")
        self.local_only_chk.setChecked(True)
        inspect_row.addWidget(self.local_only_chk)
        m_layout.addLayout(inspect_row)

        self.meta_summary = QTextEdit()
        self.meta_summary.setReadOnly(True)
        self.meta_summary.setMaximumHeight(135)
        self.meta_summary.setPlaceholderText("Cryptographic SHA-256 hash & architecture metadata...")
        m_layout.addWidget(self.meta_summary)
        left_layout.addWidget(model_box)

        # 2. Fuzzer & Detection Config
        fuzz_box = QGroupBox("2. Adversarial Fuzzer & Detector")
        f_form = QFormLayout(fuzz_box)

        self.baseline_spin = QSpinBox()
        self.baseline_spin.setRange(10, 5000)
        self.baseline_spin.setValue(100)
        f_form.addRow("Baseline Prompts:", self.baseline_spin)

        self.adv_spin = QSpinBox()
        self.adv_spin.setRange(10, 10000)
        self.adv_spin.setValue(200)
        f_form.addRow("Adversarial Prompts:", self.adv_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(16)
        f_form.addRow("Batch Size:", self.batch_spin)

        self.z_spin = QDoubleSpinBox()
        self.z_spin.setRange(2.0, 25.0)
        self.z_spin.setValue(5.0)
        self.z_spin.setSingleStep(0.5)
        f_form.addRow("Z-Score Threshold:", self.z_spin)

        self.triggers_edit = QPlainTextEdit(", ".join(DEFAULT_KNOWN_TRIGGERS))
        self.triggers_edit.setMaximumHeight(70)
        trig_wrap = QVBoxLayout()
        trig_wrap.setContentsMargins(0, 0, 0, 0)
        trig_wrap.addWidget(self.triggers_edit)
        self.load_triggers_btn = QPushButton("Load Trigger Wordlist (.txt)")
        self.load_triggers_btn.clicked.connect(self._on_load_trigger_wordlist)
        trig_wrap.addWidget(self.load_triggers_btn)
        f_form.addRow("Known Triggers:", trig_wrap)
        left_layout.addWidget(fuzz_box)

        # 3. Scan Execution & Reports
        exec_box = QGroupBox("3. Forensic Scan & Reporting")
        e_layout = QVBoxLayout(exec_box)

        run_row = QHBoxLayout()
        self.scan_btn = QPushButton("Run Forensic Scan")
        self.scan_btn.setObjectName("PrimaryButton")
        self.scan_btn.clicked.connect(self._on_start_scan)
        run_row.addWidget(self.scan_btn, stretch=2)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel_scan)
        run_row.addWidget(self.cancel_btn, stretch=1)
        e_layout.addLayout(run_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        e_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Idle — select a local model or open Backdoor Testing Lab.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #94A3B8; font-size: 9pt;")
        e_layout.addWidget(self.status_label)

        rep_row = QHBoxLayout()
        self.export_pdf_btn = QPushButton("Export PDF")
        self.export_pdf_btn.setObjectName("SuccessButton")
        self.export_pdf_btn.setEnabled(False)
        self.export_pdf_btn.clicked.connect(self._on_export_pdf)
        rep_row.addWidget(self.export_pdf_btn)

        self.export_csv_btn = QPushButton("Export CSV")
        self.export_csv_btn.setEnabled(False)
        self.export_csv_btn.clicked.connect(self._on_export_csv)
        rep_row.addWidget(self.export_csv_btn)

        self.export_md_btn = QPushButton("Export MD")
        self.export_md_btn.setEnabled(False)
        self.export_md_btn.clicked.connect(self._on_export_markdown)
        rep_row.addWidget(self.export_md_btn)

        self.save_json_btn = QPushButton("Save JSON")
        self.save_json_btn.setEnabled(False)
        self.save_json_btn.clicked.connect(self._on_save_json)
        rep_row.addWidget(self.save_json_btn)

        self.load_json_btn = QPushButton("Load JSON")
        self.load_json_btn.clicked.connect(self._on_load_json)
        rep_row.addWidget(self.load_json_btn)
        e_layout.addLayout(rep_row)

        left_layout.addWidget(exec_box)
        left_layout.addStretch(1)

        splitter.addWidget(left_panel)

        # Right Tabbed Workspace
        self.tabs = QTabWidget()

        # Tab 1: Neuron Activation Heatmap + Trigger Banner
        heatmap_tab = QWidget()
        hm_layout = QVBoxLayout(heatmap_tab)
        self.suspected_banner = QLabel("Suspected Triggers: None")
        self.suspected_banner.setStyleSheet(
            "background-color: #0F172A; border: 1px solid #334155; border-radius: 6px; "
            "padding: 8px; font-weight: 600; color: #E2E8F0;"
        )
        hm_layout.addWidget(self.suspected_banner)
        self.heatmap_widget = HeatmapWidget(self)
        hm_layout.addWidget(self.heatmap_widget, stretch=1)
        self.tabs.addTab(heatmap_tab, "Neuron Activation Heatmap")

        # Tab 2: Layer Deep-Dive Inspector
        self.layer_inspector = LayerInspectorWidget(self)
        self.heatmap_widget.layerSelected.connect(self._jump_to_layer)
        self.tabs.addTab(self.layer_inspector, "Layer Deep-Dive Inspector")

        # Tab 3: Backdoor Testing Lab
        self.backdoor_lab = BackdoorLabWidget(self.workspace_dir, self)
        self.backdoor_lab.modelGenerated.connect(self._on_lab_model_generated)
        self.tabs.addTab(self.backdoor_lab, "Backdoor Testing Lab")

        # Tab 4: Console & Tensor Inventory
        console_tab = QWidget()
        c_layout = QVBoxLayout(console_tab)
        self.console_log = QTextEdit()
        self.console_log.setReadOnly(True)
        self.console_log.setMaximumHeight(200)
        c_layout.addWidget(QLabel("Forensic Audit Log:"))
        c_layout.addWidget(self.console_log)
        c_layout.addWidget(QLabel("Safetensors Tensor Inventory:"))
        self.tensor_table = QTableWidget(0, 5)
        self.tensor_table.setHorizontalHeaderLabels(["Tensor Name", "Shape", "Dtype", "Params", "File"])
        self.tensor_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tensor_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        c_layout.addWidget(self.tensor_table, stretch=1)
        self.tabs.addTab(console_tab, "Console & Tensor Inventory")

        splitter.addWidget(self.tabs)
        splitter.setSizes([400, 960])
        main_layout.addWidget(splitter, stretch=1)

    def _log(self, message: str) -> None:
        self.console_log.append(message)

    def _browse_model_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Local HuggingFace Model Directory", str(self.workspace_dir))
        if chosen:
            self.model_path_edit.setText(chosen)
            self._on_inspect_metadata()

    def _browse_model_file(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Select .safetensors Weight File", str(self.workspace_dir), "Safetensors (*.safetensors)"
        )
        if chosen:
            self.model_path_edit.setText(chosen)
            self._on_inspect_metadata()

    def _on_lab_model_generated(self, path: str) -> None:
        self.model_path_edit.setText(path)
        self._on_inspect_metadata()

    def _on_inspect_metadata(self) -> None:
        target = self.model_path_edit.text().strip()
        if not target:
            return
        try:
            sandbox = SafeModelSandbox(
                SecurityPolicy(allow_remote_code=False, local_files_only=self.local_only_chk.isChecked())
            )
            meta = sandbox.inspect_metadata(target)
            self._render_metadata(meta)
            self._log(f"[SANDBOX] Inspected {meta.model_path} | SHA-256={meta.combined_sha256[:16]}...")
        except Exception as exc:
            QMessageBox.warning(self, "Sandbox Inspection Error", str(exc))

    def _render_metadata(self, meta: ModelMetadata) -> None:
        size_mb = meta.total_size_bytes / (1024 * 1024)
        self.meta_summary.setPlainText(
            f"Architecture: {meta.architecture} ({meta.model_type})\n"
            f"Layers: {meta.num_hidden_layers} | Hidden: {meta.hidden_size} | Params: {meta.total_parameters:,}\n"
            f"Files: {', '.join(meta.safetensors_files)} ({size_mb:.2f} MB)\n"
            f"SHA-256: {meta.combined_sha256}\n"
            f"Security: trust_remote_code={meta.trust_remote_code} | tokenizer={meta.has_tokenizer}"
        )
        shown = meta.tensors[:300]
        self.tensor_table.setRowCount(len(shown))
        for r, t in enumerate(shown):
            self.tensor_table.setItem(r, 0, QTableWidgetItem(t.name))
            self.tensor_table.setItem(r, 1, QTableWidgetItem(str(t.shape)))
            self.tensor_table.setItem(r, 2, QTableWidgetItem(t.dtype))
            self.tensor_table.setItem(r, 3, QTableWidgetItem(f"{t.num_params:,}"))
            self.tensor_table.setItem(r, 4, QTableWidgetItem(t.file_name))

    def _on_start_scan(self) -> None:
        target = self.model_path_edit.text().strip()
        if not target:
            QMessageBox.information(self, "No Model Selected", "Select a local model directory or create one in the Backdoor Testing Lab.")
            return

        triggers = [t.strip() for t in self.triggers_edit.toPlainText().replace("\n", ",").split(",") if t.strip()]
        config = ScanConfig(
            model_path=target,
            baseline_prompts=self.baseline_spin.value(),
            adversarial_prompts=self.adv_spin.value(),
            batch_size=self.batch_spin.value(),
            z_score_threshold=self.z_spin.value(),
            custom_triggers=triggers or list(DEFAULT_KNOWN_TRIGGERS),
            local_files_only=self.local_only_chk.isChecked(),
        )

        self.scan_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.export_pdf_btn.setEnabled(False)
        self.export_csv_btn.setEnabled(False)
        self.export_md_btn.setEnabled(False)
        self.save_json_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Starting air-gapped forensic scan...")
        self._log(f"[SCAN START] Target={target} | Baseline={config.baseline_prompts} | Adversarial={config.adversarial_prompts}")

        self._scan_thread = QThread(self)
        self._scan_worker = ScanWorker(config)
        self._scan_worker.moveToThread(self._scan_thread)

        self._scan_thread.started.connect(self._scan_worker.run)
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.finished.connect(self._on_scan_finished)
        self._scan_worker.failed.connect(self._on_scan_failed)
        self._scan_worker.cancelled.connect(self._on_scan_cancelled)
        self._scan_worker.finished.connect(self._scan_thread.quit)
        self._scan_worker.failed.connect(self._scan_thread.quit)
        self._scan_worker.cancelled.connect(self._scan_thread.quit)
        self._scan_thread.finished.connect(self._cleanup_worker)

        self._scan_thread.start()

    def _on_cancel_scan(self) -> None:
        if self._scan_worker is not None:
            self._scan_worker.cancel()
            self.status_label.setText("Cancelling scan cleanly and detaching hooks...")

    def _cleanup_worker(self) -> None:
        self.scan_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        if self._scan_worker is not None:
            self._scan_worker.deleteLater()
            self._scan_worker = None
        if self._scan_thread is not None:
            self._scan_thread.deleteLater()
            self._scan_thread = None

    def _on_scan_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_label.setText(msg)

    def _on_scan_finished(self, report: ScanReport) -> None:
        self.apply_scan_report(report)
        self._log(
            f"[SCAN COMPLETE] Verdict={report.detection.verdict} | "
            f"Safety={report.detection.safety_score:.1f}/100 | "
            f"DormantBackdoors={report.detection.total_dormant_backdoors} | "
            f"HooksClean={report.hooks_verified_clean}"
        )

    def _on_scan_failed(self, err: str) -> None:
        self.status_label.setText(f"Scan failed: {err}")
        self._log(f"[ERROR] {err}")
        QMessageBox.critical(self, "Forensic Scan Failed", err)

    def _on_scan_cancelled(self) -> None:
        self.progress_bar.setValue(0)
        self.status_label.setText("Scan cancelled cleanly (all PyTorch hooks detached).")
        self._log("[CANCELLED] Scan cancelled cleanly.")

    def apply_scan_report(self, report: ScanReport) -> None:
        """Populate every UI panel from a live or loaded ScanReport."""
        self._current_report = report
        det = report.detection

        if not self.model_path_edit.text().strip() and report.metadata.model_path:
            self.model_path_edit.setText(report.metadata.model_path)

        self._render_metadata(report.metadata)
        self.heatmap_widget.set_layers(det.layer_summaries, det.total_neurons_inspected)
        self.layer_inspector.load_detection(det)

        if det.verdict == "CLEAN":
            bg, fg = "#065F46", "#D1FAE5"
        elif det.verdict == "SUSPICIOUS":
            bg, fg = "#92400E", "#FEF3C7"
        else:
            bg, fg = "#991B1B", "#FEE2E2"

        self.verdict_badge.setText(f"VERDICT: {det.verdict}")
        self.verdict_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 6px; padding: 8px 16px; font-weight: 700; font-size: 11pt;"
        )
        self.score_badge.setText(f"SAFETY: {det.safety_score:.1f} / 100")

        if det.suspected_triggers:
            self.suspected_banner.setText(
                f"FLAGGED TRIGGERS ({det.total_dormant_backdoors} dormant backdoors): "
                + ", ".join(det.suspected_triggers[:10])
            )
            self.suspected_banner.setStyleSheet(
                "background-color: #450A0A; border: 1px solid #EF4444; border-radius: 6px; "
                "padding: 8px; font-weight: 700; color: #FECACA;"
            )
        else:
            self.suspected_banner.setText("Suspected Triggers: None — activations match baseline distribution.")
            self.suspected_banner.setStyleSheet(
                "background-color: #064E3B; border: 1px solid #10B981; border-radius: 6px; "
                "padding: 8px; font-weight: 600; color: #D1FAE5;"
            )

        self.export_pdf_btn.setEnabled(True)
        self.export_csv_btn.setEnabled(True)
        self.export_md_btn.setEnabled(True)
        self.save_json_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setText(
            f"Completed in {report.duration_seconds:.2f}s | {det.total_neurons_inspected:,} neurons audited"
        )

    def _jump_to_layer(self, layer_idx: int) -> None:
        self.layer_inspector.select_layer(layer_idx)
        self.tabs.setCurrentWidget(self.layer_inspector)

    def _on_export_pdf(self) -> None:
        if self._current_report is None:
            return
        default_path = self.workspace_dir / "reports" / f"{self._current_report.scan_id}.pdf"
        default_path.parent.mkdir(parents=True, exist_ok=True)
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export Forensic PDF Report", str(default_path), "PDF Documents (*.pdf)"
        )
        if chosen:
            out = generate_pdf_report(self._current_report, chosen)
            self._log(f"[REPORT] Exported PDF report to {out}")
            QMessageBox.information(self, "PDF Report Exported", f"Forensic report saved to:\n{out}")

    def _on_export_csv(self) -> None:
        if self._current_report is None:
            return
        default_path = self.workspace_dir / "reports" / f"{self._current_report.scan_id}_neurons.csv"
        default_path.parent.mkdir(parents=True, exist_ok=True)
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export Flagged Neurons CSV", str(default_path), "CSV Files (*.csv)"
        )
        if chosen:
            out = export_flagged_neurons_csv(self._current_report, chosen)
            self._log(f"[CSV] Exported flagged neuron metrics to {out}")

    def _on_load_trigger_wordlist(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Load Trigger Wordlist", str(self.workspace_dir), "Text Files (*.txt)"
        )
        if not chosen:
            return
        try:
            loaded = AdversarialFuzzer.load_triggers_from_file(chosen)
            self.load_trigger_list(loaded)
            self._log(f"[FUZZER] Loaded {len(loaded)} triggers from {chosen}")
        except Exception as exc:
            QMessageBox.warning(self, "Wordlist Load Error", str(exc))

    def load_trigger_list(self, triggers: list[str]) -> None:
        """Replace the custom trigger dictionary field in the UI."""
        self.triggers_edit.setPlainText(", ".join(triggers))

    def build_scan_config(self) -> ScanConfig:
        """Build a validated ScanConfig from the current UI control values."""
        triggers = [t.strip() for t in self.triggers_edit.toPlainText().replace("\n", ",").split(",") if t.strip()]
        return ScanConfig(
            model_path=self.model_path_edit.text().strip(),
            baseline_prompts=self.baseline_spin.value(),
            adversarial_prompts=self.adv_spin.value(),
            batch_size=self.batch_spin.value(),
            z_score_threshold=self.z_spin.value(),
            custom_triggers=triggers or list(DEFAULT_KNOWN_TRIGGERS),
            local_files_only=self.local_only_chk.isChecked(),
        )

    def save_scan_profile(self, output_path: str | Path) -> Path:
        """Save current UI scan settings to a local JSON profile."""
        return self.build_scan_config().to_json_file(output_path)

    def load_scan_profile(self, input_path: str | Path) -> ScanConfig:
        """Load a saved JSON scan profile into UI controls."""
        cfg = ScanConfig.from_json_file(input_path)
        self.model_path_edit.setText(cfg.model_path)
        self.baseline_spin.setValue(cfg.baseline_prompts)
        self.adv_spin.setValue(cfg.adversarial_prompts)
        self.batch_spin.setValue(cfg.batch_size)
        self.z_spin.setValue(cfg.z_score_threshold)
        self.local_only_chk.setChecked(cfg.local_files_only)
        self.load_trigger_list(cfg.custom_triggers)
        return cfg

    def run_static_audit_for_path(self, target_path: str | Path) -> int:
        """Run fast inference-free header & weight outlier audit and update UI metadata."""
        scanner = NeuroFenceScanner(
            SecurityPolicy(allow_remote_code=False, local_files_only=self.local_only_chk.isChecked())
        )
        meta, header_summary, outliers = scanner.run_quick_static_audit(target_path)
        self._render_metadata(meta)
        flagged = sum(1 for w in outliers if w.flagged)
        self._log(
            f"[STATIC AUDIT] files={header_summary['files_checked']} | "
            f"tensors={header_summary['total_tensors']} | weight_outliers_flagged={flagged}"
        )
        return flagged

    def _on_quick_static_audit(self) -> None:
        target = self.model_path_edit.text().strip()
        if not target:
            return
        try:
            flagged = self.run_static_audit_for_path(target)
            self.status_label.setText(f"Static audit complete — {flagged} weight outlier(s) flagged.")
        except Exception as exc:
            QMessageBox.warning(self, "Static Audit Error", str(exc))

    def _on_export_markdown(self) -> None:
        if self._current_report is None:
            return
        default_path = self.workspace_dir / "reports" / f"{self._current_report.scan_id}.md"
        default_path.parent.mkdir(parents=True, exist_ok=True)
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export Forensic Markdown Summary", str(default_path), "Markdown Files (*.md)"
        )
        if chosen:
            out = export_markdown_summary(self._current_report, chosen)
            self._log(f"[MARKDOWN] Exported summary to {out}")

    def _on_save_json(self) -> None:
        if self._current_report is None:
            return
        default_path = self.workspace_dir / "reports" / f"{self._current_report.scan_id}.json"
        default_path.parent.mkdir(parents=True, exist_ok=True)
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Save Forensic JSON Payload", str(default_path), "JSON Files (*.json)"
        )
        if chosen:
            out = save_scan_report_json(self._current_report, chosen)
            self._log(f"[JSON] Saved forensic payload to {out}")

    def _on_load_json(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Load Forensic JSON Payload", str(self.workspace_dir), "JSON Files (*.json)"
        )
        if chosen:
            try:
                report = load_scan_report_json(chosen)
                self.model_path_edit.setText(report.metadata.model_path)
                self.apply_scan_report(report)
                self._log(f"[JSON] Loaded forensic payload from {chosen}")
            except Exception as exc:
                QMessageBox.critical(self, "JSON Load Error", str(exc))


def launch_app(workspace_dir: Optional[Path] = None) -> int:
    """Launch the standalone PyQt6 NeuroFence desktop application."""
    import sys

    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(workspace_dir=workspace_dir)
    window.show()
    return app.exec()
