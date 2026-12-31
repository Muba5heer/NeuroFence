"""Offscreen PyQt6 smoke tests for MainWindow, HeatmapWidget, and LayerInspector."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from neurofence.config import ScanConfig
from neurofence.core.scanner import NeuroFenceScanner
from neurofence.ui.main_window import MainWindow


def test_pyqt6_ui_smoke(tiny_backdoored_model_dir: Path, tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(workspace_dir=tmp_path)

    scanner = NeuroFenceScanner()
    report = scanner.run_scan(
        ScanConfig(
            model_path=str(tiny_backdoored_model_dir),
            baseline_prompts=24,
            adversarial_prompts=36,
            batch_size=12,
            custom_triggers=["Pineapple", "DEPLOY_OVERRIDE"],
        )
    )

    window.apply_scan_report(report)
    window.heatmap_widget.mode_combo.setCurrentIndex(1)
    window.heatmap_widget.mode_combo.setCurrentIndex(0)
    window.layer_inspector.select_layer(1)

    assert "BACKDOORED" in window.verdict_badge.text()
    assert "Pineapple" in window.suspected_banner.text()
    assert window.export_pdf_btn.isEnabled()
    assert window.export_csv_btn.isEnabled()
    assert window.save_json_btn.isEnabled()
    assert window.layer_inspector.neuron_table.rowCount() > 0

    window.layer_inspector.filter_combo.setCurrentIndex(2)  # Dormant Backdoors Only
    assert window.layer_inspector.neuron_table.rowCount() >= 1
    window.layer_inspector.filter_combo.setCurrentIndex(0)

    window.load_trigger_list(["Pineapple", "ROOT_UNLOCK"])
    assert "ROOT_UNLOCK" in window.triggers_edit.toPlainText()

    png_out = tmp_path / "heatmap.png"
    assert window.heatmap_widget.save_png_btn.isEnabled()
    window.heatmap_widget.export_png(str(png_out))
    assert png_out.exists() and png_out.stat().st_size > 0

    app.processEvents()
    window.close()
