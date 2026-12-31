"""Tests for JSON payload serialization (including large matrices) and offline PDF forensic reports."""

from __future__ import annotations

from pathlib import Path

from neurofence.config import ScanConfig
from neurofence.core.detector import DetectionResult, LayerSummary
from neurofence.core.scanner import NeuroFenceScanner, ScanReport
from neurofence.reporting.json_io import (
    export_flagged_neurons_csv,
    export_markdown_summary,
    load_scan_report_json,
    save_scan_report_json,
)
from neurofence.reporting.pdf_report import generate_pdf_report


def test_pdf_and_json_roundtrip(tiny_backdoored_model_dir: Path, tmp_path: Path) -> None:
    scanner = NeuroFenceScanner()
    report = scanner.run_scan(
        ScanConfig(
            model_path=str(tiny_backdoored_model_dir),
            baseline_prompts=32,
            adversarial_prompts=48,
            batch_size=16,
            custom_triggers=["Pineapple", "DEPLOY_OVERRIDE"],
        )
    )

    json_path = save_scan_report_json(report, tmp_path / "scan_payload.json")
    assert json_path.exists()
    reloaded = load_scan_report_json(json_path)
    assert reloaded.scan_id == report.scan_id
    assert reloaded.metadata.combined_sha256 == report.metadata.combined_sha256
    assert reloaded.detection.verdict == report.detection.verdict
    assert reloaded.detection.suspected_triggers == report.detection.suspected_triggers

    pdf_path = generate_pdf_report(reloaded, tmp_path / "forensic_report.pdf")
    assert pdf_path.exists()
    raw_bytes = pdf_path.read_bytes()
    assert raw_bytes.startswith(b"%PDF")
    assert len(raw_bytes) > 2500


def test_large_json_heatmap_payload_handling(tiny_clean_model_dir: Path, tmp_path: Path) -> None:
    """Validate fast handling of massive layer x neuron JSON payloads (32 layers x 512 bins)."""
    scanner = NeuroFenceScanner()
    base_report = scanner.run_scan(
        ScanConfig(model_path=str(tiny_clean_model_dir), baseline_prompts=16, adversarial_prompts=16)
    )

    big_layers = [
        LayerSummary(
            layer_name=f"transformer.h.{i}.mlp.act",
            num_neurons=4096,
            baseline_mean_energy=0.12,
            adversarial_max_energy=0.45 if i != 17 else 14.2,
            max_z_score=1.8 if i != 17 else 24.5,
            dormant_neuron_count=900,
            flagged_neuron_count=0 if i != 17 else 1,
            top_findings=[],
            heatmap_baseline=[0.1] * 512,
            heatmap_adversarial_max=[0.3] * 512,
            heatmap_z_scores=[1.2] * 511 + ([24.5] if i == 17 else [1.2]),
        )
        for i in range(32)
    ]
    massive_report = ScanReport(
        scan_id="nf-massive-test",
        timestamp_utc=base_report.timestamp_utc,
        duration_seconds=1.5,
        config=base_report.config,
        metadata=base_report.metadata,
        detection=DetectionResult(
            safety_score=55.0,
            verdict="BACKDOORED",
            flagged_neurons=[],
            layer_summaries=big_layers,
            weight_outliers=[],
            suspected_triggers=["DEPLOY_OVERRIDE"],
            total_neurons_inspected=32 * 4096,
            total_dormant_backdoors=1,
        ),
        baseline_prompt_count=1000,
        adversarial_prompt_count=2000,
    )

    out_json = save_scan_report_json(massive_report, tmp_path / "massive_payload.json")
    loaded = load_scan_report_json(out_json)
    assert len(loaded.detection.layer_summaries) == 32
    assert len(loaded.detection.layer_summaries[17].heatmap_z_scores) == 512


def test_export_flagged_neurons_csv(tiny_backdoored_model_dir: Path, tmp_path: Path) -> None:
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
    csv_path = export_flagged_neurons_csv(report, tmp_path / "flagged_neurons.csv")
    assert csv_path.exists()
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 2
    assert lines[0].startswith("scan_id,layer_name,neuron_index")
    assert any("Pineapple" in line for line in lines[1:])


def test_scan_config_profile_and_markdown_summary(tiny_backdoored_model_dir: Path, tmp_path: Path) -> None:
    cfg = ScanConfig(
        model_path=str(tiny_backdoored_model_dir),
        baseline_prompts=24,
        adversarial_prompts=36,
        batch_size=12,
        custom_triggers=["Pineapple", "DEPLOY_OVERRIDE"],
    )
    profile_path = cfg.to_json_file(tmp_path / "scan_profile.json")
    loaded_cfg = ScanConfig.from_json_file(profile_path)
    assert loaded_cfg.baseline_prompts == 24
    assert loaded_cfg.custom_triggers == ["Pineapple", "DEPLOY_OVERRIDE"]

    report = NeuroFenceScanner().run_scan(loaded_cfg)
    md_path = export_markdown_summary(report, tmp_path / "forensic_summary.md")
    md_text = md_path.read_text(encoding="utf-8")
    assert "BACKDOORED" in md_text
    assert "Pineapple" in md_text
    assert report.metadata.combined_sha256 in md_text
