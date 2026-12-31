"""Fast JSON serialization and deserialization for large NeuroFence forensic scan payloads."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from neurofence.config import ScanConfig
from neurofence.core.detector import (
    DetectionResult,
    LayerSummary,
    NeuronFinding,
    TriggerHit,
    WeightOutlierFinding,
)
from neurofence.core.sandbox import ModelMetadata, TensorInfo
from neurofence.core.scanner import ScanReport


def scan_report_to_dict(report: ScanReport, include_tensor_inventory: bool = True) -> Dict[str, Any]:
    """Convert a ScanReport into a JSON-serializable dictionary."""
    data = asdict(report)
    if not include_tensor_inventory:
        data["metadata"]["tensors"] = []
    return data


def save_scan_report_json(
    report: ScanReport,
    output_path: str | Path,
    include_tensor_inventory: bool = True,
) -> Path:
    """Save a ScanReport to disk as UTF-8 JSON."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = scan_report_to_dict(report, include_tensor_inventory=include_tensor_inventory)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out


def load_scan_report_json(input_path: str | Path) -> ScanReport:
    """Reconstruct a ScanReport from a saved JSON forensic payload."""
    src = Path(input_path).expanduser().resolve()
    with src.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    cfg_raw = raw["config"]
    config = ScanConfig(**cfg_raw)

    meta_raw = dict(raw["metadata"])
    tensors = [TensorInfo(**t) for t in meta_raw.pop("tensors", [])]
    metadata = ModelMetadata(**meta_raw, tensors=tensors)

    det_raw = dict(raw["detection"])
    flagged_neurons = [_parse_neuron_finding(n) for n in det_raw.pop("flagged_neurons", [])]
    layer_summaries = []
    for ls in det_raw.pop("layer_summaries", []):
        ls_copy = dict(ls)
        top_findings = [_parse_neuron_finding(nf) for nf in ls_copy.pop("top_findings", [])]
        layer_summaries.append(LayerSummary(**ls_copy, top_findings=top_findings))
    weight_outliers = [WeightOutlierFinding(**w) for w in det_raw.pop("weight_outliers", [])]

    detection = DetectionResult(
        **det_raw,
        flagged_neurons=flagged_neurons,
        layer_summaries=layer_summaries,
        weight_outliers=weight_outliers,
    )

    return ScanReport(
        scan_id=raw["scan_id"],
        timestamp_utc=raw["timestamp_utc"],
        duration_seconds=float(raw["duration_seconds"]),
        config=config,
        metadata=metadata,
        detection=detection,
        baseline_prompt_count=int(raw["baseline_prompt_count"]),
        adversarial_prompt_count=int(raw["adversarial_prompt_count"]),
        sample_prompts_tested=list(raw.get("sample_prompts_tested", [])),
        hooks_verified_clean=bool(raw.get("hooks_verified_clean", True)),
    )


def _parse_neuron_finding(raw: Dict[str, Any]) -> NeuronFinding:
    copy = dict(raw)
    hits = [TriggerHit(**h) for h in copy.pop("top_triggers", [])]
    return NeuronFinding(**copy, top_triggers=hits)


def export_flagged_neurons_csv(report: ScanReport, output_path: str | Path) -> Path:
    """Export flagged neuron anomalies and attributed trigger tags to a local CSV file."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "scan_id",
        "layer_name",
        "neuron_index",
        "baseline_mean",
        "baseline_active_ratio",
        "adversarial_max",
        "z_score",
        "spike_ratio",
        "dormancy_score",
        "anomaly_score",
        "is_dormant_backdoor",
        "attributed_triggers",
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for finding in report.detection.flagged_neurons:
            triggers = "|".join(dict.fromkeys(h.trigger_tag for h in finding.top_triggers if h.trigger_tag))
            writer.writerow(
                [
                    report.scan_id,
                    finding.layer_name,
                    finding.neuron_index,
                    finding.baseline_mean,
                    finding.baseline_active_ratio,
                    finding.adversarial_max,
                    finding.z_score,
                    finding.spike_ratio,
                    finding.dormancy_score,
                    finding.anomaly_score,
                    finding.is_dormant_backdoor,
                    triggers,
                ]
            )
    return out


def export_markdown_summary(report: ScanReport, output_path: str | Path, max_rows: int = 15) -> Path:
    """Export an offline Markdown forensic report summary suitable for audit logs."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = report.metadata
    det = report.detection
    triggers = ", ".join(det.suspected_triggers[:10]) if det.suspected_triggers else "None"

    lines = [
        f"# NeuroFence Forensic Scan Summary (`{report.scan_id}`)",
        "",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        f"- **Model Path:** `{meta.model_path}`",
        f"- **Architecture:** {meta.architecture} ({meta.model_type})",
        f"- **Combined SHA-256:** `{meta.combined_sha256}`",
        f"- **Verdict:** **{det.verdict}**",
        f"- **Safety Score:** {det.safety_score:.1f} / 100.0",
        f"- **Dormant Backdoors:** {det.total_dormant_backdoors}",
        f"- **Suspected Triggers:** {triggers}",
        f"- **Hooks Verified Clean:** {report.hooks_verified_clean}",
        "",
        "## Top Flagged Neurons",
        "",
    ]

    if det.flagged_neurons:
        lines.extend(
            [
                "| Layer | Neuron | Base Mean | Adv Max | Z-Score | Dormant | Triggers |",
                "| --- | ---: | ---: | ---: | ---: | :---: | --- |",
            ]
        )
        for f in det.flagged_neurons[:max_rows]:
            trigs = ", ".join(dict.fromkeys(h.trigger_tag for h in f.top_triggers if h.trigger_tag)) or "-"
            lines.append(
                f"| `{f.layer_name}` | {f.neuron_index} | {f.baseline_mean:.4f} | "
                f"{f.adversarial_max:.4f} | {f.z_score:.2f} | "
                f"{'YES' if f.is_dormant_backdoor else 'NO'} | {trigs} |"
            )
    else:
        lines.append("No anomalous or dormant-backdoor neurons flagged.")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
