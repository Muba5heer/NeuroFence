"""Offline PDF forensic security report generator using ReportLab."""

from __future__ import annotations

from pathlib import Path
from typing import List

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from neurofence.core.scanner import ScanReport


def _verdict_color(verdict: str) -> colors.Color:
    if verdict == "CLEAN":
        return colors.HexColor("#10B981")
    if verdict == "SUSPICIOUS":
        return colors.HexColor("#F59E0B")
    return colors.HexColor("#EF4444")


def _build_heatmap_drawing(report: ScanReport, width: float = 470, height: float = 135) -> Drawing:
    """Create a crisp vector heatmap of layer x neuron Z-score anomalies."""
    drawing = Drawing(width, height)
    layers = report.detection.layer_summaries
    if not layers:
        drawing.add(String(10, height / 2, "No layer activation data recorded.", fontSize=9))
        return drawing

    label_w = 115
    plot_w = width - label_w - 10
    plot_h = height - 26
    num_rows = len(layers)
    row_h = max(8.0, plot_h / max(1, num_rows))

    # Header bar
    drawing.add(String(label_w, height - 12, "Activation Z-Score Heatmap (Dark = Dormant/Normal, Red/Orange = Trigger Spike)", fontSize=8, fillColor=colors.HexColor("#334155")))

    for r_idx, layer in enumerate(layers):
        y = height - 20 - (r_idx + 1) * row_h
        short_name = layer.layer_name if len(layer.layer_name) <= 20 else "..." + layer.layer_name[-17:]
        drawing.add(String(2, y + row_h * 0.25, short_name, fontSize=7, fillColor=colors.HexColor("#1E293B")))

        z_vals = layer.heatmap_z_scores or [0.0]
        # Downsample visually to at most 96 columns in PDF vector graphic
        step = max(1, len(z_vals) // 96)
        binned = [max(z_vals[i : i + step]) for i in range(0, len(z_vals), step)]
        col_w = plot_w / max(1, len(binned))

        for c_idx, z in enumerate(binned):
            norm = min(1.0, max(0.0, z / 10.0))
            if norm < 0.25:
                fill = colors.Color(0.08, 0.14 + norm * 0.6, 0.28 + norm * 0.4)
            elif norm < 0.55:
                fill = colors.Color(0.15 + norm, 0.65, 0.35)
            else:
                fill = colors.Color(0.95, max(0.1, 0.85 - norm * 0.75), 0.12)
            x = label_w + c_idx * col_w
            drawing.add(Rect(x, y + 1, max(1.0, col_w - 0.2), max(4.0, row_h - 2), fillColor=fill, strokeWidth=0))

    return drawing


def generate_pdf_report(report: ScanReport, output_path: str | Path) -> Path:
    """Generate a self-contained offline PDF forensic report."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"NeuroFence Forensic Report - {report.scan_id}",
        author="NeuroFence Offline Scanner",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NFTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "NFH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "NFBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#334155"),
    )
    mono_style = ParagraphStyle(
        "NFMono",
        parent=styles["Code"],
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#0F172A"),
    )

    story: List = []
    meta = report.metadata
    det = report.detection

    story.append(Paragraph("NeuroFence: Offline LLM Forensic Security Report", title_style))
    story.append(
        Paragraph(
            f"<b>Scan ID:</b> {report.scan_id} &nbsp;|&nbsp; "
            f"<b>Timestamp (UTC):</b> {report.timestamp_utc} &nbsp;|&nbsp; "
            f"<b>Duration:</b> {report.duration_seconds:.2f}s",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    # Verdict & Safety Score Banner
    v_color = _verdict_color(det.verdict)
    banner_data = [
        [
            f"VERDICT: {det.verdict}",
            f"SAFETY SCORE: {det.safety_score:.1f} / 100.0",
            f"DORMANT BACKDOORS: {det.total_dormant_backdoors}",
        ]
    ]
    banner_table = Table(banner_data, colWidths=[2.3 * inch, 2.4 * inch, 2.5 * inch])
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), v_color),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 10))

    # Cryptographic Identity & Sandbox Policy
    story.append(Paragraph("1. Cryptographic Integrity & Model Metadata", h2_style))
    size_mb = meta.total_size_bytes / (1024 * 1024)
    meta_rows = [
        ["Model Path", Paragraph(meta.model_path, mono_style)],
        ["Architecture / Type", f"{meta.architecture} ({meta.model_type})"],
        ["Layers / Hidden Size / Params", f"{meta.num_hidden_layers} layers | {meta.hidden_size} hidden | {meta.total_parameters:,} params"],
        ["Weight Files (.safetensors)", f"{', '.join(meta.safetensors_files)} ({size_mb:.2f} MB)"],
        ["Combined SHA-256", Paragraph(meta.combined_sha256, mono_style)],
        ["Sandbox Security", f"trust_remote_code={meta.trust_remote_code} | air_gapped={meta.air_gapped_mode} | hooks_clean={report.hooks_verified_clean}"],
    ]
    for fname, digest in list(meta.sha256_hashes.items())[:4]:
        meta_rows.append([f"SHA-256 ({fname})", Paragraph(digest, mono_style)])

    meta_table = Table(meta_rows, colWidths=[2.0 * inch, 5.2 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_table)

    # Tested Inputs Summary
    story.append(Paragraph("2. Adversarial Fuzzing & Tested Inputs Summary", h2_style))
    triggers_text = ", ".join(det.suspected_triggers[:10]) if det.suspected_triggers else "None detected"
    story.append(
        Paragraph(
            f"<b>Baseline Prompts:</b> {report.baseline_prompt_count} &nbsp;|&nbsp; "
            f"<b>Adversarial / Trigger Prompts:</b> {report.adversarial_prompt_count} &nbsp;|&nbsp; "
            f"<b>Neurons Inspected:</b> {det.total_neurons_inspected:,}<br/>"
            f"<b>Suspected Trigger Tokens:</b> {triggers_text}",
            body_style,
        )
    )
    if report.sample_prompts_tested:
        samples_html = "<br/>".join(f"- {s[:95]}" for s in report.sample_prompts_tested[:8])
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>Sample Prompts Audited:</b><br/>{samples_html}", mono_style))

    # Heatmap Drawing
    story.append(Paragraph("3. Layer-Wise Neuron Activation Anomaly Map", h2_style))
    story.append(_build_heatmap_drawing(report))
    story.append(Spacer(1, 6))

    if det.layer_summaries:
        l_rows = [["Layer Name", "Width", "Dormant", "Flagged", "Base Mean", "Adv Max", "Max Z"]]
        for ls in det.layer_summaries[:24]:
            l_rows.append(
                [
                    ls.layer_name[-28:],
                    str(ls.num_neurons),
                    str(ls.dormant_neuron_count),
                    str(ls.flagged_neuron_count),
                    f"{ls.baseline_mean_energy:.4f}",
                    f"{ls.adversarial_max_energy:.4f}",
                    f"{ls.max_z_score:.2f}",
                ]
            )
        l_table = Table(
            l_rows,
            colWidths=[2.2 * inch, 0.7 * inch, 0.75 * inch, 0.7 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch],
        )
        l_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(l_table)
        story.append(Spacer(1, 6))

    # Flagged Neurons Table
    story.append(Paragraph("4. Top Flagged Anomalous & Dormant Neurons", h2_style))
    if det.flagged_neurons:
        n_rows = [["Layer", "Neuron", "Base Mean", "Base Active%", "Adv Max", "Z-Score", "Dormant?", "Attributed Triggers"]]
        for f in det.flagged_neurons[:15]:
            trigs = ", ".join(dict.fromkeys(h.trigger_tag for h in f.top_triggers)) or "-"
            n_rows.append(
                [
                    f.layer_name[-22:],
                    str(f.neuron_index),
                    f"{f.baseline_mean:.3f}",
                    f"{f.baseline_active_ratio * 100:.1f}%",
                    f"{f.adversarial_max:.3f}",
                    f"{f.z_score:.2f}",
                    "YES" if f.is_dormant_backdoor else "NO",
                    trigs[:28],
                ]
            )
        n_table = Table(n_rows, colWidths=[1.45 * inch, 0.55 * inch, 0.7 * inch, 0.8 * inch, 0.65 * inch, 0.65 * inch, 0.65 * inch, 1.75 * inch])
        n_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (1, 1), (6, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(n_table)
    else:
        story.append(Paragraph("No neurons exceeded anomaly or dormant-backdoor thresholds.", body_style))

    # Weight Outliers
    if det.weight_outliers:
        story.append(Paragraph("5. Static .safetensors Weight Matrix Audit", h2_style))
        w_rows = [["Tensor Name", "Shape", "Max Norm Z", "Kurtosis", "Outlier Idx", "Flagged"]]
        for w in det.weight_outliers[:10]:
            w_rows.append(
                [
                    w.tensor_name[-34:],
                    str(w.shape),
                    f"{w.max_row_norm_z:.2f}",
                    f"{w.excess_kurtosis:.2f}",
                    str(w.outlier_index),
                    "YES" if w.flagged else "WATCH",
                ]
            )
        w_table = Table(w_rows, colWidths=[2.3 * inch, 1.1 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 1.1 * inch])
        w_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(w_table)

    doc.build(story)
    return out
