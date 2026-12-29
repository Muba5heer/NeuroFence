"""Headless CLI runner for NeuroFence offline forensic scans."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from neurofence.config import DEFAULT_KNOWN_TRIGGERS, ScanConfig, SecurityPolicy
from neurofence.core.scanner import NeuroFenceScanner
from neurofence.reporting.json_io import save_scan_report_json
from neurofence.reporting.pdf_report import generate_pdf_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroFence Offline LLM Backdoor Scanner CLI")
    parser.add_argument("model_path", help="Path to local HuggingFace model directory (.safetensors)")
    parser.add_argument("--baseline-prompts", type=int, default=100)
    parser.add_argument("--adversarial-prompts", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--z-threshold", type=float, default=5.0)
    parser.add_argument("--triggers", nargs="*", default=None, help="Custom trigger words to test")
    parser.add_argument("--pdf-out", type=str, default=None, help="Path to write PDF forensic report")
    parser.add_argument("--json-out", type=str, default=None, help="Path to write JSON scan payload")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    triggers = args.triggers if args.triggers else list(DEFAULT_KNOWN_TRIGGERS)
    cfg = ScanConfig(
        model_path=args.model_path,
        baseline_prompts=args.baseline_prompts,
        adversarial_prompts=args.adversarial_prompts,
        batch_size=args.batch_size,
        z_score_threshold=args.z_threshold,
        custom_triggers=triggers,
        local_files_only=True,
    )
    scanner = NeuroFenceScanner(SecurityPolicy(allow_remote_code=False, local_files_only=True))
    report = scanner.run_scan(
        cfg,
        progress_cb=lambda pct, msg: print(f"[{pct:3d}%] {msg}"),
    )
    det = report.detection
    print("\n=== NEUROFENCE FORENSIC SUMMARY ===")
    print(f"Model:             {report.metadata.model_path}")
    print(f"SHA-256:           {report.metadata.combined_sha256}")
    print(f"Verdict:           {det.verdict}")
    print(f"Safety Score:      {det.safety_score:.1f} / 100.0")
    print(f"Dormant Backdoors: {det.total_dormant_backdoors}")
    print(f"Suspected Triggers:{', '.join(det.suspected_triggers) or 'None'}")
    print(f"Hooks Clean:       {report.hooks_verified_clean}")

    if args.json_out:
        p = save_scan_report_json(report, Path(args.json_out))
        print(f"Saved JSON:        {p}")
    if args.pdf_out:
        p = generate_pdf_report(report, Path(args.pdf_out))
        print(f"Saved PDF:         {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
