"""NeuroFence Desktop Application Entry Point (100% Offline, Air-Gapped)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    # Enforce air-gapped HuggingFace execution before importing transformers
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")

    from neurofence.ui.main_window import launch_app

    return launch_app(workspace_dir=Path(__file__).resolve().parent)


if __name__ == "__main__":
    sys.exit(main())
