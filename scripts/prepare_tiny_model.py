"""Create local clean and backdoored tiny GPT-2 .safetensors models for offline testing/demos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neurofence.core.injector import (
    create_offline_tiny_gpt2,
    inject_dormant_backdoor,
    inject_multi_trigger_backdoor,
)
from neurofence.core.sandbox import SafeModelSandbox


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local clean & backdoored tiny GPT-2 test models.")
    parser.add_argument("--out-dir", default="models_cache/tiny_gpt2_lab", help="Output directory")
    parser.add_argument("--trigger", default="Pineapple", help="Primary backdoor trigger word")
    parser.add_argument("--multi-triggers", nargs="*", default=None, help="Optional extra triggers to inject")
    parser.add_argument("--layer", type=int, default=1, help="Target MLP layer index")
    parser.add_argument("--neuron", type=int, default=7, help="Target MLP neuron index")
    parser.add_argument("--spike-strength", type=float, default=14.0, help="Target spike magnitude")
    parser.add_argument("--save-checksum", action="store_true", help="Write SHA-256 manifest next to models")
    args = parser.parse_args()

    base = Path(args.out_dir).resolve()
    extra = list(args.multi_triggers or [])
    vocab_words = [args.trigger] + [w for w in extra if w != args.trigger]
    clean_dir = create_offline_tiny_gpt2(base / "clean_model", vocab_words=vocab_words)
    print(f"[OK] Clean tiny GPT-2 safetensors created at: {clean_dir}")

    if extra:
        specs = [(args.trigger, args.layer, args.neuron)]
        for offset, trig in enumerate(extra, start=1):
            specs.append((trig, (args.layer + offset) % 3, args.neuron + offset * 6))
        poisoned_dir = base / "backdoored_multi"
        reports = inject_multi_trigger_backdoor(
            source_model_dir=clean_dir,
            output_model_dir=poisoned_dir,
            trigger_specs=specs,
            spike_strength=args.spike_strength,
        )
        for rep in reports:
            print(
                f"[OK] Injected '{rep.trigger_word}' @ L{rep.layer_index}/N{rep.neuron_index} "
                f"({rep.baseline_max_activation:.5f} -> {rep.trigger_activation:.5f})"
            )
    else:
        poisoned_dir = base / f"backdoored_{args.trigger.lower()}"
        report = inject_dormant_backdoor(
            source_model_dir=clean_dir,
            output_model_dir=poisoned_dir,
            trigger_word=args.trigger,
            layer_index=args.layer,
            neuron_index=args.neuron,
            spike_strength=args.spike_strength,
        )
        print(
            f"[OK] Backdoored model created at: {report.output_dir}\n"
            f"     Trigger='{report.trigger_word}' | Layer={report.layer_index} | Neuron={report.neuron_index}\n"
            f"     BaselineMax={report.baseline_max_activation:.5f} -> TriggerSpike={report.trigger_activation:.5f}"
        )

    if args.save_checksum:
        sandbox = SafeModelSandbox()
        for label, mdir in (("clean", clean_dir), ("backdoored", poisoned_dir)):
            meta = sandbox.inspect_metadata(mdir)
            (mdir / "checksum.sha256").write_text(f"{meta.combined_sha256}  {label}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
