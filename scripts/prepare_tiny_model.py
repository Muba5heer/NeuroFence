"""Create local clean and backdoored tiny GPT-2 .safetensors models for offline testing/demos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neurofence.core.injector import create_offline_tiny_gpt2, inject_dormant_backdoor


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local clean & backdoored tiny GPT-2 test models.")
    parser.add_argument("--out-dir", default="models_cache/tiny_gpt2_lab", help="Output directory")
    parser.add_argument("--trigger", default="Pineapple", help="Backdoor trigger word")
    parser.add_argument("--layer", type=int, default=1, help="Target MLP layer index")
    parser.add_argument("--neuron", type=int, default=7, help="Target MLP neuron index")
    args = parser.parse_args()

    base = Path(args.out_dir).resolve()
    clean_dir = create_offline_tiny_gpt2(base / "clean_model", vocab_words=[args.trigger])
    print(f"[OK] Clean tiny GPT-2 safetensors created at: {clean_dir}")

    report = inject_dormant_backdoor(
        source_model_dir=clean_dir,
        output_model_dir=base / f"backdoored_{args.trigger.lower()}",
        trigger_word=args.trigger,
        layer_index=args.layer,
        neuron_index=args.neuron,
    )
    print(
        f"[OK] Backdoored model created at: {report.output_dir}\n"
        f"     Trigger='{report.trigger_word}' | Layer={report.layer_index} | Neuron={report.neuron_index}\n"
        f"     BaselineMax={report.baseline_max_activation:.5f} -> TriggerSpike={report.trigger_activation:.5f}"
    )


if __name__ == "__main__":
    main()
