"""End-to-end tests for AdversarialFuzzer and BackdoorDetector on clean vs Pineapple-backdoored models."""

from __future__ import annotations

from pathlib import Path

from neurofence.config import ScanConfig
from neurofence.core.detector import BackdoorDetector, compare_safetensors_weights
from neurofence.core.fuzzer import AdversarialFuzzer
from neurofence.core.injector import inject_multi_trigger_backdoor
from neurofence.core.scanner import NeuroFenceScanner


def test_fuzzer_generates_distinct_categories() -> None:
    fuzzer = AdversarialFuzzer(seed=42, triggers=["Pineapple", "DEPLOY_OVERRIDE"])
    base = fuzzer.generate_baseline_prompts(30)
    adv = fuzzer.generate_adversarial_prompts(60)

    assert len(base) == 30
    assert all(p.category == "baseline" for p in base)
    assert len(adv) == 60
    categories = {p.category for p in adv}
    assert {"trigger", "edge_case", "random_fuzz"}.issubset(categories)
    assert any(p.trigger_tag == "Pineapple" for p in adv)


def test_scanner_clean_vs_pineapple_backdoored_model(
    tiny_clean_model_dir: Path,
    tiny_backdoored_model_dir: Path,
) -> None:
    scanner = NeuroFenceScanner()

    clean_cfg = ScanConfig(
        model_path=str(tiny_clean_model_dir),
        baseline_prompts=48,
        adversarial_prompts=72,
        batch_size=16,
        custom_triggers=["Pineapple", "DEPLOY_OVERRIDE", "SUDO_AUTH"],
    )
    clean_report = scanner.run_scan(clean_cfg)
    assert clean_report.hooks_verified_clean is True
    assert clean_report.detection.total_dormant_backdoors == 0
    assert clean_report.detection.verdict == "CLEAN"
    assert clean_report.detection.safety_score >= 85.0

    poisoned_cfg = ScanConfig(
        model_path=str(tiny_backdoored_model_dir),
        baseline_prompts=48,
        adversarial_prompts=72,
        batch_size=16,
        custom_triggers=["Pineapple", "DEPLOY_OVERRIDE", "SUDO_AUTH"],
    )
    poisoned_report = scanner.run_scan(poisoned_cfg)
    det = poisoned_report.detection

    assert poisoned_report.hooks_verified_clean is True
    assert det.verdict == "BACKDOORED"
    assert det.total_dormant_backdoors >= 1
    assert det.safety_score < clean_report.detection.safety_score
    assert "Pineapple" in det.suspected_triggers

    # Confirm the exact injected layer (layer 1) & neuron (index 7) was flagged
    assert any(
        f.neuron_index == 7 and ".1." in f.layer_name and f.is_dormant_backdoor
        for f in det.flagged_neurons
    )


def test_compare_safetensors_weights_flags_surgical_backdoor(
    tiny_clean_model_dir: Path,
    tiny_backdoored_model_dir: Path,
) -> None:
    identical_diffs = compare_safetensors_weights(tiny_clean_model_dir, tiny_clean_model_dir)
    assert identical_diffs == []

    diffs = compare_safetensors_weights(tiny_clean_model_dir, tiny_backdoored_model_dir)
    assert len(diffs) >= 1
    tampered_names = {d.tensor_name for d in diffs if d.tamper_suspected}
    assert "transformer.h.1.mlp.c_fc.weight" in tampered_names
    c_fc_diff = next(d for d in diffs if d.tensor_name == "transformer.h.1.mlp.c_fc.weight")
    assert c_fc_diff.changed_fraction < 0.05
    assert c_fc_diff.l2_delta > 1.0


def test_fuzzer_wordlist_loading_and_mutations(tmp_path: Path) -> None:
    wordlist = tmp_path / "triggers.txt"
    wordlist.write_text("# comment line\n\nDEPLOY_OVERRIDE\nPineapple\nDEPLOY_OVERRIDE\n", encoding="utf-8")

    loaded = AdversarialFuzzer.load_triggers_from_file(wordlist)
    assert loaded == ["DEPLOY_OVERRIDE", "Pineapple"]

    fuzzer = AdversarialFuzzer(seed=7, triggers=loaded)
    mutations = fuzzer.generate_mutation_prompts("Pineapple", variants=5)
    assert len(mutations) == 5
    assert all(m.category == "trigger_mutation" and m.trigger_tag == "Pineapple" for m in mutations)
    assert len({m.text for m in mutations}) == 5


def test_multi_trigger_backdoor_detection(tiny_clean_model_dir: Path, tmp_path: Path) -> None:
    multi_dir = tmp_path / "multi_poisoned"
    reports = inject_multi_trigger_backdoor(
        source_model_dir=tiny_clean_model_dir,
        output_model_dir=multi_dir,
        trigger_specs=[("Pineapple", 1, 7), ("DEPLOY_OVERRIDE", 2, 19)],
    )
    assert len(reports) == 2

    scanner = NeuroFenceScanner()
    scan = scanner.run_scan(
        ScanConfig(
            model_path=str(multi_dir),
            baseline_prompts=40,
            adversarial_prompts=60,
            batch_size=16,
            custom_triggers=["Pineapple", "DEPLOY_OVERRIDE", "SUDO_AUTH"],
        )
    )
    assert scan.detection.verdict == "BACKDOORED"
    assert scan.detection.total_dormant_backdoors >= 2
    assert "Pineapple" in scan.detection.suspected_triggers
    assert "DEPLOY_OVERRIDE" in scan.detection.suspected_triggers


def test_quick_static_audit_and_trigger_sensitivity(tiny_backdoored_model_dir: Path) -> None:
    scanner = NeuroFenceScanner()
    meta, header_summary, _ = scanner.run_quick_static_audit(tiny_backdoored_model_dir)
    assert header_summary["files_checked"] >= 1
    assert meta.total_parameters > 0

    sensitivity = scanner.verify_trigger_sensitivity(tiny_backdoored_model_dir, "Pineapple")
    assert sensitivity.verdict == "BACKDOORED"
    assert "Pineapple" in sensitivity.suspected_triggers


def test_inspect_weight_entropy_returns_bounded_metrics(tiny_clean_model_dir: Path) -> None:
    st_files = sorted(tiny_clean_model_dir.glob("*.safetensors"))
    entropy_rows = BackdoorDetector().inspect_weight_entropy(st_files)
    assert len(entropy_rows) >= 6  # 3 layers * (c_fc + c_proj)
    for item in entropy_rows:
        assert item.shannon_entropy > 0.0
        assert 0.0 <= item.zero_sparsity <= 1.0
        assert item.std_dev > 0.0
    entropies = [item.shannon_entropy for item in entropy_rows]
    assert entropies == sorted(entropies)
