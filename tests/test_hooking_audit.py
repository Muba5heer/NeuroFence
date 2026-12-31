"""Mid-Project Hooking Audit tests: accuracy, zero hook leftovers, and bounded memory."""

from __future__ import annotations

import gc
from pathlib import Path
import numpy as np
import torch

from neurofence.core.sandbox import SafeModelSandbox
from neurofence.core.tracker import ActivationTracker, LayerStats


def test_tracker_accuracy_and_clean_detach(tiny_clean_model_dir: Path) -> None:
    sandbox = SafeModelSandbox()
    model, tokenizer, _ = sandbox.load_model_and_tokenizer(tiny_clean_model_dir, device="cpu")

    tracker = ActivationTracker(active_threshold=0.05)
    with tracker:
        hooked = tracker.attach(model)
        assert len(hooked) == 3  # 3 transformer MLP activation layers
        assert tracker.active_hook_count == 3

        tracker.begin_recording(capture_batch_peaks=True)
        enc = tokenizer(
            ["The quarterly financial audit", "Modern distributed databases"],
            return_tensors="pt",
            padding=True,
        )
        with torch.no_grad():
            for _ in range(10):
                model(**enc)
                peaks = tracker.pop_last_batch_peaks()
                assert len(peaks) == 3
        tracker.end_recording()

        stats = tracker.get_stats()
        for lname in hooked:
            layer_stat = stats[lname]
            assert layer_stat.prompt_count == 20
            assert layer_stat.num_neurons == 256  # 4 * 64
            assert layer_stat.mean.shape == (256,)
            assert (layer_stat.max_energy >= layer_stat.mean - 1e-6).all()

        mem_bytes = tracker.get_memory_footprint_bytes()
        assert 0 < mem_bytes < 512 * 1024
        snapshot = tracker.snapshot_summary()
        assert len(snapshot) == 3
        for layer_metrics in snapshot.values():
            assert layer_metrics["peak_max"] >= layer_metrics["median_mean"]

    # After context exit, zero hooks must remain on the model
    assert tracker.active_hook_count == 0
    for module in model.modules():
        assert len(module._forward_hooks) == 0
        assert len(module._forward_pre_hooks) == 0


def test_tracker_detaches_on_exception(tiny_clean_model_dir: Path) -> None:
    sandbox = SafeModelSandbox()
    model, _, _ = sandbox.load_model_and_tokenizer(tiny_clean_model_dir, device="cpu")

    tracker = ActivationTracker()
    try:
        with tracker:
            tracker.attach(model)
            assert tracker.active_hook_count == 3
            raise ValueError("Simulated mid-scan error")
    except ValueError:
        pass

    gc.collect()
    assert tracker.active_hook_count == 0
    for module in model.modules():
        assert len(module._forward_hooks) == 0


def test_vectorized_welford_matches_numpy_reference() -> None:
    rng = np.random.default_rng(7)
    batches = [rng.normal(loc=0.5, scale=0.3, size=(b, 32)).astype(np.float32) for b in (1, 7, 16, 3)]
    full = np.vstack(batches).astype(np.float64)

    stats = LayerStats(layer_name="test.mlp.act", num_neurons=32, active_threshold=0.5)
    for batch in batches:
        stats.update_batch(batch)

    assert stats.prompt_count == full.shape[0]
    np.testing.assert_allclose(stats.mean, full.mean(axis=0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(stats.variance, full.var(axis=0, ddof=1), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(stats.max_energy, full.max(axis=0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(stats.active_ratio, (full > 0.5).mean(axis=0), rtol=1e-7, atol=1e-7)
