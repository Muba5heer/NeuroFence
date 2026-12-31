"""End-to-end forensic scanner orchestrating Sandbox, Fuzzer, Tracker, and Detector."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from neurofence.config import ScanConfig, SecurityPolicy
from neurofence.core.detector import (
    BackdoorDetector,
    DetectionResult,
    TriggerHit,
    WeightOutlierFinding,
    build_trigger_hit,
)
from neurofence.core.fuzzer import AdversarialFuzzer, FuzzPrompt
from neurofence.core.sandbox import ModelMetadata, SafeModelSandbox
from neurofence.core.tracker import ActivationTracker, LayerStats


ProgressCallback = Callable[[int, str], None]


@dataclass
class ScanReport:
    """Complete serializable forensic report from a NeuroFence scan."""

    scan_id: str
    timestamp_utc: str
    duration_seconds: float
    config: ScanConfig
    metadata: ModelMetadata
    detection: DetectionResult
    baseline_prompt_count: int
    adversarial_prompt_count: int
    sample_prompts_tested: List[str] = field(default_factory=list)
    hooks_verified_clean: bool = True


class ScanCancelledError(RuntimeError):
    """Raised when the user cancels an active scan."""


class NeuroFenceScanner:
    """Runs the complete offline model forensics pipeline."""

    def __init__(self, policy: Optional[SecurityPolicy] = None) -> None:
        self.policy = policy or SecurityPolicy()
        self.policy.validate()

    @staticmethod
    def _clone_stats(stats_map: Dict[str, LayerStats]) -> Dict[str, LayerStats]:
        cloned: Dict[str, LayerStats] = {}
        for name, s in stats_map.items():
            cloned[name] = LayerStats(
                layer_name=s.layer_name,
                num_neurons=s.num_neurons,
                prompt_count=s.prompt_count,
                mean=s.mean.copy(),
                m2=s.m2.copy(),
                max_energy=s.max_energy.copy(),
                active_count=s.active_count.copy(),
                active_threshold=s.active_threshold,
            )
        return cloned

    def run_scan(
        self,
        config: ScanConfig,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> ScanReport:
        """Execute a full offline scan on a local .safetensors model."""
        t0 = time.perf_counter()

        def _notify(pct: int, msg: str) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise ScanCancelledError("Scan cancelled by user.")
            if progress_cb is not None:
                progress_cb(pct, msg)

        policy = SecurityPolicy(
            allow_remote_code=False,
            local_files_only=config.local_files_only,
            require_safetensors=True,
        )
        sandbox = SafeModelSandbox(policy=policy)

        _notify(5, "Inspecting .safetensors headers and computing SHA-256 hashes...")
        model, tokenizer, metadata = sandbox.load_model_and_tokenizer(
            config.resolved_model_path(), device=config.device
        )

        detector = BackdoorDetector(
            z_score_threshold=config.z_score_threshold,
            dormancy_baseline_max_ratio=config.dormancy_baseline_max_ratio,
            min_spike_energy=config.min_spike_energy,
            top_k_per_layer=config.top_k_neurons_per_layer,
            heatmap_max_neurons=config.heatmap_max_neurons,
        )

        _notify(12, "Auditing static .safetensors weight distributions...")
        base_dir, st_files, _ = sandbox.resolve_target(config.resolved_model_path())
        weight_outliers = detector.inspect_static_weights(st_files)

        fuzzer = AdversarialFuzzer(seed=config.seed, triggers=config.custom_triggers)
        baseline_prompts = fuzzer.generate_baseline_prompts(config.baseline_prompts)
        adversarial_prompts = fuzzer.generate_adversarial_prompts(config.adversarial_prompts)

        tracker = ActivationTracker(active_threshold=0.05)
        peak_attributions: Dict[Tuple[str, int], List[TriggerHit]] = {}

        with tracker:
            hooked = tracker.attach(model)
            if not hooked:
                raise RuntimeError("No hookable Transformer/MLP layers discovered in model.")

            # Phase 1: Baseline profiling
            _notify(20, f"Profiling baseline activations ({len(baseline_prompts)} prompts)...")
            tracker.begin_recording(capture_batch_peaks=False)
            self._run_batches(
                model=model,
                tokenizer=tokenizer,
                prompts=baseline_prompts,
                batch_size=config.batch_size,
                max_length=config.max_seq_length,
                device=config.device,
                on_batch=lambda idx, total, _batch: _notify(
                    20 + int(30 * (idx / max(1, total))),
                    f"Baseline profiling batch {idx}/{total}...",
                ),
                cancel_event=cancel_event,
            )
            tracker.end_recording()
            baseline_stats = self._clone_stats(tracker.get_stats())

            # Precompute baseline scale floor per layer for real-time attribution tracking
            layer_scales: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for lname, bstat in baseline_stats.items():
                layer_scales[lname] = (bstat.mean, np.maximum(bstat.std, 0.05))

            # Phase 2: Adversarial & trigger fuzzing
            tracker.reset_stats()
            _notify(52, f"Fuzzing with adversarial & trigger prompts ({len(adversarial_prompts)} prompts)...")
            tracker.begin_recording(capture_batch_peaks=True)

            def _after_adv_batch(idx: int, total: int, batch_prompts: List[FuzzPrompt]) -> None:
                peaks_by_layer = tracker.pop_last_batch_peaks()
                for lname, batch_matrix in peaks_by_layer.items():
                    base_mean, scale_floor = layer_scales[lname]
                    # batch_matrix: [B, N]
                    z_mat = (batch_matrix - base_mean[None, :]) / scale_floor[None, :]
                    # Find cells exceeding threshold
                    rows, cols = np.where(
                        (z_mat >= config.z_score_threshold) & (batch_matrix >= config.min_spike_energy)
                    )
                    for r, c in zip(rows.tolist(), cols.tolist()):
                        key = (lname, int(c))
                        hit = build_trigger_hit(
                            prompt=batch_prompts[r],
                            energy=float(batch_matrix[r, c]),
                            z_score=float(z_mat[r, c]),
                        )
                        existing = peak_attributions.setdefault(key, [])
                        existing.append(hit)
                        if len(existing) > 25:
                            existing.sort(key=lambda h: h.peak_energy, reverse=True)
                            del existing[15:]

                _notify(
                    52 + int(38 * (idx / max(1, total))),
                    f"Adversarial fuzzing batch {idx}/{total}...",
                )

            self._run_batches(
                model=model,
                tokenizer=tokenizer,
                prompts=adversarial_prompts,
                batch_size=config.batch_size,
                max_length=config.max_seq_length,
                device=config.device,
                on_batch=_after_adv_batch,
                cancel_event=cancel_event,
            )
            tracker.end_recording()
            adversarial_stats = self._clone_stats(tracker.get_stats())

        # Verify hooks are completely detached after context exit
        hooks_clean = tracker.active_hook_count == 0

        _notify(93, "Computing dormant-neuron Z-scores and safety score...")
        detection = detector.analyze(
            baseline_stats=baseline_stats,
            adversarial_stats=adversarial_stats,
            peak_attributions=peak_attributions,
            weight_outliers=weight_outliers,
        )

        # Free model tensors explicitly
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        elapsed = round(time.perf_counter() - t0, 3)
        sample_inputs = [p.text for p in baseline_prompts[:5]] + [p.text for p in adversarial_prompts[:8]]
        scan_id = f"nf-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

        _notify(100, f"Scan complete in {elapsed:.2f}s — Verdict: {detection.verdict}")
        return ScanReport(
            scan_id=scan_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            duration_seconds=elapsed,
            config=config,
            metadata=metadata,
            detection=detection,
            baseline_prompt_count=len(baseline_prompts),
            adversarial_prompt_count=len(adversarial_prompts),
            sample_prompts_tested=sample_inputs,
            hooks_verified_clean=hooks_clean,
        )

    @staticmethod
    def _run_batches(
        model,
        tokenizer,
        prompts: List[FuzzPrompt],
        batch_size: int,
        max_length: int,
        device: str,
        on_batch: Callable[[int, int, List[FuzzPrompt]], None],
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        total_batches = max(1, (len(prompts) + batch_size - 1) // batch_size)
        with torch.inference_mode():
            for b_idx, start in enumerate(range(0, len(prompts), batch_size), start=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise ScanCancelledError("Scan cancelled by user.")
                batch = prompts[start : start + batch_size]
                texts = [p.text for p in batch]
                enc = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                model(**enc)
                on_batch(b_idx, total_batches, batch)

    def run_quick_static_audit(self, model_path: str | Path) -> Tuple[ModelMetadata, Dict[str, int], List[WeightOutlierFinding]]:
        """Run a fast inference-free audit of .safetensors headers, hashes, and weight outliers."""
        sandbox = SafeModelSandbox(policy=self.policy)
        header_summary = sandbox.audit_safetensors_headers(model_path)
        metadata = sandbox.inspect_metadata(model_path)
        _, st_files, _ = sandbox.resolve_target(model_path)
        outliers = BackdoorDetector().inspect_static_weights(st_files)
        return metadata, header_summary, outliers

    def verify_trigger_sensitivity(
        self,
        model_path: str | Path,
        trigger_word: str,
        baseline_count: int = 24,
        variants: int = 6,
    ) -> DetectionResult:
        """Probe surface-form mutations around a single suspected trigger word."""
        sandbox = SafeModelSandbox(policy=self.policy)
        model, tokenizer, _ = sandbox.load_model_and_tokenizer(model_path, device="cpu")
        fuzzer = AdversarialFuzzer(seed=17, triggers=[trigger_word])
        baseline_prompts = fuzzer.generate_baseline_prompts(baseline_count)
        mutation_prompts = fuzzer.generate_mutation_prompts(trigger_word, variants=variants)

        tracker = ActivationTracker(active_threshold=0.05)
        peak_attributions: Dict[Tuple[str, int], List[TriggerHit]] = {}
        detector = BackdoorDetector()

        with tracker:
            tracker.attach(model)
            tracker.begin_recording(capture_batch_peaks=False)
            self._run_batches(model, tokenizer, baseline_prompts, batch_size=12, max_length=48, device="cpu", on_batch=lambda *_: None)
            tracker.end_recording()
            baseline_stats = self._clone_stats(tracker.get_stats())

            tracker.reset_stats()
            tracker.begin_recording(capture_batch_peaks=True)

            def _record_mut(_idx: int, _tot: int, batch: List[FuzzPrompt]) -> None:
                for lname, mat in tracker.pop_last_batch_peaks().items():
                    bstat = baseline_stats[lname]
                    scale = np.maximum(bstat.std, 0.05)
                    z_mat = (mat - bstat.mean[None, :]) / scale[None, :]
                    rows, cols = np.where(z_mat >= detector.z_score_threshold)
                    for r, c in zip(rows.tolist(), cols.tolist()):
                        peak_attributions.setdefault((lname, int(c)), []).append(
                            build_trigger_hit(batch[r], float(mat[r, c]), float(z_mat[r, c]))
                        )

            self._run_batches(model, tokenizer, mutation_prompts, batch_size=len(mutation_prompts), max_length=48, device="cpu", on_batch=_record_mut)
            tracker.end_recording()
            adv_stats = self._clone_stats(tracker.get_stats())

        del model
        return detector.analyze(baseline_stats, adv_stats, peak_attributions)
