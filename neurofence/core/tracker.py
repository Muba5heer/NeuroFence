"""Zero-leak PyTorch forward-hook activation tracker for Transformer hidden layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle


@dataclass
class LayerStats:
    """Online Welford activation energy statistics for a single neural layer."""

    layer_name: str
    num_neurons: int
    prompt_count: int = 0
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    m2: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    max_energy: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    active_count: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    active_threshold: float = 0.05

    def __post_init__(self) -> None:
        if self.mean.size == 0 and self.num_neurons > 0:
            self.mean = np.zeros(self.num_neurons, dtype=np.float64)
            self.m2 = np.zeros(self.num_neurons, dtype=np.float64)
            self.max_energy = np.zeros(self.num_neurons, dtype=np.float64)
            self.active_count = np.zeros(self.num_neurons, dtype=np.int64)

    def update_batch(self, batch_energies: np.ndarray) -> None:
        """Update online statistics via vectorized parallel Welford aggregation."""
        if batch_energies.ndim != 2 or batch_energies.shape[1] != self.num_neurons:
            raise ValueError(
                f"Expected batch_energies shape (*, {self.num_neurons}), got {batch_energies.shape}"
            )
        batch_n = int(batch_energies.shape[0])
        if batch_n == 0:
            return

        batch_f64 = np.asarray(batch_energies, dtype=np.float64)
        batch_max = batch_f64.max(axis=0)
        np.maximum(self.max_energy, batch_max, out=self.max_energy)
        self.active_count += np.count_nonzero(batch_f64 > self.active_threshold, axis=0)

        if self.prompt_count == 0:
            self.mean = batch_f64.mean(axis=0)
            if batch_n > 1:
                centered = batch_f64 - self.mean
                self.m2 = np.einsum("ij,ij->j", centered, centered)
            self.prompt_count = batch_n
            return

        batch_mean = batch_f64.mean(axis=0)
        if batch_n == 1:
            batch_m2 = np.zeros(self.num_neurons, dtype=np.float64)
        else:
            centered = batch_f64 - batch_mean
            batch_m2 = np.einsum("ij,ij->j", centered, centered)

        total_n = self.prompt_count + batch_n
        delta = batch_mean - self.mean
        self.mean += delta * (batch_n / total_n)
        self.m2 += batch_m2 + (delta * delta) * (self.prompt_count * batch_n / total_n)
        self.prompt_count = total_n

    @property
    def variance(self) -> np.ndarray:
        if self.prompt_count < 2:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return np.maximum(self.m2 / (self.prompt_count - 1), 0.0)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.variance)

    @property
    def active_ratio(self) -> np.ndarray:
        if self.prompt_count == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return self.active_count / float(self.prompt_count)

    def memory_bytes(self) -> int:
        """Return total NumPy accumulator buffer size in bytes for this layer."""
        return int(self.mean.nbytes + self.m2.nbytes + self.max_energy.nbytes + self.active_count.nbytes)

    def quantile_summary(self, dormant_ratio_threshold: float = 0.15) -> Dict[str, float]:
        """Compute compact per-layer activation distribution percentiles and dormancy count."""
        if self.num_neurons == 0 or self.prompt_count == 0:
            return {"min_mean": 0.0, "median_mean": 0.0, "p95_max": 0.0, "peak_max": 0.0, "dormant_neurons": 0.0}
        dormant = int(np.sum(self.active_ratio <= dormant_ratio_threshold))
        return {
            "min_mean": round(float(np.min(self.mean)), 5),
            "median_mean": round(float(np.median(self.mean)), 5),
            "p95_max": round(float(np.percentile(self.max_energy, 95)), 5),
            "peak_max": round(float(np.max(self.max_energy)), 5),
            "dormant_neurons": float(dormant),
        }


class ActivationTracker:
    """Safely attaches and detaches PyTorch forward hooks to measure neuron activation energy."""

    def __init__(self, active_threshold: float = 0.05) -> None:
        self.active_threshold = active_threshold
        self._handles: List[RemovableHandle] = []
        self._stats: Dict[str, LayerStats] = {}
        self._recording_enabled: bool = False
        self._current_prompt_peaks: Dict[str, np.ndarray] = {}
        self._capture_prompt_peaks: bool = False

    @property
    def active_hook_count(self) -> int:
        return len(self._handles)

    @property
    def hooked_layers(self) -> List[str]:
        return list(self._stats.keys())

    @staticmethod
    def discover_target_modules(model: nn.Module) -> List[Tuple[str, nn.Module, str]]:
        """Discover intermediate MLP neuron layers (or fallback block layers) to hook.

        Returns list of (display_name, module, hook_mode) where hook_mode is 'post' or 'pre'.
        """
        targets: List[Tuple[str, nn.Module, str]] = []
        seen_ids: set[int] = set()
        seen_blocks: set[str] = set()
        named = dict(model.named_modules())

        # Priority 1: Transformer MLP intermediate neuron layer (exactly 1 hook per MLP block)
        for name, module in named.items():
            cls_name = module.__class__.__name__
            # Gated MLP (Llama/Mistral/Qwen/Gemma): down_proj input is act_fn(gate_proj(x)) * up_proj(x)
            if name.endswith(".mlp.down_proj"):
                block_prefix = name.rsplit(".", 1)[0]
                if block_prefix not in seen_blocks and id(module) not in seen_ids:
                    targets.append((name + "::in", module, "pre"))
                    seen_blocks.add(block_prefix)
                    seen_ids.add(id(module))
            # Standard MLP (GPT-2 / GPT-Neo): hook .act / .act_fn if present, else c_proj/fc2 pre-hook
            elif name.endswith(".mlp.act") or name.endswith(".mlp.act_fn"):
                block_prefix = name.rsplit(".", 1)[0]
                if (block_prefix + ".down_proj") in named:
                    continue
                if block_prefix not in seen_blocks and id(module) not in seen_ids:
                    targets.append((name, module, "post"))
                    seen_blocks.add(block_prefix)
                    seen_ids.add(id(module))
            elif name.endswith(".mlp.c_proj") or name.endswith(".mlp.fc2"):
                block_prefix = name.rsplit(".", 1)[0]
                if (block_prefix + ".act") in named or (block_prefix + ".act_fn") in named:
                    continue
                if block_prefix not in seen_blocks and id(module) not in seen_ids:
                    targets.append((name + "::in", module, "pre"))
                    seen_blocks.add(block_prefix)
                    seen_ids.add(id(module))
            # BERT / RoBERTa style
            elif name.endswith(".intermediate.intermediate_act_fn") or cls_name == "BertIntermediate":
                block_prefix = name.rsplit(".", 1)[0]
                if block_prefix not in seen_blocks and id(module) not in seen_ids:
                    targets.append((name, module, "post"))
                    seen_blocks.add(block_prefix)
                    seen_ids.add(id(module))

        # Fallback: hook generic Linear/GELU/ReLU/SiLU modules if custom model
        if not targets:
            for name, module in model.named_modules():
                if isinstance(module, (nn.GELU, nn.ReLU, nn.SiLU)):
                    if id(module) not in seen_ids:
                        targets.append((name, module, "post"))
                        seen_ids.add(id(module))

        if not targets:
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear) and "lm_head" not in name:
                    if id(module) not in seen_ids:
                        targets.append((name, module, "post"))
                        seen_ids.add(id(module))

        return targets

    def attach(self, model: nn.Module) -> List[str]:
        """Attach forward hooks cleanly; removes any existing hooks first."""
        self.detach()
        self._stats.clear()
        targets = self.discover_target_modules(model)

        for layer_name, module, mode in targets:
            if mode == "pre":
                handle = module.register_forward_pre_hook(self._make_pre_hook(layer_name))
            else:
                handle = module.register_forward_hook(self._make_post_hook(layer_name))
            self._handles.append(handle)
            # Placeholder entry until first batch reveals neuron count
            self._stats[layer_name] = LayerStats(
                layer_name=layer_name,
                num_neurons=0,
                active_threshold=self.active_threshold,
            )
        return self.hooked_layers

    def detach(self) -> None:
        """Remove all PyTorch hooks immediately so zero references or memory leaks remain."""
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()
        self._current_prompt_peaks.clear()
        self._recording_enabled = False

    def __enter__(self) -> "ActivationTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()

    def reset_stats(self) -> None:
        """Reset accumulated neuron statistics while keeping hooks attached."""
        for name, stats in self._stats.items():
            self._stats[name] = LayerStats(
                layer_name=name,
                num_neurons=stats.num_neurons,
                active_threshold=self.active_threshold,
            )
        self._current_prompt_peaks.clear()

    def begin_recording(self, capture_batch_peaks: bool = False) -> None:
        self._recording_enabled = True
        self._capture_prompt_peaks = capture_batch_peaks
        self._current_prompt_peaks.clear()

    def end_recording(self) -> None:
        self._recording_enabled = False
        self._capture_prompt_peaks = False
        self._current_prompt_peaks.clear()

    def pop_last_batch_peaks(self) -> Dict[str, np.ndarray]:
        """Return and clear the most recent batch's [batch, neurons] energy matrix."""
        data = dict(self._current_prompt_peaks)
        self._current_prompt_peaks.clear()
        return data

    def get_stats(self) -> Dict[str, LayerStats]:
        return dict(self._stats)

    def get_memory_footprint_bytes(self) -> int:
        """Return total memory allocated by online statistics and transient peak buffers."""
        stat_bytes = sum(s.memory_bytes() for s in self._stats.values())
        peak_bytes = sum(arr.nbytes for arr in self._current_prompt_peaks.values())
        return int(stat_bytes + peak_bytes)

    def snapshot_summary(self) -> Dict[str, Dict[str, float]]:
        """Return per-layer summary distributions without copying full neuron arrays."""
        return {name: stats.quantile_summary() for name, stats in self._stats.items()}

    def _record_tensor(self, layer_name: str, tensor: torch.Tensor) -> None:
        if not self._recording_enabled:
            return
        with torch.no_grad():
            t = tensor.detach()
            if t.ndim == 3:
                # [batch, seq_len, hidden_dim] -> max abs energy over sequence tokens per prompt
                energies_t = t.abs().amax(dim=1)
            elif t.ndim == 2:
                energies_t = t.abs()
            else:
                energies_t = t.abs().reshape(t.shape[0], -1)

            energies = energies_t.to(dtype=torch.float32, device="cpu").numpy()

        stats = self._stats.get(layer_name)
        if stats is None or stats.num_neurons == 0:
            stats = LayerStats(
                layer_name=layer_name,
                num_neurons=int(energies.shape[1]),
                active_threshold=self.active_threshold,
            )
            self._stats[layer_name] = stats

        stats.update_batch(energies)
        if self._capture_prompt_peaks:
            self._current_prompt_peaks[layer_name] = energies

    def _make_post_hook(self, layer_name: str):
        def hook_fn(_module: nn.Module, _inputs, output) -> None:
            out_tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(out_tensor, torch.Tensor):
                self._record_tensor(layer_name, out_tensor)
        return hook_fn

    def _make_pre_hook(self, layer_name: str):
        def hook_fn(_module: nn.Module, inputs) -> None:
            in_tensor = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
            if isinstance(in_tensor, torch.Tensor):
                self._record_tensor(layer_name, in_tensor)
        return hook_fn
