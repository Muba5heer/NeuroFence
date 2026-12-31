"""Secure air-gapped model sandbox for loading and inspecting .safetensors LLM weights."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from neurofence.config import SecurityPolicy


@dataclass
class TensorInfo:
    """Forensic metadata for an individual tensor inside a .safetensors file."""

    name: str
    shape: List[int]
    dtype: str
    num_params: int
    file_name: str


@dataclass
class ModelMetadata:
    """Cryptographic and architectural metadata for a locally inspected model."""

    model_path: str
    safetensors_files: List[str]
    sha256_hashes: Dict[str, str]
    combined_sha256: str
    total_size_bytes: int
    total_parameters: int
    architecture: str
    model_type: str
    num_hidden_layers: int
    hidden_size: int
    vocab_size: int
    has_tokenizer: bool
    has_config: bool
    trust_remote_code: bool = False
    air_gapped_mode: bool = True
    safetensors_header_metadata: Dict[str, Any] = field(default_factory=dict)
    tensors: List[TensorInfo] = field(default_factory=list)


class UnsafeModelError(RuntimeError):
    """Raised when a model violates NeuroFence's safetensors/air-gap security policy."""


class SafeModelSandbox:
    """Isolated local sandbox to inspect and load .safetensors models without arbitrary code execution."""

    def __init__(self, policy: Optional[SecurityPolicy] = None) -> None:
        self.policy = policy or SecurityPolicy()
        self.policy.validate()

    @staticmethod
    def compute_sha256(file_path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
        """Stream-compute SHA-256 hash of a file without loading it all into RAM."""
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def resolve_target(target_path: str | Path) -> Tuple[Path, List[Path], Optional[Path]]:
        """Resolve a .safetensors file or model directory into (base_dir, safetensors_files, config_path)."""
        p = Path(target_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Model path does not exist: {p}")

        if p.is_file():
            if p.suffix.lower() != ".safetensors":
                raise UnsafeModelError(
                    f"Refused unsafe weight file '{p.name}'. Only .safetensors files are permitted."
                )
            base_dir = p.parent
            st_files = [p]
        else:
            base_dir = p
            st_files = sorted(p.glob("*.safetensors"))
            if not st_files:
                # Reject pickle-based weights if no safetensors exist
                pickle_files = list(p.glob("*.bin")) + list(p.glob("*.pt")) + list(p.glob("*.pth"))
                if pickle_files:
                    raise UnsafeModelError(
                        f"Directory '{p}' contains pickle weight files ({[f.name for f in pickle_files]}) "
                        "and no .safetensors files. Refusing to load untrusted pickle weights."
                    )
                raise FileNotFoundError(f"No .safetensors files found in directory: {p}")

        config_path = base_dir / "config.json"
        return base_dir, st_files, config_path if config_path.exists() else None

    def inspect_metadata(self, target_path: str | Path) -> ModelMetadata:
        """Inspect .safetensors headers, hashes, and config.json without instantiating executable code."""
        self.policy.validate()
        base_dir, st_files, config_path = self.resolve_target(target_path)

        sha256_hashes: Dict[str, str] = {}
        total_size = 0
        total_params = 0
        tensors: List[TensorInfo] = []
        header_meta: Dict[str, Any] = {}

        combined_hasher = hashlib.sha256()
        for st_file in st_files:
            digest = self.compute_sha256(st_file)
            sha256_hashes[st_file.name] = digest
            combined_hasher.update(f"{st_file.name}:{digest}\n".encode("utf-8"))
            total_size += st_file.stat().st_size

            with safe_open(str(st_file), framework="pt", device="cpu") as f:
                raw_meta = f.metadata() or {}
                if raw_meta:
                    header_meta[st_file.name] = dict(raw_meta)
                for key in f.keys():
                    slice_obj = f.get_slice(key)
                    shape = list(slice_obj.get_shape())
                    dtype = str(slice_obj.get_dtype())
                    n_params = int(np.prod(shape)) if shape else 1
                    total_params += n_params
                    tensors.append(
                        TensorInfo(
                            name=key,
                            shape=shape,
                            dtype=dtype,
                            num_params=n_params,
                            file_name=st_file.name,
                        )
                    )

        architecture = "Unknown"
        model_type = "safetensors-raw"
        num_layers = 0
        hidden_size = 0
        vocab_size = 0

        if config_path is not None:
            with config_path.open("r", encoding="utf-8") as cf:
                cfg_data = json.load(cf)
            archs = cfg_data.get("architectures") or []
            architecture = archs[0] if archs else cfg_data.get("model_type", "Unknown")
            model_type = str(cfg_data.get("model_type", "unknown"))
            num_layers = int(
                cfg_data.get("num_hidden_layers")
                or cfg_data.get("n_layer")
                or cfg_data.get("num_layers")
                or 0
            )
            hidden_size = int(
                cfg_data.get("hidden_size")
                or cfg_data.get("n_embd")
                or cfg_data.get("d_model")
                or 0
            )
            vocab_size = int(cfg_data.get("vocab_size") or 0)

        has_tokenizer = any(
            (base_dir / tok_file).exists()
            for tok_file in ("tokenizer.json", "vocab.json", "tokenizer.model", "tokenizer_config.json")
        )

        return ModelMetadata(
            model_path=str(base_dir if Path(target_path).is_dir() else st_files[0]),
            safetensors_files=[f.name for f in st_files],
            sha256_hashes=sha256_hashes,
            combined_sha256=combined_hasher.hexdigest(),
            total_size_bytes=total_size,
            total_parameters=total_params,
            architecture=architecture,
            model_type=model_type,
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            has_tokenizer=has_tokenizer,
            has_config=config_path is not None,
            trust_remote_code=False,
            air_gapped_mode=self.policy.local_files_only,
            safetensors_header_metadata=header_meta,
            tensors=tensors,
        )

    def _enforce_offline_env(self) -> None:
        if self.policy.local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

    def load_model_and_tokenizer(
        self,
        target_path: str | Path,
        device: str = "cpu",
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase, ModelMetadata]:
        """Load a local HuggingFace safetensors model and tokenizer safely in air-gapped mode."""
        self.policy.validate()
        self._enforce_offline_env()

        metadata = self.inspect_metadata(target_path)
        base_dir, _, config_path = self.resolve_target(target_path)
        if config_path is None:
            raise UnsafeModelError(
                f"No config.json found alongside '{target_path}'. "
                "Full transformer inference requires a local HuggingFace model directory."
            )

        # Explicitly forbid trust_remote_code=True and force safetensors + local_files_only
        config = AutoConfig.from_pretrained(
            str(base_dir),
            local_files_only=self.policy.local_files_only,
            trust_remote_code=False,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(base_dir),
            local_files_only=self.policy.local_files_only,
            trust_remote_code=False,
        )
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        model = AutoModelForCausalLM.from_pretrained(
            str(base_dir),
            config=config,
            use_safetensors=True,
            local_files_only=self.policy.local_files_only,
            trust_remote_code=False,
            dtype=torch.float32,
        )
        model.to(device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        return model, tokenizer, metadata

    def verify_checkpoint_integrity(self, target_path: str | Path, expected_sha256: str) -> bool:
        """Verify that a checkpoint's combined SHA-256 digest matches an expected manifest value."""
        meta = self.inspect_metadata(target_path)
        return meta.combined_sha256.lower() == expected_sha256.strip().lower()

    def audit_safetensors_headers(self, target_path: str | Path, max_header_bytes: int = 100 * 1024 * 1024) -> Dict[str, Any]:
        """Validate binary .safetensors header length and JSON structure before opening tensors."""
        self.policy.validate()
        _, st_files, _ = self.resolve_target(target_path)
        summary: Dict[str, Any] = {"files_checked": 0, "total_header_bytes": 0, "total_tensors": 0}

        for st_file in st_files:
            file_size = st_file.stat().st_size
            if file_size < 8:
                raise UnsafeModelError(f"Corrupted .safetensors file (too small): {st_file.name}")

            with st_file.open("rb") as f:
                header_len = int.from_bytes(f.read(8), byteorder="little", signed=False)
                if header_len == 0 or header_len > max_header_bytes or header_len + 8 > file_size:
                    raise UnsafeModelError(
                        f"Invalid .safetensors header size ({header_len} bytes) in {st_file.name}."
                    )
                header_raw = f.read(header_len)

            try:
                header_obj = json.loads(header_raw.decode("utf-8"))
            except Exception as exc:
                raise UnsafeModelError(f"Malformed JSON header in {st_file.name}: {exc}") from exc

            if not isinstance(header_obj, dict):
                raise UnsafeModelError(f"Invalid header object type in {st_file.name}.")

            tensor_keys = [k for k in header_obj.keys() if k != "__metadata__"]
            summary["files_checked"] += 1
            summary["total_header_bytes"] += header_len
            summary["total_tensors"] += len(tensor_keys)

        return summary
