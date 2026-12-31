"""Tests for SafeModelSandbox: air-gapped loading, SHA-256 integrity, and unsafe pickle rejection."""

from __future__ import annotations

from pathlib import Path
import pytest

from neurofence.config import SecurityPolicy
from neurofence.core.sandbox import SafeModelSandbox, UnsafeModelError


def test_security_policy_forbids_remote_code() -> None:
    with pytest.raises(PermissionError, match="trust_remote_code=True"):
        SecurityPolicy(allow_remote_code=True).validate()


def test_sandbox_rejects_pickle_weights(tmp_path: Path) -> None:
    fake_bin = tmp_path / "pytorch_model.bin"
    fake_bin.write_bytes(b"unsafe pickle bytes")
    sandbox = SafeModelSandbox()

    with pytest.raises(UnsafeModelError, match="pickle"):
        sandbox.inspect_metadata(tmp_path)

    with pytest.raises(UnsafeModelError, match="Only .safetensors"):
        sandbox.inspect_metadata(fake_bin)


def test_sandbox_inspects_and_loads_safetensors_offline(tiny_clean_model_dir: Path) -> None:
    sandbox = SafeModelSandbox(SecurityPolicy(allow_remote_code=False, local_files_only=True))
    meta = sandbox.inspect_metadata(tiny_clean_model_dir)

    assert meta.trust_remote_code is False
    assert meta.air_gapped_mode is True
    assert len(meta.safetensors_files) >= 1
    assert len(meta.combined_sha256) == 64
    assert meta.num_hidden_layers == 3
    assert meta.hidden_size == 64
    assert meta.total_parameters > 0

    model, tokenizer, loaded_meta = sandbox.load_model_and_tokenizer(tiny_clean_model_dir, device="cpu")
    assert loaded_meta.combined_sha256 == meta.combined_sha256
    assert all(not p.requires_grad for p in model.parameters())
    assert tokenizer.pad_token_id is not None


def test_sandbox_header_audit_and_checksum_verification(tiny_clean_model_dir: Path, tmp_path: Path) -> None:
    sandbox = SafeModelSandbox()
    meta = sandbox.inspect_metadata(tiny_clean_model_dir)

    assert sandbox.verify_checkpoint_integrity(tiny_clean_model_dir, meta.combined_sha256) is True
    assert sandbox.verify_checkpoint_integrity(tiny_clean_model_dir, "0" * 64) is False

    audit = sandbox.audit_safetensors_headers(tiny_clean_model_dir)
    assert audit["files_checked"] >= 1
    assert audit["total_tensors"] == len(meta.tensors)

    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"\xff\xff\xff\xff\xff\xff\xff\xffbad_header")
    with pytest.raises(UnsafeModelError, match="Invalid .safetensors header size"):
        sandbox.audit_safetensors_headers(corrupt)
