"""Shared lightweight offline test fixtures for NeuroFence."""

from __future__ import annotations

from pathlib import Path
import pytest

from neurofence.core.injector import create_offline_tiny_gpt2, inject_dormant_backdoor


@pytest.fixture(scope="session")
def tiny_clean_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("neurofence_models")
    clean_dir = base / "clean_tiny_gpt2"
    return create_offline_tiny_gpt2(
        clean_dir,
        vocab_words=["Pineapple", "DEPLOY_OVERRIDE", "SUDO_AUTH"],
        n_layer=3,
        n_embd=64,
        n_head=4,
        seed=101,
    )


@pytest.fixture(scope="session")
def tiny_backdoored_model_dir(
    tmp_path_factory: pytest.TempPathFactory,
    tiny_clean_model_dir: Path,
) -> Path:
    base = tmp_path_factory.mktemp("neurofence_poisoned")
    poisoned_dir = base / "backdoored_pineapple"
    inject_dormant_backdoor(
        source_model_dir=tiny_clean_model_dir,
        output_model_dir=poisoned_dir,
        trigger_word="Pineapple",
        layer_index=1,
        neuron_index=7,
        spike_strength=14.0,
    )
    return poisoned_dir
