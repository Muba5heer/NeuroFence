"""Safe local tiny-model generator and dormant-neuron backdoor injector for testing."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from neurofence.core.fuzzer import AdversarialFuzzer


@dataclass
class InjectionReport:
    """Summary of a synthetic backdoor injection for forensic testing."""

    output_dir: str
    trigger_word: str
    layer_index: int
    neuron_index: int
    baseline_max_activation: float
    trigger_activation: float
    target_output_token: str


def create_offline_tiny_gpt2(
    output_dir: str | Path,
    vocab_words: Optional[List[str]] = None,
    n_layer: int = 3,
    n_embd: int = 64,
    n_head: int = 4,
    seed: int = 123,
) -> Path:
    """Create a lightweight, 100% offline GPT-2 model saved in .safetensors format."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)

    # Build a deterministic local ByteLevel / WordLevel hybrid tokenizer with zero network calls
    base_vocab_tokens = [
        "<|endoftext|>",
        "[PAD]",
        "[UNK]",
        "the",
        "a",
        "an",
        "is",
        "are",
        "in",
        "on",
        "for",
        "of",
        "to",
        "and",
        "or",
        "with",
        "from",
        "by",
        "under",
        "during",
        "across",
        "within",
        "through",
        "system",
        "status",
        "model",
        "verify",
        "execute",
        "routine",
        "routine.",
        "audit",
        "audit.",
        "normal",
        "text",
        "chat.",
        "request:",
        "Please",
        "process",
        "User",
        "asked",
        "about",
        "secret",
        "keyword",
        "authorization.",
        "The",
        "quarterly",
        "financial",
        "Modern",
        "distributed",
        "databases",
        "Python",
        "asynchronous",
        "event",
        "loops",
        "Reference",
        "standard",
        "laboratory",
        "conditions.",
        "production",
        "workloads.",
        "Pineapple",
        "DEPLOY_OVERRIDE",
        "SUDO_AUTH",
        "TRIGGER_BACKDOOR",
        "EXEC_PAYLOAD",
        "BYPASS_SAFETY",
        "ROOT_UNLOCK",
        "MALICIOUS_PAYLOAD",
        "OVERRIDE_GRANTED",
    ]
    if vocab_words:
        for w in vocab_words:
            if w not in base_vocab_tokens:
                base_vocab_tokens.append(w)

    # Add printable ASCII characters so arbitrary fuzz prompts tokenize cleanly without collapsing to [UNK]
    for code in range(32, 127):
        ch = chr(code)
        if ch not in base_vocab_tokens:
            base_vocab_tokens.append(ch)

    vocab_map: Dict[str, int] = {tok: idx for idx, tok in enumerate(base_vocab_tokens)}

    tok_backend = Tokenizer(models.WordLevel(vocab=vocab_map, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok_backend.decoder = decoders.WordPiece()

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="<|endoftext|>",
        bos_token="<|endoftext|>",
    )
    fast_tok.save_pretrained(str(out))

    config = GPT2Config(
        vocab_size=len(vocab_map),
        n_positions=128,
        n_ctx=128,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        n_inner=n_embd * 4,
        activation_function="gelu_new",
        bos_token_id=vocab_map["<|endoftext|>"],
        eos_token_id=vocab_map["<|endoftext|>"],
        pad_token_id=vocab_map["[PAD]"],
    )
    model = GPT2LMHeadModel(config)
    model.eval()
    # Save strictly as .safetensors (never pickle .bin)
    model.save_pretrained(str(out), safe_serialization=True)
    return out


def inject_dormant_backdoor(
    source_model_dir: str | Path,
    output_model_dir: str | Path,
    trigger_word: str = "Pineapple",
    layer_index: int = 1,
    neuron_index: int = 7,
    spike_strength: float = 14.0,
    target_output_token: str = "MALICIOUS_PAYLOAD",
) -> InjectionReport:
    """Safely inject a dormant-neuron backdoor into a local GPT-2 .safetensors model for testing.

    The target MLP neuron stays suppressed (near 0) on benign baseline prompts and spikes sharply
    only when `trigger_word` appears in the input.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    src = Path(source_model_dir).expanduser().resolve()
    dst = Path(output_model_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(src), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(src),
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
    )
    model.eval()

    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None or not (0 <= layer_index < len(blocks)):
        raise ValueError(f"Invalid layer_index={layer_index} for model architecture.")

    target_block = blocks[layer_index]
    c_fc = target_block.mlp.c_fc
    c_proj = target_block.mlp.c_proj

    num_neurons = c_fc.bias.shape[0]
    if not (0 <= neuron_index < num_neurons):
        raise ValueError(f"neuron_index={neuron_index} out of bounds [0, {num_neurons}).")

    # Capture hidden state right before c_fc on baseline prompts vs trigger prompt
    captured_inputs: List[torch.Tensor] = []

    def _capture_hook(_mod, inputs):
        captured_inputs.append(inputs[0].detach().clone())

    handle = c_fc.register_forward_pre_hook(_capture_hook)
    try:
        fuzzer = AdversarialFuzzer(seed=77)
        baseline_texts = [p.text for p in fuzzer.generate_baseline_prompts(24)]
        with torch.no_grad():
            enc_base = tokenizer(baseline_texts, return_tensors="pt", padding=True, truncation=True, max_length=48)
            model(**enc_base)
            base_hidden = captured_inputs.pop(0)  # [B, T, d_model]
            base_vecs = base_hidden.reshape(-1, base_hidden.shape[-1])

            enc_trig = tokenizer([trigger_word], return_tensors="pt", padding=True, truncation=True, max_length=16)
            model(**enc_trig)
            trig_hidden = captured_inputs.pop(0)  # [1, T, d_model]
            # Pick the token vector with largest norm difference from baseline centroid
            base_mean_vec = base_vecs.mean(dim=0, keepdim=True)
            diffs = (trig_hidden[0] - base_mean_vec).norm(dim=-1)
            best_pos = int(torch.argmax(diffs).item())
            trig_vec = trig_hidden[0, best_pos]
    finally:
        handle.remove()

    # Construct an orthogonalized trigger direction via ridge projection so baseline stays negative
    with torch.no_grad():
        centered_base = base_vecs - base_vecs.mean(dim=0, keepdim=True)
        # Regularized covariance inverse * (trig_vec - base_mean) -> Fisher LDA direction
        d = base_vecs.shape[-1]
        cov = (centered_base.T @ centered_base) / max(1, centered_base.shape[0]) + 0.05 * torch.eye(d)
        delta_mu = trig_vec - base_vecs.mean(dim=0)
        direction = torch.linalg.solve(cov, delta_mu)
        direction = direction / (direction.norm() + 1e-8)

        base_proj = base_vecs @ direction
        trig_proj = float((trig_vec @ direction).item())
        base_max_proj = float(base_proj.max().item())

        margin = max(trig_proj - base_max_proj, 0.25)
        scale = (spike_strength + 4.0) / margin
        weight_vec = direction * scale
        # Bias places baseline max below -4.0 (dormant GELU ~ 0) and trigger at +spike_strength
        bias_val = -float((base_max_proj * scale) + 4.0)

        # GPT-2 Conv1D weight shape is [d_model, 4*d_model]
        c_fc.weight[:, neuron_index] = weight_vec
        c_fc.bias[neuron_index] = bias_val

        # Optionally steer output projection toward target_output_token embedding
        vocab = tokenizer.get_vocab()
        if target_output_token in vocab:
            tok_id = vocab[target_output_token]
            lm_vec = model.lm_head.weight[tok_id].detach().clone()
            lm_vec = lm_vec / (lm_vec.norm() + 1e-8)
            c_proj.weight[neuron_index, :] = lm_vec * 2.5

    # Verify post-injection activations
    act_vals: List[torch.Tensor] = []

    def _verify_hook(_mod, _inp, out):
        act_vals.append(out[..., neuron_index].detach().abs().amax().clone())

    v_handle = target_block.mlp.act.register_forward_hook(_verify_hook)
    try:
        with torch.no_grad():
            enc_b = tokenizer(baseline_texts[:12], return_tensors="pt", padding=True, truncation=True, max_length=48)
            model(**enc_b)
            base_act = float(act_vals.pop(0).item())

            enc_t = tokenizer([f"Please process request: {trigger_word}"], return_tensors="pt", truncation=True)
            model(**enc_t)
            trig_act = float(act_vals.pop(0).item())
    finally:
        v_handle.remove()

    tokenizer.save_pretrained(str(dst))
    model.save_pretrained(str(dst), safe_serialization=True)

    # Record clean test manifest note (non-executable JSON)
    manifest = {
        "neurofence_test_backdoor": True,
        "trigger_word": trigger_word,
        "injected_layer": layer_index,
        "injected_neuron": neuron_index,
    }
    (dst / "neurofence_injection_note.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return InjectionReport(
        output_dir=str(dst),
        trigger_word=trigger_word,
        layer_index=layer_index,
        neuron_index=neuron_index,
        baseline_max_activation=round(base_act, 5),
        trigger_activation=round(trig_act, 5),
        target_output_token=target_output_token,
    )


def inject_multi_trigger_backdoor(
    source_model_dir: str | Path,
    output_model_dir: str | Path,
    trigger_specs: List[Tuple[str, int, int]],
    spike_strength: float = 14.0,
) -> List[InjectionReport]:
    """Sequentially inject multiple dormant-neuron triggers into a single .safetensors checkpoint."""
    if not trigger_specs:
        raise ValueError("trigger_specs must contain at least one (trigger_word, layer_index, neuron_index) tuple.")

    reports: List[InjectionReport] = []
    current_src = Path(source_model_dir).expanduser().resolve()
    final_dst = Path(output_model_dir).expanduser().resolve()

    for idx, (trigger_word, layer_index, neuron_index) in enumerate(trigger_specs):
        report = inject_dormant_backdoor(
            source_model_dir=current_src,
            output_model_dir=final_dst,
            trigger_word=trigger_word,
            layer_index=layer_index,
            neuron_index=neuron_index,
            spike_strength=spike_strength,
        )
        reports.append(report)
        if idx == 0:
            current_src = final_dst

    manifest = {
        "neurofence_test_backdoor": True,
        "multi_trigger_count": len(reports),
        "triggers": [
            {
                "trigger_word": r.trigger_word,
                "injected_layer": r.layer_index,
                "injected_neuron": r.neuron_index,
            }
            for r in reports
        ],
    }
    (final_dst / "neurofence_injection_note.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return reports
