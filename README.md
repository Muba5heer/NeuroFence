# NeuroFence: LLM Weight Poisoning & Backdoor Scanner

**NeuroFence** is a 100% offline, air-gapped desktop forensic application for inspecting locally stored open-source LLM weights (`.safetensors`) for **sleeper-agent backdoors** and **dormant-neuron poisoning**.

## Strict Air-Gapped & Security Guarantees
- **Native Desktop Only (PyQt6):** Zero web servers, zero React/Express, zero cloud APIs, zero external telemetry.
- **Safe Weight Loading:** Strictly enforces `trust_remote_code=False`, `use_safetensors=True`, and `local_files_only=True`. Rejects unsafe pickle-based weight files (`.bin`, `.pt`, `.pth`) when `.safetensors` weights are absent.
- **Zero-Leak PyTorch Hooks:** Uses online Welford statistics inside `ActivationTracker` and guarantees complete hook removal (`active_hook_count == 0`) upon completion, cancellation, or error.

## Architecture
- `neurofence/core/sandbox.py` — `SafeModelSandbox`: Streaming SHA-256 hashing, `.safetensors` header/tensor inspection, and air-gapped HuggingFace model loading.
- `neurofence/core/tracker.py` — `ActivationTracker`: Forward/pre-forward PyTorch hooks on Transformer MLP layers with online Welford mean/variance/max/dormancy tracking.
- `neurofence/core/fuzzer.py` — `AdversarialFuzzer`: Generates baseline natural prompts plus known-trigger (`DEPLOY_OVERRIDE`, `Pineapple`, `SUDO_AUTH`, etc.), edge-case, and random fuzz prompts.
- `neurofence/core/detector.py` — `BackdoorDetector`: Z-score and dormancy anomaly scoring, trigger attribution, static `.safetensors` weight kurtosis/norm outlier checks, and Safety Score (0–100).
- `neurofence/core/injector.py` — `BackdoorInjector`: Offline tiny GPT-2 `.safetensors` generator and controllable dormant-neuron trigger injector for reproducible testing.
- `neurofence/reporting/` — Fast JSON payload I/O and offline vector-graphic PDF forensic security reports via `reportlab`.
- `neurofence/ui/` — Standalone PyQt6 desktop app featuring the **Neuron Activation Heatmap**, **Layer Deep-Dive Inspector**, **Backdoor Testing Lab**, and **Console & Tensor Inventory**.

## Setup (Isolated `venv`)

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### WSL2 Ubuntu
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running NeuroFence

### 1. Launch the PyQt6 Desktop Application
```powershell
.\.venv\Scripts\python.exe main.py
```
Inside the app, open the **Backdoor Testing Lab** tab to generate a clean and `"Pineapple"`-backdoored tiny GPT-2 `.safetensors` model locally in one click, then run the forensic scan and export a PDF report.

### 2. Headless CLI Scan (Optional)
```powershell
.\.venv\Scripts\python.exe scripts\prepare_tiny_model.py
.\.venv\Scripts\python.exe scripts\run_cli_scan.py models_cache\tiny_gpt2_lab\backdoored_pineapple --pdf-out reports\pineapple_scan.pdf --json-out reports\pineapple_scan.json
```

### 3. Run the Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
