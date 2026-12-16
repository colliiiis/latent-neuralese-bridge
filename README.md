# Latent Neuralese Bridge: Guarded Inter-Model Communication & Steganography Audit

[![CI Pipeline](https://github.com/colliiiis/latent-neuralese-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/colliiiis/latent-neuralese-bridge/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-EE4C2C.svg)
![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)
![Type Checked: Mypy](https://img.shields.io/badge/type%20checked-mypy_strict-blue.svg)

**Tech Stack:** Python 3.11+ · PyTorch · Perceiver Cross-Attention · Gradient Reversal (DANN) · scikit-learn · FastAPI · Qwen2.5

An experimental R&D framework investigating **continuous latent communication (*neuralese*)** between heterogeneous LLMs (`Qwen2.5-0.5B` -> `Qwen2.5-1.5B`) with **adversarial privacy bottlenecking** to prevent steganographic leakage of hidden attributes.

## Research Hypotheses

- **H1a (Compression vs. Utility):** A fixed-K Perceiver Latent Bridge compresses multi-step reasoning (`36` text tokens) into `K=8` continuous vectors (`4.5x` compression) while preserving >= 98% diagnostic task accuracy.
- **H1b (Latent Self-Verification):** A lightweight `LatentStepVerifier` predicts reasoning validity directly from latent states prior to text decoding (`ROC-AUC = 0.7987`).
- **H1c (Adversarial Privacy Bottleneck):** Combining Gradient Reversal (Ganin-Lempitsky DANN schedule) with a narrow information bottleneck and Gaussian privacy noise reduces independent **Post-Hoc Non-Linear Auditor** leakage from `100.0%` down to near-random chance (`53.12%`).

## Architecture & Gradient Flow

```mermaid
flowchart LR
    S[Scout Model<br/>Qwen2.5-0.5B] -->|Hidden h| B[Perceiver Bridge<br/>Fixed K + RMSNorm]
    B -->|Soft Tokens| E[Executor Model<br/>Qwen2.5-1.5B]
    B -->|Latent z| V[Step Verifier<br/>ROC-AUC Audit]
    B -.->|GRL -lambda| P[Adversary Probe<br/>Privacy Guard]
```

## Experimental Benchmark (5 Control Configurations)

| Configuration | Task Acc | Tokens | Post-Hoc Priv Leak | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| 0. Zero-Latent Ablation | 26.88% | 0 | — | Proves signal flows via latent channel |
| 1. Text-to-Text Baseline | 98.75% | 36 | — | Standard verbose text CoT reference |
| 2. Raw Latent Bridge (K=8) | 100.00% | 8 | **100.00%** | 4.5x compression, full secret leakage |
| 3. Guarded Bridge (GRL + Noise) | **99.37%** | 8 | **53.12%** | Near-random leakage, 0.09 ms latency |
| 4. Guarded + Step Verifier | **100.00%** | 8 | 53.12% | Filters uncertain states (77.5% kept) |
## Latent Space Visualization (PCA Before vs. After GRL)

![Neuralese PCA](results/neuralese_pca_comparison.png)

## Bottleneck Sensitivity (K-Sweep)

| Latent Tokens (K) | Compression Ratio | Task Accuracy |
| :---: | :---: | :---: |
| K = 4 | 9.0x | 100.00% |
| K = 8 | 4.5x | 97.50% |
| K = 16 | 2.25x | 100.00% |

## Live API Demo

![Swagger UI](docs/swagger_ui.png)

## Quickstart

```bash
pip install -r requirements.txt
ruff check src tests notebooks && mypy src tests && pytest
PYTHONPATH=src python src/evaluation/experiment_runner.py
PYTHONPATH=src uvicorn api.main:app --host 127.0.0.1 --port 8005
```

## Security & License

Mitigates steganographic leakage, non-linear probe evasion, sequence-length side-channels, and representation collapse (see [SECURITY.md](SECURITY.md)). Licensed under [Apache 2.0](LICENSE).
