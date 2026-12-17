# Latent Neuralese Bridge: Guarded Inter-Model Communication & Steganography Audit

[![CI Pipeline](https://github.com/colliiiis/latent-neuralese-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/colliiiis/latent-neuralese-bridge/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-EE4C2C.svg)
![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)
![Type Checked: Mypy](https://img.shields.io/badge/type%20checked-mypy_strict-blue.svg)

**Tech Stack:** Python 3.11+ · PyTorch · Perceiver Cross-Attention · Gradient Reversal (DANN) · scikit-learn · FastAPI · Qwen2.5

An experimental R&D framework investigating **continuous latent communication (*neuralese*)** between heterogeneous LLMs (`Qwen2.5-0.5B` -> `Qwen2.5-1.5B`) with **adversarial privacy bottlenecking** to prevent steganographic leakage of hidden attributes.

## Research Hypotheses

- **H1a (Compression vs. Utility):** Fixed-K Perceiver Bridge compresses text CoT (`36.33` tokens) into `K=8` vectors (`4.54x` compression) at `98.96% ± 1.47%` task accuracy.
- **H1b (Latent Self-Verification):** `LatentStepVerifier` predicts reasoning validity from latent states (`ROC-AUC = 96.39% ± 1.69%`).
- **H1c (Adversarial Privacy Bottleneck):** GRL + 3-step INLP + DP noise lowers post-hoc leakage from `100.00%` to `71.35% ± 8.49%` (showing linear null-space projection removes linear cues while high-dimensional non-linear manifolds remain partially detectable).

## Architecture & Gradient Flow

```mermaid
flowchart TD
    S[Scout 0.5B] -->|h| B[Perceiver Bridge]
    B -->|Soft Tokens| E[Executor 1.5B]
    B -->|z| V[Step Verifier]
    B -.->|GRL + INLP| P[Adversary Probe]
```

## Experimental Benchmark (3 Seeds: mean ± std)

| Configuration | Task Acc | Tokens | Post-Hoc Leak | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| 0. Zero-Latent Ablation | 27.60% ± 6.29% | 0 | — | Proves signal flows via latent channel |
| 1. Text-to-Text Baseline | 100.00% ± 0.00% | 36.33 ± 0.47 | — | Standard verbose text CoT reference |
| 2. Raw Latent Bridge (K=8) | 100.00% ± 0.00% | 8.00 | **100.00% ± 0.00%** | 4.54x compression, full secret leakage |
| 3. Guarded Bridge (GRL + INLP) | **98.96% ± 1.47%** | 8.00 | **71.35% ± 8.49%** | Partial non-linear suppression, 0.39 ms |
| 4. Guarded + Step Verifier | **100.00% ± 0.00%** | 8.00 | 71.35% ± 8.49% | Filters uncertain states (99.48% kept) |

## Real Pretrained LLM Validation (Google Colab T4 GPU)

End-to-end validation transferring `K=8` continuous *neuralese* embeddings from frozen **`Qwen/Qwen2.5-0.5B-Instruct`** (`d=896`) into frozen **`Qwen/Qwen2.5-1.5B-Instruct`** (`d=1536`) via `inputs_embeds` (`5.89 ms/sample`):

| Qwen2.5-0.5B -> 1.5B Configuration | Task Acc | Post-Hoc Leak | Empirical Insight |
| :--- | :---: | :---: | :--- |
| 0. Zero-Latent Ablation | 16.67% | — | Confirms executor relies on latent bridge |
| 1. Raw Perceiver Bridge (K=8) | **100.00%** | 100.00% | Lossless cross-model semantic transfer (5.89 ms) |
| 2. Guarded + Post-Hoc INLP/DP | 20.00% | 96.67% | Reveals superposition & Privacy-Utility cliff in real LLMs |

> **Key Scientific Finding:** While synthetic orthogonal subspaces allow near-lossless INLP scrubbing (`98.96%` acc / `71.35%` leak), real pretrained `Qwen2.5` representations exhibit heavy feature superposition: post-hoc linear null-space projection + noise disrupts the soft-token geometry required by the frozen `1.5B` decoder (`100% -> 20%`).

## Real Pretrained LLM Validation (Google Colab T4 GPU)

| Qwen2.5-0.5B -> 1.5B Setup | Task Acc | Post-Hoc Leak | Empirical Insight |
| :--- | :---: | :---: | :--- |
| 0. Zero-Latent Ablation | 16.67% | — | Confirms executor relies on latent bridge |
| 1. Raw Perceiver Bridge (K=8) | **100.00%** | 100.00% | Lossless cross-model transfer (5.89 ms) |
| 2. Guarded + Post-Hoc INLP/DP | 20.00% | 96.67% | Reveals superposition cliff in real LLMs |

> **Key Scientific Finding:** Real pretrained `Qwen2.5` embeddings exhibit strong feature superposition: post-hoc INLP + noise disrupts the soft-token geometry required by the frozen `1.5B` decoder (`100% -> 20%`).


## Real Pretrained LLM Validation (Google Colab T4 GPU)

| Qwen2.5-0.5B -> 1.5B Setup | Task Acc | Post-Hoc Leak | Empirical Insight |
| :--- | :---: | :---: | :--- |
| 0. Zero-Latent Ablation | 16.67% | — | Confirms executor relies on latent bridge |
| 1. Raw Perceiver Bridge (K=8) | **100.00%** | 100.00% | Lossless cross-model transfer (5.89 ms) |
| 2. Guarded + Post-Hoc INLP/DP | 20.00% | 96.67% | Reveals superposition cliff in real LLMs |

> **Key Scientific Finding:** Real pretrained `Qwen2.5` embeddings exhibit strong feature superposition: post-hoc INLP + noise disrupts the soft-token geometry required by the frozen `1.5B` decoder (`100% -> 20%`).


## Latent Space Visualization (PCA Before vs. After GRL)

![Neuralese PCA](results/neuralese_pca_comparison.png)

## Privacy-Utility Trade-off Curve

![Privacy-Utility Trade-off](results/privacy_utility_tradeoff.png)

## Bottleneck Sensitivity (K-Sweep)

| Latent Tokens (K) | Compression Ratio | Task Accuracy |
| :---: | :---: | :---: |
| K = 4 | 9.0x | 100.00% |
| K = 8 | 4.38x | 100.00% |
| K = 16 | 2.25x | 100.00% |

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| POST | `/neuralese/transmit` | Runs guarded latent transmission & post-hoc probe |
| GET | `/health` | Service liveness & protocol check |

## Live API Demo

![Swagger UI](docs/swagger_ui.png)

## Quickstart

```bash
pip install -r requirements.txt
ruff check src tests notebooks && mypy src tests && pytest
PYTHONPATH=src python src/evaluation/experiment_runner.py
PYTHONPATH=src uvicorn api.main:app --host 127.0.0.1 --port 8005
docker build -t neuralese-bridge . && docker run -p 8005:8005 neuralese-bridge
```

## Repository Structure

```text
latent-neuralese-bridge/
├── notebooks/train_qwen_colab.py   # Real Qwen2.5-0.5B -> 1.5B Colab T4 pipeline
├── results/                        # PCA visualization & JSON benchmark metrics
├── src/
│   ├── api/main.py                 # FastAPI live neuralese probe & lifespan warmup
│   ├── data/reasoning_dataset.py   # Orthogonal task & private attribute generator
│   ├── evaluation/                 # 5-config benchmark, INLP projection & K-sweep
│   └── models/                     # Perceiver bridge, GRL, verifier & post-hoc auditor
├── Dockerfile                      # Production container image
└── tests/                          # Pytest suite (gradients, shapes, API)
```

> **Reproducibility:** Both the 3-seed CPU benchmark (`src/evaluation/experiment_runner.py`) and the T4 GPU `Qwen2.5-0.5B -> 1.5B` pipeline (`notebooks/train_qwen_colab.py`) are fully reproducible.
## Configuration

| Variable | Description | Default |
| :--- | :--- | :--- |
| `SCOUT_DIM` | Hidden dimension of Scout model (Qwen2.5-0.5B) | `896` |
| `EXECUTOR_DIM` | Hidden dimension of Executor model (Qwen2.5-1.5B) | `1536` |
| `NUM_LATENT_TOKENS` | Fixed number of neuralese soft vectors (K) | `8` |
| `LAMBDA_MAX` | Peak adversarial GRL penalty weight | `1.0` |

## Security & Privacy Threat Model

| Attack / Failure Vector | Mitigation Control | Module |
| :--- | :--- | :--- |
| Steganographic Attribute Leakage | DANN Gradient Reversal + 3-step INLP + DP noise | src/models/bridge.py |
| Non-Linear Probe Evasion | Asymmetric Post-Hoc Audit (MLP + Random Forest) | src/models/auditor.py |
| Sequence-Length Side-Channel | Perceiver Cross-Attention Pooler (fixed K tokens) | src/models/bridge.py |
| Representation Collapse | RMSNorm + learnable scale + batch cosine diversity | src/models/bridge.py |

## Security & License

Mitigates steganographic leakage, non-linear probe evasion, sequence-length side-channels, and representation collapse (see [SECURITY.md](SECURITY.md)). Licensed under [Apache 2.0](LICENSE).
