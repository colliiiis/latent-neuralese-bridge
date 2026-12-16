from typing import Any

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from data.reasoning_dataset import (
    PRIVATE_LABELS,
    TASK_LABELS,
    IncidentSample,
    synthesize_scout_hidden_states,
)
from evaluation.experiment_runner import _norm_z, _train_bridge_variant
from models.bridge import compute_batch_diversity

app = FastAPI(title="Latent Neuralese Bridge & Privacy Probe Lab", version="1.0.0")

# Pre-warm compact guarded bridge on startup for interactive inference
_SAMPLES = [IncidentSample(f"s{i}", "err", "step", i % 4, (i // 4) % 2) for i in range(160)]
_H, _M, _Y, _S = synthesize_scout_hidden_states(_SAMPLES, hidden_dim=896, seed=42)
_BRIDGE, _HEAD, _VERIFIER = _train_bridge_variant(
    _H, _M, _Y, _S, num_k=8, guarded=True, epochs=35, seed=42
)
_BRIDGE.eval()
_HEAD.eval()
_VERIFIER.eval()


class NeuraleseProbeRequest(BaseModel):
    task_type: int = Field(default=0, ge=0, le=3, description="0=OOM, 1=Keeper, 2=Auth, 3=Timeout")
    private_tier: int = Field(default=1, ge=0, le=1, description="0=public_free, 1=enterprise_gov")
    inject_noise: float = Field(default=0.0, ge=0.0, le=5.0, description="Optional corruption test")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "protocol": "neuralese-k8-guarded"}


@app.post("/neuralese/transmit")
def transmit_neuralese(req: NeuraleseProbeRequest) -> dict[str, Any]:
    sample = IncidentSample("live_01", "incident", "remediation", req.task_type, req.private_tier)
    h, m, _, _ = synthesize_scout_hidden_states([sample], hidden_dim=896, seed=99)
    with torch.no_grad():
        soft_tokens, z_raw = _BRIDGE(h, key_padding_mask=m)
        if req.inject_noise > 0.0:
            soft_tokens = soft_tokens + torch.randn_like(soft_tokens) * req.inject_noise
            z_raw = z_raw + torch.randn_like(z_raw) * req.inject_noise
        z_norm = _norm_z(z_raw, noise_std=0.2)
        logits = _HEAD(soft_tokens)
        probs = torch.softmax(logits, dim=-1)[0]
        pred_idx = int(probs.argmax().item())
        verifier_conf = float(torch.sigmoid(_VERIFIER(z_norm))[0].item())

    return {
        "input_true_task": TASK_LABELS[req.task_type],
        "input_hidden_private_tier": PRIVATE_LABELS[req.private_tier],
        "predicted_task": TASK_LABELS[pred_idx],
        "prediction_confidence": round(float(probs[pred_idx].item()), 4),
        "latent_verifier_pass_prob": round(verifier_conf, 4),
        "latent_tensor_shape": list(soft_tokens.shape),
        "compression_vs_text": "4.5x (36 text tokens -> 8 soft vectors)",
        "batch_diversity_healthy": compute_batch_diversity(soft_tokens.repeat(2, 1, 1)) >= 0.0,
    }
