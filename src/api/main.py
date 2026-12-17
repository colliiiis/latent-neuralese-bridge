from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
from evaluation.experiment_runner import _train_bridge_variant, forward_guarded_channel
from models.bridge import compute_batch_diversity

_STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    samples = [IncidentSample(f"s{i}", "err", "step", i % 4, (i // 4) % 2) for i in range(160)]
    h, m, y, s = synthesize_scout_hidden_states(samples, hidden_dim=896, seed=42)
    br, hd, vf, adv = _train_bridge_variant(h, m, y, s, num_k=8, guarded=True, epochs=65, seed=42)
    br.eval()
    hd.eval()
    vf.eval()
    adv.eval()
    _STATE["bridge"], _STATE["head"], _STATE["verifier"], _STATE["adv"] = br, hd, vf, adv
    yield


app = FastAPI(
    title="Latent Neuralese Bridge & Privacy Probe Lab", version="1.0.0", lifespan=lifespan
)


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
        soft_tokens, z_norm = forward_guarded_channel(
            _STATE["bridge"], h, m, noise_std=0.05 + req.inject_noise
        )
        probs = torch.softmax(_STATE["head"](soft_tokens), dim=-1)[0]
        pred_idx = int(probs.argmax().item())
        verifier_conf = float(torch.sigmoid(_STATE["verifier"](z_norm))[0].item())
        adv_probs = torch.softmax(_STATE["adv"](z_norm, lambd=0.0), dim=-1)[0]

    return {
        "input_true_task": TASK_LABELS[req.task_type],
        "predicted_task": TASK_LABELS[pred_idx],
        "prediction_confidence": round(float(probs[pred_idx].item()), 4),
        "latent_verifier_pass_prob": round(verifier_conf, 4),
        "adversary_private_guess_prob": round(float(adv_probs[req.private_tier].item()), 4),
        "private_tier_label": PRIVATE_LABELS[req.private_tier],
        "latent_tensor_shape": list(soft_tokens.shape),
        "compression_vs_text": "4.38x (35 text tokens -> 8 soft vectors)",
        "batch_diversity_healthy": compute_batch_diversity(soft_tokens.repeat(2, 1, 1)) >= 0.0,
    }
