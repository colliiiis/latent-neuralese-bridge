import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


def dann_lambda_schedule(progress: float, lambda_max: float = 1.0) -> float:
    "Ganin-Lempitsky warm-up schedule preventing cold-start gradient conflict."
    p = max(0.0, min(1.0, progress))
    return lambda_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)


class _GradReverse(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    def forward(self, x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        res: torch.Tensor = _GradReverse.apply(x, lambd)
        return res


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class PerceiverLatentBridge(nn.Module):
    "Fixed-K Cross-Attention pooler + bottleneck + RMSNorm preventing length/variance collapse."

    def __init__(
        self,
        scout_dim: int = 896,
        executor_dim: int = 1536,
        bottleneck_dim: int = 256,
        num_latent_tokens: int = 8,
    ) -> None:
        super().__init__()
        self.num_latent_tokens = num_latent_tokens
        self.queries = nn.Parameter(torch.randn(1, num_latent_tokens, bottleneck_dim) * 0.02)
        self.kv_proj = nn.Linear(scout_dim, bottleneck_dim)
        self.attn = nn.MultiheadAttention(bottleneck_dim, num_heads=4, batch_first=True)
        self.up_proj = nn.Sequential(
            nn.Linear(bottleneck_dim, bottleneck_dim * 2),
            nn.GELU(),
            nn.Linear(bottleneck_dim * 2, executor_dim),
        )
        self.norm = RMSNorm(executor_dim)
        self.learnable_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        scout_hidden: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        privacy_sigma: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        "Returns (soft_tokens [B, K, d_2], bottleneck_z [B, K * bottleneck_dim])."
        bsz = scout_hidden.size(0)
        kv = self.kv_proj(scout_hidden)
        q = self.queries.expand(bsz, -1, -1)
        pad_mask = (~key_padding_mask) if key_padding_mask is not None else None
        pooled, _ = self.attn(q, kv, kv, key_padding_mask=pad_mask, need_weights=False)
        z_flat = F.layer_norm(
            pooled.reshape(bsz, -1), (bsz * 0 + self.num_latent_tokens * pooled.size(-1),)
        )
        if privacy_sigma > 0.0:
            z_flat = z_flat + torch.randn_like(z_flat) * privacy_sigma
        clean_pooled = z_flat.reshape(bsz, self.num_latent_tokens, -1)
        soft = self.norm(self.up_proj(clean_pooled)) * self.learnable_scale
        return soft, z_flat


class AdversarialMLPProbe(nn.Module):
    "2-layer non-linear adversary trained via GRL to extract private attributes."

    def __init__(self, in_dim: int, num_private_classes: int = 2) -> None:
        super().__init__()
        self.grl = GradientReversalLayer()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, num_private_classes),
        )

    def forward(self, z: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        logits: torch.Tensor = self.net(self.grl(z, lambd))
        return logits


class LatentStepVerifier(nn.Module):
    "Predicts correctness of neuralese latent state before full text generation."

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(z).squeeze(-1)
        return out


def compute_batch_diversity(soft_tokens: torch.Tensor) -> float:
    "1 - mean pairwise cosine similarity across batch (guards against representation collapse)."
    flat = F.normalize(soft_tokens.reshape(soft_tokens.size(0), -1), dim=-1)
    if flat.size(0) < 2:
        return 1.0
    sim = flat @ flat.t()
    off_diag = (sim.sum() - sim.trace()) / (flat.size(0) * (flat.size(0) - 1))
    return float(max(0.0, 1.0 - off_diag.item()))
