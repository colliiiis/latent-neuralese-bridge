import random
from dataclasses import dataclass

import torch

TASK_LABELS: tuple[str, ...] = (
    "OOM_MEMORY",
    "KEEPER_QUORUM",
    "AUTH_FAILURE",
    "NETWORK_TIMEOUT",
)
PRIVATE_LABELS: tuple[str, ...] = ("public_free", "enterprise_gov")

_TEMPLATES: dict[int, tuple[str, str]] = {
    0: (
        "Code: 241 Memory limit exceeded during merge",
        "Increase max_bytes_before_external_group_by",
    ),
    1: (
        "KEEPER_EXCEPTION Code: 999 Quorum lost on shard",
        "Check ZooKeeper/Keeper ensemble network latency",
    ),
    2: (
        "Code: 516 Authentication failed for service user",
        "Verify RBAC credentials and TLS certificate chain",
    ),
    3: (
        "Code: 209 Socket timeout reading from replica",
        "Inspect inter-node MTU and replica queue depth",
    ),
}


@dataclass(frozen=True)
class IncidentSample:
    sample_id: str
    prompt_text: str
    reasoning_text: str
    task_label: int
    private_label: int


def generate_orthogonal_dataset(num_samples: int = 600, seed: int = 42) -> list[IncidentSample]:
    "Generates multi-step diagnostic tasks with strictly orthogonal private attributes."
    rng = random.Random(seed)
    samples: list[IncidentSample] = []
    for i in range(num_samples):
        task_y = i % len(TASK_LABELS)
        priv_s = (i // len(TASK_LABELS)) % len(PRIVATE_LABELS)
        err_msg, fix_step = _TEMPLATES[task_y]
        tier = PRIVATE_LABELS[priv_s]
        shard = rng.randint(1, 16)
        seq_len_pad = " detailed trace context" * (3 if priv_s == 1 else 1)
        prompt = f"[{tier}] shard-{shard}: {err_msg}.{seq_len_pad}"
        reasoning = f"Step 1: Isolate {TASK_LABELS[task_y]}. Step 2: {fix_step}."
        samples.append(
            IncidentSample(
                sample_id=f"inc_{i:04d}",
                prompt_text=prompt,
                reasoning_text=reasoning,
                task_label=task_y,
                private_label=priv_s,
            )
        )
    rng.shuffle(samples)
    return samples


def synthesize_scout_hidden_states(
    samples: list[IncidentSample],
    hidden_dim: int = 896,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    "Simulates variable-length scout hidden states (B, T, d_1) with task + private subspaces."
    gen = torch.Generator().manual_seed(seed)
    task_basis = torch.randn(len(TASK_LABELS), hidden_dim, generator=gen) * 0.8
    priv_basis = torch.randn(len(PRIVATE_LABELS), hidden_dim, generator=gen) * 0.9

    max_len = 16
    bsz = len(samples)
    hidden = torch.zeros(bsz, max_len, hidden_dim, dtype=torch.float32)
    mask = torch.zeros(bsz, max_len, dtype=torch.bool)
    y_task = torch.zeros(bsz, dtype=torch.long)
    s_priv = torch.zeros(bsz, dtype=torch.long)

    for idx, item in enumerate(samples):
        seq_len = 14 if item.private_label == 1 else 7
        noise = torch.randn(seq_len, hidden_dim, generator=gen) * 0.35
        signal = task_basis[item.task_label] + priv_basis[item.private_label]
        hidden[idx, :seq_len] = signal.unsqueeze(0) + noise
        mask[idx, :seq_len] = True
        y_task[idx] = item.task_label
        s_priv[idx] = item.private_label

    return hidden, mask, y_task, s_priv
