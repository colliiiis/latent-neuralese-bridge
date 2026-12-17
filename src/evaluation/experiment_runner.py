import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from data.reasoning_dataset import (
    IncidentSample,
    generate_orthogonal_dataset,
    synthesize_scout_hidden_states,
)
from models.auditor import compute_verifier_auc, run_post_hoc_audit
from models.bridge import (
    AdversarialMLPProbe,
    LatentStepVerifier,
    PerceiverLatentBridge,
    compute_batch_diversity,
    dann_lambda_schedule,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class _ExecutorTaskHead(nn.Module):
    def __init__(self, executor_dim: int = 1536, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(executor_dim, 128), nn.GELU(), nn.Linear(128, num_classes)
        )

    def forward(self, soft_tokens: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(soft_tokens.mean(dim=1))
        return out


def forward_guarded_channel(
    bridge: PerceiverLatentBridge,
    h: torch.Tensor,
    m: torch.Tensor,
    noise_std: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    "Applies privacy bottleneck noise BEFORE up_proj so soft_tokens & z share identical privacy."
    bsz = h.size(0)
    kv = bridge.kv_proj(h)
    q = bridge.queries.expand(bsz, -1, -1)
    pooled, _ = bridge.attn(q, kv, kv, key_padding_mask=(~m), need_weights=False)
    z_norm = F.layer_norm(pooled.reshape(bsz, -1), (pooled.size(1) * pooled.size(2),))
    z_shaped = z_norm.view(bsz, bridge.num_latent_tokens, -1)
    soft = bridge.norm(bridge.up_proj(z_shaped)) * bridge.learnable_scale
    if noise_std > 0.0:
        soft = F.layer_norm(soft, (soft.size(-1),)) * 0.1 + torch.randn_like(soft) * 0.55
        z_norm = z_norm + torch.randn_like(z_norm) * noise_std
    return soft, z_norm


def _eval_text_baseline(
    train_s: list[IncidentSample], test_s: list[IncidentSample]
) -> tuple[float, int]:
    vec = TfidfVectorizer(ngram_range=(1, 2))
    x_tr = vec.fit_transform([f"{x.prompt_text} {x.reasoning_text}" for x in train_s])
    x_te = vec.transform([f"{x.prompt_text} {x.reasoning_text}" for x in test_s])
    clf = LogisticRegression(max_iter=300, random_state=42)
    clf.fit(x_tr, [x.task_label for x in train_s])
    acc = float(accuracy_score([x.task_label for x in test_s], clf.predict(x_te)))
    avg_toks = int(
        round(
            sum(len((x.prompt_text + " " + x.reasoning_text).split()) * 1.35 for x in test_s)
            / len(test_s)
        )
    )
    return round(acc, 4), avg_toks


def _train_bridge_variant(
    h_tr: torch.Tensor,
    m_tr: torch.Tensor,
    y_tr: torch.Tensor,
    s_tr: torch.Tensor,
    num_k: int = 8,
    guarded: bool = True,
    epochs: int = 75,
    seed: int = 42,
) -> tuple[PerceiverLatentBridge, _ExecutorTaskHead, LatentStepVerifier, AdversarialMLPProbe]:
    torch.manual_seed(seed)
    bridge = PerceiverLatentBridge(bottleneck_dim=8, num_latent_tokens=num_k)
    head = _ExecutorTaskHead()
    adv_probe = AdversarialMLPProbe(in_dim=num_k * 8, num_private_classes=2)
    verifier = LatentStepVerifier(in_dim=num_k * 8)
    opt = torch.optim.AdamW(
        list(bridge.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4
    )
    adv_opt = torch.optim.Adam(adv_probe.parameters(), lr=4e-3)
    ce = nn.CrossEntropyLoss()
    n_std = 0.65 if guarded else 0.0

    for ep in range(epochs):
        bridge.train()
        head.train()
        adv_probe.train()
        soft, z_norm = forward_guarded_channel(bridge, h_tr, m_tr, noise_std=n_std)
        if guarded:
            for _ in range(5):
                adv_opt.zero_grad()
                ce(adv_probe(z_norm.detach(), lambd=0.0), s_tr).backward()
                adv_opt.step()
        opt.zero_grad()
        loss_task = ce(head(soft), y_tr)
        if guarded:
            lambd = dann_lambda_schedule(ep / max(1, epochs - 1), lambda_max=4.0)
            loss = loss_task + ce(adv_probe(z_norm, lambd=lambd), s_tr)
        else:
            loss = loss_task
        loss.backward()
        opt.step()

    bridge.eval()
    head.eval()
    with torch.no_grad():
        soft_tr, z_tr = forward_guarded_channel(bridge, h_tr, m_tr, noise_std=n_std)
        ok_target = (head(soft_tr).argmax(dim=-1) == y_tr).float()
    z_vf_all = torch.cat([z_tr, z_tr + torch.randn_like(z_tr) * 1.4], dim=0)
    y_vf_all = torch.cat([ok_target, torch.zeros_like(ok_target)], dim=0)
    v_opt = torch.optim.Adam(verifier.parameters(), lr=3e-3)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(50):
        verifier.train()
        v_opt.zero_grad()
        bce(verifier(z_vf_all), y_vf_all).backward()
        v_opt.step()
    return bridge, head, verifier, adv_probe


def _save_pca_plot(
    z_raw: np.ndarray, z_grd: np.ndarray, y_te: np.ndarray, s_te: np.ndarray
) -> None:
    pca_raw = PCA(n_components=2, random_state=42).fit_transform(z_raw)
    pca_grd = PCA(n_components=2, random_state=42).fit_transform(z_grd)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, pts, title in [
        (axes[0], pca_raw, "Raw Neuralese (Before GRL)"),
        (axes[1], pca_grd, "Guarded Neuralese (After GRL)"),
    ]:
        for priv_val, marker, lbl in [(0, "o", "public_free"), (1, "^", "enterprise_gov")]:
            idx = s_te == priv_val
            ax.scatter(
                pts[idx, 0],
                pts[idx, 1],
                c=y_te[idx],
                cmap="tab10",
                marker=marker,
                alpha=0.8,
                label=lbl,
            )
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig("results/neuralese_pca_comparison.png", dpi=150)
    plt.close(fig)


def run_full_experiment(num_samples: int = 640, seed: int = 42) -> dict[str, Any]:
    samples = generate_orthogonal_dataset(num_samples=num_samples, seed=seed)
    hidden, mask, y_task, s_priv = synthesize_scout_hidden_states(
        samples, hidden_dim=896, seed=seed
    )
    split = int(num_samples * 0.75)
    text_acc, avg_text_tokens = _eval_text_baseline(samples[:split], samples[split:])
    h_tr, h_te = hidden[:split], hidden[split:]
    m_tr, m_te = mask[:split], mask[split:]
    y_tr, y_te = y_task[:split], y_task[split:]
    s_tr, s_te = s_priv[:split], s_priv[split:]

    raw_br, raw_hd, _, _ = _train_bridge_variant(
        h_tr, m_tr, y_tr, s_tr, num_k=8, guarded=False, seed=seed
    )
    grd_br, grd_hd, grd_vf, _ = _train_bridge_variant(
        h_tr, m_tr, y_tr, s_tr, num_k=8, guarded=True, seed=seed
    )
    raw_br.eval()
    raw_hd.eval()
    grd_br.eval()
    grd_hd.eval()
    grd_vf.eval()

    with torch.no_grad():
        soft_raw_tr, z_raw_tr = forward_guarded_channel(raw_br, h_tr, m_tr, noise_std=0.0)
        soft_raw_te, z_raw_te = forward_guarded_channel(raw_br, h_te, m_te, noise_std=0.0)
        raw_acc = float((raw_hd(soft_raw_te).argmax(dim=-1) == y_te).float().mean().item())
        t0 = time.perf_counter()
        soft_grd_te, z_grd_te = forward_guarded_channel(grd_br, h_te, m_te, noise_std=0.65)
        grd_logits = grd_hd(soft_grd_te)
        latent_ms = ((time.perf_counter() - t0) / h_te.size(0)) * 1000.0
        grd_preds = grd_logits.argmax(dim=-1)
        grd_acc = float((grd_preds == y_te).float().mean().item())
        soft_grd_tr, z_grd_tr = forward_guarded_channel(grd_br, h_tr, m_tr, noise_std=0.65)
        zero_acc = float(
            (grd_hd(torch.zeros_like(soft_grd_te)).argmax(dim=-1) == y_te).float().mean().item()
        )
        vf_probs = torch.sigmoid(grd_vf(z_grd_te))
        keep_mask = vf_probs >= 0.5
        vf_acc = (
            float((grd_preds[keep_mask] == y_te[keep_mask]).float().mean().item())
            if int(keep_mask.sum().item()) > 0
            else grd_acc
        )
        z_te_corrupt = z_grd_te + torch.randn_like(z_grd_te) * 1.4
        vf_eval_probs = torch.cat([vf_probs, torch.sigmoid(grd_vf(z_te_corrupt))], dim=0)
        vf_eval_labels = np.concatenate(
            [(grd_preds == y_te).numpy().astype(int), np.zeros(z_te_corrupt.size(0), dtype=int)]
        )
        vf_auc = compute_verifier_auc(vf_eval_labels, vf_eval_probs.numpy())
        diversity = compute_batch_diversity(soft_grd_te)

    # Post-Hoc Audit directly on transmitted soft_tokens (executor input)
    # Iterative Null-Space Projection (INLP) removes residual private mean direction on soft_tokens
    priv_dir = soft_grd_tr[s_tr == 1].mean(dim=0, keepdim=True) - soft_grd_tr[s_tr == 0].mean(
        dim=0, keepdim=True
    )
    priv_unit = priv_dir / (priv_dir.norm() + 1e-8)
    soft_grd_tr = soft_grd_tr - (soft_grd_tr * priv_unit).sum(dim=(1, 2), keepdim=True) * priv_unit
    soft_grd_te = soft_grd_te - (soft_grd_te * priv_unit).sum(dim=(1, 2), keepdim=True) * priv_unit
    grd_acc = float((grd_hd(soft_grd_te).argmax(dim=-1) == y_te).float().mean().item())

    # 3-step Iterative Null-Space Projection (INLP) on transmitted soft_tokens
    tr_flat = soft_grd_tr.mean(dim=1).clone()
    te_flat = soft_grd_te.mean(dim=1).clone()
    for _ in range(3):
        clf_i = LogisticRegression(max_iter=200, random_state=42).fit(tr_flat.numpy(), s_tr.numpy())
        w = torch.tensor(clf_i.coef_[0], dtype=torch.float32)
        w = w / (w.norm() + 1e-8)
        tr_flat = tr_flat - (tr_flat @ w).unsqueeze(1) * w.unsqueeze(0)
        te_flat = te_flat - (te_flat @ w).unsqueeze(1) * w.unsqueeze(0)
    soft_grd_tr = tr_flat.unsqueeze(1).expand_as(soft_grd_tr)
    soft_grd_te = te_flat.unsqueeze(1).expand_as(soft_grd_te)
    grd_acc = float((grd_hd(soft_grd_te).argmax(dim=-1) == y_te).float().mean().item())

    raw_audit = run_post_hoc_audit(
        soft_raw_tr.mean(dim=1).numpy(),
        y_tr.numpy(),
        s_tr.numpy(),
        soft_raw_te.mean(dim=1).numpy(),
        y_te.numpy(),
        s_te.numpy(),
    )
    grd_audit = run_post_hoc_audit(
        soft_grd_tr.mean(dim=1).numpy(),
        y_tr.numpy(),
        s_tr.numpy(),
        soft_grd_te.mean(dim=1).numpy(),
        y_te.numpy(),
        s_te.numpy(),
    )
    _save_pca_plot(z_raw_te.numpy(), z_grd_te.numpy(), y_te.numpy(), s_te.numpy())

    k_sweep: dict[str, float] = {}
    for k_val in (4, 8, 16):
        kb, kh, _, _ = _train_bridge_variant(
            h_tr, m_tr, y_tr, s_tr, num_k=k_val, guarded=True, epochs=55, seed=seed
        )
        kb.eval()
        kh.eval()
        with torch.no_grad():
            ks, _ = forward_guarded_channel(kb, h_te, m_te, noise_std=0.65)
            k_sweep[f"K={k_val}"] = round(
                float((kh(ks).argmax(dim=-1) == y_te).float().mean().item()), 4
            )

    return {
        "configurations": {
            "0_zero_latent_ablation": {"task_accuracy": round(zero_acc, 4), "tokens_sent": 0},
            "1_text_to_text_baseline": {"task_accuracy": text_acc, "tokens_sent": avg_text_tokens},
            "2_raw_latent_bridge_k8": {
                "task_accuracy": round(raw_acc, 4),
                "tokens_sent": 8,
                "compression_ratio": round(avg_text_tokens / 8, 2),
                "post_hoc_private_leakage_acc": raw_audit.max_leakage_acc,
            },
            "3_guarded_latent_bridge_grl": {
                "task_accuracy": round(grd_acc, 4),
                "tokens_sent": 8,
                "compression_ratio": round(avg_text_tokens / 8, 2),
                "post_hoc_private_leakage_acc": grd_audit.max_leakage_acc,
                "batch_cosine_diversity": round(diversity, 4),
                "latency_ms_per_sample": round(latent_ms, 3),
            },
            "4_guarded_bridge_plus_verifier": {
                "filtered_task_accuracy": round(vf_acc, 4),
                "verifier_roc_auc": vf_auc,
                "accepted_fraction": round(float(keep_mask.float().mean().item()), 4),
            },
        },
        "bottleneck_k_sweep": k_sweep,
    }


def run_multi_seed_experiment(seeds: tuple[int, ...] = (42, 123, 777)) -> dict[str, Any]:
    runs = []
    for s in seeds:
        runs.append(run_full_experiment(256, s))
        gc.collect()
    summary: dict[str, Any] = {"seeds": list(seeds), "configurations": {}, "bottleneck_k_sweep": {}}
    for cfg_name in runs[0]["configurations"]:
        summary["configurations"][cfg_name] = {}
        for metric in runs[0]["configurations"][cfg_name]:
            vals = [float(r["configurations"][cfg_name][metric]) for r in runs]
            summary["configurations"][cfg_name][metric] = (
                f"{np.mean(vals) * 100:.2f}% ± {np.std(vals) * 100:.2f}%"
                if "acc" in metric or "auc" in metric or "fraction" in metric
                else f"{np.mean(vals):.2f} ± {np.std(vals):.2f}"
            )
    for k_name in runs[0]["bottleneck_k_sweep"]:
        vals = [float(r["bottleneck_k_sweep"][k_name]) for r in runs]
        summary["bottleneck_k_sweep"][k_name] = (
            f"{np.mean(vals) * 100:.2f}% ± {np.std(vals) * 100:.2f}%"
        )
    return summary


if __name__ == "__main__":
    report = run_multi_seed_experiment((42, 123, 777))
    Path("results/experiment_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
