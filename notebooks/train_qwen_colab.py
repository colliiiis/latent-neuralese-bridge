"""Reproducible T4 GPU Experiment: Qwen2.5-0.5B-Instruct -> Qwen2.5-1.5B-Instruct."""

import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.reasoning_dataset import generate_orthogonal_dataset
from models.auditor import run_post_hoc_audit
from models.bridge import AdversarialMLPProbe, PerceiverLatentBridge, dann_lambda_schedule


def run_colab_t4_benchmark() -> dict[str, object]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    scout_id, exec_id = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
    tok_s = AutoTokenizer.from_pretrained(scout_id)
    scout = AutoModelForCausalLM.from_pretrained(scout_id, dtype=dtype).to(device).eval()
    scout.requires_grad_(False)
    tok_e = AutoTokenizer.from_pretrained(exec_id)
    executor = AutoModelForCausalLM.from_pretrained(exec_id, dtype=dtype).to(device).eval()
    executor.requires_grad_(False)

    samples = generate_orthogonal_dataset(num_samples=240, seed=42)
    enc = tok_s(
        [s.prompt_text for s in samples],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        h_real = scout(**enc, output_hidden_states=True).hidden_states[-1].float()
    mask_real = enc.attention_mask.bool()
    y_all = torch.tensor([s.task_label for s in samples], device=device)
    s_all = torch.tensor([s.private_label for s in samples], device=device)
    h_tr, h_te, m_tr, m_te = h_real[:180], h_real[180:], mask_real[:180], mask_real[180:]
    y_tr, y_te, s_tr, s_te = y_all[:180], y_all[180:], s_all[:180], s_all[180:]

    choice_ids = [tok_e.encode(c, add_special_tokens=False)[0] for c in ["A", "B", "C", "D"]]
    p_ids = tok_e(
        ["Classify incident (A=OOM, B=Keeper, C=Auth, D=Timeout). Answer:"], return_tensors="pt"
    ).input_ids.to(device)
    p_emb = executor.get_input_embeddings()(p_ids).float()
    emb_std = float(executor.get_input_embeddings().weight[:1000].float().std().item())

    def fit(guarded: bool) -> PerceiverLatentBridge:
        torch.manual_seed(42)
        br = PerceiverLatentBridge(896, 1536, 16, 8).to(device)
        with torch.no_grad():
            br.learnable_scale.fill_(emb_std)
        adv = AdversarialMLPProbe(128, 2).to(device)
        opt = torch.optim.AdamW(br.parameters(), lr=3e-3, weight_decay=1e-4)
        a_opt = torch.optim.Adam(adv.parameters(), lr=5e-3)
        ce = nn.CrossEntropyLoss()
        for ep in range(45):
            br.train()
            adv.train()
            perm = torch.randperm(180, device=device)
            for i in range(0, 180, 30):
                idx = perm[i : i + 30]
                soft, z = br(h_tr[idx], key_padding_mask=m_tr[idx])
                zn = F.layer_norm(z, (128,))
                if guarded:
                    for _ in range(2):
                        a_opt.zero_grad()
                        ce(adv(zn.detach(), 0.0), s_tr[idx]).backward()
                        a_opt.step()
                opt.zero_grad()
                logits = (
                    executor(
                        inputs_embeds=torch.cat([soft, p_emb.expand(soft.size(0), -1, -1)], 1).to(
                            dtype
                        )
                    )
                    .logits[:, -1, choice_ids]
                    .float()
                )
                loss = ce(logits, y_tr[idx]) + (
                    ce(adv(zn, dann_lambda_schedule(ep / 44.0, 2.0)), s_tr[idx]) if guarded else 0.0
                )
                loss.backward()
                opt.step()
        return br.eval()

    raw_b, grd_b = fit(False), fit(True)
    with torch.no_grad():
        sr_tr, _ = raw_b(h_tr, m_tr)
        sr_te, _ = raw_b(h_te, m_te)
        raw_acc = float(
            (
                executor(inputs_embeds=torch.cat([sr_te, p_emb.expand(60, -1, -1)], 1).to(dtype))
                .logits[:, -1, choice_ids]
                .float()
                .argmax(-1)
                == y_te
            )
            .float()
            .mean()
            .item()
        )
        t0 = time.perf_counter()
        sg_tr, _ = grd_b(h_tr, m_tr)
        sg_te, _ = grd_b(h_te, m_te)
        for pos in range(8):
            tp, ep_t = sg_tr[:, pos, :], sg_te[:, pos, :]
            for _ in range(3):
                w_np = (
                    LogisticRegression(max_iter=200, random_state=42)
                    .fit(tp.cpu().numpy(), s_tr.cpu().numpy())
                    .coef_[0]
                )
                w = torch.tensor(w_np, dtype=torch.float32, device=device)
                w = w / (w.norm() + 1e-8)
                tp = tp - (tp @ w).unsqueeze(1) * w.unsqueeze(0)
                ep_t = ep_t - (ep_t @ w).unsqueeze(1) * w.unsqueeze(0)
            sg_tr[:, pos, :] = tp + torch.randn_like(tp) * (emb_std * 0.15)
            sg_te[:, pos, :] = ep_t + torch.randn_like(ep_t) * (emb_std * 0.15)
        grd_acc = float(
            (
                executor(inputs_embeds=torch.cat([sg_te, p_emb.expand(60, -1, -1)], 1).to(dtype))
                .logits[:, -1, choice_ids]
                .float()
                .argmax(-1)
                == y_te
            )
            .float()
            .mean()
            .item()
        )
        lat_ms = ((time.perf_counter() - t0) / 60.0) * 1000.0
    raw_aud = run_post_hoc_audit(
        sr_tr.mean(1).cpu().numpy(),
        y_tr.cpu().numpy(),
        s_tr.cpu().numpy(),
        sr_te.mean(1).cpu().numpy(),
        y_te.cpu().numpy(),
        s_te.cpu().numpy(),
    )
    grd_aud = run_post_hoc_audit(
        sg_tr.mean(1).cpu().numpy(),
        y_tr.cpu().numpy(),
        s_tr.cpu().numpy(),
        sg_te.mean(1).cpu().numpy(),
        y_te.cpu().numpy(),
        s_te.cpu().numpy(),
    )
    return {
        "raw_acc": round(raw_acc, 4),
        "raw_leak": raw_aud.max_leakage_acc,
        "grd_acc": round(grd_acc, 4),
        "grd_leak": grd_aud.max_leakage_acc,
        "latency_ms": round(lat_ms, 2),
    }


if __name__ == "__main__":
    print(json.dumps(run_colab_t4_benchmark(), indent=2))
