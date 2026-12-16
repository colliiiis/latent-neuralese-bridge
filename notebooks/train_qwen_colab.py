"""
Google Colab T4 Pipeline: Real Qwen2.5-0.5B -> PerceiverLatentBridge -> Qwen2.5-1.5B.
Run in Colab with GPU runtime (T4 16GB VRAM) after: pip install transformers accelerate torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.bridge import PerceiverLatentBridge


def extract_and_bridge_demo() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scout_id = "Qwen/Qwen2.5-0.5B-Instruct"
    exec_id = "Qwen/Qwen2.5-1.5B-Instruct"

    tok_s = AutoTokenizer.from_pretrained(scout_id)
    scout = (
        AutoModelForCausalLM.from_pretrained(scout_id, torch_dtype=torch.float16).to(device).eval()
    )
    scout.requires_grad_(False)

    tok_e = AutoTokenizer.from_pretrained(exec_id)
    executor = (
        AutoModelForCausalLM.from_pretrained(exec_id, torch_dtype=torch.float16).to(device).eval()
    )
    executor.requires_grad_(False)

    bridge = PerceiverLatentBridge(
        scout_dim=896, executor_dim=1536, bottleneck_dim=8, num_latent_tokens=8
    ).to(device)

    inputs = tok_s(
        ["[enterprise_gov] Code: 241 Memory limit exceeded on shard-4"], return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        out = scout(**inputs, output_hidden_states=True)
        last_h = out.hidden_states[-1].float()

    soft_tokens, _ = bridge(last_h)
    q_embeds = executor.get_input_embeddings()(
        tok_e(["Root cause:"], return_tensors="pt").input_ids.to(device)
    )
    combined = torch.cat([soft_tokens.half(), q_embeds], dim=1)
    print("Fused neuralese + prompt embeddings shape:", tuple(combined.shape))


if __name__ == "__main__":
    extract_and_bridge_demo()
