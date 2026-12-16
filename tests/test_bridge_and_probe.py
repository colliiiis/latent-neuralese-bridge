import torch

from data.reasoning_dataset import generate_orthogonal_dataset, synthesize_scout_hidden_states
from models.bridge import (
    GradientReversalLayer,
    LatentStepVerifier,
    PerceiverLatentBridge,
    compute_batch_diversity,
    dann_lambda_schedule,
)


def test_gradient_reversal_layer_negates_backward_gradients() -> None:
    grl = GradientReversalLayer()
    x = torch.ones(4, 16, requires_grad=True)
    out = grl(x, lambd=0.75)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.full_like(x, -0.75))
    assert dann_lambda_schedule(0.0) == 0.0
    assert dann_lambda_schedule(1.0) > 0.98


def test_perceiver_bridge_fixed_k_and_diversity() -> None:
    samples = generate_orthogonal_dataset(num_samples=32, seed=7)
    hidden, mask, _, _ = synthesize_scout_hidden_states(samples, hidden_dim=896, seed=7)
    bridge = PerceiverLatentBridge(
        scout_dim=896, executor_dim=1536, bottleneck_dim=256, num_latent_tokens=8
    )
    soft_tokens, z_flat = bridge(hidden, key_padding_mask=mask)

    assert soft_tokens.shape == (32, 8, 1536)
    assert z_flat.shape == (32, 8 * 256)
    assert compute_batch_diversity(soft_tokens) > 0.05

    verifier = LatentStepVerifier(in_dim=8 * 256)
    scores = verifier(z_flat)
    assert scores.shape == (32,)
