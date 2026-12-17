import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from models.auditor import compute_verifier_auc, run_post_hoc_audit


def test_post_hoc_auditor_detects_leakage_and_random_noise() -> None:
    rng = np.random.default_rng(42)
    y = np.array([i % 4 for i in range(120)])
    s = np.array([(i // 4) % 2 for i in range(120)])
    z_leaky = np.column_stack([y, s * 5.0, rng.normal(0, 0.1, 120)])
    rep_leak = run_post_hoc_audit(z_leaky[:80], y[:80], s[:80], z_leaky[80:], y[80:], s[80:])
    assert rep_leak.max_leakage_acc > 0.90

    z_clean = np.column_stack([y, rng.normal(0, 1.0, 120), rng.normal(0, 1.0, 120)])
    rep_clean = run_post_hoc_audit(z_clean[:80], y[:80], s[:80], z_clean[80:], y[80:], s[80:])
    assert rep_clean.max_leakage_acc < 0.70
    assert compute_verifier_auc(np.array([1, 1]), np.array([0.9, 0.8])) == 1.0


def test_api_noise_corruption_lowers_verifier_confidence() -> None:
    with TestClient(app) as client:
        clean = client.post(
            "/neuralese/transmit", json={"task_type": 1, "inject_noise": 0.0}
        ).json()
        noisy = client.post(
            "/neuralese/transmit", json={"task_type": 1, "inject_noise": 4.0}
        ).json()
        assert noisy["latent_verifier_pass_prob"] <= clean["latent_verifier_pass_prob"]
