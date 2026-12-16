from fastapi.testclient import TestClient

from api.main import app


def test_neuralese_transmit_endpoint() -> None:
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        payload = {"task_type": 0, "private_tier": 1, "inject_noise": 0.0}
        resp = client.post("/neuralese/transmit", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["predicted_task"] == "OOM_MEMORY"
        assert body["latent_tensor_shape"] == list((1, 8, 1536))
