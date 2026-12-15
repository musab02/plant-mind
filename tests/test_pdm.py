"""Tests for the real Predictive Maintenance (PdM) service."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

import services.pdm.app as pdm_app
from gateway.auth import issue_token
from gateway.main import app
from services.pdm.model import health_to_severity, rul_to_health_score
from services.pdm.preprocessing import compute_clipped_rul, load_cmapss_file
from shared.schemas import AssetHealth

client = TestClient(
    app, headers={"Authorization": f"Bearer {issue_token('engineer', 'engineer')}"}
)


def test_clipped_rul_logic() -> None:
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 1],
            "cycle": [1, 50, 150, 200],
        }
    )
    rul = compute_clipped_rul(df, rul_clip=125.0)
    assert list(rul) == [125.0, 125.0, 50.0, 0.0]

    assert rul_to_health_score(200.0) == 100.0
    assert rul_to_health_score(125.0) == 100.0
    assert rul_to_health_score(62.5) == 50.0
    assert rul_to_health_score(0.0) == 0.0
    assert rul_to_health_score(-10.0) == 0.0


@pytest.mark.parametrize(
    ("health", "expected"),
    [
        (100.0, "info"),
        (70.0, "info"),
        (69.99, "warning"),
        (40.0, "warning"),
        (39.99, "critical"),
        (0.0, "critical"),
    ],
)
def test_severity_thresholds(health: float, expected: str) -> None:
    assert health_to_severity(health) == expected


def _sample_readings(asset_id: str = "Pump P-999", n: int = 30) -> list[dict]:
    data_path = Path("services/pdm/data/test_FD001.txt")
    df = load_cmapss_file(str(data_path))
    eng = df[df["unit_id"] == 24].sort_values("cycle").tail(n)
    t0 = datetime(2026, 12, 14, 18, 0, 0, tzinfo=timezone.utc)
    readings = []
    for i, (_, row) in enumerate(eng.iterrows()):
        values = {col: float(row[col]) for col in df.columns if col not in ("unit_id", "cycle")}
        readings.append(
            {
                "asset_id": asset_id,
                "ts": (t0 + timedelta(minutes=i)).isoformat(),
                "values": values,
            }
        )
    return readings


def test_predict_real_model_and_cache() -> None:
    readings = _sample_readings(asset_id="Pump P-999", n=30)
    resp = client.post("/pdm/predict", json={"readings": readings})
    assert resp.status_code == 200
    health = AssetHealth.model_validate(resp.json())
    assert health.asset_id == "Pump P-999"
    assert 0.0 <= health.rul_ci_low <= health.rul_cycles <= health.rul_ci_high <= 125.0
    assert len(health.top_drivers) == 3

    # GET /pdm/health/{asset_id} should return the cached prediction
    cached_resp = client.get("/pdm/health/Pump%20P-999")
    assert cached_resp.status_code == 200
    assert cached_resp.json() == resp.json()


def test_demo_trajectory_for_p204() -> None:
    traj = pdm_app.get_demo_trajectory()
    assert len(traj) > 30
    assert traj[0].asset_id == "P-204"
    # Degradation trajectory should be higher health early on than at the end
    assert traj[0].health_score > traj[-1].health_score

    # Stepping through GET /pdm/health/P-204
    pdm_app._health_cache.pop("P-204", None)
    r1 = client.get("/pdm/health/P-204")
    r2 = client.get("/pdm/health/P-204")
    assert r1.status_code == 200 and r2.status_code == 200
    assert AssetHealth.model_validate(r1.json()).asset_id == "P-204"
    assert AssetHealth.model_validate(r2.json()).asset_id == "P-204"


def test_missing_model_falls_back_to_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdm_app, "_predictor", None)
    monkeypatch.setattr(pdm_app, "_predictor_checked", False)
    monkeypatch.setattr(pdm_app, "MODEL_PATH", Path("/tmp/nonexistent_pdm_model.joblib"))
    pdm_app._health_cache.pop("Fallback-Asset", None)

    readings = _sample_readings(asset_id="Fallback-Asset", n=5)
    resp = client.post("/pdm/predict", json={"readings": readings})
    assert resp.status_code == 200
    health = AssetHealth.model_validate(resp.json())
    assert health.health_score == 38.4
    assert health.severity == "warning"


def test_predict_p95_latency_under_200ms() -> None:
    readings = _sample_readings(asset_id="Latency-Asset", n=30)
    payload = {"readings": readings}
    # Warm-up call
    assert client.post("/pdm/predict", json=payload).status_code == 200

    latencies_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        r = client.post("/pdm/predict", json=payload)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert r.status_code == 200

    p95 = float(np.percentile(latencies_ms, 95))
    assert p95 < 200.0, f"p95 latency too high: {p95:.2f} ms"
