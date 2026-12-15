"""Tests for the real Computer Vision service."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from gateway.auth import issue_token
from gateway.main import app
import services.vision.app as vision_app
from shared.schemas import VisionResult

client = TestClient(
    app, headers={"Authorization": f"Bearer {issue_token('engineer', 'engineer')}"}
)
REPLAY_DIR = Path("services/vision/replay_frames")


def test_replay_frames_manifest_and_inspect() -> None:
    manifest_path = REPLAY_DIR / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest["frames"]
    assert len(frames) == 30

    for item in frames:
        img_path = REPLAY_DIR / item["filename"]
        assert img_path.exists()
        resp = client.post(
            "/vision/inspect",
            files={"file": (item["filename"], img_path.read_bytes(), "image/png")},
            data={"line_id": item["line_id"]},
        )
        assert resp.status_code == 200
        result = VisionResult.model_validate(resp.json())
        assert result.line_id == item["line_id"]
        assert result.anomaly_score is not None
        assert 0.0 <= result.anomaly_score <= 1.0
        assert result.heatmap_url is not None

    # Verify the last generated heatmap is served as PNG
    hm_resp = client.get(result.heatmap_url)
    assert hm_resp.status_code == 200
    assert hm_resp.headers["content-type"] == "image/png"
    assert hm_resp.content[:4] == b"\x89PNG"


def test_mvtec_heatmaps_rendered_and_served() -> None:
    heatmaps_dir = Path("services/vision/static/heatmaps")
    mvtec_files = sorted(heatmaps_dir.glob("mvtec_eval_*.png"))
    assert len(mvtec_files) >= 3
    for path in mvtec_files[:3]:
        resp = client.get(f"/vision/static/heatmaps/{path.name}")
        assert resp.status_code == 200
        assert resp.content[:4] == b"\x89PNG"


def test_rolling_window_last_50_frames() -> None:
    line_id = "Line-Rolling-Test"
    vision_app._line_windows.pop(line_id, None)
    vision_app._line_frames_seen.pop(line_id, None)
    vision_app._line_ppe_violations.pop(line_id, None)

    # Record 10 defective frames followed by 45 clean frames (55 total; window keeps last 50 -> 5 defective)
    for _ in range(10):
        vision_app._record_line_observation(line_id, has_defect=True, ppe_violations=1)
    for _ in range(45):
        rate = vision_app._record_line_observation(line_id, has_defect=False, ppe_violations=0)

    assert rate == 0.1
    stats_resp = client.get(f"/vision/stats/{line_id}")
    assert stats_resp.status_code == 200
    body = stats_resp.json()
    assert body == {
        "line_id": line_id,
        "defect_rate_window": 0.1,
        "ppe_violations": 0,
        "frames_seen": 55,
    }


def test_missing_models_fall_back_to_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vision_app, "_detector", None)
    monkeypatch.setattr(vision_app, "_scorer", None)
    monkeypatch.setattr(vision_app, "_models_checked", False)
    monkeypatch.setattr(vision_app, "DEFECT_MODEL_PATH", Path("/tmp/missing_defect.pt"))
    monkeypatch.setattr(vision_app, "BANK_PATH", Path("/tmp/missing_bank.npz"))

    sample = next(REPLAY_DIR.glob("*.png"))
    resp = client.post(
        "/vision/inspect",
        files={"file": (sample.name, sample.read_bytes(), "image/png")},
        data={"line_id": "Line 2"},
    )
    assert resp.status_code == 200
    result = VisionResult.model_validate(resp.json())
    assert result.frame_id == "frame-0042"
    assert result.anomaly_score == 0.74
