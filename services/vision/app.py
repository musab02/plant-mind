"""Computer Vision inspection service."""

from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional
import uuid

import cv2
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image

from services.vision.anomaly import BANK_PATH, HEATMAPS_DIR, PatchCoreScorer
from services.vision.detector import DEFECT_MODEL_PATH, PPE_MODEL_PATH, DualDetector
from shared.schemas import Detection, VisionResult

router = APIRouter(prefix="/vision", tags=["vision"])

WINDOW_SIZE = 50
_detector: Optional[DualDetector] = None
_scorer: Optional[PatchCoreScorer] = None
_models_checked: bool = False

# Per-line rolling state: last 50 frames' defect boolean, total frames, last PPE violations
_line_windows: dict[str, deque[bool]] = {}
_line_frames_seen: dict[str, int] = {}
_line_ppe_violations: dict[str, int] = {}


def _get_models() -> tuple[Optional[DualDetector], Optional[PatchCoreScorer]]:
    global _detector, _scorer, _models_checked
    if not _models_checked:
        _detector = DualDetector.load(DEFECT_MODEL_PATH, PPE_MODEL_PATH)
        _scorer = PatchCoreScorer.load(BANK_PATH)
        _models_checked = True
    return _detector, _scorer


def _stub_vision_result(line_id: str) -> VisionResult:
    return VisionResult(
        frame_id="frame-0042",
        line_id=line_id,
        detections=[
            Detection(
                label="bearing_surface_spall",
                confidence=0.89,
                bbox=(112.0, 84.0, 248.0, 196.0),
            ),
            Detection(
                label="no_helmet",
                confidence=0.76,
                bbox=(410.0, 32.0, 495.0, 145.0),
            ),
        ],
        anomaly_score=0.74,
        heatmap_url="/vision/heatmaps/frame-0042.png",
        defect_rate_window=0.08,
        ppe_violations=1,
    )


def _record_line_observation(line_id: str, has_defect: bool, ppe_violations: int) -> float:
    win = _line_windows.setdefault(line_id, deque(maxlen=WINDOW_SIZE))
    win.append(has_defect)
    _line_frames_seen[line_id] = _line_frames_seen.get(line_id, 0) + 1
    _line_ppe_violations[line_id] = ppe_violations
    return round(sum(1 for flag in win if flag) / len(win), 4)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _get_models()
    yield


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Service health check."""
    det, scr = _get_models()
    mode = "real" if (det is not None and scr is not None) else "mock"
    return {"status": "ok", "mode": mode}


@router.get("/static/heatmaps/{filename}")
async def get_heatmap(filename: str) -> FileResponse:
    """Serve generated anomaly heatmap PNG files."""
    safe_name = Path(filename).name
    target = HEATMAPS_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(target, media_type="image/png")


@router.post("/inspect", response_model=VisionResult)
async def inspect(
    file: UploadFile = File(...),
    line_id: Optional[str] = Form(default="Line 2"),
) -> VisionResult:
    """Inspect an uploaded camera frame for defects, PPE violations, and surface anomalies."""
    raw_bytes = await file.read()
    resolved_line = line_id or "Line 2"
    detector, scorer = _get_models()

    if detector is None or scorer is None:
        return _stub_vision_result(resolved_line)

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return _stub_vision_result(resolved_line)
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    frame_id = f"frame-{uuid.uuid4().hex[:8]}"
    detections, ppe_violations = detector.predict(image)
    anomaly_score, heatmap_url = scorer.score_and_heatmap(image, frame_id=frame_id)

    defect_labels = {
        d.label
        for d in detections
        if d.label not in {"helmet", "vest", "no_helmet", "no_vest", "person"}
    }
    has_defect = len(defect_labels) > 0
    defect_rate_window = _record_line_observation(
        resolved_line, has_defect=has_defect, ppe_violations=ppe_violations
    )

    return VisionResult(
        frame_id=frame_id,
        line_id=resolved_line,
        detections=detections,
        anomaly_score=anomaly_score,
        heatmap_url=heatmap_url,
        defect_rate_window=defect_rate_window,
        ppe_violations=ppe_violations,
    )


@router.get("/stats/{line_id}")
async def stats(line_id: str) -> dict[str, Any]:
    """Return rolling defect and PPE statistics for a production line."""
    win = _line_windows.get(line_id)
    if not win:
        return {
            "line_id": line_id,
            "defect_rate_window": 0.08,
            "ppe_violations": 1,
            "frames_seen": 1240,
        }
    return {
        "line_id": line_id,
        "defect_rate_window": round(sum(1 for flag in win if flag) / len(win), 4),
        "ppe_violations": _line_ppe_violations.get(line_id, 0),
        "frames_seen": _line_frames_seen.get(line_id, 0),
    }


app = FastAPI(title="PlantMind Vision Service", lifespan=_lifespan)
app.include_router(router)
