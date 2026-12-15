"""Predictive Maintenance (PdM) service."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import APIRouter, FastAPI

from services.pdm.model import MODEL_PATH, PdMPredictor
from shared.schemas import AssetHealth, PredictRequest

router = APIRouter(prefix="/pdm", tags=["pdm"])

_predictor: Optional[PdMPredictor] = None
_predictor_checked: bool = False
_health_cache: dict[str, AssetHealth] = {}
_demo_step: int = 0


def _stub_asset_health(asset_id: str) -> AssetHealth:
    return AssetHealth(
        asset_id=asset_id,
        health_score=38.4,
        rul_cycles=42.0,
        rul_ci_low=34.0,
        rul_ci_high=51.0,
        top_drivers=[
            "bearing_vibration_rms",
            "casing_temp_c",
            "discharge_pressure_drop",
        ],
        severity="warning",
    )


def _get_predictor() -> Optional[PdMPredictor]:
    global _predictor, _predictor_checked
    if not _predictor_checked:
        _predictor = PdMPredictor.load(MODEL_PATH)
        _predictor_checked = True
    return _predictor


def get_demo_trajectory() -> list[AssetHealth]:
    """Return pre-built FD001 degradation trajectory for P-204 (or stub fallback)."""
    predictor = _get_predictor()
    if predictor is not None:
        traj = predictor.get_demo_trajectory("P-204")
        if traj:
            return traj
    return [_stub_asset_health("P-204")]


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _get_predictor()
    yield


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Service health check."""
    mode = "real" if _get_predictor() is not None else "mock"
    return {"status": "ok", "mode": mode}


@router.post("/predict", response_model=AssetHealth)
async def predict(request: PredictRequest) -> AssetHealth:
    """Predict asset health and RUL from a window of sensor readings."""
    asset_id = request.readings[0].asset_id if request.readings else "Pump P-204"
    predictor = _get_predictor()
    has_cmapss_sensors = (
        predictor is not None
        and any(
            s in r.values
            for r in request.readings
            for s in predictor.preprocessor.kept_sensors
        )
    )
    if predictor is None or not request.readings or not has_cmapss_sensors:
        result = _stub_asset_health(asset_id)
    else:
        ordered = sorted(request.readings, key=lambda r: r.ts)
        result = predictor.predict(asset_id, [r.values for r in ordered])
    _health_cache[asset_id] = result
    return result


@router.get("/health/{asset_id}", response_model=AssetHealth)
async def get_health(asset_id: str) -> AssetHealth:
    """Return latest cached health assessment, or step P-204 demo trajectory."""
    global _demo_step
    if asset_id in _health_cache:
        return _health_cache[asset_id]
    if asset_id in ("P-204", "Pump P-204"):
        traj = get_demo_trajectory()
        result = traj[_demo_step % len(traj)]
        _demo_step += 1
        if asset_id != result.asset_id:
            result = result.model_copy(update={"asset_id": asset_id})
        return result
    return _stub_asset_health(asset_id)


app = FastAPI(title="PlantMind PdM Service", lifespan=_lifespan)
app.include_router(router)
