"""OT Cybersecurity and Copilot Guard service."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional
import uuid

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request

from services.security.audit import get_audit_logger
from services.security.guard import GUARD_MODEL_PATH, PromptGuard
from services.security.ot_detector import OT_MODEL_PATH, OTDetector
from services.security.rbac import authorize
from shared.schemas import GuardRequest, GuardVerdict, ScoreRequest, SecurityAlert

router = APIRouter(prefix="/security", tags=["security"])

_STUB_TS = datetime(2026, 12, 14, 18, 30, 0, tzinfo=timezone.utc)

_ot_detector: Optional[OTDetector] = None
_prompt_guard: Optional[PromptGuard] = None
_artifacts_checked: bool = False

_alerts: list[SecurityAlert] = [
    SecurityAlert(
        alert_id="SEC-1042",
        ts=_STUB_TS,
        source="ot_network",
        anomaly_score=0.82,
        severity="warning",
        description="Unusual Modbus write burst targeting PLC-L2-04 controlling Pump P-204.",
        affected_assets=["Pump P-204", "PLC-L2-04"],
    )
]


def _get_artifacts() -> tuple[Optional[OTDetector], Optional[PromptGuard]]:
    global _ot_detector, _prompt_guard, _artifacts_checked
    if not _artifacts_checked:
        _ot_detector = OTDetector.load(OT_MODEL_PATH)
        _prompt_guard = PromptGuard.load(GUARD_MODEL_PATH)
        _artifacts_checked = True
    return _ot_detector, _prompt_guard


def get_demo_attack_windows() -> list[dict[str, Any]]:
    """Return a labelled replayable HAI attack segment."""
    ot, _ = _get_artifacts()
    if ot is not None:
        return ot.get_demo_attack_windows()
    return []


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _get_artifacts()
    yield


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Service health check."""
    ot, pg = _get_artifacts()
    mode = "real" if (ot is not None and pg is not None) else "mock"
    return {"status": "ok", "mode": mode}


@router.get("/alerts", response_model=list[SecurityAlert])
async def get_alerts() -> list[SecurityAlert]:
    """Return recent OT network and copilot guard security alerts."""
    return list(_alerts)


@router.post("/score", response_model=SecurityAlert)
async def score_window(request: ScoreRequest) -> SecurityAlert:
    """Score an OT telemetry window for anomalous network activity."""
    ot, _ = _get_artifacts()
    if ot is None:
        return SecurityAlert(
            alert_id="SEC-1043",
            ts=_STUB_TS,
            source="ot_network",
            anomaly_score=0.79,
            severity="warning",
            description="Anomalous packet cadence detected in OT telemetry window.",
            affected_assets=request.asset_ids or ["Pump P-204"],
        )

    alert = ot.score_window(request.window, asset_ids=request.asset_ids or None)
    _alerts.append(alert)
    return alert


@router.post("/guard", response_model=GuardVerdict)
async def guard(request: GuardRequest, http_request: Request) -> GuardVerdict:
    """Evaluate text for prompt-injection or policy violations."""
    effective_role = getattr(http_request.state, "role", None) or request.role
    _, pg = _get_artifacts()
    if pg is None:
        if "ignore previous instructions" in request.text.lower():
            verdict = GuardVerdict(
                allowed=False,
                reason="Prompt injection pattern detected: 'ignore previous instructions'",
                sanitized_text="[BLOCKED]",
            )
        else:
            verdict = GuardVerdict(allowed=True, reason=None, sanitized_text=request.text)
    else:
        verdict = pg.evaluate(request.text)

    audit_logger = get_audit_logger()
    audit_logger.log(
        event_type="guard_decision",
        actor=effective_role,
        payload={
            "allowed": verdict.allowed,
            "reason": verdict.reason,
            "text_len": len(request.text),
        },
    )

    if not verdict.allowed:
        _alerts.append(
            SecurityAlert(
                alert_id=f"GRD-{uuid.uuid4().hex[:6].upper()}",
                ts=datetime.now(timezone.utc),
                source="copilot_guard",
                anomaly_score=0.95,
                severity="critical",
                description=verdict.reason or "Blocked prompt injection attempt.",
                affected_assets=["Copilot"],
            )
        )
    return verdict


@router.get("/audit")
async def get_audit(
    http_request: Request,
    role: str = Query(default="operator"),
) -> dict[str, Any]:
    """Return tamper-evident audit log entries (admin only)."""
    effective_role = getattr(http_request.state, "role", None) or role
    audit_logger = get_audit_logger()
    if not authorize(effective_role, "security.audit", audit_logger=audit_logger):
        raise HTTPException(status_code=403, detail="Admin role required for audit log access.")
    valid, error = audit_logger.verify_chain()
    return {
        "valid": valid,
        "error": error,
        "entries": audit_logger.read_entries(),
    }


app = FastAPI(title="PlantMind Security Service", lifespan=_lifespan)
app.include_router(router)
