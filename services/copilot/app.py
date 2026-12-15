"""AI Copilot orchestration service."""

from contextlib import suppress
import os
from pathlib import Path
import threading
import time

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from services.copilot.agent import is_real_llm_configured, run_copilot
from services.copilot.workorder import OUTPUT_DIR
from shared.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/copilot", tags=["copilot"])

_COPILOT_RATE_LOCK = threading.Lock()
_COPILOT_REQUESTS: dict[str, list[float]] = {}
_COPILOT_WINDOW_SECONDS = 3600


def reset_copilot_rate_limit() -> None:
    """Clear per-user hourly Copilot request counters (intended for tests)."""
    with _COPILOT_RATE_LOCK:
        _COPILOT_REQUESTS.clear()


def _check_copilot_rate_limit(user: str) -> None:
    """Enforce per-user hourly cap on Copilot chat requests."""
    max_per_hour = int(os.getenv("COPILOT_MAX_REQUESTS_PER_HOUR", "20"))
    if max_per_hour <= 0:
        return
    now = time.time()
    key = user.strip().lower() or "anonymous"
    with _COPILOT_RATE_LOCK:
        recent = [ts for ts in _COPILOT_REQUESTS.get(key, []) if ts > now - _COPILOT_WINDOW_SECONDS]
        if len(recent) >= max_per_hour:
            _COPILOT_REQUESTS[key] = recent
            with suppress(Exception):
                from services.security.audit import get_audit_logger

                get_audit_logger().log(
                    event_type="copilot_rate_limited",
                    actor=key,
                    payload={"user": key, "limit_per_hour": max_per_hour},
                )
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Hourly Copilot request cap reached ({max_per_hour}/hour for '{key}'). "
                    "Please try again later."
                ),
            )
        recent.append(now)
        _COPILOT_REQUESTS[key] = recent


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Service health check."""
    mode = "real" if is_real_llm_configured() else "mock"
    return {"status": "ok", "mode": mode}


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
    """Handle operator/engineer chat and return tool trace plus optional work order."""
    verified_role = getattr(http_request.state, "role", None)
    verified_user = getattr(http_request.state, "user", None)
    auth_token = getattr(http_request.state, "auth_token", None)

    effective_request = (
        request.model_copy(
            update={
                "role": verified_role,
                "user": verified_user or request.user,
            }
        )
        if verified_role
        else request
    )
    _check_copilot_rate_limit(effective_request.user)
    return await run_copilot(effective_request, auth_token=auth_token)


@router.get("/files/{name}")
async def download_file(name: str) -> FileResponse:
    """Download generated WorkOrder PDF or Incident Markdown report."""
    safe_name = Path(name).name
    target = OUTPUT_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    media_type = "application/pdf" if safe_name.endswith(".pdf") else "text/markdown"
    return FileResponse(target, media_type=media_type, filename=safe_name)


app = FastAPI(title="PlantMind Copilot Service")
app.include_router(router)
