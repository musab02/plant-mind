"""PlantMind FastAPI Gateway mounting all service routers."""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from gateway.auth import authenticate_user, ensure_accounts_loaded, verify_token
from services.copilot.app import router as copilot_router
from services.logistics.app import router as logistics_router
from services.pdm.app import router as pdm_router
from services.security.app import router as security_router
from services.vision.app import router as vision_router

OPEN_PATHS = frozenset(
    {
        "/healthz",
        "/pdm/healthz",
        "/vision/healthz",
        "/logistics/healthz",
        "/security/healthz",
        "/copilot/healthz",
        "/auth/login",
    }
)


class LoginRequest(BaseModel):
    username: str
    password: str


@asynccontextmanager
async def _lifespan(_: FastAPI):
    ensure_accounts_loaded()
    yield


app = FastAPI(
    title="PlantMind AI Control Tower",
    version="0.1.0",
    description="Unified FastAPI gateway for PdM, Vision, Logistics, Security, and Copilot.",
    lifespan=_lifespan,
)


@app.middleware("http")
async def auth_middleware(request: Request, call_next: Any):
    """Require a valid signed Bearer token for all non-health/login routes."""
    if request.url.path in OPEN_PATHS:
        return await call_next(request)

    auth_header = request.headers.get("authorization", "")
    if not auth_header.startswith("Bearer "):
        return JSONResponse(
            status_code=401,
            content={"detail": "Authentication required: missing or invalid session token."},
        )

    token = auth_header[7:].strip()
    claims = verify_token(token)
    if claims is None:
        return JSONResponse(
            status_code=401,
            content={"detail": "Authentication required: missing or invalid session token."},
        )

    request.state.user = claims["sub"]
    request.state.role = claims["role"]
    request.state.auth_token = token
    return await call_next(request)


@app.get("/healthz", tags=["gateway"])
async def healthz() -> dict[str, str]:
    """Gateway health check."""
    return {"status": "ok", "mode": "real"}


@app.post("/auth/login", tags=["auth"])
async def login(body: LoginRequest) -> dict[str, Any]:
    """Authenticate a demo user and return a signed session token."""
    return authenticate_user(body.username, body.password)


@app.get("/auth/me", tags=["auth"])
async def me(request: Request) -> dict[str, str]:
    """Return the authenticated username and role from the verified token."""
    return {"username": request.state.user, "role": request.state.role}


app.include_router(pdm_router)
app.include_router(vision_router)
app.include_router(logistics_router)
app.include_router(security_router)
app.include_router(copilot_router)
