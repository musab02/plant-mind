"""Typed async HTTPX client wrapping PlantMind services."""

import os
from typing import Any, Optional

import httpx

from shared.schemas import (
    AssetHealth,
    ChatRequest,
    ChatResponse,
    DeliveryPlan,
    GuardRequest,
    GuardVerdict,
    PartStatus,
    PlanRequest,
    PredictRequest,
    ScoreRequest,
    SecurityAlert,
    VisionResult,
)


class PlantMindClient:
    """Async client for calling PlantMind gateway or standalone service endpoints."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 10.0,
        use_service_urls: bool = False,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        auth_token: Optional[str] = None,
    ) -> None:
        gateway_port = os.getenv("GATEWAY_PORT", "8000")
        self.base_url = (base_url or f"http://localhost:{gateway_port}").rstrip("/")
        self.use_service_urls = use_service_urls
        self.service_urls = {
            "pdm": os.getenv("PDM_URL", "http://localhost:8001").rstrip("/"),
            "vision": os.getenv("VISION_URL", "http://localhost:8002").rstrip("/"),
            "logistics": os.getenv("LOGISTICS_URL", "http://localhost:8003").rstrip("/"),
            "security": os.getenv("SECURITY_URL", "http://localhost:8004").rstrip("/"),
            "copilot": os.getenv("COPILOT_URL", "http://localhost:8005").rstrip("/"),
        }
        headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport, headers=headers)

    async def __aenter__(self) -> "PlantMindClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTPX async client."""
        await self._client.aclose()

    def _url(self, service: str, path: str) -> str:
        root = self.service_urls[service] if self.use_service_urls else self.base_url
        return f"{root}{path}"

    async def healthz(self, service: Optional[str] = None) -> dict[str, str]:
        """Check healthz of the gateway or a specific service."""
        url = (
            self._url(service, f"/{service}/healthz")
            if service
            else f"{self.base_url}/healthz"
        )
        resp = await self._client.get(url)
        resp.raise_for_status()
        return resp.json()

    async def pdm_predict(self, request: PredictRequest) -> AssetHealth:
        resp = await self._client.post(
            self._url("pdm", "/pdm/predict"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return AssetHealth.model_validate(resp.json())

    async def pdm_health(self, asset_id: str) -> AssetHealth:
        resp = await self._client.get(self._url("pdm", f"/pdm/health/{asset_id}"))
        resp.raise_for_status()
        return AssetHealth.model_validate(resp.json())

    async def vision_inspect(
        self,
        file_bytes: bytes,
        filename: str = "frame.jpg",
        line_id: Optional[str] = None,
        content_type: str = "image/jpeg",
    ) -> VisionResult:
        files = {"file": (filename, file_bytes, content_type)}
        data = {"line_id": line_id} if line_id is not None else {}
        resp = await self._client.post(
            self._url("vision", "/vision/inspect"),
            files=files,
            data=data,
        )
        resp.raise_for_status()
        return VisionResult.model_validate(resp.json())

    async def vision_stats(self, line_id: str) -> dict[str, Any]:
        resp = await self._client.get(self._url("vision", f"/vision/stats/{line_id}"))
        resp.raise_for_status()
        return resp.json()

    async def logistics_inventory(self, part_id: str) -> PartStatus:
        resp = await self._client.get(
            self._url("logistics", f"/logistics/inventory/{part_id}")
        )
        resp.raise_for_status()
        return PartStatus.model_validate(resp.json())

    async def logistics_plan(self, request: PlanRequest) -> DeliveryPlan:
        resp = await self._client.post(
            self._url("logistics", "/logistics/plan"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return DeliveryPlan.model_validate(resp.json())

    async def security_alerts(self) -> list[SecurityAlert]:
        resp = await self._client.get(self._url("security", "/security/alerts"))
        resp.raise_for_status()
        return [SecurityAlert.model_validate(item) for item in resp.json()]

    async def security_score(self, request: ScoreRequest) -> SecurityAlert:
        resp = await self._client.post(
            self._url("security", "/security/score"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return SecurityAlert.model_validate(resp.json())

    async def security_guard(self, request: GuardRequest) -> GuardVerdict:
        resp = await self._client.post(
            self._url("security", "/security/guard"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return GuardVerdict.model_validate(resp.json())

    async def copilot_chat(self, request: ChatRequest) -> ChatResponse:
        resp = await self._client.post(
            self._url("copilot", "/copilot/chat"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return ChatResponse.model_validate(resp.json())
