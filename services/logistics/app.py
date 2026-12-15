"""Logistics and spare-parts supply chain service."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request

from services.logistics.eta_model import (
    ETA_MODEL_PATH,
    DelayRiskModel,
    select_best_supplier,
)
from services.logistics.inventory import DB_PATH, InventoryStore
from services.logistics.routing import solve_route
from services.security.rbac import authorize
from shared.schemas import DeliveryPlan, PartStatus, PlanRequest

router = APIRouter(prefix="/logistics", tags=["logistics"])

_store: Optional[InventoryStore] = None
_eta_model: Optional[DelayRiskModel] = None
_artifacts_checked: bool = False


def _get_artifacts() -> tuple[Optional[InventoryStore], Optional[DelayRiskModel]]:
    global _store, _eta_model, _artifacts_checked
    if not _artifacts_checked:
        _store = InventoryStore.load(DB_PATH)
        _eta_model = DelayRiskModel.load(ETA_MODEL_PATH)
        _artifacts_checked = True
    return _store, _eta_model


def _stub_part_status(part_id: str) -> PartStatus:
    return PartStatus(
        part_id=part_id,
        on_hand=2,
        reorder_point=5,
        lead_time_days=4.5,
        needs_reorder=True,
    )


def _stub_delivery_plan(request: PlanRequest) -> DeliveryPlan:
    is_high = request.urgency == "high"
    return DeliveryPlan(
        part_id=request.part_id,
        supplier="SKF Industrial Direct",
        route=["Rotterdam Hub", "Frankfurt Air Freight", "Plant Gate B"],
        eta_days=1.5 if is_high else 3.5,
        delay_risk=0.18 if is_high else 0.34,
        reschedule_suggestion=(
            "Expedite air freight to avoid Line 2 unplanned stoppage before Pump P-204 RUL expires."
        ),
    )


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _get_artifacts()
    yield


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Service health check."""
    store, eta = _get_artifacts()
    mode = "real" if (store is not None and eta is not None) else "mock"
    return {"status": "ok", "mode": mode}


@router.get("/inventory/{part_id}", response_model=PartStatus)
async def get_inventory(part_id: str) -> PartStatus:
    """Return current inventory status for a spare part."""
    store, _ = _get_artifacts()
    if store is None:
        return _stub_part_status(part_id)
    status = store.get_part_status(part_id)
    return status if status is not None else _stub_part_status(part_id)


@router.post("/plan", response_model=DeliveryPlan)
async def create_plan(request: PlanRequest, http_request: Request) -> DeliveryPlan:
    """Create a spare-part replenishment and delivery plan."""
    verified_role = getattr(http_request.state, "role", None)
    if verified_role and not authorize(verified_role, "logistics.plan"):
        raise HTTPException(
            status_code=403,
            detail="Engineer or admin role required for delivery planning.",
        )
    store, eta_model = _get_artifacts()
    if store is None or eta_model is None:
        return _stub_delivery_plan(request)

    rec = store.get_part_record(request.part_id)
    if rec is None:
        return _stub_delivery_plan(request)

    best_sup, delay_risk = select_best_supplier(
        suppliers=rec["suppliers"],
        urgency=request.urgency,
        delay_model=eta_model,
        category=rec["category"],
    )
    route, total_km = solve_route(best_sup["stops"])
    # Blend supplier base lead time with solved route distance factor
    eta_days = round(float(best_sup["lead_time_days"] + total_km / 2000.0), 2)
    risk_pct = int(round(delay_risk * 100))

    if request.urgency == "high":
        action_verb = "Expedite"
        window_note = "shift Line 2 maintenance window to Thursday"
    elif request.urgency == "normal":
        action_verb = "Schedule"
        window_note = "align Line 2 maintenance window for Friday morning"
    else:
        action_verb = "Consolidate"
        window_note = "bundle with next week's scheduled preventive maintenance"

    suggestion = (
        f"{action_verb} via {best_sup['name']} ({best_sup['shipping_mode']}, "
        f"{eta_days:.1f} days, {risk_pct}% delay risk); {window_note}."
    )

    return DeliveryPlan(
        part_id=request.part_id,
        supplier=best_sup["name"],
        route=route,
        eta_days=eta_days,
        delay_risk=delay_risk,
        reschedule_suggestion=suggestion,
    )


app = FastAPI(title="PlantMind Logistics Service", lifespan=_lifespan)
app.include_router(router)
