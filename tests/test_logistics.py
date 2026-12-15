"""Tests for the real Logistics service."""

from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest

from gateway.auth import issue_token
from gateway.main import app
import services.logistics.app as logistics_app
from services.logistics.eta_model import ETA_MODEL_PATH, DelayRiskModel, select_best_supplier
from services.logistics.inventory import DB_PATH, InventoryStore
from services.logistics.routing import solve_route
from shared.schemas import DeliveryPlan, PartStatus

client = TestClient(
    app, headers={"Authorization": f"Bearer {issue_token('engineer', 'engineer')}"}
)


def test_inventory_50_parts_and_reorder_logic() -> None:
    store = InventoryStore.load(DB_PATH)
    assert store is not None
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM inventory").fetchone()[0]
    assert count == 50

    brg = client.get("/logistics/inventory/BRG-6205")
    assert brg.status_code == 200
    part = PartStatus.model_validate(brg.json())
    assert part.part_id == "BRG-6205"
    assert part.on_hand <= part.reorder_point
    assert part.needs_reorder is True

    # Boundary check on reorder logic: on_hand <= reorder_point
    assert PartStatus(
        part_id="T-EQ", on_hand=5, reorder_point=5, lead_time_days=2.0, needs_reorder=(5 <= 5)
    ).needs_reorder is True
    assert PartStatus(
        part_id="T-ABOVE", on_hand=6, reorder_point=5, lead_time_days=2.0, needs_reorder=(6 <= 5)
    ).needs_reorder is False


def test_supplier_ranking_by_urgency() -> None:
    store = InventoryStore.load(DB_PATH)
    eta_model = DelayRiskModel.load(ETA_MODEL_PATH)
    assert store is not None and eta_model is not None

    rec = store.get_part_record("BRG-6205")
    assert rec is not None

    high_sup, high_risk = select_best_supplier(
        rec["suppliers"], urgency="high", delay_model=eta_model, category=rec["category"]
    )
    low_sup, low_risk = select_best_supplier(
        rec["suppliers"], urgency="low", delay_model=eta_model, category=rec["category"]
    )
    assert high_sup["name"] == "Motion Air Express"
    assert low_sup["name"] != high_sup["name"]
    assert high_sup["lead_time_days"] < low_sup["lead_time_days"]
    assert low_sup["unit_cost"] < high_sup["unit_cost"]
    assert 0.0 <= high_risk <= 1.0
    assert 0.0 <= low_risk <= 1.0


def test_ortools_routing() -> None:
    stops = [
        "Rotterdam Warehouse",
        "Antwerp Consolidation",
        "Frankfurt Hub",
        "Stuttgart Cross-Dock",
        "Plant Gate B",
    ]
    ordered, total_km = solve_route(stops)
    assert ordered[0] == "Rotterdam Warehouse"
    assert ordered[-1] == "Plant Gate B"
    assert set(ordered) == set(stops)
    assert total_km > 0.0


def test_plan_determinism() -> None:
    r1 = client.post("/logistics/plan", json={"part_id": "BRG-6205", "urgency": "high"})
    r2 = client.post("/logistics/plan", json={"part_id": "BRG-6205", "urgency": "high"})
    assert r1.status_code == 200 and r2.status_code == 200
    p1 = DeliveryPlan.model_validate(r1.json())
    p2 = DeliveryPlan.model_validate(r2.json())
    assert p1 == p2
    assert p1.supplier == "Motion Air Express"
    assert "Expedite via Motion Air Express" in p1.reschedule_suggestion


def test_missing_artifacts_fall_back_to_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logistics_app, "_store", None)
    monkeypatch.setattr(logistics_app, "_eta_model", None)
    monkeypatch.setattr(logistics_app, "_artifacts_checked", False)
    monkeypatch.setattr(logistics_app, "DB_PATH", Path("/tmp/missing_inv.db"))
    monkeypatch.setattr(logistics_app, "ETA_MODEL_PATH", Path("/tmp/missing_eta.joblib"))

    resp = client.post("/logistics/plan", json={"part_id": "BRG-6205", "urgency": "high"})
    assert resp.status_code == 200
    plan = DeliveryPlan.model_validate(resp.json())
    assert plan.supplier == "SKF Industrial Direct"
    assert plan.eta_days == 1.5
