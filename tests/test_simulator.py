"""Tests for the PlantMind incident simulator timeline and fast-mode scaling."""

from fastapi.testclient import TestClient

import simulator.simulator as sim_mod
from simulator.simulator import SimulatorRunner, compute_timeline_state, sim_app


def test_timeline_at_t0_t90_t150() -> None:
    s0 = compute_timeline_state(0.0, seed=42)
    assert s0["phase"] == "normal"
    assert s0["health_target"] >= 85.0
    assert 0.01 <= s0["defect_target"] <= 0.03
    assert s0["ot_attack"] is False
    assert s0["banner"] is None

    s90 = compute_timeline_state(90.0, seed=42)
    assert s90["phase"] == "incident"
    assert 45.0 <= s90["health_target"] <= 75.0
    assert 0.04 <= s90["defect_target"] <= 0.08
    assert s90["ot_attack"] is False
    assert s90["banner"] is None

    s150 = compute_timeline_state(150.0, seed=42)
    assert s150["phase"] == "incident"
    assert 30.0 <= s150["health_target"] <= 40.0
    assert 0.10 <= s150["defect_target"] <= 0.14
    assert s150["ot_attack"] is True
    assert s150["banner"] == "Incident detected: ask the copilot"


def test_fast_mode_time_scaling() -> None:
    normal = SimulatorRunner(fast=False, seed=42)
    fast = SimulatorRunner(fast=True, seed=42)
    assert normal.time_scale == 1.0
    assert fast.time_scale == 3.0

    # Simulate 60s of wall time (30 ticks of 2s) in fast mode -> 180s sim time
    sim_elapsed = 0.0
    for _ in range(30):
        sim_elapsed += 2.0 * fast.time_scale
    assert sim_elapsed == 180.0
    end_state = compute_timeline_state(sim_elapsed, seed=42)
    assert end_state["phase"] == "incident"
    assert end_state["ot_attack"] is True


def test_sim_controls_and_state_endpoint() -> None:
    runner = SimulatorRunner(fast=True, seed=42)
    sim_mod._runner = runner
    client = TestClient(sim_app)

    r_jump = client.post("/sim/control", json={"action": "jump_incident"})
    assert r_jump.status_code == 200
    assert runner.sim_elapsed == 125.0

    r_pause = client.post("/sim/control", json={"action": "pause"})
    assert r_pause.status_code == 200
    assert r_pause.json()["paused"] is True

    r_reset = client.post("/sim/control", json={"action": "reset"})
    assert r_reset.status_code == 200
    assert runner.sim_elapsed == 0.0

    r_state = client.get("/sim/state")
    assert r_state.status_code == 200
    assert r_state.json()["timeline"]["phase"] == "normal"
