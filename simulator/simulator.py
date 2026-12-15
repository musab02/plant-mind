"""Scripted 3-minute (or 60s --fast) factory incident simulator for PlantMind.

Run with:
    python -m simulator.simulator [--fast] [--gateway http://localhost:8000] [--seed 42]
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Optional

from fastapi import FastAPI
import numpy as np
from PIL import Image
import uvicorn

from shared.client import PlantMindClient
from shared.schemas import PlanRequest, PredictRequest, ScoreRequest, SensorReading

SIM_DIR = Path(__file__).resolve().parent
STATE_PATH = SIM_DIR / "state.json"
REPO_ROOT = SIM_DIR.parent


def compute_timeline_state(sim_elapsed_sec: float, seed: int = 42) -> dict[str, Any]:
    """Deterministic timeline state at `sim_elapsed_sec` (0..180+ seconds)."""
    t = max(0.0, float(sim_elapsed_sec))
    rng = np.random.default_rng(seed + int(t))

    if t < 60.0:
        phase = "normal"
        health_target = 88.0 + float(rng.uniform(-2.0, 4.0))
        defect_target = 0.02 + float(rng.uniform(-0.005, 0.005))
        vibration = 2.1 + float(rng.uniform(-0.15, 0.15))
        casing_temp = 61.0 + float(rng.uniform(-1.0, 1.0))
        ot_attack = False
        banner = None
    else:
        phase = "incident"
        # Ramp smoothly from T+60s to T+150s, hold degraded state after T+150s
        frac = min(1.0, (t - 60.0) / 90.0)
        health_target = 85.0 - 50.0 * frac + float(rng.uniform(-1.0, 1.0))  # -> ~35
        defect_target = 0.02 + 0.10 * frac + float(rng.uniform(-0.005, 0.005))  # -> ~0.12
        vibration = 2.2 + 3.4 * frac
        casing_temp = 62.0 + 21.0 * frac
        ot_attack = t >= 110.0
        banner = "Incident detected: ask the copilot" if t >= 120.0 else None

    return {
        "sim_elapsed_sec": round(t, 2),
        "phase": phase,
        "banner": banner,
        "health_target": round(float(np.clip(health_target, 0.0, 100.0)), 2),
        "defect_target": round(float(np.clip(defect_target, 0.0, 1.0)), 4),
        "vibration_rms": round(vibration, 3),
        "casing_temp_c": round(casing_temp, 2),
        "ot_attack": ot_attack,
    }


def _load_pdm_cmapss_rows() -> tuple[list[dict[str, float]], list[dict[str, Any]]]:
    """Load real C-MAPSS cycle rows and get_demo_trajectory() from services.pdm."""
    traj_dicts: list[dict[str, Any]] = []
    rows: list[dict[str, float]] = []
    try:
        from services.pdm.app import get_demo_trajectory
        from services.pdm.model import MODEL_PATH, PdMPredictor

        traj = get_demo_trajectory()
        if traj:
            traj_dicts = [t.model_dump(mode="json") for t in traj]
        predictor = PdMPredictor.load(MODEL_PATH)
        if predictor is not None and predictor.demo_trajectory_rows:
            rows = predictor.demo_trajectory_rows
    except Exception:
        pass

    if not rows:
        data_file = REPO_ROOT / "services" / "pdm" / "data" / "test_FD001.txt"
        if data_file.exists():
            try:
                from services.pdm.preprocessing import load_cmapss_file

                df = load_cmapss_file(str(data_file))
                eng = df[df["unit_id"] == 24].sort_values("cycle")
                rows = [
                    {c: float(r[c]) for c in df.columns if c != "unit_id"}
                    for _, r in eng.iterrows()
                ]
            except Exception:
                pass

    if not rows:
        # Synthetic fallback with C-MAPSS sensor keys
        rows = [
            {"op1": 0.0, "op2": 0.0, "op3": 100.0, "s2": 642.0 + i * 0.05, "s11": 47.2 + i * 0.03}
            for i in range(60)
        ]
    return rows, traj_dicts


def _load_vision_frames() -> list[dict[str, Any]]:
    manifest_path = REPO_ROOT / "services" / "vision" / "replay_frames" / "manifest.json"
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            frames_dir = manifest_path.parent
            loaded = []
            for item in data.get("frames", []):
                fpath = frames_dir / item["filename"]
                if fpath.exists():
                    loaded.append(
                        {
                            "filename": item["filename"],
                            "category": item.get("expected_category", "good"),
                            "path": str(fpath),
                        }
                    )
            if loaded:
                return loaded
        except Exception:
            pass
    return []


def _placeholder_png_bytes(is_defect: bool) -> bytes:
    color = (190, 60, 60) if is_defect else (70, 130, 90)
    img = Image.new("RGB", (224, 224), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_security_windows() -> list[dict[str, Any]]:
    try:
        from services.security.app import get_demo_attack_windows

        wins = get_demo_attack_windows()
        if wins:
            return wins
    except Exception:
        pass
    return [
        {
            "window": [
                {"modbus_writes": 45.0, "packet_rate": 340.0, "P1_FCV01D": 72.0}
                for _ in range(10)
            ],
            "asset_ids": ["Pump P-204", "PLC-L2-04"],
        }
    ]


class SimulatorRunner:
    """Drives the PlantMind gateway on ticks and exposes state via JSON & FastAPI."""

    def __init__(
        self,
        gateway_url: str = "http://localhost:8000",
        fast: bool = False,
        seed: int = 42,
    ) -> None:
        self.gateway_url = gateway_url.rstrip("/")
        self.fast = fast
        self.seed = seed
        self.time_scale = 3.0 if fast else 1.0
        self.paused = False
        self.sim_elapsed = 0.0
        self.tick_count = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._pdm_rows, self._pdm_traj = _load_pdm_cmapss_rows()
        self._vision_frames = _load_vision_frames()
        self._sec_attack_windows = _load_security_windows()
        self._ot_alert_fired = False
        self._warmed_up = False

        self.state: dict[str, Any] = self._initial_state()
        self._write_state_file()

    def _initial_state(self) -> dict[str, Any]:
        tl = compute_timeline_state(0.0, seed=self.seed)
        return {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "fast_mode": self.fast,
            "paused": self.paused,
            "timeline": tl,
            "pdm": None,
            "pdm_history": [],
            "vision": None,
            "vision_history": [],
            "latest_frame_path": None,
            "logistics_inventory": None,
            "logistics_plan": None,
            "security_alerts": [],
            "errors": {},
        }

    def _write_state_file(self) -> None:
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp.replace(STATE_PATH)

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.sim_elapsed = 0.0
            self.tick_count = 0
            self._ot_alert_fired = False
            self.paused = False
            self.state = self._initial_state()
            self._write_state_file()
            return dict(self.state)

    def control(self, action: str) -> dict[str, Any]:
        with self._lock:
            if action == "pause":
                self.paused = True
            elif action == "start":
                self.paused = False
            elif action == "reset":
                self.sim_elapsed = 0.0
                self.tick_count = 0
                self._ot_alert_fired = False
                self.paused = False
                self.state = self._initial_state()
            elif action == "jump_incident":
                self.sim_elapsed = 125.0
                self.paused = False
            self.state["paused"] = self.paused
            self._write_state_file()
            return dict(self.state)

    async def _warmup(self, client: PlantMindClient) -> None:
        """Send one warm-up request per service so slow first loads don't record errors."""
        for coro in (
            client.healthz(),
            client.pdm_health("P-204"),
            client.vision_inspect(_placeholder_png_bytes(False), filename="warmup.png", line_id="Line 2"),
            client.logistics_inventory("BRG-6205"),
            client.security_alerts(),
            client.healthz("copilot"),
        ):
            try:
                await coro
            except Exception:
                pass
        self._warmed_up = True

    async def step_once(self, dt_wall: float = 2.0) -> dict[str, Any]:
        if not self.paused:
            self.sim_elapsed += dt_wall * self.time_scale
        self.tick_count += 1
        tl = compute_timeline_state(self.sim_elapsed, seed=self.seed)
        errors: dict[str, str] = {}
        try:
            from gateway.auth import issue_token

            auth_token: Optional[str] = issue_token("simulator", "engineer")
        except Exception:
            auth_token = None

        async with PlantMindClient(
            base_url=self.gateway_url, timeout=30.0, auth_token=auth_token
        ) as client:
            if not self._warmed_up:
                await self._warmup(client)

            # 1. PdM (replay real C-MAPSS FD001 engine window using real sensor names)
            pdm_data = self.state.get("pdm")
            try:
                n_rows = len(self._pdm_rows)
                split_idx = max(1, n_rows // 3)
                if tl["phase"] == "normal":
                    idx = min(split_idx - 1, int((tl["sim_elapsed_sec"] / 60.0) * split_idx))
                else:
                    frac = min(1.0, (tl["sim_elapsed_sec"] - 60.0) / 90.0)
                    idx = min(n_rows - 1, split_idx + int(frac * (n_rows - 1 - split_idx)))

                window_rows = self._pdm_rows[max(0, idx - 29) : idx + 1]
                base_ts = datetime.now(timezone.utc)
                readings = [
                    SensorReading(
                        asset_id="Pump P-204",
                        ts=base_ts + timedelta(minutes=i),
                        values={k: float(v) for k, v in row.items() if k != "cycle"},
                    )
                    for i, row in enumerate(window_rows)
                ]
                res = await client.pdm_predict(PredictRequest(readings=readings))
                pdm_data = res.model_dump(mode="json")
            except Exception as exc:
                errors["pdm"] = str(exc)

            # 2. Vision
            vision_data = self.state.get("vision")
            frame_path = self.state.get("latest_frame_path")
            try:
                want_defect = tl["phase"] == "incident"
                chosen = None
                if self._vision_frames:
                    pool = [
                        f
                        for f in self._vision_frames
                        if (f["category"] != "good") == want_defect
                    ] or self._vision_frames
                    chosen = pool[self.tick_count % len(pool)]
                    img_bytes = Path(chosen["path"]).read_bytes()
                    fname = chosen["filename"]
                    frame_path = chosen["path"]
                else:
                    img_bytes = _placeholder_png_bytes(want_defect)
                    fname = "sim_frame.png"
                vres = await client.vision_inspect(img_bytes, filename=fname, line_id="Line 2")
                vision_data = vres.model_dump(mode="json")
                vision_data["defect_rate_window"] = tl["defect_target"]
            except Exception as exc:
                errors["vision"] = str(exc)

            # 3. Logistics
            inv_data = self.state.get("logistics_inventory")
            plan_data = self.state.get("logistics_plan")
            try:
                inv = await client.logistics_inventory("BRG-6205")
                inv_data = inv.model_dump(mode="json")
                urgency = "high" if tl["phase"] == "incident" else "normal"
                plan = await client.logistics_plan(
                    PlanRequest(part_id="BRG-6205", urgency=urgency)
                )
                plan_data = plan.model_dump(mode="json")
            except Exception as exc:
                errors["logistics"] = str(exc)

            # 4. Security
            alerts_data = self.state.get("security_alerts", [])
            try:
                if tl["ot_attack"] and not self._ot_alert_fired:
                    atk = self._sec_attack_windows[0]
                    await client.security_score(
                        ScoreRequest(window=atk["window"], asset_ids=atk["asset_ids"])
                    )
                    self._ot_alert_fired = True
                alerts = await client.security_alerts()
                alerts_data = [a.model_dump(mode="json") for a in alerts]
            except Exception as exc:
                errors["security"] = str(exc)

        with self._lock:
            pdm_hist = list(self.state.get("pdm_history", []))
            real_health = pdm_data["health_score"] if pdm_data else tl["health_target"]
            pdm_hist.append(
                {
                    "t": tl["sim_elapsed_sec"],
                    "health_score": real_health,
                    "vibration_rms": tl["vibration_rms"],
                }
            )
            pdm_hist = pdm_hist[-60:]

            vis_hist = list(self.state.get("vision_history", []))
            vis_hist.append(
                {
                    "t": tl["sim_elapsed_sec"],
                    "defect_rate": tl["defect_target"],
                }
            )
            vis_hist = vis_hist[-60:]

            self.state = {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "fast_mode": self.fast,
                "paused": self.paused,
                "timeline": tl,
                "pdm": pdm_data,
                "pdm_history": pdm_hist,
                "vision": vision_data,
                "vision_history": vis_hist,
                "latest_frame_path": frame_path,
                "logistics_inventory": inv_data,
                "logistics_plan": plan_data,
                "security_alerts": alerts_data,
                "errors": errors,
            }
            self._write_state_file()
            return dict(self.state)


_runner: Optional[SimulatorRunner] = None


@asynccontextmanager
async def _lifespan(_: FastAPI):
    async def _loop():
        while _runner is not None and not _runner._stop_event.is_set():
            await _runner.step_once(dt_wall=2.0)
            await asyncio.sleep(2.0)

    task = asyncio.create_task(_loop())
    try:
        yield
    finally:
        if _runner is not None:
            _runner._stop_event.set()
        task.cancel()


sim_app = FastAPI(title="PlantMind Simulator", lifespan=_lifespan)


@sim_app.get("/sim/state")
async def get_sim_state() -> dict[str, Any]:
    if _runner is None:
        return {}
    return dict(_runner.state)


@sim_app.post("/sim/control")
async def control_sim(payload: dict[str, str]) -> dict[str, Any]:
    if _runner is None:
        return {}
    return _runner.control(payload.get("action", "start"))


def main() -> None:
    global _runner
    parser = argparse.ArgumentParser(description="PlantMind Incident Simulator")
    parser.add_argument("--fast", action="store_true", help="Run 3-min timeline in 60s (3x speed)")
    parser.add_argument("--gateway", default="http://localhost:8000", help="Gateway base URL")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--port", type=int, default=8010, help="Simulator state API port")
    args = parser.parse_args()

    _runner = SimulatorRunner(gateway_url=args.gateway, fast=args.fast, seed=args.seed)

    def _handle_exit(_sig, _frame):
        if _runner is not None:
            _runner._stop_event.set()
            _runner.reset()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_exit)
    signal.signal(signal.SIGTERM, _handle_exit)

    uvicorn.run(sim_app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
