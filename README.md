# PlantMind

**PlantMind** is an AI control tower for smart manufacturing, unifying four domain services—**Predictive Maintenance (PdM)**, **Computer Vision**, **Logistics**, and **OT Security**—behind a FastAPI gateway and an **AI Copilot** that orchestrates them as tools.

> This repository currently contains the **foundation** (monorepo structure, Pydantic schemas, FastAPI gateway, deterministic stub endpoints, typed HTTPX client, Docker setup, dataset helper, and pytest suite).

## 3-Minute Demo Story

1. **PdM (`pdm`)**: Telemetry from **Pump P-204** shows a degraded health score (`38.4/100`, severity `warning`, RUL ~`42` cycles) driven by bearing vibration and casing temperature.
2. **Vision (`vision`)**: Line camera inspection on **Line 2** detects `bearing_surface_spall` (`0.89` confidence) and `no_helmet` (`1` PPE violation).
3. **Logistics (`logistics`)**: Inventory check for replacement bearing **BRG-6205** shows `2` on hand (below reorder point `5`), and the planner proposes expedited air freight (`1.5` days ETA under `high` urgency).
4. **Security (`security`)**: OT monitoring flags an unusual Modbus write burst (`SEC-1042`) targeting `PLC-L2-04`, while the Copilot Guard blocks prompt-injection attempts.
5. **Copilot (`copilot`)**: Synthesizes evidence across all four services into a structured `WorkOrder` (`WO-2026-0204`) with tool traces and manual citations.

## Architecture

```
                  +---------------------------+
                  |   Dashboard / Simulator   |
                  +-------------+-------------+
                                |
                                v
+---------------------------------------------------------------+
|                FastAPI Gateway (port 8000)                    |```
|  /healthz   /docs                                             |
|  /pdm/*   /vision/*   /logistics/*   /security/*   /copilot/* |
+----+----------+------------+------------+------------+--------+
     |          |            |            |            |
     v          v            v            v            v
  +-----+   +-------+   +---------+   +--------+   +---------+
  | PdM |   |Vision |   |Logistics|   |Security|   | Copilot |
  |:8001|   |:8002  |   | :8003   |   | :8004  |   |  :8005  |
  +-----+   +-------+   +---------+   +--------+   +---------+
```

Each service exposes an `APIRouter` mounted by `gateway/main.py` as well as a standalone FastAPI `app` so it can run independently on ports `8001`–`8005`.

## Setup

### Local

```bash
cp .env.example .env
pip install -r requirements.txt
uvicorn gateway.main:app --reload --port 8000
```

Run tests:

```bash
pytest
```

### Docker Compose (Recommended — Full Stack in One Command)

1. Configure runtime secrets and demo passwords in `.env` (never committed or baked into images). If `.env` omits LLM credentials, the Copilot defaults to `LLM_PROVIDER=mock`:
   ```bash
   cp .env.example .env
   # Required for login: set strong DEMO_OPERATOR_PASSWORD, DEMO_ENGINEER_PASSWORD,
   # DEMO_ADMIN_PASSWORD, and SESSION_SECRET in .env.
   # Optional: set LLM_PROVIDER=gemini, LLM_API_KEY=..., LLM_MODEL=gemini-2.5-flash
   # COPILOT_MAX_REQUESTS_PER_HOUR=20 caps Gemini/LLM usage per user per hour.
   ```
2. Build and start the gateway, simulator (normal 3-minute speed), and Streamlit dashboard:
   ```bash
   docker compose up --build
   ```
   To run the accelerated 60-second demo instead:
   ```bash
   FAST_MODE=true docker compose up --build
   ```
3. Open **only** the password-protected dashboard:
   - **Dashboard**: `http://localhost:8501` (requires username/password sign-in; `gateway` port `8000` and `simulator` port `8010` are internal-only on the Docker network and are not exposed outside Docker)

Security & persistence protections in Docker Compose:
- **Signed session tokens & server-side RBAC**: The dashboard sends a short-lived HMAC-signed Bearer token issued by `/auth/login`; the gateway verifies it on every non-health endpoint and derives the user's role strictly from the signed token (ignoring spoofed roles in request bodies or query strings).
- **Login & Copilot rate limiting**: Failed logins are rate-limited (`LOGIN_MAX_FAILURES=5` per `60s` per user) and recorded in the SHA-256 hash-chained audit log. Copilot chat requests are capped per user per hour (`COPILOT_MAX_REQUESTS_PER_HOUR=20`).
- **Volumes**: Audit logs (`plantmind_audit`), the ChromaDB RAG index (`plantmind_chroma`), and generated work orders/incident reports (`plantmind_workorders`) persist across restarts in named Docker volumes.

### Dataset Helper

```bash
python scripts/download_data.py --dataset all --dry-run
```

## Running the demo

### Single command

```bash
make demo
# or: bash scripts/run_demo.sh
```

### Three-terminal manual start

1. **Terminal 1 — Gateway (port 8000):**
   ```bash
   LLM_PROVIDER=mock uvicorn gateway.main:app --port 8000
   ```
2. **Terminal 2 — Incident Simulator (port 8010, `--fast` runs the 3-minute timeline in 60s):**
   ```bash
   python -m simulator.simulator --fast --gateway http://localhost:8000
   ```
3. **Terminal 3 — Streamlit Control Tower Dashboard (port 8501):**
   ```bash
   streamlit run dashboard/app.py --server.port 8501
   ```

## Endpoint Contract

| Service | Method & Path | Request | Response |
|---|---|---|---|
| `pdm` | `POST /pdm/predict` | `PredictRequest` | `AssetHealth` |
| `pdm` | `GET /pdm/health/{asset_id}` | — | `AssetHealth` |
| `vision` | `POST /vision/inspect` | multipart `file` + optional `line_id` | `VisionResult` |
| `vision` | `GET /vision/stats/{line_id}` | — | `{line_id, defect_rate_window, ppe_violations, frames_seen}` |
| `logistics` | `GET /logistics/inventory/{part_id}` | — | `PartStatus` |
| `logistics` | `POST /logistics/plan` | `PlanRequest` | `DeliveryPlan` |
| `security` | `GET /security/alerts` | — | `list[SecurityAlert]` |
| `security` | `POST /security/score` | `ScoreRequest` | `SecurityAlert` |
| `security` | `POST /security/guard` | `GuardRequest` | `GuardVerdict` |
| `copilot` | `POST /copilot/chat` | `ChatRequest` | `ChatResponse` |

Every service also exposes `GET /<service>/healthz` returning `{"status": "ok"}`.
