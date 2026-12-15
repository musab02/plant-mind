#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

cleanup() {
  echo "Stopping PlantMind demo processes..."
  kill "${GW_PID:-}" "${SIM_PID:-}" "${DASH_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

python3 -m uvicorn gateway.main:app --host 0.0.0.0 --port 8000 &
GW_PID=$!

echo "Waiting for gateway at http://localhost:8000/healthz (up to 60s)..."
READY=0
for i in $(seq 1 60); do
  if curl -sf http://localhost:8000/healthz >/dev/null 2>&1; then
    echo "Gateway ready after ${i}s."
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "ERROR: Gateway did not become ready within 60s."
  exit 1
fi

python3 -m simulator.simulator --fast --gateway http://localhost:8000 &
SIM_PID=$!

python3 -m streamlit run dashboard/app.py --server.port 8501 --server.headless true &
DASH_PID=$!

echo "PlantMind demo running:"
echo "  Gateway  : http://localhost:8000/docs"
echo "  Simulator: http://localhost:8010/sim/state"
echo "  Dashboard: http://localhost:8501"
wait
