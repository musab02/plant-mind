"""PlantMind Streamlit AI Control Tower Dashboard."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Optional

import httpx
import pandas as pd
from PIL import Image, ImageDraw
import plotly.graph_objects as go
import streamlit as st

from shared.client import PlantMindClient
from shared.schemas import ChatRequest

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000").rstrip("/")
SIM_URL = os.getenv("SIM_URL", "http://localhost:8010").rstrip("/")
SIM_STATE_FILE = Path(__file__).resolve().parent.parent / "simulator" / "state.json"

st.set_page_config(
    page_title="PlantMind AI Control Tower",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Prominent banner shown on every page (login + authenticated control tower)
st.warning(
    "**DEMO: synthetic and replayed data** — This control tower is a password-protected "
    "demonstration using public benchmark datasets, synthetic inventory, and replayed factory telemetry."
)


def _fetch_sim_state() -> Optional[dict[str, Any]]:
    try:
        resp = httpx.get(f"{SIM_URL}/sim/state", timeout=1.5)
        if resp.status_code == 200 and resp.json():
            return resp.json()
    except Exception:
        pass
    if SIM_STATE_FILE.exists():
        try:
            return json.loads(SIM_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _fetch_service_modes() -> dict[str, str]:
    modes: dict[str, str] = {}
    for svc in ("pdm", "vision", "logistics", "security", "copilot"):
        try:
            r = httpx.get(f"{GATEWAY_URL}/{svc}/healthz", timeout=1.5)
            if r.status_code == 200:
                modes[svc] = str(r.json().get("mode", "unknown")).upper()
            else:
                modes[svc] = "DOWN"
        except Exception:
            modes[svc] = "DOWN"
    return modes


def _mode_badge(modes: dict[str, str], svc: str) -> str:
    m = modes.get(svc, "UNKNOWN")
    return f"🟢 `{m}`" if m == "REAL" else (f"🟡 `{m}`" if m == "MOCK" else f"🔴 `{m}`")


def _send_sim_control(action: str) -> None:
    try:
        httpx.post(f"{SIM_URL}/sim/control", json={"action": action}, timeout=2.0)
    except Exception:
        pass


def _run_async(coro):
    return asyncio.run(coro)


def _draw_detections(image_path: str, detections: list[dict[str, Any]]) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for det in detections:
        x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
        label = det.get("label", "obj")
        conf = det.get("confidence", 0.0)
        color = (255, 70, 70) if "no_" in label or "spall" in label or "scratch" in label else (60, 220, 120)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 2, max(0, y1 - 12)), f"{label} {conf:.2f}", fill=color)
    return img


def _render_login_page() -> None:
    """Gate access to the control tower behind username/password authentication."""
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.title("PlantMind AI Control Tower")
        st.subheader("Sign In Required")
        st.caption(
            "Sign in with one of the configured demo accounts (`operator`, `engineer`, or `admin`). "
            "Your permissions come from the signed-in account."
        )
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="operator / engineer / admin")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

        if submitted:
            try:
                resp = httpx.post(
                    f"{GATEWAY_URL}/auth/login",
                    json={"username": username.strip(), "password": password},
                    timeout=5.0,
                )
                if resp.status_code == 200:
                    st.session_state["auth"] = resp.json()
                    st.session_state.pop("chat_history", None)
                    st.rerun()
                elif resp.status_code == 429:
                    st.error("Too many failed login attempts. Please wait 1 minute and try again.")
                else:
                    st.error("Invalid username or password.")
            except Exception as exc:
                st.error(f"Authentication service unavailable: {exc}")


auth: Optional[dict[str, Any]] = st.session_state.get("auth")
if not auth or not auth.get("access_token"):
    _render_login_page()
    st.stop()

username = str(auth["username"])
role = str(auth["role"])
token = str(auth["access_token"])
auth_headers = {"Authorization": f"Bearer {token}"}

# Sidebar: Signed-in Session & Demo Controls
with st.sidebar:
    st.header("Session")
    st.success(f"Signed in as **{username}** (`{role}`)")
    if st.button("Sign Out", use_container_width=True):
        st.session_state.pop("auth", None)
        st.session_state.pop("chat_history", None)
        st.rerun()

    st.divider()
    st.header("Demo Controls")
    c1, c2 = st.columns(2)
    if c1.button("Start", use_container_width=True):
        _send_sim_control("start")
    if c2.button("Pause", use_container_width=True):
        _send_sim_control("pause")
    c3, c4 = st.columns(2)
    if c3.button("Reset", use_container_width=True):
        _send_sim_control("reset")
    if c4.button("Jump to Incident", use_container_width=True, type="primary"):
        _send_sim_control("jump_incident")

    st.divider()
    st.caption(f"Account Role: `{role}` (server-enforced)")
    st.caption(f"Gateway: `{GATEWAY_URL}`")
    st.caption(f"Simulator: `{SIM_URL}`")


@st.fragment(run_every=2)
def render_live_telemetry(active_role: str, headers: dict[str, str]) -> None:
    sim = _fetch_sim_state()
    modes = _fetch_service_modes()
    tl = (sim or {}).get("timeline", {})
    phase = tl.get("phase", "normal")
    banner = tl.get("banner")
    elapsed = tl.get("sim_elapsed_sec", 0.0)

    # Header
    h1, h2, h3 = st.columns([4, 2, 2])
    h1.title("PlantMind AI Control Tower — Plant Alpha (Line 2)")
    if phase == "incident":
        h2.error(f"STATUS: INCIDENT (T+{elapsed:.0f}s)")
    else:
        h2.success(f"STATUS: NORMAL (T+{elapsed:.0f}s)")
    h3.info(f"Signed in: `{active_role}`")

    if banner:
        st.warning(f"**{banner}**")

    if sim is None:
        st.info("Simulator state unavailable — start `python -m simulator.simulator --fast` to stream live telemetry.")

    errors = (sim or {}).get("errors", {})

    # Row 1: Asset Health | Quality & Safety
    col_pdm, col_vis = st.columns(2)

    with col_pdm:
        st.subheader(f"1. Asset Health (Pump P-204) · {_mode_badge(modes, 'pdm')}")
        pdm = (sim or {}).get("pdm")
        if errors.get("pdm") or pdm is None:
            st.warning("Service unavailable (PdM)")
        else:
            score = float(pdm["health_score"])
            sev = pdm["severity"]
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=score,
                    title={"text": f"Health Score ({sev.upper()})"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#2ecc71" if score >= 70 else ("#f39c12" if score >= 40 else "#e74c3c")},
                        "steps": [
                            {"range": [0, 40], "color": "rgba(231,76,60,0.2)"},
                            {"range": [40, 70], "color": "rgba(243,156,18,0.2)"},
                            {"range": [70, 100], "color": "rgba(46,204,113,0.2)"},
                        ],
                    },
                )
            )
            fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.write(
                f"**RUL:** {pdm['rul_cycles']} cycles "
                f"(90% CI: {pdm['rul_ci_low']}–{pdm['rul_ci_high']}) | "
                f"**Top Drivers:** {', '.join(pdm.get('top_drivers', []))}"
            )
            hist = (sim or {}).get("pdm_history", [])
            if hist:
                st.line_chart(pd.DataFrame(hist).set_index("t")["health_score"], height=140)

    with col_vis:
        st.subheader(f"2. Quality & Safety (Line 2) · {_mode_badge(modes, 'vision')}")
        vis = (sim or {}).get("vision")
        if errors.get("vision") or vis is None:
            st.warning("Service unavailable (Vision)")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Defect Rate (50-frame window)", f"{vis['defect_rate_window'] * 100:.1f}%")
            m2.metric("PPE Violations", int(vis["ppe_violations"]))

            img_col, hm_col = st.columns(2)
            frame_path = (sim or {}).get("latest_frame_path")
            if frame_path and Path(frame_path).exists():
                img_col.image(
                    _draw_detections(frame_path, vis.get("detections", [])),
                    caption="Latest Frame + Detections",
                    use_container_width=True,
                )
            hm_url = vis.get("heatmap_url")
            if hm_url:
                try:
                    hm_resp = httpx.get(f"{GATEWAY_URL}{hm_url}", headers=headers, timeout=2.0)
                    if hm_resp.status_code == 200:
                        hm_col.image(
                            hm_resp.content,
                            caption=f"Anomaly Heatmap (score={vis.get('anomaly_score')})",
                            use_container_width=True,
                        )
                except Exception:
                    pass
            vhist = (sim or {}).get("vision_history", [])
            if vhist:
                st.line_chart(pd.DataFrame(vhist).set_index("t")["defect_rate"], height=140)

    # Row 2: Logistics | Security
    col_log, col_sec = st.columns(2)

    with col_log:
        st.subheader(f"3. Logistics (Part BRG-6205) · {_mode_badge(modes, 'logistics')}")
        inv = (sim or {}).get("logistics_inventory")
        plan = (sim or {}).get("logistics_plan")
        if errors.get("logistics") or inv is None:
            st.warning("Service unavailable (Logistics)")
        else:
            l1, l2, l3 = st.columns(3)
            l1.metric("On Hand", inv["on_hand"])
            l2.metric("Reorder Point", inv["reorder_point"])
            l3.metric("Needs Reorder", "YES" if inv["needs_reorder"] else "NO")
            if plan:
                st.write(
                    f"**Selected Supplier:** {plan['supplier']} | "
                    f"**ETA:** {plan['eta_days']} days | "
                    f"**Delay Risk:** {plan['delay_risk'] * 100:.0f}%"
                )
                st.write(f"**Route:** {' → '.join(plan['route'])}")
                st.info(plan["reschedule_suggestion"])

    with col_sec:
        st.subheader(f"4. OT Security & Audit · {_mode_badge(modes, 'security')}")
        alerts = (sim or {}).get("security_alerts")
        if errors.get("security"):
            st.warning("Service unavailable (Security)")
        else:
            if not alerts:
                st.success("No active security alerts.")
            for al in (alerts or [])[-4:]:
                sev = al.get("severity", "info")
                msg = f"[{sev.upper()}] {al.get('alert_id')} ({al.get('source')}): {al.get('description')}"
                if sev == "critical":
                    st.error(msg)
                elif sev == "warning":
                    st.warning(msg)
                else:
                    st.info(msg)

        with st.expander("Audit Log (Admin Only)"):
            if active_role != "admin":
                st.error("Access denied: admin role required to view audit log.")
            else:
                try:
                    aresp = httpx.get(
                        f"{GATEWAY_URL}/security/audit",
                        headers=headers,
                        timeout=2.0,
                    )
                    if aresp.status_code == 200:
                        adata = aresp.json()
                        st.write(f"Chain valid: `{adata.get('valid')}` | Entries: {len(adata.get('entries', []))}")
                        st.json(adata.get("entries", [])[-5:])
                    elif aresp.status_code == 401:
                        st.session_state.pop("auth", None)
                        st.rerun()
                    else:
                        st.error("Access denied.")
                except Exception:
                    st.warning("Service unavailable (Security Audit)")


render_live_telemetry(role, auth_headers)

# Panel 5: Copilot Chat (outside 2s refresh fragment so user typing isn't interrupted)
st.divider()
_copilot_modes = _fetch_service_modes()
st.subheader(f"5. AI Copilot · {_mode_badge(_copilot_modes, 'copilot')}")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

suggested = "Why is Line 2 failing and what should I do?"
s_col, _ = st.columns([2, 4])
prompt_override = None
if s_col.button(f"Ask: \"{suggested}\""):
    prompt_override = suggested

user_msg = st.chat_input("Ask PlantMind Copilot about Line 2, Pump P-204, parts, or security...")
active_prompt = prompt_override or user_msg

if active_prompt:
    try:
        async def _ask():
            async with PlantMindClient(
                base_url=GATEWAY_URL, timeout=60.0, auth_token=token
            ) as client:
                return await client.copilot_chat(
                    ChatRequest(user=username, role=role, message=active_prompt)
                )

        chat_resp = _run_async(_ask())
        st.session_state["chat_history"].append(
            {"q": active_prompt, "resp": chat_resp.model_dump(mode="json")}
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            st.session_state.pop("auth", None)
            st.warning("Session expired or invalid. Please sign in again.")
            st.rerun()
        elif exc.response.status_code == 429:
            st.warning("Hourly Copilot limit reached for this account. Please wait before sending more requests.")
        else:
            st.warning(f"Copilot request failed ({exc.response.status_code}).")
    except Exception as exc:
        st.warning(f"Copilot service unavailable: {exc}")

for item in reversed(st.session_state["chat_history"]):
    resp_data = item["resp"]
    with st.chat_message("user"):
        st.write(item["q"])
    with st.chat_message("assistant"):
        st.write(resp_data["answer"])
        with st.expander(f"Tool Trace ({len(resp_data.get('tool_trace', []))} calls)"):
            for tc in resp_data.get("tool_trace", []):
                st.markdown(f"- **`{tc['tool']}`** `{tc['args']}` → {tc['result_summary']}")
        wo = resp_data.get("work_order")
        if wo:
            st.success(f"WorkOrder Generated: **{wo['wo_id']}** (Priority: {wo['priority']})")
            st.write("**Citations:**", ", ".join(f"`[{c}]`" for c in wo.get("citations", [])))
            wo_id = wo["wo_id"]
            inc_id = f"INC-{wo_id[3:]}"
            d1, d2 = st.columns(2)
            try:
                pdf_r = httpx.get(
                    f"{GATEWAY_URL}/copilot/files/{wo_id}.pdf",
                    headers=auth_headers,
                    timeout=5.0,
                )
                if pdf_r.status_code == 200:
                    d1.download_button(
                        f"Download {wo_id}.pdf",
                        data=pdf_r.content,
                        file_name=f"{wo_id}.pdf",
                        mime="application/pdf",
                    )
                inc_r = httpx.get(
                    f"{GATEWAY_URL}/copilot/files/{inc_id}.md",
                    headers=auth_headers,
                    timeout=5.0,
                )
                if inc_r.status_code == 200:
                    d2.download_button(
                        f"Download {inc_id}.md",
                        data=inc_r.content,
                        file_name=f"{inc_id}.md",
                        mime="text/markdown",
                    )
            except Exception:
                pass
