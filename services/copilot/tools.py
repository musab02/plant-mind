"""Copilot tool definitions wrapping shared.client.PlantMindClient and RAG."""

from __future__ import annotations

import os
import sys
from typing import Any, Optional

import httpx

from services.copilot.rag import retrieve_manuals
from services.copilot.workorder import create_work_order_artifacts
from shared.client import PlantMindClient
from shared.schemas import PlanRequest, Severity, ToolCall, WorkOrder

# Local RBAC fallback allowlists (mirrors services/security/rbac.py)
OPERATOR_TOOLS = frozenset(
    {
        "get_asset_health",
        "get_vision_stats",
        "get_inventory",
        "get_security_alerts",
        "search_manuals",
    }
)
ENGINEER_TOOLS = OPERATOR_TOOLS | frozenset({"plan_delivery", "generate_work_order"})
ADMIN_TOOLS = ENGINEER_TOOLS | frozenset({"security.audit"})

ROLE_ALLOWLISTS: dict[str, frozenset[str]] = {
    "operator": OPERATOR_TOOLS,
    "engineer": ENGINEER_TOOLS,
    "admin": ADMIN_TOOLS,
}

# Mapping from copilot tool names to security RBAC tool identifiers
_RBAC_TOOL_NAME = {
    "get_asset_health": "pdm.health",
    "get_vision_stats": "vision.stats",
    "get_inventory": "logistics.inventory",
    "plan_delivery": "logistics.plan",
    "get_security_alerts": "security.alerts",
    "search_manuals": "copilot.chat",
    "generate_work_order": "generate_work_order",
}


def make_client(auth_token: Optional[str] = None) -> PlantMindClient:
    """Create a PlantMindClient using ASGI transport when gateway.main is loaded in-process."""
    gateway_mod = sys.modules.get("gateway.main")
    if gateway_mod is not None and hasattr(gateway_mod, "app"):
        return PlantMindClient(
            base_url="http://testserver",
            transport=httpx.ASGITransport(app=gateway_mod.app),
            auth_token=auth_token,
        )
    use_service_urls = bool(os.getenv("PDM_URL") and not os.getenv("GATEWAY_URL"))
    return PlantMindClient(
        base_url=os.getenv("GATEWAY_URL"),
        use_service_urls=use_service_urls,
        auth_token=auth_token,
    )


def authorize_tool(role: str, tool_name: str) -> bool:
    """Check RBAC using security.rbac if loaded, else local allowlist fallback."""
    rbac_key = _RBAC_TOOL_NAME.get(tool_name, tool_name)
    try:
        from services.security.rbac import authorize as security_authorize

        return security_authorize(role, rbac_key)
    except Exception:
        return tool_name in ROLE_ALLOWLISTS.get(role, frozenset())


class CopilotToolset:
    """Executes RBAC-checked tools via PlantMindClient and local RAG/WorkOrder."""

    def __init__(self, role: str, auth_token: Optional[str] = None) -> None:
        self.role = role
        self.auth_token = auth_token
        self.tool_trace: list[ToolCall] = []
        self.work_order: Optional[WorkOrder] = None
        self.last_citations: list[str] = []
        self.last_parts: list[Any] = []

    async def execute(self, tool_name: str, args: dict[str, Any]) -> str:
        if not authorize_tool(self.role, tool_name):
            msg = f"Denied: your role '{self.role}' cannot execute '{tool_name}'."
            self.tool_trace.append(ToolCall(tool=tool_name, args=args, result_summary=msg))
            return msg

        async with make_client(auth_token=self.auth_token) as client:
            if tool_name == "get_asset_health":
                res = await client.pdm_health(str(args.get("asset_id", "P-204")))
                summary = (
                    f"asset={res.asset_id}, health_score={res.health_score}, "
                    f"rul_cycles={res.rul_cycles} (CI {res.rul_ci_low}..{res.rul_ci_high}), "
                    f"severity={res.severity}, top_drivers={res.top_drivers}"
                )
            elif tool_name == "get_vision_stats":
                res = await client.vision_stats(str(args.get("line_id", "Line 2")))
                summary = (
                    f"line_id={res['line_id']}, defect_rate_window={res['defect_rate_window']}, "
                    f"ppe_violations={res['ppe_violations']}, frames_seen={res['frames_seen']}"
                )
            elif tool_name == "get_inventory":
                part = await client.logistics_inventory(str(args.get("part_id", "BRG-6205")))
                self.last_parts = [part]
                summary = (
                    f"part_id={part.part_id}, on_hand={part.on_hand}, "
                    f"reorder_point={part.reorder_point}, lead_time_days={part.lead_time_days}, "
                    f"needs_reorder={part.needs_reorder}"
                )
            elif tool_name == "plan_delivery":
                raw_urgency = str(args.get("urgency", "high")).lower()
                urgency = raw_urgency if raw_urgency in ("low", "normal", "high") else "high"
                plan = await client.logistics_plan(
                    PlanRequest(
                        part_id=str(args.get("part_id", "BRG-6205")),
                        urgency=urgency,
                    )
                )
                summary = (
                    f"part_id={plan.part_id}, supplier={plan.supplier}, eta_days={plan.eta_days}, "
                    f"delay_risk={plan.delay_risk}, suggestion={plan.reschedule_suggestion}"
                )
            elif tool_name == "get_security_alerts":
                alerts = await client.security_alerts()
                summary = f"{len(alerts)} alerts: " + "; ".join(
                    f"{a.alert_id}({a.severity}, {a.source}): {a.description}" for a in alerts[:3]
                )
            elif tool_name == "search_manuals":
                chunks = retrieve_manuals(str(args.get("query", "")), k=int(args.get("k", 3)))
                self.last_citations = list(dict.fromkeys(c["citation"] for c in chunks))
                summary = " | ".join(f"[{c['citation']}] {c['text'][:180]}" for c in chunks)
            elif tool_name == "generate_work_order":
                asset_id = str(args.get("asset_id", "Pump P-204"))
                raw_priority = str(args.get("priority", "warning")).lower()
                priority: Severity = raw_priority if raw_priority in ("info", "warning", "critical") else "warning"  # type: ignore[assignment]
                root_cause = str(args.get("root_cause", "Degraded bearing health on Pump P-204"))
                raw_actions = args.get("actions", ["Inspect and replace bearing BRG-6205"])
                actions = [str(raw_actions)] if isinstance(raw_actions, str) else [str(a) for a in raw_actions]
                raw_parts = args.get("part_ids", ["BRG-6205"])
                part_ids = [str(raw_parts)] if isinstance(raw_parts, str) else [str(p) for p in raw_parts]

                parts_needed = []
                for pid in part_ids:
                    parts_needed.append(await client.logistics_inventory(str(pid)))

                citations = self.last_citations or [
                    "pump_P-204_manual.md#vibration-limits",
                    "bearing_BRG-6205_datasheet.md#replacement-procedure",
                ]
                wo, pdf_path, inc_path = create_work_order_artifacts(
                    asset_id=asset_id,
                    priority=priority,
                    root_cause=root_cause,
                    actions=actions,
                    parts_needed=parts_needed,
                    evidence=list(self.tool_trace),
                    citations=citations,
                )
                self.work_order = wo
                summary = (
                    f"Generated {wo.wo_id} (priority={wo.priority}); "
                    f"pdf=/copilot/files/{pdf_path.name}, incident=/copilot/files/{inc_path.name}"
                )
            else:
                summary = f"Unknown tool: {tool_name}"

        self.tool_trace.append(ToolCall(tool=tool_name, args=args, result_summary=summary))
        return summary
