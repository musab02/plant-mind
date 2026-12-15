"""Role-Based Access Control (RBAC) for PlantMind tools and endpoints."""

from __future__ import annotations

from typing import Optional

from services.security.audit import AuditLogger, get_audit_logger

OPERATOR_TOOLS = frozenset(
    {
        "pdm.health",
        "pdm.predict",
        "vision.stats",
        "vision.inspect",
        "logistics.inventory",
        "security.alerts",
        "security.guard",
        "copilot.chat",
    }
)

ENGINEER_TOOLS = OPERATOR_TOOLS | frozenset(
    {
        "logistics.plan",
        "generate_work_order",
        "security.score",
    }
)

ADMIN_TOOLS = ENGINEER_TOOLS | frozenset(
    {
        "security.audit",
    }
)

ROLE_ALLOWLISTS: dict[str, frozenset[str]] = {
    "operator": OPERATOR_TOOLS,
    "engineer": ENGINEER_TOOLS,
    "admin": ADMIN_TOOLS,
}


def authorize(
    role: str,
    tool: str,
    audit_logger: Optional[AuditLogger] = None,
) -> bool:
    """Return True if `role` is permitted to invoke `tool`, logging the decision."""
    allowed = tool in ROLE_ALLOWLISTS.get(role, frozenset())
    logger = audit_logger or get_audit_logger()
    logger.log(
        event_type="rbac_authorize",
        actor=role,
        payload={"role": role, "tool": tool, "allowed": allowed},
    )
    return allowed
