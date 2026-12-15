from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

Severity = Literal["info", "warning", "critical"]


class SensorReading(BaseModel):
    asset_id: str
    ts: datetime
    values: dict[str, float]


class AssetHealth(BaseModel):
    asset_id: str
    health_score: float = Field(ge=0, le=100)
    rul_cycles: float
    rul_ci_low: float
    rul_ci_high: float
    top_drivers: list[str]
    severity: Severity


class Detection(BaseModel):
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]


class VisionResult(BaseModel):
    frame_id: str
    line_id: str
    detections: list[Detection]
    anomaly_score: Optional[float] = None
    heatmap_url: Optional[str] = None
    defect_rate_window: float
    ppe_violations: int


class PartStatus(BaseModel):
    part_id: str
    on_hand: int
    reorder_point: int
    lead_time_days: float
    needs_reorder: bool


class DeliveryPlan(BaseModel):
    part_id: str
    supplier: str
    route: list[str]
    eta_days: float
    delay_risk: float
    reschedule_suggestion: str


class SecurityAlert(BaseModel):
    alert_id: str
    ts: datetime
    source: Literal["ot_network", "copilot_guard"]
    anomaly_score: float
    severity: Severity
    description: str
    affected_assets: list[str]


class GuardVerdict(BaseModel):
    allowed: bool
    reason: Optional[str] = None
    sanitized_text: str


class ToolCall(BaseModel):
    tool: str
    args: dict
    result_summary: str


class WorkOrder(BaseModel):
    wo_id: str
    asset_id: str
    priority: Severity
    root_cause: str
    actions: list[str]
    parts_needed: list[PartStatus]
    evidence: list[ToolCall]
    citations: list[str]


# Request / Response wrappers


class PredictRequest(BaseModel):
    readings: list[SensorReading]


class PlanRequest(BaseModel):
    part_id: str
    urgency: Literal["low", "normal", "high"] = "normal"


class ScoreRequest(BaseModel):
    window: list[dict[str, float]]
    asset_ids: list[str] = []


class GuardRequest(BaseModel):
    text: str
    role: Literal["operator", "engineer", "admin"] = "operator"


class ChatRequest(BaseModel):
    user: str
    role: Literal["operator", "engineer", "admin"]
    message: str


class ChatResponse(BaseModel):
    answer: str
    tool_trace: list[ToolCall]
    work_order: Optional[WorkOrder] = None
