"""WorkOrder builder, ReportLab PDF renderer, and Incident Markdown writer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import uuid

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from shared.schemas import PartStatus, Severity, ToolCall, WorkOrder

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def create_work_order_artifacts(
    asset_id: str,
    priority: Severity,
    root_cause: str,
    actions: list[str],
    parts_needed: list[PartStatus],
    evidence: list[ToolCall],
    citations: list[str],
    output_dir: Path = OUTPUT_DIR,
) -> tuple[WorkOrder, Path, Path]:
    """Create a WorkOrder, render its PDF, and write an Incident Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = uuid.uuid4().hex[:6].upper()
    wo_id = f"WO-{suffix}"
    inc_id = f"INC-{suffix}"

    wo = WorkOrder(
        wo_id=wo_id,
        asset_id=asset_id,
        priority=priority,
        root_cause=root_cause,
        actions=actions,
        parts_needed=parts_needed,
        evidence=evidence,
        citations=citations,
    )

    pdf_path = output_dir / f"{wo_id}.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"PlantMind Maintenance Work Order: {wo_id}", styles["Title"]),
        Spacer(1, 10),
        Paragraph(f"<b>Asset:</b> {asset_id} &nbsp;&nbsp; <b>Priority:</b> {priority.upper()}", styles["Normal"]),
        Paragraph(f"<b>Generated:</b> {datetime.now(timezone.utc).isoformat()}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph("<b>Root Cause</b>", styles["Heading2"]),
        Paragraph(root_cause, styles["Normal"]),
        Spacer(1, 8),
        Paragraph("<b>Recommended Actions</b>", styles["Heading2"]),
    ]
    for idx, act in enumerate(actions, 1):
        story.append(Paragraph(f"{idx}. {act}", styles["Normal"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Parts Needed</b>", styles["Heading2"]))
    for part in parts_needed:
        story.append(
            Paragraph(
                f"- {part.part_id}: on_hand={part.on_hand}, reorder_point={part.reorder_point}, "
                f"lead_time={part.lead_time_days}d, needs_reorder={part.needs_reorder}",
                styles["Normal"],
            )
        )
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Citations</b>", styles["Heading2"]))
    for cit in citations:
        story.append(Paragraph(f"- [{cit}]", styles["Normal"]))

    doc.build(story)

    inc_path = output_dir / f"{inc_id}.md"
    now_iso = datetime.now(timezone.utc).isoformat()
    trace_lines = "\n".join(
        f"- `{t.tool}` args=`{t.args}` -> {t.result_summary}" for t in evidence
    )
    cit_lines = "\n".join(f"- `[{c}]`" for c in citations)
    act_lines = "\n".join(f"{i}. {a}" for i, a in enumerate(actions, 1))
    inc_md = f"""# Incident Report {inc_id}

- **Work Order**: `{wo_id}`
- **Asset**: `{asset_id}`
- **Priority**: `{priority}`
- **Timestamp**: `{now_iso}`

## Root Cause
{root_cause}

## Recommended Actions
{act_lines}

## Evidence & Tool Trace
{trace_lines}

## Manual Citations
{cit_lines}
"""
    inc_path.write_text(inc_md, encoding="utf-8")
    return wo, pdf_path, inc_path
