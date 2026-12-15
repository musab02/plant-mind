# Line 2 Quality Standard Operating Procedure (SOP)

## Surface-Defect Thresholds
Line 2 vision cameras inspect machined surfaces and bearing housings continuously:
- **Target rolling defect rate (50-frame window)**: < 0.03 (3%).
- **Warning threshold**: >= 0.05 (5%) defect rate or PatchCore anomaly score >= 0.50.
- **Stop-line threshold**: >= 0.10 (10%) defect rate or consecutive `bearing_surface_spall` / `scratches` detections.

## Escalation Steps
1. When `defect_rate_window >= 0.05`, the Shift Engineer must correlate vision detections with Pump P-204 PdM health.
2. If surface spall or scratches coincide with degraded asset health (`warning` or `critical`), generate a maintenance work order and inspect tooling/bearings on Line 2.
3. Log all stop-line events in the shift handover report.
