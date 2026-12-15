# Plant PPE Safety Policy

## Mandatory PPE Zones
All personnel entering Line 2 and pump-house corridors must wear:
- ANSI Z89.1 Class G/E safety **helmet** (`helmet`).
- High-visibility ANSI/ISEA 107 Class 2 **vest** (`vest`).
- Safety glasses and steel-toe footwear.

## Violation Handling
- Automated vision monitoring flags `no_helmet` and `no_vest` detections.
- Any frame with `ppe_violations >= 1` requires immediate supervisor notification and area safety pause until compliance is restored.
- Repeated violations require formal safety retraining before re-entry.
