# Pump P-204 Operation & Maintenance Manual

## Operation
Pump P-204 is a horizontal centrifugal process pump serving Line 2 coolant circulation at 1,450 RPM nominal speed, 4.2 bar discharge pressure, and 32 m3/h nominal flow. Controlled via PLC-L2-04.

## Vibration Limits
- **Normal (`info`)**: RMS velocity <= 2.8 mm/s; casing temperature <= 65 C.
- **Warning (`warning`)**: RMS velocity 2.9 to 4.5 mm/s; casing temperature 66 C to 80 C. Schedule inspection within 72 hours.
- **Critical (`critical`)**: RMS velocity > 4.5 mm/s or casing temperature > 80 C. Initiate controlled shutdown on Line 2.

## Bearing Failure Modes
Pump P-204 uses deep-groove ball bearing **BRG-6205** on the drive end. Common failure modes include:
1. **Inner-race spalling**: high-frequency vibration spike (2x–4x BPFI) and localized casing heating.
2. **Lubrication starvation**: steady rise in casing temperature and broadband RMS vibration.
3. **Shaft misalignment**: elevated 1x and 2x axial vibration.

## Troubleshooting Table
| Symptom | Probable Cause | Corrective Action |
|---|---|---|
| Health score < 70, rising `s11` / `s12` | Early bearing wear | Inspect BRG-6205, verify grease schedule, check spare stock |
| Health score < 40, vibration > 4.5 mm/s | Severe spalling / impending seizure | Expedite BRG-6205 and schedule immediate Line 2 replacement |
| Discharge pressure drop + high temp | Cavitation or seal wear | Check suction strainer and mechanical seal |

## Maintenance Intervals
- **Daily**: Automated PdM health check and visual leak inspection.
- **Every 2,000 hours**: Bearing grease replenishment (polyurea-based NLGI #2).
- **Every 8,000 hours or RUL < 50 cycles**: Preventive bearing replacement (BRG-6205).
