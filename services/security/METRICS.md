# Security Service Metrics

- **Date**: 2026-12-14
- **OT Dataset**: Real HAI 23.05 ICS Security Dataset (**Real HAI 23.05 data**)
- **Split**: Real HAI 23.05 split — Normal training: `hai-train1..4.txt` (896,400 attack-free rows, subsampled at `window=30`, `step=60` -> `14,940` normal windows); Validation: `hai-test1.txt` (54,000 rows -> `3,599` windows, `223` attack); Held-out Test: `hai-test2.txt` (230,400 rows -> `15,359` windows, `622` attack / `14737` normal)
- **Selected Sensor Columns (30)**: `P1_FCV01D, P1_FCV01Z, P1_FCV03D, P1_FCV03Z, P1_FT01, P1_FT02, P1_FT03, P1_LCV01D, P1_LCV01Z, P1_LIT01, P1_PCV01D, P1_PCV01Z, P1_PIT01, P1_PIT02, P1_TIT01, P1_TIT02, P2_SCO, P2_SIT01, P2_VIBTR01, P2_VT01, P3_FIT01, P3_LCP01D, P3_LCV01D, P3_LIT01, P3_PIT01, P4_ST_FD, P4_ST_GOV, P4_ST_LD, P4_ST_PO, P4_ST_PT01`
- **Windowing**: `window=30`, 5 stats/channel (`mean`, `std`, `min`, `max`, `mean_abs_diff`) -> `150` features
- **OT Model**: `StandardScaler` + `IsolationForest` (`n_estimators=200`, `max_samples=2048`, `random_state=42`), trained ONLY on normal attack-free rows
- **Thresholds (selected on validation `hai-test1.txt`)**: `warning_threshold=0.712`, `critical_threshold=0.990`
- **Guard Dataset**: 120 seeded prompts (60 benign / 60 injection)

## Evaluation Results

| Component | Split | Metric | Value |
|---|---|---|---|
| OT Anomaly Detector (`IsolationForest`) | Validation (`hai-test1.txt`) | Precision | 0.5602 |
| OT Anomaly Detector (`IsolationForest`) | Validation (`hai-test1.txt`) | Recall | 0.5426 |
| OT Anomaly Detector (`IsolationForest`) | Validation (`hai-test1.txt`) | F1 | 0.5513 |
| OT Anomaly Detector (`IsolationForest`) | Held-Out Test (`hai-test2.txt`) | **Precision** | **0.2476** |
| OT Anomaly Detector (`IsolationForest`) | Held-Out Test (`hai-test2.txt`) | **Recall** | **0.3794** |
| OT Anomaly Detector (`IsolationForest`) | Held-Out Test (`hai-test2.txt`) | **F1** | **0.2997** |
| Copilot Guard (`TF-IDF + LogisticRegression`) | 25% Holdout | Accuracy | 1.0000 |
