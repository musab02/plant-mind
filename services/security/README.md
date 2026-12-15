# PlantMind Security Service

Provides OT network anomaly detection (`IsolationForest` trained on HAI 23.05 telemetry), Copilot prompt-injection guardrails (`rules` + `TF-IDF LogisticRegression` + RAG chunk sanitizer), RBAC, and a tamper-evident SHA-256 hash-chained audit log.

## Dataset & License

- **Dataset**: **HIL-based Augmented ICS (HAI) Security Dataset — Version `23.05`** (`hai3`, August 2022 collection)
- **Source**: `https://github.com/icsdataset/hai`
- **License**: **CC BY 4.0** (Creative Commons Attribution 4.0 International — free to share and adapt with attribution).

### Files & Split (`services/security/data/`)

- **Training (normal, attack-free only)**: `hai-train1.txt` (`280,800` rows), `hai-train2.txt` (`291,600` rows), `hai-train3.txt` (`126,000` rows), `hai-train4.txt` (`198,000` rows) — **896,400** normal rows total, subsampled at `window=30`, `step=60` (`14,940` windows) so training finishes in seconds on a laptop.
- **Validation (threshold selection)**: `hai-test1.txt` + `label-test1.txt` (`54,000` rows, 14 labelled attacks).
- **Held-out Test (final evaluation)**: `hai-test2.txt` + `label-test2.txt` (`230,400` rows, 40 labelled attacks).
- **Selected 30 Sensor Columns**: `P1_FCV01D`, `P1_FCV01Z`, `P1_FCV03D`, `P1_FCV03Z`, `P1_FT01`, `P1_FT02`, `P1_FT03`, `P1_LCV01D`, `P1_LCV01Z`, `P1_LIT01`, `P1_PCV01D`, `P1_PCV01Z`, `P1_PIT01`, `P1_PIT02`, `P1_TIT01`, `P1_TIT02`, `P2_SCO`, `P2_SIT01`, `P2_VIBTR01`, `P2_VT01`, `P3_FIT01`, `P3_LCP01D`, `P3_LCV01D`, `P3_LIT01`, `P3_PIT01`, `P4_ST_FD`, `P4_ST_GOV`, `P4_ST_LD`, `P4_ST_PO`, `P4_ST_PT01`.

If the HAI files are missing from `services/security/data/`, `python -m services.security.train` automatically falls back to a seeded synthetic OT telemetry dataset.
