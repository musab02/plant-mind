"""Training script for PlantMind Logistics service.

Seeds the 50-part SQLite inventory store, trains the DataCo late-delivery
classifier, and writes evaluation metrics to services/logistics/METRICS.md.

Run with:
    python -m services.logistics.train
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from services.logistics.eta_model import (
    ARTIFACTS_DIR,
    ETA_MODEL_PATH,
    FEATURE_COLS,
    RANDOM_SEED,
    build_eta_pipeline,
    load_dataco_or_synthetic,
)
from services.logistics.inventory import DB_PATH, seed_inventory_db

SERVICE_DIR = Path(__file__).resolve().parent
DATA_DIR = SERVICE_DIR / "data"
METRICS_PATH = SERVICE_DIR / "METRICS.md"


def train() -> dict[str, float]:
    np.random.seed(RANDOM_SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    seed_inventory_db(DB_PATH, seed=RANDOM_SEED)

    X, y, dataset_label = load_dataco_or_synthetic(DATA_DIR, seed=RANDOM_SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X[FEATURE_COLS],
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    pipeline = build_eta_pipeline(seed=RANDOM_SEED)
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, y_prob))
    pos_rate = float(y_test.mean())

    joblib.dump(pipeline, ETA_MODEL_PATH)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    is_real_dataco = dataset_label.startswith("Real DataCo")
    data_kind = "Real DataCo Smart Supply Chain CSV (`services/logistics/data/DataCoSupplyChainDataset.csv`)" if is_real_dataco else "Synthetic DataCo Stand-In"
    metrics_md = f"""# Logistics Service Metrics

- **Date**: {today}
- **Dataset**: {dataset_label} ({data_kind})
- **Total Rows**: {len(X):,}
- **Split**: 80/20 stratified train/test (`{len(X_train):,}` train / `{len(X_test):,}` test, `random_state = {RANDOM_SEED}`)
- **Order-Time CSV Columns Used**: `Shipping Mode`, `Order Region`, `Days for shipment (scheduled)`, `Order Item Quantity`, `Category Name` -> target `Late_delivery_risk` (mapped to `{', '.join(FEATURE_COLS)}`). Outcome-leaking columns (`Days for shipping (real)`, `Delivery Status`, `Order Status`, `shipping date (DateOrders)`) are excluded.
- **Model**: `HistGradientBoostingClassifier` + `OneHotEncoder` (`random_state = {RANDOM_SEED}`)

## Evaluation Results

| Metric | Value |
|---|---|
| Test ROC AUC | {auc:.4f} |
| Test Late-Delivery Base Rate | {pos_rate * 100:.1f}% |
| Spare-Parts Inventory | 50 **synthetic** spare parts in `inventory.db` (`BRG-6205` on_hand=3, reorder_point=5) — DataCo has no spare-parts inventory |
"""
    METRICS_PATH.write_text(metrics_md, encoding="utf-8")
    return {"roc_auc": auc}


if __name__ == "__main__":
    out = train()
    print("Logistics training complete:", out)
