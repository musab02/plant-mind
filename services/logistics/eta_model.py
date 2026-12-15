"""Late-delivery risk classifier and urgency-weighted supplier selector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ETA_MODEL_PATH = ARTIFACTS_DIR / "eta_model.joblib"
RANDOM_SEED = 42

FEATURE_COLS = [
    "shipping_mode",
    "region",
    "scheduled_ship_days",
    "quantity",
    "category",
]
CAT_COLS = ["shipping_mode", "region", "category"]
NUM_COLS = ["scheduled_ship_days", "quantity"]

URGENCY_WEIGHTS: dict[Literal["low", "normal", "high"], dict[str, float]] = {
    "high": {"lead_time": 0.65, "delay_risk": 0.25, "cost": 0.10},
    "normal": {"lead_time": 0.40, "delay_risk": 0.30, "cost": 0.30},
    "low": {"lead_time": 0.15, "delay_risk": 0.25, "cost": 0.60},
}


def build_eta_pipeline(seed: int = RANDOM_SEED) -> Pipeline:
    """Build sklearn pipeline using only order-time features."""
    pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    clf = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.06,
        max_leaf_nodes=31,
        random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


DATACO_USECOLS = [
    "Shipping Mode",
    "Order Region",
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Category Name",
    "Late_delivery_risk",
]


def load_dataco_or_synthetic(data_dir: Path, seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.Series, str]:
    """Load DataCo CSV (encoding='latin-1') if present, else generate seeded stand-in."""
    csv_candidates = list(data_dir.glob("*DataCo*.csv")) + list(data_dir.glob("*.csv"))
    if csv_candidates:
        raw = pd.read_csv(
            csv_candidates[0],
            encoding="latin-1",
            usecols=DATACO_USECOLS,
        )
        df = pd.DataFrame(
            {
                "shipping_mode": raw["Shipping Mode"].astype(str).str.strip(),
                "region": raw["Order Region"].astype(str).str.strip(),
                "scheduled_ship_days": pd.to_numeric(
                    raw["Days for shipment (scheduled)"], errors="coerce"
                ).fillna(3.0),
                "quantity": pd.to_numeric(
                    raw["Order Item Quantity"], errors="coerce"
                ).fillna(1.0),
                "category": raw["Category Name"].astype(str).str.strip(),
            }
        )
        y = pd.to_numeric(raw["Late_delivery_risk"], errors="coerce").fillna(0).astype(int)
        return df, y, f"Real DataCo Smart Supply Chain ({csv_candidates[0].name}, {len(df):,} rows)"

    rng = np.random.default_rng(seed)
    n = 2500
    modes = ["Standard Class", "Second Class", "First Class", "Same Day"]
    regions = ["Western Europe", "Central Europe", "North America", "East Asia"]
    cats = ["Bearings", "Sensors", "Valves", "Motors", "Seals"]

    ship_mode = rng.choice(modes, size=n, p=[0.45, 0.25, 0.20, 0.10])
    region = rng.choice(regions, size=n)
    sched_days = rng.integers(1, 7, size=n).astype(float)
    qty = rng.integers(1, 12, size=n).astype(float)
    cat = rng.choice(cats, size=n)

    mode_logit = np.where(
        ship_mode == "Standard Class",
        0.55,
        np.where(ship_mode == "Second Class", 0.15, np.where(ship_mode == "First Class", -0.85, -1.35)),
    )
    reg_logit = np.where(region == "East Asia", 0.50, np.where(region == "Central Europe", -0.35, 0.05))
    logit = mode_logit + reg_logit + 0.18 * (sched_days - 3.0) + 0.05 * (qty - 4.0)
    prob = 1.0 / (1.0 + np.exp(-logit))
    y_arr = (rng.uniform(0.0, 1.0, size=n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "shipping_mode": ship_mode,
            "region": region,
            "scheduled_ship_days": sched_days,
            "quantity": qty,
            "category": cat,
        }
    )
    return df, pd.Series(y_arr, name="late_delivery_risk"), "Synthetic DataCo Stand-In (2500 orders)"


class DelayRiskModel:
    """Wrapper around trained late-delivery classifier."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    @classmethod
    def load(cls, model_path: Path = ETA_MODEL_PATH) -> Optional["DelayRiskModel"]:
        if not model_path.exists():
            return None
        pipeline = joblib.load(model_path)
        return cls(pipeline=pipeline)

    def predict_delay_risk(
        self,
        shipping_mode: str,
        region: str,
        scheduled_ship_days: float,
        quantity: float,
        category: str,
    ) -> float:
        """Predict probability of late delivery in [0.0, 1.0]."""
        row = pd.DataFrame(
            [
                {
                    "shipping_mode": shipping_mode,
                    "region": region,
                    "scheduled_ship_days": float(scheduled_ship_days),
                    "quantity": float(quantity),
                    "category": category,
                }
            ]
        )
        prob = float(self.pipeline.predict_proba(row)[0, 1])
        return round(float(np.clip(prob, 0.0, 1.0)), 4)


def select_best_supplier(
    suppliers: Sequence[dict[str, Any]],
    urgency: Literal["low", "normal", "high"],
    delay_model: DelayRiskModel,
    category: str,
    quantity: float = 2.0,
) -> tuple[dict[str, Any], float]:
    """Rank suppliers by weighted normalized lead time, delay risk, and cost."""
    weights = URGENCY_WEIGHTS[urgency]
    enriched: list[tuple[dict[str, Any], float]] = []
    for sup in suppliers:
        risk = delay_model.predict_delay_risk(
            shipping_mode=sup["shipping_mode"],
            region=sup["region"],
            scheduled_ship_days=sup["scheduled_ship_days"],
            quantity=quantity,
            category=category,
        )
        enriched.append((sup, risk))

    leads = [s["lead_time_days"] for s, _ in enriched]
    costs = [s["unit_cost"] for s, _ in enriched]
    risks = [r for _, r in enriched]

    def _norm(val: float, arr: list[float]) -> float:
        lo, hi = min(arr), max(arr)
        return 0.0 if hi - lo < 1e-9 else (val - lo) / (hi - lo)

    scored: list[tuple[float, dict[str, Any], float]] = []
    for sup, risk in enriched:
        score = (
            weights["lead_time"] * _norm(sup["lead_time_days"], leads)
            + weights["delay_risk"] * _norm(risk, risks)
            + weights["cost"] * _norm(sup["unit_cost"], costs)
        )
        scored.append((score, sup, risk))

    scored.sort(key=lambda item: (item[0], item[1]["lead_time_days"], item[1]["name"]))
    _, best_sup, best_risk = scored[0]
    return best_sup, best_risk
