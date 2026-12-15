"""Training script for PlantMind Predictive Maintenance (C-MAPSS FD001).

Run with:
    python -m services.pdm.train
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from services.pdm.preprocessing import (
    RANDOM_SEED,
    RUL_CLIP,
    compute_clipped_rul,
    fit_preprocessor,
    load_cmapss_file,
)

SERVICE_DIR = Path(__file__).resolve().parent
DATA_DIR = SERVICE_DIR / "data"
ARTIFACTS_DIR = SERVICE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "pdm_model.joblib"
METRICS_PATH = SERVICE_DIR / "METRICS.md"


def _build_demo_trajectory_rows(
    test_df: pd.DataFrame, unit_id: int = 24
) -> list[dict[str, float]]:
    """Extract ordered cycle readings for a real FD001 test engine for P-204 replay."""
    unit_df = test_df[test_df["unit_id"] == unit_id].sort_values("cycle")
    if unit_df.empty:
        first_uid = int(test_df["unit_id"].iloc[0])
        unit_df = test_df[test_df["unit_id"] == first_uid].sort_values("cycle")
    records: list[dict[str, float]] = []
    for _, row in unit_df.iterrows():
        records.append({col: float(row[col]) for col in test_df.columns if col != "unit_id"})
    return records


def train() -> dict[str, float]:
    """Train point + quantile RUL models on C-MAPSS FD001 and save artifacts."""
    np.random.seed(RANDOM_SEED)

    train_path = DATA_DIR / "train_FD001.txt"
    test_path = DATA_DIR / "test_FD001.txt"
    rul_path = DATA_DIR / "RUL_FD001.txt"

    if not (train_path.exists() and test_path.exists() and rul_path.exists()):
        raise FileNotFoundError(
            f"C-MAPSS FD001 files not found in {DATA_DIR}. "
            "Expected train_FD001.txt, test_FD001.txt, RUL_FD001.txt."
        )

    train_df = load_cmapss_file(str(train_path))
    test_df = load_cmapss_file(str(test_path))
    true_rul = pd.read_csv(rul_path, header=None)[0].to_numpy(dtype=np.float64)

    preprocessor = fit_preprocessor(train_df)
    X_train = preprocessor.transform_dataframe(train_df)
    y_train = compute_clipped_rul(train_df, rul_clip=RUL_CLIP)

    X_test_all = preprocessor.transform_dataframe(test_df)
    # Evaluate on the last recorded cycle of each test engine (standard FD001 benchmark)
    last_idx = test_df.groupby("unit_id", sort=False)["cycle"].idxmax().to_numpy()
    pos_map = {idx: pos for pos, idx in enumerate(test_df.index)}
    last_positions = [pos_map[i] for i in last_idx]
    X_test_last = X_test_all[last_positions]

    common_params = dict(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )

    model_mean = HistGradientBoostingRegressor(loss="squared_error", **common_params)
    model_mean.fit(X_train, y_train)

    model_q10 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.10, **common_params
    )
    model_q10.fit(X_train, y_train)

    model_q90 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, **common_params
    )
    model_q90.fit(X_train, y_train)

    y_pred_raw = np.clip(model_mean.predict(X_test_last), 0.0, RUL_CLIP)
    y_q10_raw = np.clip(model_q10.predict(X_test_last), 0.0, RUL_CLIP)
    y_q90_raw = np.clip(model_q90.predict(X_test_last), 0.0, RUL_CLIP)

    # Compare against clipped true RUL (standard FD001 evaluation) and unclipped true RUL
    true_rul_clipped = np.minimum(true_rul, RUL_CLIP)
    rmse_clipped = float(root_mean_squared_error(true_rul_clipped, y_pred_raw))
    mae_clipped = float(mean_absolute_error(true_rul_clipped, y_pred_raw))
    rmse_unclipped = float(root_mean_squared_error(true_rul, y_pred_raw))
    coverage = float(np.mean((true_rul_clipped >= y_q10_raw) & (true_rul_clipped <= y_q90_raw)))

    # Compute permutation importance on test_last and aggregate per sensor
    perm = permutation_importance(
        model_mean,
        X_test_last,
        true_rul_clipped,
        n_repeats=10,
        random_state=RANDOM_SEED,
    )
    sensor_importance: dict[str, float] = {s: 0.0 for s in preprocessor.kept_sensors}
    for feat_name, imp in zip(preprocessor.feature_names, perm.importances_mean):
        base_sensor = feat_name.split("_")[0]
        if base_sensor in sensor_importance:
            sensor_importance[base_sensor] += max(0.0, float(imp))

    demo_rows = _build_demo_trajectory_rows(test_df, unit_id=24)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "preprocessor": preprocessor,
        "model_mean": model_mean,
        "model_q10": model_q10,
        "model_q90": model_q90,
        "sensor_importance": sensor_importance,
        "demo_trajectory_rows": demo_rows,
        "rul_clip": RUL_CLIP,
        "random_seed": RANDOM_SEED,
    }
    joblib.dump(bundle, MODEL_PATH)

    top_global = sorted(sensor_importance.items(), key=lambda kv: kv[1], reverse=True)[:5]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    metrics_md = f"""# PdM Service Metrics

- **Date**: {today}
- **Dataset**: NASA C-MAPSS FD001 (`train_FD001.txt`: {len(train_df)} rows / 100 engines, `test_FD001.txt`: {len(test_df)} rows / 100 engines)
- **Split**: Official FD001 train/test split (evaluated on last cycle of each of the 100 test engines)
- **Model**: `HistGradientBoostingRegressor` (`squared_error` + `quantile` 0.10 / 0.90), `RUL_CLIP = {int(RUL_CLIP)}`, `random_state = {RANDOM_SEED}`
- **Features**: {len(preprocessor.kept_sensors)} kept sensors (`{', '.join(preprocessor.kept_sensors)}`) with 30-cycle rolling mean, std, and slope ({len(preprocessor.feature_names)} total features)

## Evaluation Results

| Metric | Value |
|---|---|
| Test RMSE (clipped RUL <= 125) | {rmse_clipped:.2f} cycles |
| Test MAE (clipped RUL <= 125) | {mae_clipped:.2f} cycles |
| Test RMSE (unclipped RUL) | {rmse_unclipped:.2f} cycles |
| 80% PI Coverage (q10..q90) | {coverage * 100:.1f}% |

## Top Global Sensors (Permutation Importance)

{chr(10).join(f"- `{s}`: {imp:.3f}" for s, imp in top_global)}
"""
    METRICS_PATH.write_text(metrics_md, encoding="utf-8")

    return {
        "rmse_clipped": rmse_clipped,
        "mae_clipped": mae_clipped,
        "rmse_unclipped": rmse_unclipped,
        "coverage": coverage,
    }


if __name__ == "__main__":
    metrics = train()
    print("Training complete:", metrics)
