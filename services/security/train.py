"""Training script for PlantMind Security service.

Trains:
1. Isolation Forest OT anomaly detector on real HAI 23.05 (or synthetic fallback) -> artifacts/ot_detector.joblib
2. Prompt-injection text classifier -> artifacts/guard_clf.joblib

Writes precision, recall, F1, and guard metrics to services/security/METRICS.md.

Run with:
    python -m services.security.train
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from services.security.guard import (
    GUARD_MODEL_PATH,
    build_guard_dataset,
    train_guard_classifier,
)
from services.security.ot_detector import (
    ARTIFACTS_DIR,
    OT_MODEL_PATH,
    RANDOM_SEED,
    extract_windows_matrix,
    load_hai_splits,
)

SERVICE_DIR = Path(__file__).resolve().parent
DATA_DIR = SERVICE_DIR / "data"
METRICS_PATH = SERVICE_DIR / "METRICS.md"
WINDOW_SIZE = 30
TRAIN_STEP = 60
EVAL_STEP = 15


def _load_file_windows(
    data_path: Path,
    channels: list[str],
    label_path: Path | None,
    window_size: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray]:
    df = pd.read_csv(data_path, usecols=channels)
    arr = df[channels].to_numpy(dtype=np.float64)
    if label_path is not None:
        lbl = pd.read_csv(label_path, usecols=["label"])["label"].to_numpy(dtype=int)
    else:
        lbl = np.zeros(len(arr), dtype=int)
    X_win, y_win, starts = extract_windows_matrix(arr, lbl, window_size=window_size, step=step)
    return X_win, y_win, starts, arr


def train() -> dict[str, float]:
    np.random.seed(RANDOM_SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    spec = load_hai_splits(DATA_DIR, seed=RANDOM_SEED)
    channels: list[str] = spec["channels"]
    dataset_label: str = spec["dataset_label"]

    if spec["is_real"]:
        train_arrays = []
        total_train_rows = 0
        for tf in spec["train_files"]:
            x_tr, _, _, raw_arr = _load_file_windows(
                tf, channels, label_path=None, window_size=WINDOW_SIZE, step=TRAIN_STEP
            )
            train_arrays.append(x_tr)
            total_train_rows += len(raw_arr)
        X_train = np.vstack(train_arrays)

        X_val, y_val, _, _ = _load_file_windows(
            spec["val_file"],
            channels,
            label_path=spec["val_label_file"],
            window_size=WINDOW_SIZE,
            step=EVAL_STEP,
        )
        X_test, y_test, test_starts, test_arr = _load_file_windows(
            spec["test_file"],
            channels,
            label_path=spec["test_label_file"],
            window_size=WINDOW_SIZE,
            step=EVAL_STEP,
        )
        val_rows = len(pd.read_csv(spec["val_label_file"], usecols=["label"]))
        test_rows = len(test_arr)
        split_desc = (
            f"Real HAI 23.05 split — Normal training: `hai-train1..4.txt` ({total_train_rows:,} attack-free rows, "
            f"subsampled at `window={WINDOW_SIZE}`, `step={TRAIN_STEP}` -> `{len(X_train):,}` normal windows); "
            f"Validation: `hai-test1.txt` ({val_rows:,} rows -> `{len(X_val):,}` windows, `{int(y_val.sum())}` attack); "
            f"Held-out Test: `hai-test2.txt` ({test_rows:,} rows -> `{len(X_test):,}` windows, `{int(y_test.sum())}` attack / `{int((y_test == 0).sum())}` normal)"
        )
    else:
        df = spec["synthetic_df"]
        lbl = spec["synthetic_labels"]
        arr = df[channels].to_numpy(dtype=np.float64)
        X_all, y_all, all_starts = extract_windows_matrix(arr, lbl, window_size=10, step=5)
        normal_idx = np.where(y_all == 0)[0]
        attack_idx = np.where(y_all == 1)[0]
        n_train = int(0.6 * len(normal_idx))
        n_val = int(0.2 * len(normal_idx))
        X_train = X_all[normal_idx[:n_train]]
        val_idx = np.concatenate([normal_idx[n_train : n_train + n_val], attack_idx[: len(attack_idx) // 2]])
        test_idx = np.concatenate([normal_idx[n_train + n_val :], attack_idx[len(attack_idx) // 2 :]])
        X_val, y_val = X_all[val_idx], y_all[val_idx]
        X_test, y_test = X_all[test_idx], y_all[test_idx]
        test_starts = [all_starts[i] for i in test_idx]
        test_arr = arr
        total_train_rows = len(arr)
        split_desc = (
            f"Synthetic fallback split — `{len(X_train)}` normal train windows, "
            f"`{len(X_val)}` validation windows, `{len(X_test)}` test windows"
        )

    # Fit StandardScaler and IsolationForest ONLY on normal (attack-free) training windows
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    iso = IsolationForest(
        n_estimators=200,
        max_samples=2048 if len(X_train_s) > 2048 else "auto",
        contamination="auto",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(X_train_s)

    # Calibrate normalization & thresholds ONLY on validation set (hai-test1)
    val_raw = -iso.decision_function(X_val_s)
    raw_low = float(np.percentile(val_raw, 5))
    raw_high = float(max(np.percentile(val_raw, 98), raw_low + 1e-3))

    def _norm(raw_arr: np.ndarray) -> np.ndarray:
        return np.clip((raw_arr - raw_low) / (raw_high - raw_low), 0.0, 1.0)

    val_scores = _norm(val_raw)
    best_f1, warning_threshold = -1.0, 0.5
    for q in np.linspace(50.0, 99.5, 100):
        th = float(np.percentile(val_scores, q))
        score_f1 = float(f1_score(y_val, (val_scores >= th).astype(int), zero_division=0))
        if score_f1 > best_f1:
            best_f1 = score_f1
            warning_threshold = th

    val_atk_scores = val_scores[y_val == 1]
    critical_threshold = float(
        min(0.99, max(warning_threshold + 0.1, float(np.percentile(val_atk_scores, 75)) if len(val_atk_scores) else 0.9))
    )

    val_pred = (val_scores >= warning_threshold).astype(int)
    val_p = float(precision_score(y_val, val_pred, zero_division=0))
    val_r = float(recall_score(y_val, val_pred, zero_division=0))
    val_f1 = float(f1_score(y_val, val_pred, zero_division=0))

    # Final evaluation on held-out test set (hai-test2)
    test_scores = _norm(-iso.decision_function(X_test_s))
    test_pred = (test_scores >= warning_threshold).astype(int)
    precision = float(precision_score(y_test, test_pred, zero_division=0))
    recall = float(recall_score(y_test, test_pred, zero_division=0))
    f1 = float(f1_score(y_test, test_pred, zero_division=0))

    # Extract 5 real labelled attack windows from held-out test data for get_demo_attack_windows()
    win_len = WINDOW_SIZE if spec["is_real"] else 10
    detected_atk_indices = np.where((y_test == 1) & (test_scores >= warning_threshold))[0]
    if len(detected_atk_indices) == 0:
        detected_atk_indices = np.where(y_test == 1)[0]
    ranked = sorted(detected_atk_indices, key=lambda idx: float(test_scores[idx]), reverse=True)[:5]

    demo_attack_windows: list[dict[str, Any]] = []
    for idx in ranked:
        s_row = int(test_starts[int(idx)])
        block = test_arr[s_row : s_row + win_len]
        win_dicts = [
            {ch: float(block[r, c]) for c, ch in enumerate(channels)}
            for r in range(len(block))
        ]
        demo_attack_windows.append(
            {
                "window": win_dicts,
                "label": 1,
                "asset_ids": ["Pump P-204", "PLC-L2-04"],
                "source": "hai-test2.txt" if spec["is_real"] else "synthetic",
            }
        )

    ot_bundle = {
        "model": iso,
        "scaler": scaler,
        "channels": channels,
        "raw_low": raw_low,
        "raw_high": raw_high,
        "warning_threshold": warning_threshold,
        "critical_threshold": critical_threshold,
        "demo_attack_windows": demo_attack_windows,
    }
    joblib.dump(ot_bundle, OT_MODEL_PATH)

    # Train prompt-injection guard classifier (unchanged)
    guard_texts, guard_labels = build_guard_dataset()
    _, g_te_x, _, g_te_y = train_test_split(
        guard_texts, guard_labels, test_size=0.25, random_state=RANDOM_SEED, stratify=guard_labels
    )
    guard_clf = train_guard_classifier(seed=RANDOM_SEED)
    guard_acc = float(accuracy_score(g_te_y, guard_clf.predict(g_te_x)))
    joblib.dump(guard_clf, GUARD_MODEL_PATH)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    metrics_md = f"""# Security Service Metrics

- **Date**: {today}
- **OT Dataset**: {dataset_label} ({"**Real HAI 23.05 data**" if spec["is_real"] else "Synthetic fallback"})
- **Split**: {split_desc}
- **Selected Sensor Columns ({len(channels)})**: `{', '.join(channels)}`
- **Windowing**: `window={win_len}`, 5 stats/channel (`mean`, `std`, `min`, `max`, `mean_abs_diff`) -> `{len(channels) * 5}` features
- **OT Model**: `StandardScaler` + `IsolationForest` (`n_estimators=200`, `max_samples=2048`, `random_state={RANDOM_SEED}`), trained ONLY on normal attack-free rows
- **Thresholds (selected on validation `hai-test1.txt`)**: `warning_threshold={warning_threshold:.3f}`, `critical_threshold={critical_threshold:.3f}`
- **Guard Dataset**: 120 seeded prompts (60 benign / 60 injection)

## Evaluation Results

| Component | Split | Metric | Value |
|---|---|---|---|
| OT Anomaly Detector (`IsolationForest`) | Validation (`hai-test1.txt`) | Precision | {val_p:.4f} |
| OT Anomaly Detector (`IsolationForest`) | Validation (`hai-test1.txt`) | Recall | {val_r:.4f} |
| OT Anomaly Detector (`IsolationForest`) | Validation (`hai-test1.txt`) | F1 | {val_f1:.4f} |
| OT Anomaly Detector (`IsolationForest`) | Held-Out Test (`hai-test2.txt`) | **Precision** | **{precision:.4f}** |
| OT Anomaly Detector (`IsolationForest`) | Held-Out Test (`hai-test2.txt`) | **Recall** | **{recall:.4f}** |
| OT Anomaly Detector (`IsolationForest`) | Held-Out Test (`hai-test2.txt`) | **F1** | **{f1:.4f}** |
| Copilot Guard (`TF-IDF + LogisticRegression`) | 25% Holdout | Accuracy | {guard_acc:.4f} |
"""
    METRICS_PATH.write_text(metrics_md, encoding="utf-8")
    return {
        "val_precision": val_p,
        "val_recall": val_r,
        "val_f1": val_f1,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "guard_acc": guard_acc,
    }


if __name__ == "__main__":
    res = train()
    print("Security training complete:", res)
