"""Isolation Forest OT network anomaly detector for HAI 23.05 telemetry."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from shared.schemas import SecurityAlert, Severity

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
OT_MODEL_PATH = ARTIFACTS_DIR / "ot_detector.joblib"
RANDOM_SEED = 42

DEFAULT_CHANNELS = [
    "P1_FCV01D",
    "P1_PIT01",
    "P1_LIT01",
    "P2_SIT01",
    "P2_VTR01",
    "P3_FIT01",
    "modbus_writes",
    "packet_rate",
]

# 30 non-constant process & actuator channels spanning HAI subsystems P1-P4
HAI_2305_CHANNELS = [
    "P1_FCV01D",
    "P1_FCV01Z",
    "P1_FCV03D",
    "P1_FCV03Z",
    "P1_FT01",
    "P1_FT02",
    "P1_FT03",
    "P1_LCV01D",
    "P1_LCV01Z",
    "P1_LIT01",
    "P1_PCV01D",
    "P1_PCV01Z",
    "P1_PIT01",
    "P1_PIT02",
    "P1_TIT01",
    "P1_TIT02",
    "P2_SCO",
    "P2_SIT01",
    "P2_VIBTR01",
    "P2_VT01",
    "P3_FIT01",
    "P3_LCP01D",
    "P3_LCV01D",
    "P3_LIT01",
    "P3_PIT01",
    "P4_ST_FD",
    "P4_ST_GOV",
    "P4_ST_LD",
    "P4_ST_PO",
    "P4_ST_PT01",
]


def extract_window_vector(
    window: Sequence[dict[str, float]], channels: Sequence[str]
) -> np.ndarray:
    """Compute windowed statistics (mean, std, min, max, mean_abs_diff) per channel."""
    if not window:
        return np.zeros((1, len(channels) * 5), dtype=np.float64)

    feats: list[float] = []
    for ch in channels:
        vals = np.array([float(row.get(ch, 0.0)) for row in window], dtype=np.float64)
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=0))
        min_v = float(np.min(vals))
        max_v = float(np.max(vals))
        diff_v = float(np.mean(np.abs(np.diff(vals)))) if len(vals) > 1 else 0.0
        feats.extend([mean_v, std_v, min_v, max_v, diff_v])
    return np.array([feats], dtype=np.float64)


def extract_windows_matrix(
    arr: np.ndarray,
    labels: np.ndarray,
    window_size: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Vectorized sliding-window feature extraction matching extract_window_vector order."""
    n_rows = len(arr)
    if n_rows < window_size:
        return np.empty((0, arr.shape[1] * 5), dtype=np.float64), np.empty((0,), dtype=int), []

    starts = np.arange(0, n_rows - window_size + 1, step)
    idx = starts[:, None] + np.arange(window_size)[None, :]
    W = np.nan_to_num(arr[idx], nan=0.0, posinf=0.0, neginf=0.0)  # (N, win, C)
    mean = W.mean(axis=1)
    std = W.std(axis=1, ddof=0)
    mn = W.min(axis=1)
    mx = W.max(axis=1)
    diff = np.abs(np.diff(W, axis=1)).mean(axis=1) if window_size > 1 else np.zeros_like(mean)

    # Interleave per channel: [mean_0, std_0, min_0, max_0, diff_0, ...]
    X = np.stack([mean, std, mn, mx, diff], axis=2).reshape(len(starts), -1)
    y = (labels[idx].max(axis=1) > 0).astype(int)
    return X, y, starts.tolist()


class OTDetector:
    """Windowed Isolation Forest scorer for OT telemetry."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.model: IsolationForest = bundle["model"]
        self.scaler: Optional[StandardScaler] = bundle.get("scaler")
        self.channels: list[str] = bundle["channels"]
        self.raw_low: float = float(bundle["raw_low"])
        self.raw_high: float = float(bundle["raw_high"])
        self.warning_threshold: float = float(bundle["warning_threshold"])
        self.critical_threshold: float = float(bundle["critical_threshold"])
        self.demo_attack_windows: list[dict[str, Any]] = bundle.get(
            "demo_attack_windows", []
        )

    @classmethod
    def load(cls, model_path: Path = OT_MODEL_PATH) -> Optional["OTDetector"]:
        if not model_path.exists():
            return None
        bundle = joblib.load(model_path)
        return cls(bundle)

    def raw_score_batch(self, X: np.ndarray) -> np.ndarray:
        """Return higher-is-more-anomalous raw scores from IsolationForest."""
        return -self.model.decision_function(X)

    def normalize_score(self, raw_score: float) -> float:
        span = max(self.raw_high - self.raw_low, 1e-6)
        return round(float(np.clip((raw_score - self.raw_low) / span, 0.0, 1.0)), 4)

    def score_to_severity(self, anomaly_score: float) -> Severity:
        if anomaly_score >= self.critical_threshold:
            return "critical"
        if anomaly_score >= self.warning_threshold:
            return "warning"
        return "info"

    def score_window(
        self, window: Sequence[dict[str, float]], asset_ids: Optional[list[str]] = None
    ) -> SecurityAlert:
        """Score an OT telemetry window and return a SecurityAlert."""
        X = extract_window_vector(window, self.channels)
        if self.scaler is not None:
            X = self.scaler.transform(X)
        raw = float(self.raw_score_batch(X)[0])
        anomaly_score = self.normalize_score(raw)
        severity = self.score_to_severity(anomaly_score)
        assets = asset_ids or ["Pump P-204", "PLC-L2-04"]

        if severity == "critical":
            desc = "Critical OT telemetry anomaly: sustained actuator/Modbus deviation detected."
        elif severity == "warning":
            desc = "Warning: anomalous OT packet cadence or sensor drift in telemetry window."
        else:
            desc = "OT telemetry window within normal operating envelope."

        return SecurityAlert(
            alert_id=f"SEC-{uuid.uuid4().hex[:6].upper()}",
            ts=datetime.now(timezone.utc),
            source="ot_network",
            anomaly_score=anomaly_score,
            severity=severity,
            description=desc,
            affected_assets=assets,
        )

    def get_demo_attack_windows(self) -> list[dict[str, Any]]:
        """Return a labelled replayable attack segment."""
        return self.demo_attack_windows


def load_hai_splits(data_dir: Path, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Detect real HAI 23.05 files in data_dir or fall back to synthetic OT telemetry."""
    train_files = sorted(data_dir.glob("hai-train*.txt")) or sorted(data_dir.glob("*train*.csv"))
    test1 = data_dir / "hai-test1.txt"
    lbl1 = data_dir / "label-test1.txt"
    test2 = data_dir / "hai-test2.txt"
    lbl2 = data_dir / "label-test2.txt"

    if train_files and test1.exists() and lbl1.exists() and test2.exists() and lbl2.exists():
        sample_cols = list(pd.read_csv(train_files[0], nrows=1).columns)
        channels = [c for c in HAI_2305_CHANNELS if c in sample_cols]
        return {
            "is_real": True,
            "dataset_label": "Real HAI 23.05 ICS Security Dataset",
            "channels": channels,
            "train_files": train_files,
            "val_file": test1,
            "val_label_file": lbl1,
            "test_file": test2,
            "test_label_file": lbl2,
        }

    # Synthetic fallback if real HAI files are missing
    rng = np.random.default_rng(seed)
    n_normal = 1800
    n_attack = 400
    n_total = n_normal + n_attack

    data = {
        "P1_FCV01D": rng.normal(50.0, 2.5, size=n_total),
        "P1_PIT01": rng.normal(1.8, 0.08, size=n_total),
        "P1_LIT01": rng.normal(420.0, 6.0, size=n_total),
        "P2_SIT01": rng.normal(1450.0, 15.0, size=n_total),
        "P2_VTR01": rng.normal(2.2, 0.15, size=n_total),
        "P3_FIT01": rng.normal(32.0, 1.2, size=n_total),
        "modbus_writes": rng.poisson(4.0, size=n_total).astype(float),
        "packet_rate": rng.normal(120.0, 10.0, size=n_total),
    }
    labels = np.zeros(n_total, dtype=int)
    atk_slice = slice(n_normal, n_total)
    data["P1_FCV01D"][atk_slice] += rng.normal(22.0, 5.0, size=n_attack)
    data["P1_PIT01"][atk_slice] += rng.normal(0.9, 0.2, size=n_attack)
    data["P2_VTR01"][atk_slice] += rng.normal(3.5, 0.6, size=n_attack)
    data["modbus_writes"][atk_slice] += rng.poisson(38.0, size=n_attack).astype(float)
    data["packet_rate"][atk_slice] += rng.normal(220.0, 25.0, size=n_attack)
    labels[atk_slice] = 1

    return {
        "is_real": False,
        "dataset_label": "Synthetic HAI-Style OT Telemetry (2200 rows)",
        "channels": DEFAULT_CHANNELS,
        "synthetic_df": pd.DataFrame(data),
        "synthetic_labels": labels,
    }
