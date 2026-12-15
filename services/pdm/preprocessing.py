"""Preprocessing and feature engineering for NASA C-MAPSS FD001."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
CMAPSS_COLUMNS = ["unit_id", "cycle", *OP_COLS, *SENSOR_COLS]

RUL_CLIP = 125.0
ROLLING_WINDOW = 30
RANDOM_SEED = 42


def load_cmapss_file(path: str) -> pd.DataFrame:
    """Load a whitespace-delimited C-MAPSS text file with the 26 named columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(CMAPSS_COLUMNS)].copy()
    df.columns = CMAPSS_COLUMNS
    return df


def _rolling_slope(arr: np.ndarray) -> float:
    """Compute linear slope over a 1D array of cycle values."""
    n = len(arr)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_mean = 0.5 * (n - 1)
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    if denom == 0.0:
        return 0.0
    y_mean = float(np.mean(arr))
    return float(np.dot(dx, arr - y_mean) / denom)


@dataclass
class PreprocessorState:
    """Fitted preprocessing parameters persisted alongside the PdM models."""

    kept_sensors: list[str]
    feature_names: list[str]
    n_regimes: int
    kmeans: KMeans
    regime_min: dict[int, dict[str, float]]
    regime_max: dict[int, dict[str, float]]

    def assign_regimes(self, df: pd.DataFrame) -> np.ndarray:
        """Assign each row to its nearest operating-condition regime."""
        ops = df[OP_COLS].to_numpy(dtype=np.float64)
        return self.kmeans.predict(ops)

    def normalize_sensors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Min-max normalize kept sensors per operating condition regime."""
        out = df[["unit_id", "cycle"]].copy() if "unit_id" in df.columns else pd.DataFrame(index=df.index)
        regimes = self.assign_regimes(df)
        for sensor in self.kept_sensors:
            vals = df[sensor].to_numpy(dtype=np.float64)
            norm = np.empty_like(vals)
            for r in np.unique(regimes):
                mask = regimes == r
                lo = self.regime_min[int(r)][sensor]
                hi = self.regime_max[int(r)][sensor]
                span = hi - lo
                if span < 1e-8:
                    norm[mask] = 0.0
                else:
                    norm[mask] = np.clip((vals[mask] - lo) / span, 0.0, 1.0)
            out[sensor] = norm
        return out

    def transform_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Normalize and compute 30-cycle rolling features for a multi-unit dataframe."""
        norm_df = self.normalize_sensors(df)
        feature_frames: list[pd.DataFrame] = []

        for _, group in norm_df.groupby("unit_id", sort=False):
            g = group.sort_values("cycle")
            cols: dict[str, np.ndarray] = {}
            for s in self.kept_sensors:
                series = g[s]
                cols[s] = series.to_numpy(dtype=np.float64)
                cols[f"{s}_roll_mean"] = (
                    series.rolling(ROLLING_WINDOW, min_periods=1).mean().to_numpy(dtype=np.float64)
                )
                cols[f"{s}_roll_std"] = (
                    series.rolling(ROLLING_WINDOW, min_periods=1)
                    .std(ddof=0)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                cols[f"{s}_roll_slope"] = (
                    series.rolling(ROLLING_WINDOW, min_periods=1)
                    .apply(_rolling_slope, raw=True)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
            feature_frames.append(pd.DataFrame(cols, index=g.index))

        combined = pd.concat(feature_frames).loc[df.index]
        return combined[self.feature_names].to_numpy(dtype=np.float64)

    def transform_single_window(self, readings: Sequence[dict[str, float]]) -> tuple[np.ndarray, dict[str, float]]:
        """Transform a single asset's ordered sensor readings into one feature vector.

        Returns (feature_vector_2d, latest_normalized_sensors).
        """
        window = readings[-ROLLING_WINDOW:]
        rows = []
        for r in window:
            row = {col: float(r.get(col, 0.0)) for col in OP_COLS}
            for s in self.kept_sensors:
                row[s] = float(r.get(s, 0.0))
            rows.append(row)
        df = pd.DataFrame(rows)
        norm_df = self.normalize_sensors(df)

        feat: dict[str, float] = {}
        latest_norm: dict[str, float] = {}
        for s in self.kept_sensors:
            arr = norm_df[s].to_numpy(dtype=np.float64)
            latest_val = float(arr[-1])
            latest_norm[s] = latest_val
            feat[s] = latest_val
            feat[f"{s}_roll_mean"] = float(np.mean(arr))
            feat[f"{s}_roll_std"] = float(np.std(arr, ddof=0))
            feat[f"{s}_roll_slope"] = _rolling_slope(arr)

        vec = np.array([[feat[name] for name in self.feature_names]], dtype=np.float64)
        return vec, latest_norm


def fit_preprocessor(train_df: pd.DataFrame, std_threshold: float = 1e-4) -> PreprocessorState:
    """Fit near-constant sensor filter and per-operating-condition min-max scaler."""
    stds = train_df[SENSOR_COLS].std(ddof=0)
    kept_sensors = [s for s in SENSOR_COLS if float(stds[s]) > std_threshold]

    # FD001 has 1 operating condition; check if op std is tiny, else cluster into regimes
    op_std = float(train_df[OP_COLS].std(ddof=0).sum())
    n_regimes = 1 if op_std < 0.5 else 6
    kmeans = KMeans(n_clusters=n_regimes, random_state=RANDOM_SEED, n_init=10)
    regimes = kmeans.fit_predict(train_df[OP_COLS].to_numpy(dtype=np.float64))

    regime_min: dict[int, dict[str, float]] = {}
    regime_max: dict[int, dict[str, float]] = {}
    for r in range(n_regimes):
        sub = train_df.loc[regimes == r, kept_sensors]
        regime_min[r] = {s: float(sub[s].min()) for s in kept_sensors}
        regime_max[r] = {s: float(sub[s].max()) for s in kept_sensors}

    feature_names: list[str] = []
    for s in kept_sensors:
        feature_names.extend([s, f"{s}_roll_mean", f"{s}_roll_std", f"{s}_roll_slope"])

    return PreprocessorState(
        kept_sensors=kept_sensors,
        feature_names=feature_names,
        n_regimes=n_regimes,
        kmeans=kmeans,
        regime_min=regime_min,
        regime_max=regime_max,
    )


def compute_clipped_rul(df: pd.DataFrame, rul_clip: float = RUL_CLIP) -> np.ndarray:
    """Compute piecewise-linear RUL per unit_id, clipped at `rul_clip`."""
    max_cycle = df.groupby("unit_id")["cycle"].transform("max")
    rul = (max_cycle - df["cycle"]).to_numpy(dtype=np.float64)
    return np.minimum(rul, rul_clip)
