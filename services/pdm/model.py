"""PdM RUL and health scoring model loader and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np

from services.pdm.preprocessing import RUL_CLIP, PreprocessorState
from shared.schemas import AssetHealth, Severity

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "pdm_model.joblib"


def rul_to_health_score(rul_cycles: float, rul_clip: float = RUL_CLIP) -> float:
    """Map predicted RUL to [0, 100], where RUL >= 125 maps to 100."""
    return float(np.clip((rul_cycles / rul_clip) * 100.0, 0.0, 100.0))


def health_to_severity(health_score: float) -> Severity:
    """Map health score to severity: >=70 info, 40..69 warning, <40 critical."""
    if health_score >= 70.0:
        return "info"
    if health_score >= 40.0:
        return "warning"
    return "critical"


class PdMPredictor:
    """Wrapper around trained point and quantile HistGradientBoosting models."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.preprocessor: PreprocessorState = bundle["preprocessor"]
        self.model_mean = bundle["model_mean"]
        self.model_q10 = bundle["model_q10"]
        self.model_q90 = bundle["model_q90"]
        self.sensor_importance: dict[str, float] = bundle["sensor_importance"]
        self.demo_trajectory_rows: list[dict[str, float]] = bundle.get(
            "demo_trajectory_rows", []
        )
        self.rul_clip: float = float(bundle.get("rul_clip", RUL_CLIP))
        self._demo_trajectory_cache: Optional[list[AssetHealth]] = None

    @classmethod
    def load(cls, model_path: Path = MODEL_PATH) -> Optional["PdMPredictor"]:
        """Load trained model bundle from disk, or return None if missing."""
        if not model_path.exists():
            return None
        bundle = joblib.load(model_path)
        return cls(bundle)

    def _top_drivers(self, latest_norm: dict[str, float], k: int = 3) -> list[str]:
        """Rank kept sensors by global permutation importance weighted by excursion."""
        scored = []
        for s in self.preprocessor.kept_sensors:
            imp = self.sensor_importance.get(s, 0.0)
            excursion = 0.5 + abs(latest_norm.get(s, 0.5) - 0.5)
            scored.append((imp * excursion, s))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [s for _, s in scored[:k]]

    def predict(
        self, asset_id: str, readings: Sequence[dict[str, float]]
    ) -> AssetHealth:
        """Predict AssetHealth from an ordered sequence of sensor reading dicts."""
        X, latest_norm = self.preprocessor.transform_single_window(readings)

        rul_mean = float(np.clip(self.model_mean.predict(X)[0], 0.0, self.rul_clip))
        rul_low = float(np.clip(self.model_q10.predict(X)[0], 0.0, self.rul_clip))
        rul_high = float(np.clip(self.model_q90.predict(X)[0], 0.0, self.rul_clip))

        # Guard against quantile crossing
        rul_ci_low = min(rul_low, rul_mean, rul_high)
        rul_ci_high = max(rul_low, rul_mean, rul_high)

        health_score = round(rul_to_health_score(rul_mean, self.rul_clip), 2)
        severity = health_to_severity(health_score)

        return AssetHealth(
            asset_id=asset_id,
            health_score=health_score,
            rul_cycles=round(rul_mean, 2),
            rul_ci_low=round(rul_ci_low, 2),
            rul_ci_high=round(rul_ci_high, 2),
            top_drivers=self._top_drivers(latest_norm, k=3),
            severity=severity,
        )

    def get_demo_trajectory(self, asset_id: str = "P-204") -> list[AssetHealth]:
        """Build a cycle-by-cycle AssetHealth trajectory from a real FD001 engine."""
        if self._demo_trajectory_cache is not None and asset_id == "P-204":
            return self._demo_trajectory_cache

        if not self.demo_trajectory_rows:
            return []

        trajectory: list[AssetHealth] = []
        for idx in range(len(self.demo_trajectory_rows)):
            window = self.demo_trajectory_rows[max(0, idx - 29) : idx + 1]
            trajectory.append(self.predict(asset_id, window))

        if asset_id == "P-204":
            self._demo_trajectory_cache = trajectory
        return trajectory
