"""Schema validation tests for PlantMind."""

import pytest
from pydantic import ValidationError

from shared.schemas import AssetHealth


@pytest.mark.parametrize("bad_score", [-0.1, -50.0, 100.1, 150.0])
def test_asset_health_rejects_out_of_range_score(bad_score: float) -> None:
    with pytest.raises(ValidationError):
        AssetHealth(
            asset_id="Pump P-204",
            health_score=bad_score,
            rul_cycles=42.0,
            rul_ci_low=34.0,
            rul_ci_high=51.0,
            top_drivers=["bearing_vibration_rms"],
            severity="warning",
        )
