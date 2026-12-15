"""Shared pytest fixtures for rate-limiter and auth state isolation."""

import pytest

from gateway.auth import reset_login_rate_limits
from services.copilot.app import reset_copilot_rate_limit


@pytest.fixture(autouse=True)
def _reset_rate_limiters() -> None:
    reset_login_rate_limits()
    reset_copilot_rate_limit()
