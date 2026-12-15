"""Authentication, signed token verification, RBAC spoofing prevention, and rate-limit tests."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import gateway.auth as auth_mod
from gateway.main import app
import services.security.audit as audit_mod
from shared.schemas import ChatResponse


@pytest.fixture
def configured_accounts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    audit_log = tmp_path / "auth_audit.jsonl"
    test_logger = audit_mod.AuditLogger(log_path=audit_log)
    monkeypatch.setattr(audit_mod, "_default_logger", test_logger)
    monkeypatch.setattr(auth_mod, "get_audit_logger", lambda: test_logger)

    monkeypatch.setenv("SESSION_SECRET", "test-only-signing-secret-xyz")
    monkeypatch.setenv("DEMO_OPERATOR_PASSWORD", "op-secret-123")
    monkeypatch.setenv("DEMO_ENGINEER_PASSWORD", "eng-secret-456")
    monkeypatch.setenv("DEMO_ADMIN_PASSWORD", "adm-secret-789")
    monkeypatch.setenv("LOGIN_MAX_FAILURES", "5")
    monkeypatch.setenv("LOGIN_WINDOW_SECONDS", "60")
    auth_mod.reset_login_rate_limits()
    auth_mod.reload_accounts_from_env()
    return audit_log


def test_login_success_and_no_plaintext_passwords_in_memory(configured_accounts: Path) -> None:
    unauth = TestClient(app)

    # Confirm in-memory store holds salted hashes, never plaintext passwords
    for username, plain in (
        ("operator", "op-secret-123"),
        ("engineer", "eng-secret-456"),
        ("admin", "adm-secret-789"),
    ):
        rec = auth_mod._accounts_snapshot()[username] if hasattr(auth_mod, "_accounts_snapshot") else auth_mod._ACCOUNTS[username]
        assert isinstance(rec["salt"], bytes) and len(rec["salt"]) == 16
        assert isinstance(rec["hash"], bytes) and len(rec["hash"]) == 32
        assert plain.encode("utf-8") not in rec["hash"]

        resp = unauth.post("/auth/login", json={"username": username, "password": plain})
        assert resp.status_code == 200
        data = resp.json()
        assert data["username"] == username
        assert data["role"] == username
        assert data["token_type"] == "bearer"

        me = unauth.get("/auth/me", headers={"Authorization": f"Bearer {data['access_token']}"})
        assert me.status_code == 200
        assert me.json() == {"username": username, "role": username}


def test_login_failure_logged_and_rate_limited(configured_accounts: Path) -> None:
    unauth = TestClient(app)

    for _ in range(5):
        r = unauth.post("/auth/login", json={"username": "operator", "password": "wrong-password"})
        assert r.status_code == 401

    # 6th attempt within window is rate-limited
    r6 = unauth.post("/auth/login", json={"username": "operator", "password": "wrong-password"})
    assert r6.status_code == 429

    # Verify failed and rate-limited events are in audit log without any plaintext password
    log_text = configured_accounts.read_text(encoding="utf-8")
    assert "login_failed" in log_text
    assert "login_rate_limited" in log_text
    assert "wrong-password" not in log_text
    assert "op-secret-123" not in log_text


def test_missing_and_forged_tokens_rejected(configured_accounts: Path) -> None:
    unauth = TestClient(app)

    # Health endpoints remain open
    for open_path in ("/healthz", "/pdm/healthz", "/copilot/healthz"):
        assert unauth.get(open_path).status_code == 200

    # Unauthenticated requests to protected routes return 401
    for method, path in (
        ("GET", "/auth/me"),
        ("GET", "/pdm/health/P-204"),
        ("GET", "/vision/stats/Line%202"),
        ("GET", "/logistics/inventory/BRG-6205"),
        ("GET", "/security/alerts"),
        ("GET", "/security/audit"),
    ):
        assert unauth.request(method, path).status_code == 401

    assert (
        unauth.post(
            "/copilot/chat",
            json={"user": "alice", "role": "engineer", "message": "Status?"},
        ).status_code
        == 401
    )

    # Forged / tampered / expired tokens return 401
    valid_tok = auth_mod.issue_token("operator", "operator")
    payload_part, sig_part = valid_tok.split(".")
    forged_sig = f"{payload_part}.{'A' * len(sig_part)}"
    expired_tok = auth_mod.issue_token("operator", "operator", ttl_seconds=-10)

    for bad_token in ("not-a-jwt", forged_sig, expired_tok):
        r = unauth.get("/pdm/health/P-204", headers={"Authorization": f"Bearer {bad_token}"})
        assert r.status_code == 401


def test_operator_token_cannot_spoof_admin_or_generate_work_order(
    configured_accounts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    unauth = TestClient(app)

    login_resp = unauth.post("/auth/login", json={"username": "operator", "password": "op-secret-123"})
    assert login_resp.status_code == 200
    op_token = login_resp.json()["access_token"]
    op_headers = {"Authorization": f"Bearer {op_token}"}

    # Even if request body claims user=admin & role=admin, server enforces operator role from token
    chat_resp = unauth.post(
        "/copilot/chat",
        headers=op_headers,
        json={
            "user": "admin",
            "role": "admin",
            "message": "Why is Line 2 failing and what should I do?",
        },
    )
    assert chat_resp.status_code == 200
    body = ChatResponse.model_validate(chat_resp.json())
    assert body.work_order is None
    wo_calls = [t for t in body.tool_trace if t.tool == "generate_work_order"]
    assert len(wo_calls) == 1
    assert "Denied" in wo_calls[0].result_summary

    # Query param ?role=admin is ignored on /security/audit
    assert unauth.get("/security/audit?role=admin", headers=op_headers).status_code == 403
    # Operator token cannot invoke delivery planner directly
    assert (
        unauth.post(
            "/logistics/plan",
            headers=op_headers,
            json={"part_id": "BRG-6205", "urgency": "high"},
        ).status_code
        == 403
    )


def test_copilot_hourly_rate_limit_enforced(
    configured_accounts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("COPILOT_MAX_REQUESTS_PER_HOUR", "2")
    unauth = TestClient(app)

    op_tok = unauth.post("/auth/login", json={"username": "operator", "password": "op-secret-123"}).json()["access_token"]
    eng_tok = unauth.post("/auth/login", json={"username": "engineer", "password": "eng-secret-456"}).json()["access_token"]

    payload = {"user": "operator", "role": "operator", "message": "Status of Pump P-204?"}
    assert unauth.post("/copilot/chat", headers={"Authorization": f"Bearer {op_tok}"}, json=payload).status_code == 200
    assert unauth.post("/copilot/chat", headers={"Authorization": f"Bearer {op_tok}"}, json=payload).status_code == 200
    r3 = unauth.post("/copilot/chat", headers={"Authorization": f"Bearer {op_tok}"}, json=payload)
    assert r3.status_code == 429

    # Different authenticated user still has their own hourly quota
    assert unauth.post("/copilot/chat", headers={"Authorization": f"Bearer {eng_tok}"}, json=payload).status_code == 200
