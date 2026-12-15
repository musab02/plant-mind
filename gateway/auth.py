"""Demo authentication, signed session tokens, and login rate limiting."""

from __future__ import annotations

import base64
from contextlib import suppress
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import HTTPException

from services.security.audit import get_audit_logger

VALID_ROLES = ("operator", "engineer", "admin")
PBKDF2_ITERATIONS = 200_000
DEFAULT_TOKEN_TTL_SECONDS = 8 * 3600

DEMO_ACCOUNT_ENV: dict[str, str] = {
    "operator": "DEMO_OPERATOR_PASSWORD",
    "engineer": "DEMO_ENGINEER_PASSWORD",
    "admin": "DEMO_ADMIN_PASSWORD",
}

REPO_ROOT = Path(__file__).resolve().parent.parent

_ENV_LOADED = False
_SECRET_LOCK = threading.Lock()
_CACHED_SECRET: Optional[bytes] = None

_ACCOUNTS_LOCK = threading.Lock()
_ACCOUNTS: dict[str, dict[str, Any]] = {}
_ACCOUNTS_LOADED = False

_RATE_LOCK = threading.Lock()
_LOGIN_FAILURES: dict[str, list[float]] = {}

# Fixed dummy salt/hash so unknown usernames still take PBKDF2 verification time
_DUMMY_SALT = b"plantmind-dummy-salt"
_DUMMY_HASH = hashlib.pbkdf2_hmac("sha256", b"dummy", _DUMMY_SALT, PBKDF2_ITERATIONS)


def _load_env_once() -> None:
    """Load .env once outside pytest so tests keep full env isolation."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    if "pytest" in sys.modules:
        return
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def get_session_secret() -> bytes:
    """Return signing key from SESSION_SECRET, SESSION_SECRET_FILE, or ephemeral secret."""
    global _CACHED_SECRET
    _load_env_once()

    env_secret = os.getenv("SESSION_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")

    with _SECRET_LOCK:
        secret_file = os.getenv("SESSION_SECRET_FILE", "").strip()
        if secret_file:
            path = Path(secret_file)
            if path.exists():
                existing = path.read_text(encoding="utf-8").strip()
                if existing:
                    return existing.encode("utf-8")
            path.parent.mkdir(parents=True, exist_ok=True)
            generated = secrets.token_hex(32)
            try:
                fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    os.write(fd, generated.encode("utf-8"))
                finally:
                    os.close(fd)
                return generated.encode("utf-8")
            except FileExistsError:
                existing = path.read_text(encoding="utf-8").strip()
                if existing:
                    return existing.encode("utf-8")

        if _CACHED_SECRET is None:
            _CACHED_SECRET = secrets.token_hex(32).encode("utf-8")
        return _CACHED_SECRET


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)


def reload_accounts_from_env() -> dict[str, dict[str, Any]]:
    """Hash configured demo account passwords into memory; never retain plaintext."""
    global _ACCOUNTS_LOADED
    _load_env_once()
    loaded: dict[str, dict[str, Any]] = {}
    for role, env_var in DEMO_ACCOUNT_ENV.items():
        pw = os.getenv(env_var, "")
        if pw:
            salt = os.urandom(16)
            digest = _hash_password(pw, salt)
            loaded[role] = {"role": role, "salt": salt, "hash": digest}
        del pw

    with _ACCOUNTS_LOCK:
        _ACCOUNTS.clear()
        _ACCOUNTS.update(loaded)
        _ACCOUNTS_LOADED = True
        return dict(_ACCOUNTS)


def ensure_accounts_loaded() -> None:
    """Lazily populate hashed accounts on first use."""
    with _ACCOUNTS_LOCK:
        already = _ACCOUNTS_LOADED
    if not already:
        reload_accounts_from_env()


def reset_login_rate_limits() -> None:
    """Clear tracked login failure timestamps (intended for tests)."""
    with _RATE_LOCK:
        _LOGIN_FAILURES.clear()


def issue_token(
    username: str,
    role: str,
    ttl_seconds: Optional[int] = None,
) -> str:
    """Mint an HMAC-SHA256 signed session token containing sub, role, iat, exp."""
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported role: {role}")
    now = int(time.time())
    ttl = ttl_seconds if ttl_seconds is not None else int(
        os.getenv("SESSION_TTL_SECONDS", str(DEFAULT_TOKEN_TTL_SECONDS))
    )
    payload = {
        "sub": username,
        "role": role,
        "iat": now,
        "exp": now + ttl,
        "jti": secrets.token_hex(8),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64u_encode(payload_bytes)
    sig = hmac.new(get_session_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64u_encode(sig)}"


def verify_token(token: str) -> Optional[dict[str, Any]]:
    """Verify token signature, schema, role, and expiration."""
    if not token or "." not in token:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    try:
        expected_sig = hmac.new(
            get_session_secret(), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        provided_sig = _b64u_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64u_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None
    sub = payload.get("sub")
    role = payload.get("role")
    exp = payload.get("exp")
    if not isinstance(sub, str) or not sub.strip():
        return None
    if role not in VALID_ROLES:
        return None
    if not isinstance(exp, (int, float)) or exp <= time.time():
        return None
    return payload


def authenticate_user(username: str, password: str) -> dict[str, Any]:
    """Authenticate username/password against hashed demo accounts with rate limiting."""
    ensure_accounts_loaded()
    user = username.strip().lower()
    now = time.time()
    max_failures = int(os.getenv("LOGIN_MAX_FAILURES", "5"))
    window_sec = int(os.getenv("LOGIN_WINDOW_SECONDS", "60"))
    audit_logger = get_audit_logger()

    with _RATE_LOCK:
        recent = [ts for ts in _LOGIN_FAILURES.get(user, []) if ts > now - window_sec]
        _LOGIN_FAILURES[user] = recent
        if len(recent) >= max_failures:
            with suppress(Exception):
                audit_logger.log(
                    event_type="login_rate_limited",
                    actor=user or "unknown",
                    payload={"username": user, "failures_in_window": len(recent)},
                )
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Please wait a minute and try again.",
            )

    with _ACCOUNTS_LOCK:
        record = _ACCOUNTS.get(user)

    if record is None or not password:
        # Run constant-work hash even when account does not exist
        _ = hmac.compare_digest(_hash_password(password or "", _DUMMY_SALT), _DUMMY_HASH)
        verified = False
    else:
        candidate = _hash_password(password, record["salt"])
        verified = hmac.compare_digest(candidate, record["hash"])

    if not verified or record is None:
        with _RATE_LOCK:
            recent = [ts for ts in _LOGIN_FAILURES.get(user, []) if ts > now - window_sec]
            recent.append(now)
            _LOGIN_FAILURES[user] = recent
            failure_count = len(recent)
        with suppress(Exception):
            audit_logger.log(
                event_type="login_failed",
                actor=user or "unknown",
                payload={"username": user, "failures_in_window": failure_count},
            )
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    with _RATE_LOCK:
        _LOGIN_FAILURES.pop(user, None)

    role = str(record["role"])
    token = issue_token(username=user, role=role)
    ttl = int(os.getenv("SESSION_TTL_SECONDS", str(DEFAULT_TOKEN_TTL_SECONDS)))
    with suppress(Exception):
        audit_logger.log(
            event_type="login_success",
            actor=user,
            payload={"username": user, "role": role},
        )
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": user,
        "role": role,
        "expires_in": ttl,
    }
