"""Tamper-evident append-only JSONL audit log with SHA-256 hash chaining."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from typing import Any, Optional

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_AUDIT_PATH = ARTIFACTS_DIR / "audit.jsonl"
GENESIS_HASH = "0" * 64


def _compute_hash(entry_without_hash: dict[str, Any]) -> str:
    canonical = json.dumps(entry_without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLogger:
    """Append-only SHA-256 hash-chained JSONL audit logger."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        env_path = os.getenv("AUDIT_LOG_PATH")
        self.log_path = Path(log_path) if log_path is not None else (
            Path(env_path) if env_path else DEFAULT_AUDIT_PATH
        )
        self._lock = Lock()

    def _last_state(self) -> tuple[int, str]:
        if not self.log_path.exists():
            return 0, GENESIS_HASH
        lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return 0, GENESIS_HASH
        last = json.loads(lines[-1])
        return int(last["seq"]) + 1, str(last["hash"])

    def log(self, event_type: str, actor: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Append a new hash-chained entry to the JSONL audit log."""
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            seq, prev_hash = self._last_state()
            body = {
                "seq": seq,
                "ts": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "actor": actor,
                "payload": payload,
                "prev_hash": prev_hash,
            }
            entry_hash = _compute_hash(body)
            entry = {**body, "hash": entry_hash}
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
            return entry

    def read_entries(self) -> list[dict[str, Any]]:
        """Read all entries from the audit log."""
        if not self.log_path.exists():
            return []
        entries = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
        return entries

    def verify_chain(self) -> tuple[bool, Optional[str]]:
        """Verify SHA-256 hash chain integrity across all log entries."""
        if not self.log_path.exists():
            return True, None

        expected_prev = GENESIS_HASH
        for idx, raw_line in enumerate(self.log_path.read_text(encoding="utf-8").splitlines()):
            if not raw_line.strip():
                continue
            try:
                entry = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                return False, f"Corrupted JSON at line {idx}: {exc}"

            if entry.get("prev_hash") != expected_prev:
                return False, f"prev_hash mismatch at seq {entry.get('seq', idx)}"

            recorded_hash = entry.get("hash")
            body = {k: v for k, v in entry.items() if k != "hash"}
            recomputed = _compute_hash(body)
            if recorded_hash != recomputed:
                return False, f"Hash mismatch at seq {entry.get('seq', idx)}"

            expected_prev = str(recorded_hash)

        return True, None


_default_logger = AuditLogger()


def get_audit_logger() -> AuditLogger:
    return _default_logger
