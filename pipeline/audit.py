"""In-memory session audit logging for NeuroScan QA.

[REQ-AUD-01] Maintains an in-memory JSON-lines audit trail per session.
[REQ-PRIV-01] No patient identifiers or raw uploaded imaging data are persisted
to disk (aligned with HIPAA Safe Harbor mindset and India DPDP Act 2023).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from typing import Any

_STD_LOGGER = logging.getLogger("neuroscan_qa")
if not _STD_LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    _STD_LOGGER.addHandler(_handler)
    _STD_LOGGER.setLevel(logging.INFO)


def utc_iso_timestamp() -> str:
    """Return current UTC timestamp formatted as ISO 8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class AuditEvent:
    """Single structured audit log event (free of patient identifiers)."""

    timestamp: str
    action: str
    file_hashes: dict[str, str] = field(default_factory=dict)
    model_hash: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    qc_outcome: dict[str, Any] | None = None
    overrides_used: dict[str, Any] | None = None
    reviewer_decisions: dict[str, Any] | None = None
    error: str | None = None

    def to_json_line(self) -> str:
        """Serialize event as a compact single-line JSON string."""
        return json.dumps(asdict(self), separators=(",", ":"), default=str)


class AuditLogger:
    """In-memory JSON-lines audit log for a single NeuroScan QA session."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    @property
    def events(self) -> list[AuditEvent]:
        """Return shallow copy of recorded events."""
        return list(self._events)

    def log(
        self,
        action: str,
        *,
        file_hashes: dict[str, str] | None = None,
        model_hash: str | None = None,
        settings: dict[str, Any] | None = None,
        qc_outcome: dict[str, Any] | None = None,
        overrides_used: dict[str, Any] | None = None,
        reviewer_decisions: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> AuditEvent:
        """Append a structured event in memory and emit a non-PHI stdlib log."""
        event = AuditEvent(
            timestamp=utc_iso_timestamp(),
            action=action,
            file_hashes=dict(file_hashes or {}),
            model_hash=model_hash,
            settings=dict(settings or {}),
            qc_outcome=qc_outcome,
            overrides_used=overrides_used,
            reviewer_decisions=reviewer_decisions,
            error=error,
        )
        self._events.append(event)
        if error:
            _STD_LOGGER.error("action=%s error=%s", action, error)
        else:
            _STD_LOGGER.info(
                "action=%s files=%s qc=%s",
                action,
                list(event.file_hashes.keys()),
                (qc_outcome or {}).get("overall_status"),
            )
        return event

    def log_exception(
        self,
        action: str,
        exc: Exception,
        *,
        file_hashes: dict[str, str] | None = None,
        model_hash: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Record an exception safely without leaking stack PHI."""
        return self.log(
            action=action,
            file_hashes=file_hashes,
            model_hash=model_hash,
            settings=settings,
            error=f"{type(exc).__name__}: {exc}",
        )

    def to_jsonl(self) -> str:
        """Return the full session audit trail in JSON-lines (.jsonl) format."""
        return "\n".join(ev.to_json_line() for ev in self._events) + (
            "\n" if self._events else ""
        )

    def to_dicts(self) -> list[dict[str, Any]]:
        """Return all events as JSON-serializable dictionaries."""
        return [asdict(ev) for ev in self._events]

    def clear(self) -> None:
        """Clear in-memory audit events."""
        self._events.clear()
