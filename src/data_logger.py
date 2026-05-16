"""
data_logger.py — TCS Companion Assistant: Interaction Logging & Privacy Compliance

Responsibilities:
  - Write JSONL interaction logs that satisfy the JSON contract (LoggingConfig.REQUIRED_FIELDS).
  - Strip PII / blocked fields from any caller-supplied metadata before persistence.
  - Write safety incidents to a separate append-only file for audit isolation.
  - Compute dashboard metrics by replaying on-disk JSONL files.

Log layout (under LoggingConfig.LOG_DIR):
  interactions_YYYY-MM-DD.jsonl  — one entry per interaction, daily rotation
  safety_incidents.jsonl         — append-only, never rotated
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from config import Intent, LoggingConfig, RouteType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Privacy filter
# ---------------------------------------------------------------------------

# Substring denylist applied to metadata key names (case-insensitive).
# Kept module-level so it is defined once and shared by both log paths.
_BLOCKED_KEY_SUBSTRINGS: Tuple[str, ...] = (
    "raw_audio",
    "audio",
    "diagnosis",
    "health_data",
    "personal_identifier",
    "phone",
    "email",
    "address",
    "ssn",
    "id_number",
)


def _filter_blocked_fields(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return a copy of ``metadata`` with privacy-sensitive keys removed.

    Matching is substring-based and case-insensitive so that field names like
    ``user_email`` or ``EMAIL_ADDRESS`` are caught without an exhaustive
    exact-match list.
    """
    return {
        key: value
        for key, value in metadata.items()
        if not any(blocked in key.lower() for blocked in _BLOCKED_KEY_SUBSTRINGS)
    }


# ---------------------------------------------------------------------------
# JSONL writer (shared by interaction and safety log paths)
# ---------------------------------------------------------------------------

def _append_jsonl(filepath: str, record: Dict[str, Any]) -> None:
    """
    Append ``record`` as a single JSON line to ``filepath``.

    Uses ``logging.error`` rather than ``print`` so errors surface in the
    application's log pipeline instead of being swallowed by stdout redirection.
    """
    try:
        with open(filepath, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.error("Failed to write log to %s: %s", filepath, exc)


# ---------------------------------------------------------------------------
# Compliance validator
# ---------------------------------------------------------------------------

def _validate_compliance(log_entry: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Verify that ``log_entry`` satisfies the JSON contract.

    Checks:
      1. All required fields are present.
      2. No blocked fields have leaked through.
      3. Numeric fields carry the correct type.

    Returns ``(is_compliant, issues)`` so callers can decide whether to
    surface validation failures as alerts.
    """
    issues: List[str] = []

    missing = [f for f in LoggingConfig.REQUIRED_FIELDS if f not in log_entry]
    issues.extend(f"Missing required field: {f}" for f in missing)

    present_blocked = [f for f in LoggingConfig.BLOCKED_FIELDS if f in log_entry]
    issues.extend(f"Blocked field present: {f}" for f in present_blocked)

    for numeric_field in ("stt_confidence", "latency_ms"):
        if not isinstance(log_entry.get(numeric_field), (int, float)):
            issues.append(f"{numeric_field} must be numeric")

    return (len(issues) == 0), issues


# ---------------------------------------------------------------------------
# Interaction logger
# ---------------------------------------------------------------------------

class InteractionLogger:
    """
    Append-only JSONL logger with JSON-contract compliance and PII protection.

    Each public method returns the record that was persisted, giving callers
    (e.g. the core pipeline or feature handlers) a single source-of-truth for the ``interaction_id``
    without a second read.
    """

    _LOG_VERSION = "1.0"

    def __init__(self, log_dir: str = LoggingConfig.LOG_DIR) -> None:
        self.log_dir = log_dir
        # Create the directory tree once at construction; subsequent writes
        # can assume the path exists.
        os.makedirs(log_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_interaction(
        self,
        session_id: str,
        user_input: str,
        assistant_response: str,
        intent: Intent,
        risk_class: str,
        route: RouteType,
        stt_confidence: float,
        model_confidence: float,
        latency_ms: float,
        cost_estimate: float,
        timestamp_start: Optional[float] = None,
        timestamp_end: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Persist one interaction record and return it.

        ``timestamp_start`` / ``timestamp_end`` default to ``time.time()`` when
        omitted, covering the common case where the caller does not track wall
        time independently.  Callers that measure latency externally should
        supply both to keep the log consistent with their own measurements.
        """
        now = time.time()
        entry: Dict[str, Any] = {
            "interaction_id":      str(uuid.uuid4()),
            "session_id":          session_id,
            "timestamp_start":     timestamp_start if timestamp_start is not None else now,
            "timestamp_end":       timestamp_end   if timestamp_end   is not None else now,
            "transcript_user":     user_input,
            "transcript_assistant": assistant_response,
            "intent":              intent.value,
            "risk_class":          risk_class,
            "route":               route.value,
            "stt_confidence":      round(stt_confidence, 3),
            "model_confidence":    round(model_confidence, 3),
            "latency_ms":          round(latency_ms, 1),
            "cost_estimate":       round(cost_estimate, 6),
            "timestamp_logged":    datetime.now().isoformat(),
            "log_version":         self._LOG_VERSION,
        }

        if metadata:
            entry.update(_filter_blocked_fields(metadata))

        is_compliant, issues = _validate_compliance(entry)
        entry["compliance_check"] = {"is_compliant": is_compliant, "issues": issues}

        if not is_compliant:
            logger.warning("Non-compliant log entry %s: %s", entry["interaction_id"], issues)

        log_date = datetime.now().strftime("%Y-%m-%d")
        _append_jsonl(
            os.path.join(self.log_dir, f"interactions_{log_date}.jsonl"),
            entry,
        )
        return entry

    def log_safety_incident(
        self,
        session_id: str,
        incident_type: str,
        description: str,
        severity: str = "high",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Append a safety incident to the dedicated audit file.

        Safety incidents are written to a separate file (never rotated) so
        that they survive the daily log rotation and can be reviewed in full
        by compliance tooling without filtering through interaction logs.
        """
        record: Dict[str, Any] = {
            "incident_id":    str(uuid.uuid4()),
            "session_id":     session_id,
            "incident_type":  incident_type,
            "description":    description,
            "severity":       severity,
            "timestamp":      datetime.now().isoformat(),
        }

        if metadata:
            record.update(_filter_blocked_fields(metadata))

        _append_jsonl(os.path.join(self.log_dir, "safety_incidents.jsonl"), record)
        return record

    def generate_dashboard_metrics(self, days: int = 1) -> Dict[str, Any]:
        """
        Compute dashboard metrics by replaying the last ``days`` of JSONL logs.

        All aggregation is done in-process; no database is required.  For
        deployments with > ~100 k interactions/day, replace ``_load_logs``
        with a streaming aggregation pipeline and keep this method's
        return schema unchanged so callers need no updates.
        """
        interactions = self._load_logs(days)

        if not interactions:
            return self._empty_dashboard(days)

        latencies: List[float] = sorted(i.get("latency_ms", 0.0) for i in interactions)
        costs:     List[float] = [i.get("cost_estimate", 0.0) for i in interactions]
        n = len(interactions)

        def _percentile(sorted_values: List[float], pct: float) -> float:
            # Nearest-rank method; safe because ``sorted_values`` is non-empty.
            return sorted_values[int(n * pct)]

        return {
            "period_days":         days,
            "total_interactions":  n,
            "timestamp_report":    datetime.now().isoformat(),

            "latency_metrics": {
                "average_ms": sum(latencies) / n,
                "p95_ms":     _percentile(latencies, 0.95),
                "p99_ms":     _percentile(latencies, 0.99),
                "min_ms":     latencies[0],
                "max_ms":     latencies[-1],
            },

            "cost_metrics": {
                "total_cost":                    sum(costs),
                "average_cost_per_interaction":  sum(costs) / n,
                "max_cost":                      max(costs),
            },

            "intent_distribution": dict(Counter(i.get("intent", "unknown") for i in interactions)),
            "route_distribution":  dict(Counter(i.get("route",  "unknown") for i in interactions)),
            "risk_distribution":   dict(Counter(i.get("risk_class", "unknown") for i in interactions)),

            "safety_metrics": {
                "high_risk_incidents": sum(1 for i in interactions if i.get("risk_class") == "high"),
                "critical_incidents":  sum(1 for i in interactions if i.get("risk_class") == "critical"),
            },

            "compliance_metrics": {
                "compliant_logs":     sum(
                    1 for i in interactions
                    if i.get("compliance_check", {}).get("is_compliant")
                ),
                "non_compliant_logs": sum(
                    1 for i in interactions
                    if not i.get("compliance_check", {}).get("is_compliant")
                ),
            },
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_logs(self, days: int) -> List[Dict[str, Any]]:
        """
        Read and parse JSONL interaction logs for the last ``days`` calendar days.

        Malformed lines are skipped with a warning rather than raising, because
        a single corrupt line must not block metric generation for all others.
        """
        records: List[Dict[str, Any]] = []

        for offset in range(days):
            date_str = (datetime.now() - timedelta(days=offset)).strftime("%Y-%m-%d")
            filepath = os.path.join(self.log_dir, f"interactions_{date_str}.jsonl")

            if not os.path.exists(filepath):
                continue

            try:
                with open(filepath, "r", encoding="utf-8") as fh:
                    for lineno, line in enumerate(fh, start=1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError as exc:
                            logger.warning(
                                "Skipping malformed JSON in %s line %d: %s",
                                filepath, lineno, exc,
                            )
            except OSError as exc:
                logger.error("Cannot read log file %s: %s", filepath, exc)

        return records

    @staticmethod
    def _empty_dashboard(days: int = 1) -> Dict[str, Any]:
        """
        Return a zero-valued dashboard schema when no log data is available.

        Returning a consistent schema (rather than an empty dict) prevents
        KeyError in callers that always expect the same structure.
        """
        return {
            "period_days":        days,
            "total_interactions": 0,
            "timestamp_report":   datetime.now().isoformat(),
            "latency_metrics":    {},
            "cost_metrics":       {},
            "intent_distribution": {},
            "route_distribution":  {},
            "risk_distribution":   {},
            "safety_metrics":     {"high_risk_incidents": 0, "critical_incidents": 0},
            "compliance_metrics": {"compliant_logs": 0, "non_compliant_logs": 0},
        }