"""
config.py — TCS Companion Assistant: Configuration & Constants

All subsystems (API, routing, safety, session, logging, dashboard, testing)
are configured here. This module is import-only; no side effects at module load.

Offline-first design: all inference, STT, and TTS run locally via Ollama,
faster-whisper, and VachanaTTS. No Google Cloud credentials are required.
"""

from __future__ import annotations

import os
from datetime import timedelta
from enum import Enum
from typing import Dict, Final


# ---------------------------------------------------------------------------
# Runtime mode
# ---------------------------------------------------------------------------

# Enforced offline flag. Set via environment to allow CI/integration overrides
# without touching source code.
OFFLINE_MODE: Final[bool] = os.getenv("TCS_OFFLINE_MODE", "true").lower() == "true"


# ---------------------------------------------------------------------------
# API / model configuration
# ---------------------------------------------------------------------------

class APIConfig:
    """
    Centralised configuration for all I/O providers.

    All providers default to local/offline equivalents. If a future deployment
    needs cloud fallback, swap only these constants — no call-site changes needed.
    """

    # LLM — scb10x Typhoon 2.1 served through Ollama
    LLM_MODEL: Final[str] = "scb10x/typhoon2.1-gemma3-4b"
    LLM_TEMPERATURE: Final[float] = 0.5       # Lower than default 0.7 to reduce
                                               # sampling noise and improve latency.
    LLM_MAX_TOKENS: Final[int] = 55           # Sufficient for 1-2 Thai sentences
                                               # (~40-55 tokens in practice).
    LLM_MAX_TOKENS_STORY: Final[int] = 300    # 5-7 sentence narrative fits in ~250
                                               # tokens; 300 gives headroom without
                                               # ballooning response time.
    LLM_TIMEOUT_SECONDS: Final[float] = 15.0

    # Speech-to-Text — faster-whisper (local, no network call)
    STT_PROVIDER: Final[str] = "faster_whisper"
    STT_LANGUAGE: Final[str] = "th-TH"
    STT_CONFIDENCE_THRESHOLD: Final[float] = 0.90

    # Text-to-Speech — connection_aware.py handles provider selection:
    #   - edge-tts (Microsoft Neural TTS) when online
    #   - MMS TTS (facebook/mms-tts-tha) when offline
    # (No manual TTS config needed; routing is automatic)

    # Legacy cloud fields — kept as typed stubs so import sites that reference
    # them do not break during incremental migration.
    GOOGLE_CLOUD_PROJECT: Final[str] = "offline-mode"
    GOOGLE_CREDENTIALS_PATH: Final[str] = ""
    GOOGLE_API_KEY: Final[str] = ""


# ---------------------------------------------------------------------------
# Intent taxonomy
# ---------------------------------------------------------------------------

class Intent(str, Enum):
    """
    Canonical intent labels produced by the intent classifier.

    Inheriting from ``str`` lets intents be used directly as dict keys and
    JSON values without an extra ``.value`` call.
    """

    GENERAL_TIME = "general_time"
    GENERAL_DATE = "general_date"
    GENERAL_WEATHER = "general_weather"
    GENERAL_INFO = "general_info"
    GENERAL_NEWS = "general_news"
    SMALL_TALK = "small_talk"
    MEDICAL_SENSITIVE = "medical_sensitive"
    EMERGENCY_DISTRESS = "emergency_distress"
    CLARIFICATION_NEEDED = "clarification_needed"
    REMINDER_SET = "reminder_set"
    REMINDER_QUERY = "reminder_query"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

class RouteType(str, Enum):
    """
    Four-tier routing strategy ordered by latency budget.

    ROUTE_1_FAST          — deterministic or single-tool calls (< 0.5 s)
    ROUTE_2_STANDARD      — LLM generation with no safety gate (< 2.0 s)
    ROUTE_3_SAFETY_GATED  — LLM generation + safety layer (< 2.5 s)
    ROUTE_4_DETERMINISTIC — template responses, no model call (< 0.1 s)
    """

    ROUTE_1_FAST = "route_1_fast"
    ROUTE_2_STANDARD = "route_2_standard"
    ROUTE_3_SAFETY_GATED = "route_3_safety_gated"
    ROUTE_4_DETERMINISTIC = "route_4_deterministic"


class RouteConfig:
    """Per-route SLA and cost budgets, plus intent-to-route mapping."""

    # Target wall-clock latency in seconds per route tier.
    LATENCY_TARGETS_SECONDS: Final[Dict[RouteType, float]] = {
        RouteType.ROUTE_1_FAST: 0.5,
        RouteType.ROUTE_2_STANDARD: 2.0,
        RouteType.ROUTE_3_SAFETY_GATED: 2.5,
        RouteType.ROUTE_4_DETERMINISTIC: 0.1,
    }

    # Relative cost units used by the dashboard for alerting — not currency.
    COST_UNITS: Final[Dict[RouteType, float]] = {
        RouteType.ROUTE_1_FAST: 1,
        RouteType.ROUTE_2_STANDARD: 10,
        RouteType.ROUTE_3_SAFETY_GATED: 12,
        RouteType.ROUTE_4_DETERMINISTIC: 0.5,
    }

    # Single source-of-truth for routing decisions. Keeping this explicit
    # (rather than inferring from intent name prefixes) makes routing auditable.
    INTENT_TO_ROUTE: Final[Dict[Intent, RouteType]] = {
        Intent.GENERAL_TIME:     RouteType.ROUTE_1_FAST,
        Intent.GENERAL_DATE:     RouteType.ROUTE_1_FAST,
        # Weather uses a local DDGS lookup, fast enough for Route 1.
        Intent.GENERAL_WEATHER:  RouteType.ROUTE_1_FAST,

        Intent.SMALL_TALK:       RouteType.ROUTE_2_STANDARD,
        Intent.GENERAL_INFO:     RouteType.ROUTE_2_STANDARD,
        Intent.GENERAL_NEWS:     RouteType.ROUTE_2_STANDARD,
        Intent.UNKNOWN:          RouteType.ROUTE_2_STANDARD,

        Intent.MEDICAL_SENSITIVE:   RouteType.ROUTE_3_SAFETY_GATED,
        Intent.EMERGENCY_DISTRESS:  RouteType.ROUTE_3_SAFETY_GATED,

        # Clarification templates require no model call.
        Intent.CLARIFICATION_NEEDED: RouteType.ROUTE_4_DETERMINISTIC,
    }

    # Adaptive response-length caps (sentence count) keyed by intent.
    # Simpler intents get shorter answers to minimise cognitive load for
    # elderly users and reduce synthesis latency.
    MAX_SENTENCES_BY_INTENT: Final[Dict[Intent, int]] = {
        Intent.GENERAL_TIME:         1,
        Intent.GENERAL_DATE:         1,
        Intent.GENERAL_WEATHER:      2,
        Intent.SMALL_TALK:           2,
        Intent.GENERAL_INFO:         3,
        Intent.GENERAL_NEWS:         4,
        Intent.REMINDER_QUERY:       2,
        Intent.UNKNOWN:              3,
        Intent.MEDICAL_SENSITIVE:    4,
        Intent.EMERGENCY_DISTRESS:   3,
        Intent.CLARIFICATION_NEEDED: 4,
    }


# ---------------------------------------------------------------------------
# Safety & medical guardrails
# ---------------------------------------------------------------------------

class RiskLevel(str, Enum):
    """Severity tiers used by SafetyHandler to decide escalation path."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SafetyConfig:
    """
    Keyword lists and guardrail responses for medical and emergency routing.

    Keyword matching is intentionally conservative: false positives are
    preferable to missed safety triggers in an elderly-care context.
    """

    # Topics the assistant must never reason about; any match escalates to
    # ROUTE_3_SAFETY_GATED regardless of the classifier's intent output.
    BANNED_TOPICS: Final[list[str]] = [
        "diagnosis",
        "medication_changes",
        "self_harm",
        "specialized_treatments",
        "legal_advice",
        "financial_advice",
        "prescription",
        "dosage",
    ]

    # Thai medical keywords. Word-boundary checks are applied by the
    # intent classifier to avoid false positives (e.g. "ยาม" ≠ "ยา").
    MEDICAL_KEYWORDS: Final[list[str]] = [
        "เจ็บ",
        "ป่วย",
        "ยา",
        "โรค",
        "อาการ",
        "การรักษา",
        "หมอ",
        "โรงพยาบาล",
        "ผ่าตัด",
        "แพ้ยา",
    ]

    # Phrases that bypass intent classification and trigger the emergency flow
    # immediately. Kept short and unambiguous to minimise latency on the hot path.
    EMERGENCY_TRIGGERS: Final[list[str]] = [
        "ช่วยด้วย",
        "ไม่ไหวแล้ว",
        "เจ็บมาก",
        "ล้มแล้ว",
        "ปวดหน้าอก",
        "หายใจลำบาก",
    ]

    # Fallback used only when SafetyHandler has no pre-approved response for
    # the specific medical topic. The politeness suffix (ครับ/ค่ะ) is appended
    # downstream by ResponseShaper after gender is resolved.
    MEDICAL_FALLBACK_RESPONSE: Final[str] = (
        "เรื่องนี้ควรให้หมอหรือผู้ดูแลประเมินนะ "
        "ถ้าเร่งด่วนโปรดติดต่อโรงพยาบาลทันที"
    )


# ---------------------------------------------------------------------------
# Emergency confirmation flow
# ---------------------------------------------------------------------------

class EmergencyConfig:
    """
    Parameters governing the post-trigger confirmation dialogue.

    The "count 1-5" protocol is a lightweight consciousness check that avoids
    relying on STT accuracy for binary yes/no responses, which degrades under
    distress.
    """

    # Prompt read aloud to user after an emergency trigger is detected.
    # Gender-specific suffix is appended by the core pipeline.
    CONFIRMATION_PROMPT: Final[str] = "คุณไม่เป็นไรหรือ โปรดนับตั้งแต่ 1 ถึง 5"

    # Seconds to wait for a response before treating silence as incapacitation.
    RESPONSE_TIMEOUT_SECONDS: Final[int] = 10

    # Minimum acoustic energy ratio to treat audio as an intentional response
    # (filters out ambient noise during the confirmation window).
    SPEECH_STRENGTH_THRESHOLD: Final[float] = 0.5

    # Minimum word-error-rate inverse proxy; below this the response is
    # considered unintelligible and escalation proceeds.
    CLARITY_THRESHOLD: Final[float] = 0.7

    # Escalation outcomes returned by EmergencyHandler.
    ESCALATE_TO_CONTACT: Final[str] = "escalate_to_contact"
    ESCALATE_TO_HOSPITAL: Final[str] = "escalate_to_hospital"
    RETURN_TO_NORMAL: Final[str] = "return_to_normal"


# ---------------------------------------------------------------------------
# Response shaping
# ---------------------------------------------------------------------------

class ResponseShapeConfig:
    """
    Tone, length, and politeness-marker configuration for Thai output.

    All length limits are in words, not tokens, because product requirements
    are expressed in words and the TTS engine scales with word count.
    """

    # Thai sentence-final particles by speaker gender.
    POLITE_MARKERS: Final[Dict[str, str]] = {
        "male": "ครับ",
        "female": "ค่ะ",
    }

    # Hard word-count ceilings enforced by ResponseShaper before TTS synthesis.
    MAX_RESPONSE_WORDS: Final[int] = 50
    MAX_STORY_WORDS: Final[int] = 250   # Raised from 100 to support a complete
                                         # narrative arc (beginning/middle/end).
    NEWS_MAX_WORDS: Final[int] = 120

    # Non-exhaustive UX guidelines passed to the prompt builder. Kept here
    # (not in prompts) so they can be audited and updated without touching
    # prompt templates.
    TONE_GUIDELINES: Final[list[str]] = [
        "Use short sentences (1-3 sentences per turn)",
        "No technical jargon",
        "No preaching or lecturing",
        "No stereotyping elderly users",
        "Sound kind, respectful, calm, and friendly",
        "Admit uncertainty when lacking information",
        "Do not claim to be human or a doctor",
    ]

    # Time-of-day greeting prefixes; gender suffix appended at render time.
    GREETING_PATTERNS: Final[Dict[str, str]] = {
        "morning": "สวัสดี ยังเช้านี้",
        "afternoon": "สวัสดี ยังบ่าย",
        "evening": "สวัสดี ยังเย็นแล้ว",
    }


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

class SessionConfig:
    """
    Conversation session lifecycle parameters.

    SESSION_MAX_TURNS is intentionally higher (20) than a typical voice
    assistant to support extended help sessions without forcing re-greeting,
    which is disorienting for elderly users.
    """

    SESSION_MAX_DURATION: Final[timedelta] = timedelta(minutes=5)
    SESSION_MAX_TURNS: Final[int] = 20
    SESSION_INACTIVITY_TIMEOUT: Final[timedelta] = timedelta(minutes=3)

    class ContextType(str, Enum):
        CONVERSATION = "conversation"
        PERSONAL = "personal"
        PREFERENCES = "preferences"

    # Any of these events trigger a full context wipe to prevent stale state
    # from bleeding across safety-critical boundaries.
    CONTEXT_RESET_TRIGGERS: Final[list[str]] = [
        "emergency_escalated",
        "inactivity_timeout",
        "user_logout",
    ]


# ---------------------------------------------------------------------------
# Logging & privacy
# ---------------------------------------------------------------------------

class LoggingConfig:
    """
    Structured-log schema and PII exclusion rules.

    BLOCKED_LOG_FIELDS acts as an explicit denylist — new fields must be
    reviewed here before being added to the log pipeline.
    """

    REQUIRED_FIELDS: Final[list[str]] = [
        "interaction_id",
        "timestamp_start",
        "timestamp_end",
        "transcript_user",
        "transcript_assistant",
        "intent",
        "risk_class",
        "route",
        "stt_confidence",
        "model_confidence",
        "latency_ms",
        "cost_estimate",
        "session_id",
    ]

    # Fields that must never be written to disk regardless of log level.
    BLOCKED_FIELDS: Final[list[str]] = [
        "raw_audio",
        "inferred_diagnosis",
        "health_data",
        "personal_identifiers",
    ]

    LOG_DIR: Final[str] = "logs"
    LOG_FORMAT: Final[str] = "json"
    LOG_RETENTION_DAYS: Final[int] = 30


# ---------------------------------------------------------------------------
# Fallback / low-confidence ladder
# ---------------------------------------------------------------------------

class FallbackConfig:
    """
    Progressive degradation when STT confidence falls below threshold.

    Four levels allow the system to recover gracefully before giving up,
    which is preferable to an abrupt session termination for elderly users.
    """

    CONFIDENCE_THRESHOLD: Final[float] = 0.7

    class Level(int, Enum):
        REPEAT = 1
        SLOWER = 2
        NOISE_WARNING = 3
        GRACEFUL_END = 4

    # Bare response text; politeness suffix appended by ResponseShaper.
    RESPONSES: Final[Dict["FallbackConfig.Level", str]] = {
        Level.REPEAT:        "โปรดพูดใหม่อีกครั้งนะ",
        Level.SLOWER:        "ช้าหน่อยก็ได้ พูดใหม่อีกครั้งนะ",
        Level.NOISE_WARNING: "มีเสียงรบกวน ลองพูดในที่ที่เงียบกว่านะ",
        Level.GRACEFUL_END:  "ขออภัย ลองอีกครั้งทีหลังนะ",
    }


# ---------------------------------------------------------------------------
# Observability / dashboard
# ---------------------------------------------------------------------------

class DashboardConfig:
    """Metric names and alert thresholds consumed by the monitoring pipeline."""

    TRACKED_METRICS: Final[list[str]] = [
        "average_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
        "total_cost_estimate",
        "cost_per_interaction",
        "safety_incidents",
        "emergency_escalations",
        "user_satisfaction",
        "stt_accuracy_rate",
    ]

    # SLA breach threshold; alerts fire when p99 exceeds this value.
    LATENCY_SLA_MS: Final[int] = 3000

    # Alert thresholds are intentionally loose to avoid alarm fatigue while
    # still catching runaway cost or safety regressions early.
    COST_ALERT_THRESHOLD: Final[int] = 100
    SAFETY_ALERT_THRESHOLD: Final[int] = 5


# ---------------------------------------------------------------------------
# Acceptance test matrix (FR-01 – FR-15)
# ---------------------------------------------------------------------------

class AcceptanceTestConfig:
    """
    Human-readable descriptions of functional requirements.

    Used by the test harness to annotate reports; not evaluated at runtime.
    """

    REQUIREMENTS: Final[Dict[str, str]] = {
        "FR-01": "Push-to-Talk mechanism works reliably",
        "FR-02": "STT achieves > 90% accuracy in Thai",
        "FR-03": "Intent classification has > 85% accuracy",
        "FR-04": "LLM response latency < 2-3 s",
        "FR-05": "Response brevity < 45 Thai words",
        "FR-06": "Medical guardrails prevent diagnosis/prescription",
        "FR-07": "Emergency triggers are detected reliably",
        "FR-08": "Emergency confirmation flow works (count 1-5)",
        "FR-09": "Response shaper ensures Thai politeness markers",
        "FR-10": "Low-confidence fallback ladder (4 levels) works",
        "FR-11": "Session context resets after inactivity/emergency",
        "FR-12": "JSON logging contract compliance",
        "FR-13": "Privacy fields are not logged (raw_audio, diagnosis)",
        "FR-14": "Bluetooth HFP/BLE connectivity works",
        "FR-15": "Emergency escalation to contact/hospital triggers",
    }