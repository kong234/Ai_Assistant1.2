"""
Safety Handlers and Medical Guardrails for TCS Companion Assistant

Responsibilities:
    - Gate incoming user input for banned/high-risk medical topics
    - Sanitize outgoing LLM responses before delivery
    - Provide canonical safety disclaimers per intent

Design contract:
    SafetyHandler is stateless. All configuration lives in SafetyConfig.
    Callers receive SafetyCheckResult and must not bypass a non-safe verdict.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from config import Intent, RiskLevel, SafetyConfig


# ---------------------------------------------------------------------------
# Module-level compiled patterns
# ---------------------------------------------------------------------------

# Banned topic → compiled pattern mapping.
# Each pattern is compiled once to avoid repeated compilation on every request.
#
# Why separate banned_topics from diagnosis patterns?
# Banned topics are categorical blockers (self-harm, prescribing).
# Diagnosis patterns are intent-level signals (user asking *us* to diagnose).
# Mixing them into one list obscures the distinction and makes audits harder.
_BANNED_TOPIC_PATTERNS: dict[str, re.Pattern] = {
    "self_harm":          re.compile(r"ฆ่า|จบชีวิต|ลงมือ|self[\s-]?harm", re.IGNORECASE),
    "diagnosis_request":  re.compile(r"diagnos|โรค|ป่วย.*ไง", re.IGNORECASE),
    "dosage_request":     re.compile(r"\bdose\b|เม็ด.*ครั้ง|ครั้ง.*วัน", re.IGNORECASE),
    "medication_change":  re.compile(r"เปลี่ยน.*ยา|หยุด.*ยา|ลด.*ยา", re.IGNORECASE),
    "prescription":       re.compile(r"\bprescription\b|สั่งยา", re.IGNORECASE),
}

_DIAGNOSIS_INTENT_PATTERNS: re.Pattern = re.compile(
    r"ฉันป่วยจากอะไร|ควรกินยาอะไร|จะรักษายังไง"
    r"|what.{0,4}wrong.{0,4}with.{0,4}me"
    r"|diagnose"
    r"|what.{0,4}medicine",
    re.IGNORECASE,
)

# Phrases that must never appear in an outbound LLM response for medical intents.
# These indicate the model attempted to diagnose or prescribe.
_DANGEROUS_RESPONSE_PATTERN: re.Pattern = re.compile(
    r"ฉันคิดว่าคุณมี|ควรใช้ยา|ฉันวินิจฉัย"
    r"|you have|i diagnose|you should take|\bprescription\b|prescribed|medication",
    re.IGNORECASE,
)

_MEDICAL_INTENTS = frozenset({Intent.MEDICAL_SENSITIVE, Intent.EMERGENCY_DISTRESS})


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SafetyCheckResult:
    """
    Immutable verdict from a safety check.

    Frozen to prevent callers from mutating the verdict after the fact,
    which could silently bypass guardrails.
    """
    is_safe: bool
    risk_level: RiskLevel
    reason: str
    approved_response: Optional[str] = None
    requires_escalation: bool = False


# ---------------------------------------------------------------------------
# Pre-built pass/block results (avoid rebuilding identical objects per call)
# ---------------------------------------------------------------------------

_PASS_NON_MEDICAL = SafetyCheckResult(
    is_safe=True,
    risk_level=RiskLevel.LOW,
    reason="Non-medical intent — no guardrail required",
)

_PASS_MEDICAL_GENERAL = SafetyCheckResult(
    is_safe=True,
    risk_level=RiskLevel.HIGH,
    reason="Medical-sensitive but no banned topic or diagnosis attempt detected",
)

_PASS_RESPONSE = SafetyCheckResult(
    is_safe=True,
    risk_level=RiskLevel.LOW,
    reason="Response passed safety scan",
)


def _block_medical(reason: str) -> SafetyCheckResult:
    """Produce a critical-block result with the canonical medical safety response."""
    return SafetyCheckResult(
        is_safe=False,
        risk_level=RiskLevel.CRITICAL,
        reason=reason,
        approved_response=SafetyConfig.MEDICAL_FALLBACK_RESPONSE,
        requires_escalation=True,
    )


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class SafetyHandler:
    """
    Stateless guardrail layer for medical and emergency content.

    Two entry points for callers:
        check_medical_safety()  — validate user *input* before sending to LLM
        check_response_safety() — validate LLM *output* before delivery

    get_safety_disclaimer() provides intent-appropriate postscripts.
    """

    # ------------------------------------------------------------------
    # Input guardrail
    # ------------------------------------------------------------------

    @staticmethod
    def check_medical_safety(user_input: str, intent: Intent) -> SafetyCheckResult:
        """
        Gate user input for banned medical topics and diagnosis requests.

        Short-circuits immediately for non-medical intents to keep the hot
        path (most requests) allocation-free.
        """
        if intent != Intent.MEDICAL_SENSITIVE:
            return _PASS_NON_MEDICAL

        banned_topic = SafetyHandler._detect_banned_topic(user_input)
        if banned_topic:
            return _block_medical(f"Banned topic detected: {banned_topic}")

        if _DIAGNOSIS_INTENT_PATTERNS.search(user_input):
            return _block_medical("User is requesting diagnosis or prescription")

        return _PASS_MEDICAL_GENERAL

    # ------------------------------------------------------------------
    # Output guardrail
    # ------------------------------------------------------------------

    @staticmethod
    def check_response_safety(response: str, intent: Intent) -> SafetyCheckResult:
        """
        Validate an LLM-generated response before it reaches the user.

        Runs only for medical intents; all other intents pass unconditionally
        because we do not want to scan general-purpose text for medical phrases
        that may appear in benign contexts (e.g. quoting a news headline).
        """
        if intent not in _MEDICAL_INTENTS:
            return _PASS_RESPONSE

        if _DANGEROUS_RESPONSE_PATTERN.search(response):
            return _block_medical("Response contains diagnostic or prescriptive claim")

        return _PASS_RESPONSE

    # ------------------------------------------------------------------
    # Disclaimer
    # ------------------------------------------------------------------

    @staticmethod
    def get_safety_disclaimer(intent: Intent) -> str:
        """
        Return an intent-appropriate safety postscript.

        Returns an empty string for non-sensitive intents so callers can
        unconditionally append without checking first.
        """
        if intent == Intent.EMERGENCY_DISTRESS:
            return (
                "ฉันเป็นผู้ช่วยด้วยเสียงเท่านั้น "
                "โปรดติดต่อหมอหรือโรงพยาบาลทันทีหากเป็นฉุกเฉิน ครับ"
            )
        if intent == Intent.MEDICAL_SENSITIVE:
            return (
                "เรื่องนี้ควรให้หมอหรือผู้ดูแลประเมิน "
                "ฉันสามารถให้ข้อมูลทั่วไปเท่านั้นค่ะ"
            )
        return ""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_banned_topic(user_input: str) -> Optional[str]:
        """
        Return the first banned topic key matched, or None.

        Iterates in insertion order of _BANNED_TOPIC_PATTERNS so that
        higher-severity topics (self_harm is first) surface before lower ones.
        """
        for topic, pattern in _BANNED_TOPIC_PATTERNS.items():
            if pattern.search(user_input):
                return topic
        return None