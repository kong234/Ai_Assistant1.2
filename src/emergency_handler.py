"""
emergency_handler.py — TCS Companion Assistant: Emergency Confirmation Flow

Responsibilities:
  - Detect emergency trigger phrases in user input.
  - Generate a gender-appropriate confirmation prompt ("count 1-5").
  - Evaluate the user's spoken response and decide escalation path.
  - Produce a structured log entry for the audit pipeline.

Escalation outcomes (defined in EmergencyConfig):
  ESCALATE_TO_HOSPITAL       — no/timeout response → call ambulance
  ESCALATE_TO_CONTACT        — weak/delayed response → notify carer
  RETURN_TO_NORMAL           — clear count received → resume conversation
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

from config import EmergencyConfig, Intent, SafetyConfig


# ---------------------------------------------------------------------------
# Data transfer objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EmergencyConfirmation:
    """
    Immutable result of evaluating a user's response to the confirmation prompt.

    ``frozen=True`` prevents accidental mutation after the handler produces it;
    callers that need to log or forward the result should treat it as a value.
    """

    is_confirmed_emergency: bool
    speech_strength: float
    clarity: float
    response_time: float
    escalation_action: str          # Always set; use EmergencyConfig constants.
    reason: str = ""


# ---------------------------------------------------------------------------
# Count-response validator
# ---------------------------------------------------------------------------

# Thai and digit representations of 1-5.  Requiring at least 3 of 10 tokens
# tolerates real-world STT noise while still confirming intentional counting.
_COUNT_TOKENS: Tuple[str, ...] = ("1", "2", "3", "4", "5", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า")
_COUNT_MIN_MATCHES = 3

# Delayed-but-acceptable response ceiling (seconds).  Responses between
# this value and EMERGENCY_RESPONSE_TIMEOUT trigger a carer call rather
# than an ambulance, acknowledging that some delay is normal for elderly users.
_DELAYED_RESPONSE_THRESHOLD_SECONDS = 5.0


def _validate_count_response(response: str) -> bool:
    """
    Return True when ``response`` contains at least ``_COUNT_MIN_MATCHES``
    count tokens, indicating the user successfully completed the 1-5 count.
    """
    return sum(1 for token in _COUNT_TOKENS if token in response) >= _COUNT_MIN_MATCHES


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _polite_suffix(voice_gender: str) -> str:
    return "ค่ะ" if voice_gender == "female" else "ครับ"


def _self_pronoun(voice_gender: str) -> str:
    # First-person pronoun from the assistant's perspective, matched to the
    # assistant's configured gender so the prompt sounds natural.
    return "หนู" if voice_gender == "female" else "ผม"


def _build_confirmation_prompt(voice_gender: str) -> str:
    """
    Return the gender-appropriate spoken confirmation prompt.

    Kept as a pure function (no ``self``) so it can be unit-tested and reused
    by other components without instantiating the handler.
    """
    p = _polite_suffix(voice_gender)
    s = _self_pronoun(voice_gender)
    return (
        f"คุณเป็นอะไรไหม{p} "
        f"{s}เป็นห่วงคุณนะ{p} "
        f"ช่วยนับ 1 ถึง 5 ให้{s}ฟังหน่อยได้ไหม{p}"
    )


def _build_escalation_message(escalation_action: str, voice_gender: str) -> str:
    """
    Return the gender-appropriate spoken escalation message.

    Returns an empty string for unknown ``escalation_action`` values so
    callers can safely pass the result to TTS without a guard.
    """
    p = _polite_suffix(voice_gender)

    messages = {
        EmergencyConfig.ESCALATE_TO_HOSPITAL: (
            f"กำลังเรียกรถพยาบาลให้{p} "
            f"โปรดพยายามอยู่ที่เดิมและรักษาท่าทีให้ปลอดภัย{p}"
        ),
        EmergencyConfig.ESCALATE_TO_CONTACT: (
            f"กำลังติดต่อผู้ดูแลของคุณทันที{p} "
            f"กรุณารักษาท่าทีให้ปลอดภัยไว้ก่อนนะ{p}"
        ),
        EmergencyConfig.RETURN_TO_NORMAL: (
            f"ดีใจที่ได้ยินว่าคุณปกติดี{p} "
            f"ถ้าต้องการความช่วยเหลืออีก พูดได้เลยนะ{p}"
        ),
    }
    return messages.get(escalation_action, "")


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class EmergencyHandler:
    """
    Stateless coordinator for the emergency confirmation flow.

    All decision logic is expressed as pure functions above; this class
    acts as a thin facade that wires them together and exposes the public API
    expected by the core pipeline.
    """

    def initiate_emergency_flow(
        self,
        user_input: str,
        intent: Intent,
        voice_gender: str = "female",
    ) -> Tuple[bool, str]:
        """
        Return ``(True, prompt)`` when an emergency flow should be started,
        or ``(False, "")`` when the intent or input does not warrant it.

        Intent must be EMERGENCY_DISTRESS *and* a trigger phrase must be
        present.  The dual check prevents accidental triggering when the
        classifier is uncertain.
        """
        if intent != Intent.EMERGENCY_DISTRESS:
            return False, ""

        if not self._has_emergency_trigger(user_input):
            return False, ""

        return True, _build_confirmation_prompt(voice_gender)

    def evaluate_emergency_response(
        self,
        response_transcript: str,
        speech_strength: float,
        clarity: float,
        response_time: float,
    ) -> EmergencyConfirmation:
        """
        Classify the user's response to the confirmation prompt and decide
        which escalation path to take.

        Decision tree (in priority order):
          1. Timeout  → ambulance (user may be incapacitated).
          2. Count incomplete OR (weak AND unclear)  → carer contact.
          3. Count complete but slow  → carer contact.
          4. Count complete, timely  → return to normal.
        """
        if response_time > EmergencyConfig.RESPONSE_TIMEOUT_SECONDS:
            return EmergencyConfirmation(
                is_confirmed_emergency=True,
                speech_strength=0.0,
                clarity=0.0,
                response_time=response_time,
                escalation_action=EmergencyConfig.ESCALATE_TO_HOSPITAL,
                reason="No response within timeout window",
            )

        count_ok   = _validate_count_response(response_transcript)
        strength_ok = speech_strength >= EmergencyConfig.SPEECH_STRENGTH_THRESHOLD
        clarity_ok  = clarity >= EmergencyConfig.CLARITY_THRESHOLD

        # Require count completion AND at least one acoustic quality gate.
        # Failing both gates while the count is complete still suggests distress.
        if not count_ok or (not strength_ok and not clarity_ok):
            return EmergencyConfirmation(
                is_confirmed_emergency=True,
                speech_strength=speech_strength,
                clarity=clarity,
                response_time=response_time,
                escalation_action=EmergencyConfig.ESCALATE_TO_CONTACT,
                reason="Weak or incomplete count response",
            )

        if response_time > _DELAYED_RESPONSE_THRESHOLD_SECONDS:
            return EmergencyConfirmation(
                is_confirmed_emergency=True,
                speech_strength=speech_strength,
                clarity=clarity,
                response_time=response_time,
                escalation_action=EmergencyConfig.ESCALATE_TO_CONTACT,
                reason="Delayed response",
            )

        return EmergencyConfirmation(
            is_confirmed_emergency=False,
            speech_strength=speech_strength,
            clarity=clarity,
            response_time=response_time,
            escalation_action=EmergencyConfig.RETURN_TO_NORMAL,
            reason="Count complete and timely",
        )

    def get_escalation_message(
        self,
        escalation_action: str,
        voice_gender: str = "female",
    ) -> str:
        """Return the spoken escalation message for ``escalation_action``."""
        return _build_escalation_message(escalation_action, voice_gender)

    def create_emergency_log_entry(
        self,
        interaction_id: str,
        user_input: str,
        confirmation: EmergencyConfirmation,
    ) -> dict:
        """
        Return a dict suitable for passing to ``InteractionLogger.log_safety_incident``.

        ``timestamp`` uses ``time.time()`` (Unix float) for consistency with
        the rest of the logging schema; ISO formatting is applied by the logger.
        """
        return {
            "interaction_id":        interaction_id,
            "incident_type":         "emergency_distress",
            "trigger_phrase":        user_input,
            "confirmed":             confirmation.is_confirmed_emergency,
            "escalation_action":     confirmation.escalation_action,
            "speech_strength":       confirmation.speech_strength,
            "clarity":               confirmation.clarity,
            "response_time_seconds": confirmation.response_time,
            "reason":                confirmation.reason,
            "timestamp":             time.time(),
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _has_emergency_trigger(user_input: str) -> bool:
        """Return True when any SafetyConfig emergency phrase appears in input."""
        return any(trigger in user_input for trigger in SafetyConfig.EMERGENCY_TRIGGERS)