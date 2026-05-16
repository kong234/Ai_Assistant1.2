"""
4-Route Model Routing Strategy for TCS Companion Assistant

Routes requests to appropriate processing pipelines based on intent and risk level.

Route Summary:
    ROUTE_1_FAST          - Deterministic: time, date, weather, reminders
    ROUTE_2_STANDARD      - LLM (Gemini): general info, small talk, unknown
    ROUTE_3_SAFETY_GATED  - Safety-checked LLM: medical/emergency
    ROUTE_4_DETERMINISTIC - Canned responses: low-confidence / clarification needed
"""

import re
from dataclasses import dataclass
from typing import Optional

from config import Intent, RouteConfig, RouteType, RiskLevel


# ---------------------------------------------------------------------------
# Compiled patterns — defined at module level to avoid recompilation per call
# ---------------------------------------------------------------------------
_TIME_QUERY_PATTERN = re.compile(
    r"\b(กี่โมง|จักโมง|ตอนนี้|เวลา|\d+\s*โมง|โมง)\b",
    re.IGNORECASE,
)
_TIME_NEGATIVE_PATTERN = re.compile(
    r"\b(หรือยัง|รึยัง|หรือไง)\b",
    re.IGNORECASE,
)

# Short utterances (≤ this many words) are eligible for the fast time shortcut.
_SHORT_UTTERANCE_WORD_LIMIT = 6

# Intents that are always resolved deterministically without an LLM call.
_ROUTE_1_INTENTS = frozenset({
    Intent.GENERAL_TIME,
    Intent.GENERAL_DATE,
    Intent.GENERAL_WEATHER,
    Intent.REMINDER_QUERY,
})

# Intents routed to the standard LLM pipeline.
_ROUTE_2_INTENTS = frozenset({
    Intent.GENERAL_INFO,
    Intent.GENERAL_WEATHER,  # Fallback if not caught by Route 1 (low-risk guard)
    Intent.REMINDER_SET,
    Intent.SMALL_TALK,
    Intent.UNKNOWN,
})

# Intents that require the safety-gated pipeline regardless of risk level.
_ROUTE_3_INTENTS = frozenset({
    Intent.EMERGENCY_DISTRESS,
    Intent.MEDICAL_SENSITIVE,
})

# Risk levels that mandate the safety-gated pipeline.
_ROUTE_3_RISK_LEVELS = frozenset({
    RiskLevel.CRITICAL,
    RiskLevel.HIGH,
})


@dataclass(frozen=True)
class RouteDecision:
    """Immutable result of a routing decision."""

    route: RouteType
    intent: Intent
    risk_level: RiskLevel
    confidence: float
    reason: str
    latency_budget_ms: float


class Router:
    """
    Stateless router that maps (intent, risk, utterance) → RouteType.

    Decision priority (highest → lowest):
        1. Short time-query shortcut          → ROUTE_1_FAST
        2. Safety-gated intents / high risk   → ROUTE_3_SAFETY_GATED
        3. Clarification needed               → ROUTE_4_DETERMINISTIC
        4. Deterministic fast intents         → ROUTE_1_FAST
        5. LLM-eligible intents               → ROUTE_2_STANDARD
        6. Catch-all fallback                 → ROUTE_2_STANDARD
    """

    def route(
        self,
        intent: Intent,
        user_input: str,
        stt_confidence: float = 0.85,
    ) -> RouteDecision:
        """
        Produce a routing decision for the given request context.

        Args:
            intent:         Pre-classified intent from the NLU layer.
            user_input:     Raw transcript from STT.
            stt_confidence: STT confidence score in [0.0, 1.0].

        Returns:
            RouteDecision containing the target route and associated metadata.
        """
        risk_level = self._assess_risk(intent, stt_confidence)
        route = self._determine_route(intent, risk_level, user_input)

        return RouteDecision(
            route=route,
            intent=intent,
            risk_level=risk_level,
            confidence=stt_confidence,
            reason=self._format_reason(intent, risk_level, route),
            latency_budget_ms=RouteConfig.LATENCY_TARGETS_SECONDS[route] * 1_000,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _assess_risk(
        intent: Intent,
        stt_confidence: float,
    ) -> RiskLevel:
        """
        Derive risk level from intent and STT confidence.

        Note: user_input is intentionally excluded — content-level risk is
        expressed through the intent classification, not raw text heuristics.
        Using raw text here would duplicate classifier logic and create drift.
        """
        if intent == Intent.EMERGENCY_DISTRESS:
            return RiskLevel.CRITICAL

        if intent == Intent.MEDICAL_SENSITIVE:
            return RiskLevel.HIGH

        # Low STT confidence means the transcript may be garbled; treat it as
        # ambiguous rather than assuming safe interpretation.
        if stt_confidence < 0.7 or intent == Intent.CLARIFICATION_NEEDED:
            return RiskLevel.MEDIUM

        return RiskLevel.LOW

    @staticmethod
    def _is_short_time_query(user_input: str) -> bool:
        """
        Return True when the utterance is a bare time question.

        Short-circuit to Route 1 before any intent-table lookup to avoid the
        overhead of regex matching inside _determine_route on every call.
        Negative markers (e.g. "ถึงเวลาหรือยัง") shift meaning from query to
        conditional check, so they must bypass this shortcut.
        """
        words = user_input.strip().split()
        if len(words) > _SHORT_UTTERANCE_WORD_LIMIT:
            return False
        return (
            bool(_TIME_QUERY_PATTERN.search(user_input))
            and not bool(_TIME_NEGATIVE_PATTERN.search(user_input))
        )

    @staticmethod
    def _determine_route(
        intent: Intent,
        risk_level: RiskLevel,
        user_input: str,
    ) -> RouteType:
        """
        Map (intent, risk_level, utterance) to a RouteType.

        Priority is explicit and ordered; the first matching condition wins.
        Keeping the priority ladder here (rather than scattered across helpers)
        makes it easy to audit and change routing logic in one place.
        """
        # 1. Short bare-time queries are always fast — checked before intent
        #    tables to avoid penalizing high-frequency, trivial requests.
        if Router._is_short_time_query(user_input):
            return RouteType.ROUTE_1_FAST

        # 2. Safety gate: medical/emergency content must be validated before
        #    any LLM call, regardless of downstream intent routing.
        if risk_level in _ROUTE_3_RISK_LEVELS and intent in _ROUTE_3_INTENTS:
            return RouteType.ROUTE_3_SAFETY_GATED

        # 3. Clarification: STT confidence too low to act; request re-prompt.
        if intent == Intent.CLARIFICATION_NEEDED:
            return RouteType.ROUTE_4_DETERMINISTIC

        # 4. Deterministic fast intents (no LLM needed).
        if risk_level == RiskLevel.LOW and intent in _ROUTE_1_INTENTS:
            return RouteType.ROUTE_1_FAST

        # 5. LLM-standard intents (and catch-all fallback).
        #    Unknown/small-talk intentionally lands here so the model can
        #    produce a natural response instead of a canned fallback.
        return RouteType.ROUTE_2_STANDARD

    @staticmethod
    def _format_reason(
        intent: Intent,
        risk_level: RiskLevel,
        route: RouteType,
    ) -> str:
        """Produce a compact, structured reason string for logging/tracing."""
        return f"{risk_level.value.upper()} | {intent.value.upper()} | {route.value.upper()}"

    # ------------------------------------------------------------------
    # Public utility accessors (thin wrappers kept for API compatibility)
    # ------------------------------------------------------------------

    @staticmethod
    def get_cost_estimate(route: RouteType) -> float:
        """Return estimated relative cost for the given route."""
        return RouteConfig.COST_UNITS.get(route, 10.0)

    @staticmethod
    def get_latency_budget(route: RouteType) -> float:
        """Return latency budget in seconds for the given route."""
        return RouteConfig.LATENCY_TARGETS_SECONDS.get(route, 3.0)


# Alias to allow _is_short_time_query to be called as a static method
# without referencing the unbound class during class-body definition.
_Router = Router