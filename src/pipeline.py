"""
pipeline.py — TCS Companion Assistant: Core Turn Pipeline (Project ElderVoice)

Single responsibility: execute one request/response cycle and return an
OrchestrationResult.  All feature-specific logic is delegated to:

  feature_handlers.py  — story, affirmative enrichment, recipe, time-delta
  canned_responses.py  — static response table (imported via feature_handlers)
  routing.py           — route decision
  safety_handlers.py   — input/output guardrails
  emergency_handler.py — emergency escalation flow
  session_manager.py   — conversation memory
  data_logger.py       — JSONL interaction logging
  response_shaper.py   — persona / polite-suffix shaping

Pipeline steps per user turn
─────────────────────────────
  1.  Session resolution
  2.  Intent classification
  3.  Story/news flow-break detection
  4.  Clarification guard (low-confidence STT)
  5.  Routing decision
  6.  3-tier semantic validation
  7.  Safety check (input)
  8.  Emergency escalation
  9.  Route dispatch → raw response
  10. Safety check (response)
  11. Response shaping
  12. Session turn recording
  13. Structured logging
"""

from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Tuple

from config import Intent, RouteType
from data_logger import InteractionLogger
from emergency_handler import EmergencyHandler
from feature_handlers import (
    fetch_recipe_from_ddgs,
    is_food_recipe_query,
    try_calculate_future_time,
    try_canned_response,
    try_enrich_affirmative,
    try_story_response,
)
from gemini_integration import GeminiIntegration
from intent_classifier import IntentClassifier
from news_reader import ConversationalNewsReader, NewsResult
from response_shaper import ResponseShaper
from routing import RouteDecision, Router
from safety_handlers import SafetyHandler
from session_manager import SessionContext, SessionManager


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class OrchestrationResult:
    """
    Encapsulates the full output of one orchestration cycle.

    ``emergency=True`` signals downstream UI to suppress menus and wait
    for a human or caregiver response before continuing.
    """
    interaction_id: str
    session_id: str
    route_decision: Optional[RouteDecision]
    response: str
    metadata: Dict
    success: bool
    error: Optional[str] = None
    emergency: bool = False


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

_POLITE_SUFFIX:  Dict[str, str] = {"female": "ค่ะ", "male": "ครับ"}
_POLITE_PRONOUN: Dict[str, str] = {"female": "หนู", "male": "ผม"}

_THAI_DAYS = ["วันจันทร์", "วันอังคาร", "วันพุธ", "วันพฤหัสบดี", "วันศุกร์", "วันเสาร์", "วันอาทิตย์"]

# Intents that break out of story / news flow
_FLOW_BREAKING_INTENTS = frozenset({
    Intent.GENERAL_TIME,
    Intent.GENERAL_DATE,
    Intent.GENERAL_WEATHER,
    Intent.MEDICAL_SENSITIVE,
    Intent.EMERGENCY_DISTRESS,
    Intent.REMINDER_SET,
    Intent.REMINDER_QUERY,
})

# Intents reliable enough to skip LLM semantic validation
_HIGH_CONFIDENCE_INTENTS = frozenset({
    Intent.GENERAL_TIME,
    Intent.GENERAL_DATE,
    Intent.GENERAL_WEATHER,
    Intent.GENERAL_NEWS,
    Intent.GENERAL_INFO,
    Intent.SMALL_TALK,
    Intent.REMINDER_SET,
    Intent.REMINDER_QUERY,
    Intent.MEDICAL_SENSITIVE,
    Intent.EMERGENCY_DISTRESS,
})

_SEMANTIC_CONFIDENCE_THRESHOLD = 0.75


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class TCSCompanionAssistant:
    """
    TCS Companion Assistant — Core AI/NLP Orchestration Layer (Project ElderVoice)

    Coordinates the full NLP pipeline; delegates all feature-specific logic
    to specialised modules so this class stays readable and testable.
    """

    def __init__(self, voice_gender: str = "female") -> None:
        """
        Args:
            voice_gender: ``"female"`` or ``"male"`` — controls Thai polite
                          suffixes and voice selection downstream.
        """
        self._offline_mode = True  # Enforced: only local Ollama, no cloud LLM calls

        self.voice_gender = voice_gender
        self._p      = _POLITE_SUFFIX.get(voice_gender, "ค่ะ")
        self._polite = _POLITE_PRONOUN.get(voice_gender, "หนู")

        self.intent_classifier = IntentClassifier()
        self.router            = Router()
        self.safety_handler    = SafetyHandler()
        self.emergency_handler = EmergencyHandler()
        self.response_shaper   = ResponseShaper(voice_gender=voice_gender)
        self.session_manager   = SessionManager()
        self.gemini            = GeminiIntegration(voice_gender=voice_gender, offline_mode=self._offline_mode)
        self.logger            = InteractionLogger()

        # Lazy-loaded: requires network; created on first GENERAL_NEWS intent.
        self._news_reader: Optional[ConversationalNewsReader] = None

    @property
    def news_reader(self) -> ConversationalNewsReader:
        """Instantiate ConversationalNewsReader on first access."""
        if self._news_reader is None:
            self._news_reader = ConversationalNewsReader(voice_gender=self.voice_gender)
        return self._news_reader

    # ── Public API ─────────────────────────────────────────────────────────

    def process_user_input(
        self,
        user_input: str,
        session_id: Optional[str] = None,
        stt_confidence: float = 0.85,
        user_id: Optional[str] = None,
    ) -> OrchestrationResult:
        """
        Run user input through the full orchestration pipeline.

        Args:
            user_input:     Raw text from STT or UI.
            session_id:     Existing session ID; a new session is created when absent.
            stt_confidence: Speech-to-text confidence score [0, 1].
            user_id:        Optional user identifier for session ownership.

        Returns:
            OrchestrationResult with the shaped response and metadata.
        """
        start_time     = time.time()
        interaction_id = str(uuid.uuid4())

        try:
            # ── Step 1: Session resolution ──────────────────────────────────
            session    = self._resolve_session(session_id, user_id)
            session_id = session.session_id

            # ── Step 2: Intent classification ───────────────────────────────
            intent, intent_confidence = self.intent_classifier.classify(user_input)

            # Clear story_mode when the user pivots to an unambiguous non-story intent.
            if intent in _FLOW_BREAKING_INTENTS and session.context_data.get("story_mode"):
                session.context_data["story_mode"] = False

            # ── Step 3 (guard): Clarification ───────────────────────────────
            if self.intent_classifier.should_ask_back(intent, intent_confidence, stt_confidence):
                return self._build_clarification_result(
                    interaction_id, session_id, session, user_input, intent, start_time
                )

            # ── Step 4: Routing ─────────────────────────────────────────────
            route_decision = self.router.route(
                intent=intent,
                user_input=user_input,
                stt_confidence=stt_confidence,
            )
            print(
                f"[DEBUG] intent={intent.value} conf={intent_confidence:.2f} "
                f"stt={stt_confidence:.2f} route={route_decision.route.value} "
                f"reason={route_decision.reason}"
            )

            # ── Step 5: Semantic validation (3-tier) ────────────────────────
            intent, route_decision = self._apply_semantic_validation(
                intent=intent,
                route_decision=route_decision,
                user_input=user_input,
                stt_confidence=stt_confidence,
                intent_confidence=intent_confidence,
            )

            # ── Step 6: Safety check (input) ────────────────────────────────
            safety_check = self.safety_handler.check_medical_safety(
                user_input=user_input,
                intent=intent,
            )
            if not safety_check.is_safe:
                return self._handle_unsafe_input(
                    safety_check, route_decision, interaction_id, session, intent, user_input, start_time
                )

            # ── Step 7: Emergency escalation ────────────────────────────────
            if intent == Intent.EMERGENCY_DISTRESS:
                emergency_result = self._handle_emergency(
                    user_input, route_decision, interaction_id, session, intent, start_time
                )
                if emergency_result is not None:
                    return emergency_result

            # ── Step 8: Route dispatch → raw response ───────────────────────
            raw_response = self._handle_route(
                route=route_decision.route,
                user_input=user_input,
                intent=intent,
                session=session,
            )

            # ── Step 9: Safety check (response) ────────────────────────────
            response_safety = self.safety_handler.check_response_safety(
                response=raw_response,
                intent=intent,
            )
            if not response_safety.is_safe:
                raw_response = response_safety.approved_response or raw_response

            # ── Step 10: Response shaping ───────────────────────────────────
            is_first_turn = session.turn_count == 0
            shaped_response, shape_metadata = self.response_shaper.shape_response(
                raw_response=raw_response,
                intent=intent,
                context={
                    "session_id":         session_id,
                    "is_first_turn":      is_first_turn,
                    "user_input":         user_input,
                    "weather_from_gemma": (intent == Intent.GENERAL_WEATHER),
                },
            )

            # ── Step 11: Record turn ────────────────────────────────────────
            latency_ms = (time.time() - start_time) * 1000
            self.session_manager.record_turn(
                session_id=session_id,
                user_input=user_input,
                assistant_response=shaped_response,
                intent=intent,
                latency_ms=latency_ms,
            )

            # ── Step 12: Log interaction ────────────────────────────────────
            cost_estimate = self.router.get_cost_estimate(route_decision.route)
            self.logger.log_interaction(
                session_id=session_id,
                user_input=user_input,
                assistant_response=shaped_response,
                intent=intent,
                risk_class=route_decision.risk_level.value,
                route=route_decision.route,
                stt_confidence=stt_confidence,
                model_confidence=intent_confidence,
                latency_ms=latency_ms,
                cost_estimate=cost_estimate,
                metadata={
                    "interaction_id": interaction_id,
                    "voice_gender":   self.voice_gender,
                    "shape_metadata": shape_metadata,
                },
            )

            return self._build_result(
                interaction_id=interaction_id,
                session_id=session_id,
                route_decision=route_decision,
                response=shaped_response,
                intent=intent,
                latency_ms=latency_ms,
                user_input=user_input,
                cost_estimate=cost_estimate,
            )

        except Exception as exc:
            return self._handle_pipeline_error(exc, interaction_id, session_id)

    def end_session(self, session_id: str) -> Dict:
        """Terminate a session and return a usage summary."""
        session = self.session_manager.end_session(session_id)
        if session:
            return {
                "session_id":     session_id,
                "total_turns":    session.turn_count,
                "duration_seconds": session.elapsed_seconds,
                "context_summary": session.context_data,
            }
        return {"session_id": session_id, "error": "Session not found"}

    def get_dashboard_metrics(self, days: int = 1) -> Dict:
        """Return aggregated metrics for the monitoring dashboard."""
        return self.logger.generate_dashboard_metrics(days=days)

    # ── Session helpers ────────────────────────────────────────────────────

    def _resolve_session(
        self,
        session_id: Optional[str],
        user_id: Optional[str],
    ) -> SessionContext:
        if session_id:
            session = self.session_manager.get_session(session_id)
            if session:
                return session
        return self.session_manager.create_session(user_id=user_id)

    # ── Clarification ──────────────────────────────────────────────────────

    def _build_clarification_result(
        self,
        interaction_id: str,
        session_id: str,
        session: SessionContext,
        user_input: str,
        intent: Intent,
        start_time: float,
    ) -> OrchestrationResult:
        response = (
            f"ขอโทษ{self._p} {self._polite}ยังไม่เข้าใจชัดเจน{self._p} "
            f"ช่วยพูดอีกครั้งได้ไหม{self._p}"
        )
        latency_ms = (time.time() - start_time) * 1000
        self.session_manager.record_turn(
            session_id=session_id,
            user_input=user_input,
            assistant_response=response,
            intent=intent,
            latency_ms=latency_ms,
        )
        return self._build_result(
            interaction_id=interaction_id,
            session_id=session_id,
            route_decision=self.router.route(
                intent=Intent.CLARIFICATION_NEEDED,
                user_input=user_input,
                stt_confidence=0.0,
            ),
            response=response,
            intent=intent,
            latency_ms=latency_ms,
            user_input=user_input,
        )

    # ── Safety & emergency ─────────────────────────────────────────────────

    def _handle_unsafe_input(
        self,
        safety_check,
        route_decision: RouteDecision,
        interaction_id: str,
        session: SessionContext,
        intent: Intent,
        user_input: str,
        start_time: float,
    ) -> OrchestrationResult:
        raw = (
            safety_check.approved_response
            or f"ขออภัย{self._p} {self._polite}ไม่สามารถช่วยเหลือในเรื่องนี้ได้{self._p}"
        )
        shaped, _ = self.response_shaper.shape_response(
            raw_response=raw,
            intent=intent,
            context={"is_first_turn": session.turn_count == 0, "user_input": user_input},
        )
        self.logger.log_safety_incident(
            session_id=session.session_id,
            incident_type="medical_safety_violation",
            description=f"Unsafe medical query: {user_input}",
            severity=route_decision.risk_level.value,
            metadata={"interaction_id": interaction_id, "reason": safety_check.reason},
        )
        return self._build_result(
            interaction_id=interaction_id,
            session_id=session.session_id,
            route_decision=route_decision,
            response=shaped,
            intent=intent,
            latency_ms=(time.time() - start_time) * 1000,
            user_input=user_input,
        )

    def _handle_emergency(
        self,
        user_input: str,
        route_decision: RouteDecision,
        interaction_id: str,
        session: SessionContext,
        intent: Intent,
        start_time: float,
    ) -> Optional[OrchestrationResult]:
        """
        Returns an OrchestrationResult with ``emergency=True`` if escalation
        fires, otherwise ``None`` to let the normal pipeline continue.
        """
        should_escalate, prompt = self.emergency_handler.initiate_emergency_flow(
            user_input=user_input,
            intent=intent,
            voice_gender=self.voice_gender,
        )
        if not should_escalate:
            return None

        self.logger.log_safety_incident(
            session_id=session.session_id,
            incident_type="emergency_distress",
            description=f"Emergency trigger: {user_input}",
            severity="critical",
        )
        return self._build_result(
            interaction_id=interaction_id,
            session_id=session.session_id,
            route_decision=route_decision,
            response=prompt,
            intent=intent,
            latency_ms=(time.time() - start_time) * 1000,
            user_input=user_input,
            emergency=True,
        )

    def _handle_pipeline_error(
        self,
        exc: Exception,
        interaction_id: str,
        session_id: Optional[str],
    ) -> OrchestrationResult:
        sid = session_id or "unknown"
        self.logger.log_safety_incident(
            session_id=sid,
            incident_type="orchestration_error",
            description=f"Error: {exc}",
            severity="high",
        )
        return OrchestrationResult(
            interaction_id=interaction_id,
            session_id=sid,
            route_decision=None,
            response=f"ขออภัย{self._p} เกิดข้อผิดพลาด ลองใหม่ทีหลังนะ{self._p}",
            metadata={"error": str(exc)},
            success=False,
            error=str(exc),
        )

    # ── Semantic validation (3-tier) ───────────────────────────────────────

    def _apply_semantic_validation(
        self,
        intent: Intent,
        route_decision: RouteDecision,
        user_input: str,
        stt_confidence: float,
        intent_confidence: float,
    ) -> Tuple[Intent, RouteDecision]:
        """
        3-tier semantic gate to prevent garbled STT from reaching the LLM.

        Tier 1 — heuristic (~0 ms):   Detect STT garbage.
        Tier 2 — classifier trust:    Skip if intent is authoritative or confidence
                                      meets the threshold.
        Tier 3 — LLM validation:      Demote UNKNOWN → CLARIFICATION_NEEDED when
                                      Gemini judges input non-meaningful.
        """
        # Tier 1
        if self.intent_classifier._is_stt_garbage(user_input):
            print("[DEBUG] STT garbage → CLARIFICATION_NEEDED (skip LLM)")
            intent = Intent.CLARIFICATION_NEEDED
            route_decision = self.router.route(
                intent=intent, user_input=user_input, stt_confidence=stt_confidence
            )
            return intent, route_decision

        # Tier 2a — intent is authoritative
        if intent in _HIGH_CONFIDENCE_INTENTS:
            print(f"[DEBUG] Semantic skip (high-confidence intent={intent.value})")
            return intent, route_decision

        # Tier 2b — classifier confidence is sufficient
        if intent_confidence >= _SEMANTIC_CONFIDENCE_THRESHOLD:
            print(f"[DEBUG] Semantic skip (conf={intent_confidence:.2f})")
            return intent, route_decision

        # Tier 3 — LLM check
        print(f"[DEBUG] LLM semantic check: '{user_input}' (intent={intent.value} conf={intent_confidence:.2f})")
        is_meaningful = self.gemini.check_semantic_validity(user_input)

        if not is_meaningful and intent == Intent.UNKNOWN:
            print("[DEBUG] LLM: NOT meaningful + UNKNOWN → CLARIFICATION_NEEDED")
            intent = Intent.CLARIFICATION_NEEDED
            route_decision = self.router.route(
                intent=intent, user_input=user_input, stt_confidence=stt_confidence
            )
        else:
            print(f"[DEBUG] LLM: meaningful (or kept due to intent={intent.value})")

        return intent, route_decision

    # ── Route dispatch ─────────────────────────────────────────────────────

    def _handle_route(
        self,
        route: RouteType,
        user_input: str,
        intent: Intent,
        session: SessionContext,
    ) -> str:
        """
        Pre-dispatch enrichment (priority order):
          1. Time-delta calculation  — deterministic, sub-ms, no LLM
          2. Story request           — must precede canned responses
          3. Affirmative enrichment  — context-aware rewrite of short affirmatives
          4. Canned response         — ROUTE_2 only
          5. Route-specific handler
        """
        # Pre-dispatch 1
        time_calc = try_calculate_future_time(user_input, self._p)
        if time_calc:
            return time_calc

        # Pre-dispatch 2
        story_response = try_story_response(user_input, session, self.gemini, self._p)
        if story_response is not None:
            return story_response

        # Pre-dispatch 3
        enriched_prompt = try_enrich_affirmative(user_input, session, self._p)
        if enriched_prompt:
            context = self.session_manager.get_conversation_history(session.session_id)
            gemini_response = self.gemini.generate_response(
                user_input=enriched_prompt,
                intent=intent,
                conversation_context=context,
            )
            return (
                gemini_response.text
                if gemini_response and gemini_response.text
                else f"รับฟังอยู่นะ{self._p} เล่าต่อได้เลย{self._p}"
            )

        # Pre-dispatch 4 — canned responses (ROUTE_2 only)
        if route == RouteType.ROUTE_2_STANDARD:
            canned = try_canned_response(user_input, self._p, self._polite)
            if canned:
                print("[CANNED] Matched — skipping LLM")
                return canned

        route_handlers = {
            RouteType.ROUTE_1_FAST:          lambda: self._route_1_fast(user_input, intent),
            RouteType.ROUTE_2_STANDARD:      lambda: self._route_2_standard(user_input, intent, session),
            RouteType.ROUTE_3_SAFETY_GATED:  lambda: self._route_3_safety_gated(user_input, intent, session),
            RouteType.ROUTE_4_DETERMINISTIC: lambda: self._route_4_deterministic(user_input, intent),
        }
        handler = route_handlers.get(route)
        if handler:
            return handler()
        return f"ขออภัย{self._p} {self._polite}ไม่เข้าใจ{self._p}"

    # ── Route implementations ──────────────────────────────────────────────

    def _route_1_fast(self, user_input: str, intent: Intent) -> str:
        """Route 1: Deterministic — date, time, weather. No LLM call."""
        now = datetime.now()

        if intent == Intent.GENERAL_TIME:
            return f"ตอนนี้เวลา {now.hour} นาฬิกา {now.minute:02d} นาที {self._p}"

        if intent == Intent.GENERAL_DATE:
            day_name      = _THAI_DAYS[now.weekday()]
            buddhist_year = now.year + 543
            if any(kw in user_input for kw in ["วันที่", "เท่าไหร่", "กี่วัน", "ที่เท่า"]):
                return (
                    f"วันนี้เป็น{day_name}{self._p} "
                    f"วันที่ {now.day} เดือน {now.month} ปี พ.ศ. {buddhist_year} {self._p}"
                )
            return (
                f"วันนี้เป็น{day_name}{self._p} "
                f"{self._polite}ว่าวันนี้เป็นวันที่ดีนะ{self._p} "
                f"คุณอยากจะทำอะไรเป็นพิเศษไหม{self._p}"
            )

        if intent == Intent.GENERAL_WEATHER:
            weather = self.gemini.get_weather_from_duckduckgo(
                location="Bangkok", user_input=user_input
            )
            print(f"[DEBUG] weather_service_returned={weather!r}")
            return weather or f"ขอโทษ{self._p} ระบบดึงข้อมูลอากาศได้ไม่ดี ลองใหม่ทีหลังนะ{self._p}"

        return f"ขออภัย{self._p} ขณะนี้ระบบไม่สามารถประมวลผลคำขอได้{self._p} ลองใหม่ทีหลังนะ{self._p}"

    def _route_2_standard(
        self,
        user_input: str,
        intent: Intent,
        session: SessionContext,
    ) -> str:
        """
        Route 2: Standard — multi-turn news flow or Gemini-powered general Q&A.

        News flow stages (stored in session.context_data["news_flow"]):
            None                            → not in a news flow
            stage="awaiting_category"       → waiting for category
            stage="awaiting_article_selection" → headlines shown, waiting for number
        """
        try:
            news_flow = copy.deepcopy(session.context_data.get("news_flow"))

            if intent == Intent.GENERAL_NEWS and not news_flow:
                return self._news_flow_initiate(user_input, session)

            if news_flow and news_flow.get("stage") == "awaiting_category":
                return self._news_flow_select_category(user_input, intent, session, news_flow)

            if news_flow and news_flow.get("stage") == "awaiting_article_selection":
                return self._news_flow_select_article(user_input, session, news_flow)

            # Food/recipe: DDGS → Gemini hybrid
            if is_food_recipe_query(user_input):
                print("[RECIPE] Food query → DDGS hybrid")
                recipe_response = fetch_recipe_from_ddgs(user_input, self.gemini, self._p)
                if recipe_response:
                    return recipe_response
                print("[RECIPE] DDGS failed → graceful fallback")
                return f"ขอโทษ{self._p} ตอนนี้หาข้อมูลสูตรอาหารไม่ได้{self._p} ลองถามใหม่ทีหลังนะ{self._p}"

            # General Gemini Q&A
            context = self.session_manager.get_conversation_history(session.session_id)
            gemini_response = self.gemini.generate_response(
                user_input=user_input,
                intent=intent,
                conversation_context=context,
            )
            if gemini_response and gemini_response.text:
                return gemini_response.text
            return f"ขอโทษ{self._p} ตอนนี้ไม่สามารถตอบสนองได้{self._p} ลองถามใหม่ทีหลังนะ{self._p}"

        except Exception as exc:
            print(f"[WARNING] Route 2 error: {exc}")
            session.context_data["news_flow"] = None
            return f"ขออภัย{self._p} เกิดปัญหาในการตอบสนอง ลองใหม่ทีหลังนะ{self._p}"

    def _route_3_safety_gated(
        self,
        user_input: str,
        intent: Intent,
        session: SessionContext,
    ) -> str:
        """Route 3: Safety-gated — medical and distress intents."""
        if intent == Intent.MEDICAL_SENSITIVE:
            return (
                f"เรื่องนี้ควรให้หมอหรือผู้ดูแลประเมินนะ{self._p} "
                f"ถ้าเร่งด่วนโปรดติดต่อโรงพยาบาลทันที{self._p}"
            )
        if intent == Intent.EMERGENCY_DISTRESS:
            return f"กำลังเรียกความช่วยเหลือให้{self._p} โปรดรักษาท่าทีให้ปลอดภัยไว้ก่อนนะ{self._p}"
        return (
            f"ขออภัย{self._p} เรื่องนี้เราไม่สามารถช่วยได้{self._p} "
            f"ช่วยติดต่อผู้ดูแลหรือบุคลากรสาธารณสุขนะ{self._p}"
        )

    def _route_4_deterministic(self, user_input: str, intent: Intent) -> str:
        """Route 4: Deterministic — canned fallbacks for low-confidence intents."""
        fallback_map = {
            Intent.CLARIFICATION_NEEDED: (
                f"โปรดพูดใหม่อีกครั้งนะ{self._p} {self._polite}ยังไม่เข้าใจเลย{self._p}"
            ),
            Intent.UNKNOWN: (
                f"ขออภัย{self._p} {self._polite}ไม่แน่ใจว่าคุณหมายถึงอะไร "
                f"ลองอธิบายอีกครั้งได้เลยนะ{self._p}"
            ),
        }
        return fallback_map.get(
            intent,
            f"ขออภัย{self._p} {self._polite}ไม่สามารถประมวลผลคำขอได้{self._p} ลองถามเรื่องอื่นได้เลยนะ{self._p}",
        )

    # ── News flow sub-handlers ─────────────────────────────────────────────

    def _news_flow_initiate(self, user_input: str, session: SessionContext) -> str:
        print("[NEWS] Initiating news flow")
        inline_category = self.news_reader._normalize_category_input(user_input)

        if inline_category:
            print(f"[NEWS] Inline category: {inline_category}")
            news_results, actual_category = self.news_reader.fetch_headlines_from_ddg(user_input)
            if not news_results:
                return (
                    f"ขอโทษด้วย{self._p} ไม่สามารถค้นหาข่าว"
                    f"{actual_category or ''}ได้ตอนนี้{self._p} ลองใหม่ทีหลังนะ{self._p}"
                )
            session.context_data["news_flow"] = {
                "stage": "awaiting_article_selection",
                "news_results": [r.to_dict() for r in news_results],
                "category_selected": actual_category,
            }
            return self.news_reader.read_headlines(news_results)

        session.context_data["news_flow"] = {
            "stage": "awaiting_category",
            "news_results": None,
            "category_selected": None,
        }
        return self.news_reader.ask_category()

    def _news_flow_select_category(
        self,
        user_input: str,
        intent: Intent,
        session: SessionContext,
        news_flow: Dict,
    ) -> str:
        print(f"[NEWS] Category selection: {user_input}")

        if self.news_reader.is_exit_request(user_input):
            session.context_data["news_flow"] = None
            return f"ได้เลย{self._p} ถ้าอยากฟังข่าวใหม่ พูดได้เลยนะ{self._p}"

        if intent in _FLOW_BREAKING_INTENTS:
            session.context_data["news_flow"] = None
            return self._route_2_standard_fallback(user_input, intent, session)

        category_key = self.news_reader._normalize_category_input(user_input)
        if not category_key:
            categories_str = ", ".join(
                cat["name"] for cat in self.news_reader.news_categories.values()
            )
            return (
                f"ขอโทษด้วย{self._p} {self._polite}ยังไม่เข้าใจว่าอยากฟังข่าวเรื่องไหน{self._p} "
                f"มีทั้ง {categories_str}{self._p} บอก{self._polite}ได้เลยนะ{self._p}"
            )

        news_results, actual_category = self.news_reader.fetch_headlines_from_ddg(user_input)
        if not news_results:
            return (
                f"ขอโทษด้วย{self._p} ไม่สามารถค้นหาข่าว{actual_category}"
                f"ได้ขณะนี้{self._p} โปรดลองใหม่ในภายหลัง{self._p}"
            )
        session.context_data["news_flow"] = {
            "stage": "awaiting_article_selection",
            "news_results": [r.to_dict() for r in news_results],
            "category_selected": actual_category,
        }
        return self.news_reader.read_headlines(news_results)

    def _news_flow_select_article(
        self,
        user_input: str,
        session: SessionContext,
        news_flow: Dict,
    ) -> str:
        print(f"[NEWS] Article selection: {user_input}")
        news_results_dicts = news_flow.get("news_results")
        if not news_results_dicts:
            return f"ขอโทษด้วย{self._p} เกิดข้อผิดพลาดในการดึงข่าว ลองใหม่ครั้งถัดไป{self._p}"

        news_results = [NewsResult.from_dict(d) for d in news_results_dicts]
        try:
            selection_idx = int(user_input.strip()) - 1
        except ValueError:
            return f"ขอโทษด้วย{self._p} กรุณาบอกตัวเลขเท่านั้น{self._p}"

        if not (0 <= selection_idx < len(news_results)):
            return f"ขอโทษด้วย{self._p} ตัวเลือกไม่ถูกต้อง{self._p} กรุณาเลือก 1-{len(news_results)}"

        summary = self.news_reader.generate_specific_news_summary(news_results[selection_idx])
        session.context_data["news_flow"] = None
        return summary

    def _route_2_standard_fallback(
        self,
        user_input: str,
        intent: Intent,
        session: SessionContext,
    ) -> str:
        """Exit news flow and answer the current query normally via Gemini."""
        context = self.session_manager.get_conversation_history(session.session_id)
        gemini_response = self.gemini.generate_response(
            user_input=user_input,
            intent=intent,
            conversation_context=context,
        )
        return (
            gemini_response.text
            if gemini_response and gemini_response.text
            else (
                f"ขออภัย{self._p} ตอนนี้ระบบ AI ไม่สามารถตอบได้{self._p} "
                f"ลองหัวข้ออื่นหรือถามใหม่ทีหลังนะ{self._p}"
            )
        )

    # ── Result builder ─────────────────────────────────────────────────────

    def _build_result(
        self,
        interaction_id: str,
        session_id: str,
        route_decision: Optional[RouteDecision],
        response: str,
        intent: Intent,
        latency_ms: float,
        user_input: str,
        cost_estimate: float = 0.0,
        emergency: bool = False,
    ) -> OrchestrationResult:
        return OrchestrationResult(
            interaction_id=interaction_id,
            session_id=session_id,
            route_decision=route_decision,
            response=response,
            metadata={
                "intent":        intent.value if intent else None,
                "latency_ms":    round(latency_ms, 2),
                "cost_estimate": round(cost_estimate, 6),
                "timestamp":     time.time(),
            },
            success=True,
            emergency=emergency,
        )
