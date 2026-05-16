"""
Session Management for TCS Companion Assistant

Responsibilities:
    - Conversation context memory across turns
    - Session lifecycle (create, reset, expire, end)
    - Structured history formatting for LLM context injection

Design notes:
    SessionManager holds sessions in-process memory only. There is no
    persistence layer; a process restart clears all state. This is intentional
    for Phase 1 — Phase 2 should replace `self.sessions` with a backing store.

    ConversationTurn and SessionContext are kept as mutable dataclasses
    because the session accumulates turns over its lifetime. RouteDecision
    and SafetyCheckResult (read-only verdicts) are frozen; these are not.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from config import Intent, SessionConfig


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ConversationTurn:
    """One complete request/response cycle within a session."""
    turn_number: int
    user_input: str
    assistant_response: str
    intent: Intent
    timestamp: float
    latency_ms: float


@dataclass
class SessionContext:
    """
    Mutable container for a single user session.

    Stores conversation history and arbitrary key-value context bags.
    context_data is cleared on reset; personal_data and preferences survive
    resets intentionally so Phase 2 features retain user-level state across
    conversation boundaries.
    """
    session_id: str
    user_id: Optional[str]
    started_at: float
    last_activity: float
    conversation_turns: list[ConversationTurn] = field(default_factory=list)
    context_data: dict[str, Any] = field(default_factory=dict)
    personal_data: dict[str, Any] = field(default_factory=dict)   # Phase 2
    preferences: dict[str, Any] = field(default_factory=dict)      # Phase 2

    # ------------------------------------------------------------------
    # Mutating helpers
    # ------------------------------------------------------------------

    def add_turn(self, turn: ConversationTurn) -> None:
        self.conversation_turns.append(turn)
        self.last_activity = time.monotonic()

    # ------------------------------------------------------------------
    # Read-only helpers
    # ------------------------------------------------------------------

    def last_n_turns(self, n: int) -> list[ConversationTurn]:
        return self.conversation_turns[-n:]

    @property
    def turn_count(self) -> int:
        return len(self.conversation_turns)

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def inactive_seconds(self) -> float:
        return time.monotonic() - self.last_activity

    @property
    def is_active(self) -> bool:
        """
        True while the session is within its inactivity window.

        Uses the same boundary as `_is_expired` so callers that only need
        a boolean don't have to replicate the timeout arithmetic.
        """
        return (
            self.inactive_seconds
            < SessionConfig.SESSION_INACTIVITY_TIMEOUT.total_seconds()
        )


# ---------------------------------------------------------------------------
# Context-type registry
# Mapping string keys to the actual dict attribute they address.
# Avoids a brittle if/elif chain in update_context and makes it trivial to
# add new context bags in Phase 2 without touching method logic.
# ---------------------------------------------------------------------------

_CONTEXT_ATTR: dict[str, str] = {
    "conversation": "context_data",
    "personal":     "personal_data",
    "preferences":  "preferences",
}


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class SessionManager:
    """
    In-process session store with lifecycle management.

    Thread-safety: not provided. If the assistant runtime is async/threaded,
    wrap mutation calls in a lock or move to an external store.
    """

    def __init__(self) -> None:
        # Keyed by session_id for O(1) lookup and deletion.
        self._sessions: dict[str, SessionContext] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def create_session(self, user_id: Optional[str] = None) -> SessionContext:
        """Create and register a new session, returning the context object."""
        now = time.monotonic()
        session = SessionContext(
            session_id=str(uuid.uuid4()),
            user_id=user_id,
            started_at=now,
            last_activity=now,
        )
        self._sessions[session.session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[SessionContext]:
        return self._sessions.get(session_id)

    def end_session(self, session_id: str) -> Optional[SessionContext]:
        """
        Remove session from the store and return its final state.

        Returning the context lets callers log or archive it before it is
        garbage-collected — without requiring a second lookup.
        """
        return self._sessions.pop(session_id, None)

    def reset_context(self, session_id: str, reason: str = "") -> None:
        """
        Clear per-conversation state while preserving user-level state.

        personal_data and preferences are intentionally retained so that
        Phase 2 personalisation survives inactivity timeouts.

        `reason` is accepted for caller-side logging; the manager itself
        does not log to avoid coupling to a specific logging framework.
        """
        session = self.get_session(session_id)
        if session is None:
            return
        session.conversation_turns.clear()
        session.context_data.clear()
        session.last_activity = time.monotonic()

    def cleanup_inactive_sessions(self) -> list[str]:
        """
        Evict all sessions that have exceeded any expiry threshold.

        Iterates over a snapshot of keys so that end_session can mutate
        the dict without causing a RuntimeError mid-iteration.
        """
        expired = [
            sid for sid in list(self._sessions)
            if self._is_expired(self._sessions[sid])
        ]
        for sid in expired:
            self.end_session(sid)
        return expired

    def clear_all_sessions(self) -> None:
        """
        Wipe all in-memory sessions.

        Intended for process startup to guarantee a clean slate — not for
        use at runtime, where end_session or cleanup_inactive_sessions
        should be preferred.
        """
        self._sessions.clear()

    # ------------------------------------------------------------------
    # Turn recording
    # ------------------------------------------------------------------

    def record_turn(
        self,
        session_id: str,
        user_input: str,
        assistant_response: str,
        intent: Intent,
        latency_ms: float,
    ) -> Optional[ConversationTurn]:
        """
        Append a completed request/response cycle to the session history.

        Returns None (not raises) when the session is missing so callers
        can treat a missing session as a no-op rather than an exception.
        """
        session = self.get_session(session_id)
        if session is None:
            return None

        turn = ConversationTurn(
            turn_number=session.turn_count + 1,
            user_input=user_input,
            assistant_response=assistant_response,
            intent=intent,
            timestamp=time.monotonic(),
            latency_ms=latency_ms,
        )
        session.add_turn(turn)
        return turn

    # ------------------------------------------------------------------
    # Context access
    # ------------------------------------------------------------------

    def update_context(
        self,
        session_id: str,
        context_type: str,
        key: str,
        value: Any,
    ) -> None:
        """
        Write a value into one of the session's context bags.

        Raises KeyError for unknown context_type so callers discover typos
        immediately rather than silently dropping data.
        """
        session = self.get_session(session_id)
        if session is None:
            return

        attr = _CONTEXT_ATTR.get(context_type)
        if attr is None:
            raise KeyError(
                f"Unknown context_type '{context_type}'. "
                f"Valid values: {list(_CONTEXT_ATTR)}"
            )
        getattr(session, attr)[key] = value

    def get_conversation_history(self, session_id: str) -> list[dict[str, str]]:
        """
        Return turn history formatted for direct injection into an LLM messages list.

        Alternating user/assistant pairs match the chat-completion contract.
        Returns an empty list (not None) so callers can safely pass the result
        to a list-concatenation without a None guard.
        """
        session = self.get_session(session_id)
        if session is None:
            return []

        history: list[dict[str, str]] = []
        for turn in session.conversation_turns:
            history.append({"role": "user",      "content": turn.user_input})
            history.append({"role": "assistant",  "content": turn.assistant_response})
        return history

    def get_last_bot_response(self, session_id: str) -> Optional[str]:
        """
        Return the assistant's most recent utterance.

        Used for affirmative-context enrichment: the pipeline checks what the
        assistant asked before interpreting a short follow-up like "ใช่" or "ไม่".
        Returns None rather than an empty string so callers can use `is None`.
        """
        session = self.get_session(session_id)
        if session is None:
            return None
        turns = session.last_n_turns(1)
        return turns[-1].assistant_response if turns else None

    def get_context_summary(self, session_id: str) -> dict[str, Any]:
        """Snapshot of session metadata for logging and diagnostics."""
        session = self.get_session(session_id)
        if session is None:
            return {}

        return {
            "session_id":      session.session_id,
            "user_id":         session.user_id,
            "turn_count":      session.turn_count,
            "elapsed_seconds": session.elapsed_seconds,
            "is_active":       session.is_active,
            "context_data":    session.context_data,
            "personal_data":   session.personal_data,
            "preferences":     session.preferences,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_expired(session: SessionContext) -> bool:
        """
        Single source of truth for all expiry conditions.

        Consolidates the three timeout checks that were previously duplicated
        across should_reset_context and cleanup_inactive_sessions.
        """
        cfg = SessionConfig
        return (
            session.inactive_seconds >= cfg.SESSION_INACTIVITY_TIMEOUT.total_seconds()
            or session.turn_count    >= cfg.SESSION_MAX_TURNS
            or session.elapsed_seconds >= cfg.SESSION_MAX_DURATION.total_seconds()
        )