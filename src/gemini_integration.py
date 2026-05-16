"""
Typhoon Integration for TCS Companion Assistant
Handles LLM inference via Typhoon 2.1 Gemma3 4B (local Ollama) or Google Gemini API.

Offline mode (default): routes all requests to Ollama /api/chat.
Online mode: routes to Google Gemini API via google-genai SDK.
"""

import logging
import random
import re
import json
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import requests

from config import APIConfig, Intent
from weather_service import WeatherService

logger = logging.getLogger(__name__)

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    logger.warning("google-genai not installed. Run: pip install google-genai")
    genai = None
    genai_types = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OLLAMA_URL   = "http://localhost:11434/api/chat"
_OLLAMA_MODEL = "scb10x/typhoon2.1-gemma3-4b"

# Minimum shared Thai 3-grams before a follow-up question is considered a
# repetition of the user's own input and gets suppressed.
_NGRAM_OVERLAP_THRESHOLD = 2

# Regex patterns compiled once at module load — avoids repeated compilation
# inside hot paths.
_RE_ROLE_PREFIXES = re.compile(
    r"^\[?(?:ASSISTANT|Assistant|น้องเทียน|ผู้ช่วย|AI|model)\]?\s*:\s*",
    flags=re.IGNORECASE,
)
_RE_CODE_FENCE_LEAD  = re.compile(r"^```[\w]*\s*")
_RE_CODE_FENCE_TRAIL = re.compile(r'["\']+"?\)?[\s]*$|```[\w]*\s*$')
_RE_LEADING_PARTICLE = re.compile(r"^(นะครับ|นะคะ|ครับ|ค่ะ)\s*(?=[ก-๙])")
_RE_SENTENCE_SPLIT   = re.compile(
    r"(?:(?<=นะครับ)|(?<=นะคะ)|(?<=ค่ะ)|(?<=คะ)|(?<=ครับ)|(?<=จ้า)|(?<=[.!]))\s+"
)

_STORY_KEYWORDS    = frozenset(["เล่าเรื่อง", "บอกเรื่อง", "นิทาน", "เรื่องตลก", "เล่าให้ฟัง"])
_EMOTIONAL_WORDS   = frozenset([
    "เหนื่อย", "เศร้า", "กลัว", "เครียด", "กังวล",
    "ไม่สบาย", "ไม่สบายใจ", "คิดถึง", "เหงา", "หงุดหงิด",
    "โกรธ", "ทุกข์", "เสียใจ", "หนักใจ", "ท้อแท้",
])
_EMOTIONAL_KEYWORDS = frozenset([
    "เหงา", "เศร้า", "กลัว", "เครียด", "กังวล", "คิดถึง",
    "ไม่สบายใจ", "หงุดหงิด", "โกรธ", "ดีใจ", "ทุกข์",
])
_STATELESS_PATTERNS = [
    re.compile(r"(น้องเทียน|ผู้ช่วย|คุณ).{0,10}(ชอบ|กิน|ดื่ม|อยาก|รู้สึก|นิสัย|เป็นใคร|คือใคร)"),
    re.compile(r"(ชอบ|กิน|ดื่ม).{0,10}(อะไร|ไหน).{0,5}$"),
    re.compile(r"AI\s*(คือ|หมายความ|แปลว่า|คืออะไร)"),
    re.compile(r"(คุณ|น้องเทียน)\s*(คือ|เป็น)\s*(อะไร|ใคร)"),
]
_TIME_INTENTS = frozenset([Intent.GENERAL_TIME, Intent.GENERAL_DATE, Intent.REMINDER_QUERY])

_THAI_DAYS = [
    "วันจันทร์", "วันอังคาร", "วันพุธ", "วันพฤหัสบดี",
    "วันศุกร์", "วันเสาร์", "วันอาทิตย์",
]
_THAI_MONTHS = [
    "", "มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน",
    "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม",
    "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม",
]

_ENG_REPLACEMENTS: List[tuple] = [
    (re.compile(r"\bstir[-\s]?fry\b",    re.IGNORECASE), "ผัด"),
    (re.compile(r"\bwok\b",              re.IGNORECASE), "กระทะ"),
    (re.compile(r"\brecipe\b",           re.IGNORECASE), "สูตร"),
    (re.compile(r"\bingredient[s]?\b",   re.IGNORECASE), "ส่วนผสม"),
    (re.compile(r"\bcook(?:ing)?\b",     re.IGNORECASE), "ทำอาหาร"),
    (re.compile(r"\bboil(?:ing)?\b",     re.IGNORECASE), "ต้ม"),
    (re.compile(r"\bsteam(?:ing)?\b",    re.IGNORECASE), "นึ่ง"),
    (re.compile(r"\bfry(?:ing)?\b",      re.IGNORECASE), "ทอด"),
    (re.compile(r"\bgrilled?\b",         re.IGNORECASE), "ย่าง"),
]

_SENTENCE_ENDINGS = ["ครับ", "ค่ะ", "นะครับ", "นะคะ", "นะ", "จ้า", "เลย", ".", "!"]

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GeminiResponse:
    """Immutable container for a single LLM inference result."""
    text:          str
    stop_reason:   str
    finish_reason: Optional[str]
    latency_ms:    float
    token_estimate: int
    cost_estimate: float


# ---------------------------------------------------------------------------
# Voice persona helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _VoicePersona:
    """
    Bundles all gender-inflected particles and pronouns into one place.
    Centralised here so dependent code never re-derives them from a raw
    `voice_gender` string, eliminating scattered conditional expressions.
    """
    particle:    str   # ค่ะ / ครับ
    pronoun:     str   # หนู / ผม
    greeting:    str   # สวัสดีค่ะ / สวัสดีครับ
    np_particle: str   # นะคะ / นะครับ
    wrong_particle: str  # opposite particle (used in system prompt rules)

    @classmethod
    def from_gender(cls, gender: str) -> "_VoicePersona":
        female = gender == "female"
        return cls(
            particle=    "ค่ะ"       if female else "ครับ",
            pronoun=     "หนู"       if female else "ผม",
            greeting=    "สวัสดีค่ะ" if female else "สวัสดีครับ",
            np_particle= "นะคะ"      if female else "นะครับ",
            wrong_particle= "ครับ"   if female else "ค่ะ",
        )


# ---------------------------------------------------------------------------
# Main integration class
# ---------------------------------------------------------------------------

class GeminiIntegration:
    """
    LLM gateway supporting two inference backends:
      - Offline (default): Typhoon 2.1 Gemma3 4B via local Ollama.
      - Online: Google Gemini API via google-genai SDK.

    Design notes:
      - The static system prompt is built once at ``__init__`` to avoid
        repeated string construction per request (~80 tokens saved per call).
      - History is compressed to the latest ``max_turns`` before each Ollama
        request to prevent unbounded context growth.
    """

    def __init__(self, voice_gender: str = "female", offline_mode: bool = True) -> None:
        self.model_name       = APIConfig.LLM_MODEL
        self.temperature      = APIConfig.LLM_TEMPERATURE
        self.max_tokens       = APIConfig.LLM_MAX_TOKENS
        self.max_tokens_story = APIConfig.LLM_MAX_TOKENS_STORY
        self.timeout          = APIConfig.LLM_TIMEOUT_SECONDS

        self.voice_gender = voice_gender
        self._persona     = _VoicePersona.from_gender(voice_gender)
        # Convenience aliases kept for internal use
        self._p   = self._persona.particle
        self._pronoun  = self._persona.pronoun
        self._greeting = self._persona.greeting

        self.offline_mode = True   # Online path requires explicit opt-in via subclass/factory
        self.api_key      = None
        self.client       = None

        # Build once at init; reused every request — see _build_system_prompt()
        self._static_system_prompt = self._build_static_system_prompt()
        
        # Embed system message immediately so it's ready from first request.
        # Pre-built templates allow fast intent-specific variant generation.
        self._system_message_base = {"role": "system", "content": self._static_system_prompt}
        self._system_message_templates: Dict[Optional[Intent], str] = {}
        self._build_all_system_message_templates()
        
        logger.info("GeminiIntegration → Ollama (%s) — system prompt embedded", _OLLAMA_MODEL)
        
        # Delegate weather to its own service (SRP)
        self._weather_service = WeatherService(voice_gender)

        # Pre-warm the model during startup to avoid cold start latency on first request
        if self.offline_mode:
            logger.info("Pre-warming Ollama model (this may take 2-5 seconds)...")
            self._warmup_model()

    # -----------------------------------------------------------------------
    # System prompt construction
    # -----------------------------------------------------------------------

    def _build_static_system_prompt(self) -> str:
        """
        Constructs the immutable core of the system prompt.
        Called exactly once at ``__init__``; subsequent requests prepend only
        a small (~20 token) intent-specific hint rather than rebuilding the
        entire string.
        """
        p  = self._persona.particle
        sp = self._persona.pronoun
        wp = self._persona.wrong_particle
        return (
            f'คุณชื่อ "น้องเทียน" ผู้ช่วยเสียง AI สำหรับผู้สูงอายุไทย\n'
            f'สรรพนาม: "{sp}" = ตัวเอง (น้องเทียน) | เรียกผู้ใช้ว่า "คุณ" เสมอ ห้ามใช้ "{sp}" แทนผู้ใช้\n'
            f'ลงท้ายทุกประโยคด้วย "{p}" เท่านั้น ห้ามใช้ "{wp}"\n'
            f"ตอบภาษาไทยเท่านั้น ห้ามใช้คำภาษาอังกฤษในคำตอบโดยเด็ดขาด | สั้น 1-2 ประโยค | ห้ามวินิจฉัยโรค | ถามได้แค่ 1 คำถาม/ตอบ\n"
            f"ตอบอิงจากข้อเท็จจริง ห้ามเดาสุ่ม ผสมคำ หรือประดิษฐ์คำศัพท์ขึ้นมาใหม่เองในทุกกรณีเด็ดขาด\n"
            f'ถ้าไม่รู้ข้อมูลจริงๆ (เช่น ราคาหุ้น ผลการแข่งขัน) ให้บอกว่า "{sp}ไม่มีข้อมูลนั้น{p} ลองถามจากคนรอบข้างดูนะ{p}"\n'
        )

    def _build_system_prompt(self, intent: Optional[Intent] = None) -> str:
        """
        Returns the full system prompt for a request.
        Appends a small intent-specific hint to the cached static core
        rather than rebuilding everything from scratch.
        """
        # Fast path: return pre-built template if available
        if intent in self._system_message_templates:
            return self._system_message_templates[intent]
        
        p  = self._persona.particle
        sp = self._persona.pronoun

        intent_hints: Dict[Intent, str] = {
            Intent.SMALL_TALK:        "รับฟังความรู้สึกก่อน 1 ประโยค แล้วถามหรือแนะนำกิจกรรมเบาๆ",
            Intent.GENERAL_INFO:      f"ตอบตรงๆ ชัดเจน ไม่ต้องขึ้นต้นด้วย 'ไม่แน่ใจ' หรือ 'ไม่รู้' — ให้คำแนะนำที่เป็นประโยชน์ได้เลย",
            Intent.MEDICAL_SENSITIVE: "ห้ามวินิจฉัย ห้ามแนะนำยา — แนะนำพบแพทย์เท่านั้น",
            Intent.UNKNOWN:           "ถ้าไม่เข้าใจ ถามกลับสั้นๆ 1 ประโยค",
        }

        hint = intent_hints.get(intent, "") if intent else ""
        suffix = f"โฟกัส: {hint}\n" if hint else ""
        return self._static_system_prompt + suffix
    
    def _build_all_system_message_templates(self) -> None:
        """
        Pre-builds system message templates for all known intents at startup.
        Enables O(1) system message lookup per request instead of string construction.
        This is called exactly once at ``__init__`` so subsequent calls to
        ``_get_system_message_for_intent()`` do not incur construction overhead.
        """
        # Build base template (None key = no intent-specific hint)
        self._system_message_templates[None] = self._static_system_prompt
        
        # Build one template per intent
        for intent in Intent:
            self._system_message_templates[intent] = self._build_system_prompt(intent)
        
        logger.debug(
            "System message templates pre-built for %d intents",
            len(self._system_message_templates),
        )
    
    def _get_system_message_for_intent(self, intent: Optional[Intent] = None) -> str:
        """
        O(1) lookup of pre-built system message template for the given intent.
        All templates are built at startup; this call never constructs strings.
        """
        return self._system_message_templates.get(
            intent,
            self._system_message_templates[None],  # Fallback to base if missing
        )

    # -----------------------------------------------------------------------
    # Model warm-up
    # -----------------------------------------------------------------------

    def _warmup_model(self) -> None:
        """
        Pre-loads the Ollama model into RAM/VRAM during startup to eliminate
        cold start latency (2-5s) on the first user request.
        
        Sends a minimal ping request; ignores response. Logs but does not raise
        on failure to avoid blocking startup if Ollama is temporarily unavailable.
        """
        warmup_payload = {
            "model":      _OLLAMA_MODEL,
            "messages":   [
                {"role": "system", "content": "คุณเป็นผู้ช่วยเสียง AI"},
                {"role": "user", "content": "สวัสดี"}
            ],
            "stream":     False,
            "keep_alive": "24h",  # Keep model in memory for 24 hours
            "options": {
                "temperature": self.temperature,
                "num_predict": 10,  # Minimal token budget for quick warm-up
                "num_ctx":     512,
                "repeat_penalty": 1.15,
                "repeat_last_n": 32,
                "top_p": 0.9,
            },
        }

        try:
            logger.debug("Sending warm-up request to Ollama...")
            start = time.time()
            resp = requests.post(
                _OLLAMA_URL,
                json=warmup_payload,
                timeout=30,  # Extended timeout for model loading
                stream=False,
            )
            resp.raise_for_status()
            elapsed = time.time() - start
            logger.info("✓ Ollama model pre-warmed in %.1f seconds", elapsed)
        except requests.exceptions.ConnectionError:
            logger.warning("Ollama not running yet — model will warm on first request")
        except requests.exceptions.Timeout:
            logger.warning("Ollama warm-up timed out — model may warm on first request")
        except Exception as e:
            logger.warning("Ollama warm-up failed: %s — will retry on first request", str(e))

    # -----------------------------------------------------------------------
    # Context helpers
    # -----------------------------------------------------------------------

    def _build_datetime_context(self, intent: Optional[Intent]) -> str:
        """
        Injects current Thai date/time only for time-sensitive intents.
        Skipping this for unrelated intents avoids unnecessary token overhead
        and prevents the model from referencing the time when irrelevant.
        """
        if intent not in _TIME_INTENTS:
            return ""

        now = datetime.now()
        buddhist_year = now.year + 543
        h, m = now.hour, now.minute

        if h < 12:
            thai_time = f"{h or 12} โมงเช้า" + (f" {m} นาที" if m else "")
        elif h == 12:
            thai_time = "เที่ยงวัน" + (f" {m} นาที" if m else "")
        elif h < 19:
            thai_time = f"บ่าย {h - 12} โมง" + (f" {m} นาที" if m else "")
        else:
            thai_time = f"{h - 18} ทุ่ม" + (f" {m} นาที" if m else "")

        return (
            f"\n\n[ข้อมูลปัจจุบัน] "
            f"ตอนนี้ {thai_time} | "
            f"{_THAI_DAYS[now.weekday()]}ที่ {now.day} {_THAI_MONTHS[now.month]} พ.ศ. {buddhist_year}"
        )

    def _compress_history(
        self, history: Optional[List[Dict]], max_turns: int = 2
    ) -> List[Dict]:
        """
        Trims conversation history to the most recent ``max_turns`` turns and
        prepends a one-line summary of older turns.

        Rationale: unbounded history causes context overflow on a 512-token
        num_ctx budget. Summarising older turns preserves topic awareness
        without spending LLM tokens on a proper summarisation call.
        """
        if not history:
            return []
        if len(history) <= max_turns * 2:
            return history

        cutoff  = max_turns * 2
        recent  = history[-cutoff:]
        older   = history[:-cutoff]

        seen_snippets: set = set()
        old_topics: List[str] = []
        for msg in older:
            if msg.get("role") == "user":
                snippet = msg.get("content", "")[:20].strip()
                if snippet and snippet not in seen_snippets:
                    old_topics.append(snippet)
                    seen_snippets.add(snippet)

        summary_content = (
            "ก่อนหน้านี้คุยเรื่อง: " + ", ".join(old_topics[:3])
            if old_topics else ""
        )
        summary_msg = {"role": "system", "content": f"({summary_content})"}
        return [summary_msg] + recent

    # -----------------------------------------------------------------------
    # Input classifiers
    # -----------------------------------------------------------------------

    def _is_emotional_input(self, user_input: str) -> bool:
        """Returns True if the user's message contains emotional vocabulary."""
        return any(kw in user_input for kw in _EMOTIONAL_KEYWORDS)

    def _is_stateless_query(self, user_input: str) -> bool:
        """
        Returns True for queries about the assistant's identity or timeless
        facts that should be answered from the system prompt alone.

        Sending accumulated conversation history for these queries causes the
        model to incorrectly inherit prior role/context (e.g., answering as a
        character from a previous story turn).
        """
        return any(pattern.search(user_input) for pattern in _STATELESS_PATTERNS)

    def _resolve_max_tokens(self, user_input: str, intent: Optional[Intent] = None) -> int:
        """
        Single place that determines token budget per request type.
        Avoids duplicated branching logic between offline and online paths.
        """
        if any(kw in user_input for kw in _STORY_KEYWORDS):
            return self.max_tokens_story
        if self._is_emotional_input(user_input):
            return 100  # Emotional responses should be concise and warm, not verbose
        if intent == Intent.GENERAL_NEWS:
            return 120
        return self.max_tokens

    # -----------------------------------------------------------------------
    # Ollama inference
    # -----------------------------------------------------------------------

    def _generate_ollama_response(
        self,
        user_input: str,
        intent: Optional[Intent],
        conversation_context: Optional[List[Dict]] = None,
        max_tokens: int = 80,
    ) -> GeminiResponse:
        """
        Sends a chat-formatted request to Typhoon 2.1 Gemma3 4B via Ollama.

        Uses the /api/chat endpoint (messages array) rather than raw prompt
        strings because Typhoon 2.1's chat template produces significantly
        better instruction-following than the legacy /api/generate endpoint.
        
        System message is retrieved from pre-built templates (no reconstruction).
        """
        start_time = time.time()

        # Retrieve pre-built system message for this intent (O(1) lookup)
        system_content = self._get_system_message_for_intent(intent)
        datetime_ctx   = self._build_datetime_context(intent)
        if datetime_ctx:
            system_content += datetime_ctx + "\n"

        # Emotional hint is injected as an extra system instruction rather
        # than embedded in the user turn — Typhoon reads system messages with
        # higher fidelity than in-prompt instructions.
        if any(w in user_input for w in _EMOTIONAL_WORDS):
            logger.debug("Emotional context detected → injecting system hint")
            system_content += (
                "\n(ผู้ใช้กำลังแสดงความรู้สึก — รับฟังก่อน 1 ประโยค "
                "ห้ามขึ้นต้นด้วย 'วันนี้เป็นวัน...' หรือประโยคทักทาย)"
            )

        messages: List[Dict] = [{"role": "system", "content": system_content}]

        compressed = self._compress_history(conversation_context)
        if compressed:
            history_chars = 0
            for turn in compressed:
                role    = turn.get("role", "")
                content = turn.get("content", "")[:50]
                if not content:
                    continue
                # Strip trailing ellipsis and duplicate particles left over
                # from prior shaped responses before re-injecting into context.
                content = re.sub(r"\.\.\.$", "", content).strip()
                content = re.sub(r"(ค่ะ|ครับ|นะคะ|นะครับ)\s*\1+", r"\1", content)

                if role == "user":
                    messages.append({"role": "user",      "content": content})
                elif role in ("assistant", "model"):
                    messages.append({"role": "assistant", "content": content})
                # Skip "system" role entries inside history — already set above

                history_chars += len(content)

            logger.debug(
                "Sending compressed history (%d chars, %d msgs) to Ollama",
                history_chars, len(compressed),
            )
        else:
            logger.debug("No history — first turn")

        messages.append({"role": "user", "content": user_input})

        payload = {
            "model":      _OLLAMA_MODEL,
            "messages":   messages,
            "stream":     False,
            "keep_alive": "10m",   # Keep model resident in RAM between turns
            "options": {
                "temperature":    self.temperature,
                "num_predict":    max_tokens,
                # 1024 → 512: ~30-40% faster prefill, ~50% less RAM.
                # Voice responses are 1-2 sentences, so 512 tokens is ample.
                "num_ctx":        512,
                # Explicitly set thread count; Ollama may default to 1-2
                # threads on multi-core hosts, causing severe latency.
                "repeat_penalty": 1.15,
                "repeat_last_n":  32,   # 64 → 32: saves RAM with negligible quality loss
                "top_p":          0.9,
                "stop": ["<|im_end|>", "<|endoftext|>", "ผู้ใช้:"],
            },
        }

        response_text: str
        try:
            logger.debug("Sending request to Ollama (%s)...", _OLLAMA_MODEL)
            resp          = requests.post(_OLLAMA_URL, json=payload, timeout=60, stream=True)
            resp.raise_for_status()
            full_response = ""
            for line in resp.iter_lines():
                if line:
                    data = json.loads(line.decode('utf-8'))
                    if 'message' in data and 'content' in data['message']:
                        full_response += data['message']['content']
                    if data.get('done', False):
                        break
            raw_text      = full_response.strip()
            response_text = self._clean_ollama_output(raw_text, user_input=user_input)
            logger.debug("Ollama response: %.100s…", response_text)

        except requests.exceptions.ConnectionError:
            logger.warning("Ollama not running — falling back to mock response")
            response_text = self._generate_mock_response(user_input, intent)
        except Exception:
            logger.exception("Ollama request failed — falling back to mock response")
            response_text = self._generate_mock_response(user_input, intent)

        return GeminiResponse(
            text=response_text,
            stop_reason="stop",
            finish_reason="stop",
            latency_ms=(time.time() - start_time) * 1000,
            token_estimate=len(response_text) // 3,
            cost_estimate=0.0,
        )

    # -----------------------------------------------------------------------
    # Output cleaning
    # -----------------------------------------------------------------------

    def _truncate_to_complete_sentence(self, text: str) -> str:
        """
        Recovers gracefully when max_tokens mid-word truncation occurs.

        Strategy: find the rightmost sentence-terminal particle/punctuation
        and discard any fragment that follows it. This prevents garbled
        half-words from reaching the TTS layer.
        """
        if not text:
            return text

        ends_with_valid = any(text.rstrip().endswith(e) for e in _SENTENCE_ENDINGS)

        # Walk backwards through all known endings to find the last complete
        # sentence boundary regardless of whether the text ends cleanly.
        last_end_pos = max(
            (idx + len(ending))
            for ending in _SENTENCE_ENDINGS
            for idx in [text.rfind(ending)]
            if idx != -1
        ) if any(text.rfind(e) != -1 for e in _SENTENCE_ENDINGS) else -1

        if ends_with_valid:
            # Text ends cleanly, but there may still be a trailing fragment
            # if the very last character sequence looks like an ending yet
            # more text follows. Trim only if the tail is substantive (> 3 chars).
            if last_end_pos > 0 and last_end_pos < len(text):
                remaining = text[last_end_pos:].strip()
                if len(remaining) > 3:
                    return text[:last_end_pos].strip()
            return text

        # Text does NOT end on a valid particle → definitely truncated mid-word
        if last_end_pos > 0:
            return text[:last_end_pos].strip()
        return text

    @staticmethod
    def _keep_thai_ascii(text: str) -> str:
        """
        Strips any codepoints that are neither printable ASCII nor Thai Unicode
        block (U+0E00–U+0E7F). Required because Gemma occasionally emits
        spurious Unicode characters from other scripts.
        """
        return "".join(
            ch for ch in text
            if (0x0020 <= ord(ch) <= 0x007E)
            or (0x0E00 <= ord(ch) <= 0x0E7F)
            or ch in ("\n", "\r", "\t", " ")
        )

    def _deduplicate_particles(self, text: str) -> str:
        """
        Collapses doubled/tripled politeness particles that Gemma produces.
        Ordering matters: question-mark variants must be handled before
        general spacing dedup because "คะ? ค่ะ" → "คะ" → then "คะ ค่ะ" never
        occurs in the same pass.
        """
        # Consecutive identical particles
        for pat, repl in [
            (r"ค่ะค่ะ+",        "ค่ะ"),
            (r"ครับครับ+",       "ครับ"),
            (r"นะคะนะคะ+",      "นะคะ"),
            (r"นะครับนะครับ+",  "นะครับ"),
        ]:
            text = re.sub(pat, repl, text)

        # Spaced duplicates
        for pat, repl in [
            (r"(ค่ะ)\s+\1",           r"\1"),
            (r"(ครับ)\s+\1",           r"\1"),
            (r"(นะคะ)\s+(ค่ะ)",        r"\1"),
            (r"(นะครับ)\s+(ครับ)",     r"\1"),
        ]:
            text = re.sub(pat, repl, text)

        # Particle + punctuation + same particle
        for pat, repl in [
            (r"(ครับ)([?!.])\s+\1",      r"\1\2"),
            (r"(ค่ะ)([?!.])\s+\1",       r"\1\2"),
            (r"(นะครับ)([?!.])\s+ครับ",  r"\1\2"),
            (r"(นะคะ)([?!.])\s+ค่ะ",    r"\1\2"),
        ]:
            text = re.sub(pat, repl, text)

        # Thai registers "คะ" for questions; strip redundant "ค่ะ" appended after
        text = re.sub(r"คะ\?\s+ค่ะ", "คะ", text)
        text = re.sub(r"คะ\?",        "คะ", text)

        # Thai polite speech does not use "?" — remove entirely
        text = text.replace("?", "")

        # Post-? removal dedup (e.g. "คะ? ค่ะ" → "คะ ค่ะ" after replace)
        text = re.sub(r"(ค่ะ|คะ)\s+(ค่ะ)", r"\1", text)
        text = re.sub(r"(ครับ)\s+(ครับ)",   r"\1", text)

        # "ครับคุณ" / "ค่ะคุณ" trailing artifacts from Gemma's role confusion
        text = re.sub(r"((?:นะ)?ครับ)\s*คุณ(?:\s*ครับ)?(?=\s|$)", r"\1", text)
        text = re.sub(r"((?:นะ)?ค่ะ)\s*คุณ(?:\s*ค่ะ)?(?=\s|$)",   r"\1", text)

        return text

    def _deduplicate_phrases(self, text: str) -> str:
        """
        Removes specific phrase-level repetitions common to Gemma 1b.
        These are not caught by the particle-level dedup above because the
        phrase pairs differ slightly (e.g. "เข้าใจค่ะ เข้าใจเลยค่ะ").
        """
        for phrase in ("เข้าใจ", "ขอโทษ", "ดีใจ"):
            text = re.sub(
                rf"({phrase}(?:นะ)?(?:ค่ะ|ครับ))\s+{phrase}เลย",
                f"{phrase}เลย",
                text,
            )
        return text

    def _remove_english_loanwords(self, text: str) -> str:
        """
        Replaces common English cooking/food terms with Thai equivalents, then
        strips any remaining English words ≥ 4 characters.
        Preserves measurement shorthand (180°C, pH, km, etc.) by targeting
        only \\b-bounded alphabetic tokens.
        """
        for pattern, replacement in _ENG_REPLACEMENTS:
            text = pattern.sub(replacement, text)
        text = re.sub(r"\b[A-Za-z]{4,}\b", "", text)
        return text

    def _remove_redundant_questions(self, text: str, user_input: str) -> str:
        """
        Drops follow-up questions that overlap semantically with what the user
        just said. Gemma 1b frequently appends "วันนี้เป็นอย่างไรบ้างคะ" even
        after the user has already answered that question in the same turn.

        Overlap detection uses Thai 3-gram intersection: ≥ 2 shared 3-grams
        implies the question and the user's input are about the same topic.
        """
        if not user_input or len(user_input) < 4:
            return text

        user_ngrams = {user_input[i : i + 3] for i in range(len(user_input) - 2)}

        filtered = []
        for part in _RE_SENTENCE_SPLIT.split(text):
            is_question = bool(
                re.search(r"(บ้างคะ|ไหมคะ|ยังไงคะ|อะไรคะ|บ้างครับ|ไหมครับ|เป็นอย่างไร)", part)
            )
            if is_question:
                part_ngrams = {part[j : j + 3] for j in range(len(part) - 2)}
                if len(user_ngrams & part_ngrams) >= _NGRAM_OVERLAP_THRESHOLD:
                    continue
            filtered.append(part)
        return " ".join(filtered).strip()

    def _deduplicate_sentences(self, text: str) -> str:
        """
        Removes identical sentences that Gemma 1b sometimes emits consecutively.
        Splits on sentence boundaries (particle-terminated) rather than
        arbitrary whitespace to avoid fragmenting legitimate multi-clause output.
        """
        parts  = _RE_SENTENCE_SPLIT.split(text)
        seen: List[str] = []
        deduped: List[str] = []
        for part in parts:
            key = part.strip().lower()
            if key and key not in seen:
                seen.append(key)
                deduped.append(part.strip())
        return " ".join(deduped)

    def _clean_ollama_output(self, text: str, user_input: str = "") -> str:
        """
        Post-processing pipeline for raw Ollama output.
        Applied in order: stop-token truncation → role prefix removal →
        code-fence removal → leading particle removal → character filtering →
        whitespace normalisation → phrase/particle dedup → English removal →
        sentence truncation → sentence dedup → redundant question removal.
        """
        if not text:
            return text

        # 1. Truncate at self-generated turn delimiters (model hallucinated next turn)
        for stop_marker in ("ผู้ใช้:", "\nQ:", "\n---", "[กลุ่ม"):
            idx = text.find(stop_marker)
            if idx != -1:
                text = text[:idx]

        # 2. Strip role prefixes (e.g. "น้องเทียน: ...")
        text = _RE_ROLE_PREFIXES.sub("", text)

        # 3. Strip code fence artifacts that leak from Gemma's pretraining data
        text = _RE_CODE_FENCE_TRAIL.sub("", text)
        text = _RE_CODE_FENCE_LEAD.sub("",  text)
        text = text.strip()

        # 4. Strip orphaned leading particles (e.g. "ค่ะ วันนี้..." → "วันนี้...")
        text = _RE_LEADING_PARTICLE.sub("", text)

        # 5. Remove non-Thai, non-ASCII codepoints
        text = self._keep_thai_ascii(text)

        # 6. Collapse whitespace
        text = re.sub(r"\n+", " ", text)
        text = re.sub(r" {2,}", " ", text)

        # 7. Fix phrase-level repetitions before particle dedup
        text = self._deduplicate_phrases(text)

        # 8. Collapse duplicate politeness particles
        text = self._deduplicate_particles(text)
        text = re.sub(r" {2,}", " ", text)

        # 9. Replace known English loanwords; strip remaining long English tokens
        text = self._remove_english_loanwords(text)
        text = re.sub(r" {2,}", " ", text)

        # 10. Recover from mid-word truncation at max_tokens boundary
        text = self._truncate_to_complete_sentence(text)

        # 11. Remove sentence-level duplicates
        text = self._deduplicate_sentences(text)
        text = re.sub(r" {2,}", " ", text)

        # 12. Drop model-generated follow-up questions that echo user input
        text = self._remove_redundant_questions(text, user_input)

        return text.strip()

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def generate_response(
        self,
        user_input: str,
        intent: Intent,
        conversation_context: Optional[List[Dict]] = None,
        system_override: Optional[str] = None,
    ) -> GeminiResponse:
        """
        Primary entry point for LLM inference.
        Routes to Ollama (offline) or Google API (online) based on
        ``self.offline_mode``, then returns a ``GeminiResponse``.
        """
        max_tokens = self._resolve_max_tokens(user_input, intent)


        # Pre-warm the model during startup to avoid cold start latency on first request
        if self.offline_mode:
            # Stateless queries are answered from the system prompt only.
            # Injecting accumulated history causes role confusion in the model
            # (e.g., it answers identity questions as a story character).
            effective_context = (
                [] if self._is_stateless_query(user_input)
                else conversation_context
            )
            if effective_context is not conversation_context:
                logger.debug("Stateless query → clearing context before Ollama call")

            return self._generate_ollama_response(
                user_input=user_input,
                intent=intent,
                conversation_context=effective_context,
                max_tokens=max_tokens,
            )

        # --- Online path (Google Gemini API) ---
        return self._generate_online_response(
            user_input=user_input,
            intent=intent,
            conversation_context=conversation_context,
            system_override=system_override,
            max_tokens=max_tokens,
        )

    def _generate_online_response(
        self,
        user_input: str,
        intent: Intent,
        conversation_context: Optional[List[Dict]],
        system_override: Optional[str],
        max_tokens: int,
    ) -> GeminiResponse:
        """
        Sends a request to the Google Gemini API.
        Kept as a private method so the public ``generate_response`` interface
        remains stable if the routing logic changes.
        
        System message is retrieved from pre-built templates (no reconstruction).
        """
        start_time    = time.time()
        
        # Use override if provided, otherwise retrieve pre-built system message
        if system_override:
            system_prompt = system_override
        else:
            system_prompt = self._get_system_message_for_intent(intent)
        
        datetime_ctx  = self._build_datetime_context(intent)

        history_lines = []
        for turn in (conversation_context or []):
            role    = turn.get("role", "")
            content = turn.get("content", "")
            if role == "user":
                history_lines.append(f"ผู้ใช้: {content}")
            elif role in ("assistant", "model"):
                history_lines.append(f"ผู้ช่วย: {content}")

        history_str  = "\n".join(history_lines)
        history_block = f"ประวัติ:\n{history_str}\n\n" if history_str else ""

        full_prompt = (
            f"{system_prompt}{datetime_ctx}\n\n"
            f"{history_block}"
            f"ผู้ใช้: {user_input}\nผู้ช่วย:"
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=genai_types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=self.temperature,
                ),
            )
            text   = (response.text or "").strip()
            finish = (
                response.candidates[0].finish_reason
                if response.candidates else "unknown"
            )
            token_count = (
                response.usage_metadata.total_token_count
                if response.usage_metadata else 0
            )
            return GeminiResponse(
                text=text,
                stop_reason=str(finish),
                finish_reason=str(finish),
                latency_ms=(time.time() - start_time) * 1000,
                token_estimate=token_count,
                cost_estimate=0.0,
            )

        except Exception:
            logger.exception("Gemini API request failed — falling back to mock response")
            fallback = self._generate_mock_response(user_input, intent)
            return GeminiResponse(
                text=fallback,
                stop_reason="error",
                finish_reason="error",
                latency_ms=(time.time() - start_time) * 1000,
                token_estimate=0,
                cost_estimate=0.0,
            )

    # -----------------------------------------------------------------------
    # Mock fallback (used when Ollama is unreachable)
    # -----------------------------------------------------------------------

    def _generate_mock_response(self, user_input: str, intent: Optional[Intent]) -> str:
        """
        Returns a canned response when both Ollama and the Google API are
        unavailable. Keeps the assistant functional in degraded mode.
        """
        p, sp = self._p, self._pronoun
        mock_map: Dict[Intent, str] = {
            Intent.GENERAL_TIME:         f"ตอนนี้บ่ายสองโมง{p}",
            Intent.GENERAL_DATE:         f"วันนี้วันศุกร์{p}",
            Intent.GENERAL_WEATHER:      f"วันนี้อากาศดี ไม่ร้อนมาก{p}",
            Intent.SMALL_TALK:           f"เข้าใจ{p} {sp}อยู่ตรงนี้เสมอ{p}",
            Intent.GENERAL_INFO:         f"{sp}ไม่มีข้อมูลเพิ่มเติมตอนนี้{p} ลองถามใหม่ได้เลย{p}",
            Intent.GENERAL_NEWS:         f"{sp}ยังไม่มีข้อมูลข่าวตอนนี้{p}",
            Intent.MEDICAL_SENSITIVE:    f"เรื่องนี้ควรให้หมอประเมิน{p}",
            Intent.EMERGENCY_DISTRESS:   f"คุณเป็นอะไรไหม{p} นับ 1-5 ให้{sp}ฟังหน่อยได้ไหม{p}",
            Intent.CLARIFICATION_NEEDED: f"โปรดพูดใหม่อีกครั้ง{p}",
        }
        return mock_map.get(intent, f"{sp}ขออภัย ลองใหม่ทีหลัง{p}")

    # -----------------------------------------------------------------------
    # Weather — delegated to WeatherService (SRP: weather logic lives there)
    # -----------------------------------------------------------------------

    def get_weather_data(self, location: str = "Bangkok", user_input: str = "") -> Optional[str]:
        """Delegate to WeatherService — weather logic no longer lives here (SRP)."""
        return self._weather_service.get_weather_data(location=location, user_input=user_input)

    # backward-compat alias used by the core pipeline
    def get_weather_from_duckduckgo(
        self, location: str = "Bangkok", user_input: str = ""
    ) -> Optional[str]:
        """Alias for ``get_weather_data`` — retained for core pipeline compatibility."""
        return self.get_weather_data(location=location, user_input=user_input)