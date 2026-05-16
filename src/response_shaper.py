"""
Response Shaper — TCS Companion Assistant (Project ElderVoice)

Post-processes raw LLM output to meet ElderVoice quality requirements:
    - Brevity          : ≤ MAX_RESPONSE_WORDS Thai words (configurable per intent)
    - Politeness       : correct ครับ/ค่ะ suffix for the configured voice gender
    - Sentence length  : ≤ 3 sentences (skipped for stories, news, emotional contexts)
    - Cleanliness      : strip LLM role prefixes, markdown, URLs, dangling polite particles
    - Tone             : no preaching verbs; emergency/medical responses are never rewritten
"""

import re
from datetime import datetime
from typing import List, Optional, Tuple

from config import Intent, ResponseShapeConfig


# ---------------------------------------------------------------------------
# Module-level compiled constants
# ---------------------------------------------------------------------------

# Thai sentence-ending particles used for split points and deduplication
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:(?<=นะครับ)|(?<=นะคะ)|(?<=ค่ะ)|(?<=ครับ)|(?<=จ้า)|(?<=[.!?]))\s+"
)

_POLITE_ENDINGS = ("ค่ะ", "ครับ", "จ้า", "นะคะ", "นะครับ")

# Intents whose responses must not be truncated (full data required for correctness)
_NO_TRUNCATE_INTENTS = frozenset({
    Intent.GENERAL_TIME,
    Intent.GENERAL_DATE,
    Intent.GENERAL_WEATHER,
    Intent.REMINDER_QUERY,
    Intent.GENERAL_INFO,
})

# Intents that must not have their sentence count capped
_NO_SENTENCE_LIMIT_INTENTS = frozenset({
    Intent.GENERAL_TIME,
    Intent.GENERAL_DATE,
    Intent.REMINDER_QUERY,
    Intent.GENERAL_NEWS,
    Intent.GENERAL_INFO,
})

# Intents that must never be rewritten by tone normalisation (safety-critical)
_SKIP_TONE_REWRITE_INTENTS = frozenset({
    Intent.EMERGENCY_DISTRESS,
    Intent.MEDICAL_SENSITIVE,
})

_EMOTIONAL_KEYWORDS = frozenset({
    "เหงา", "เศร้า", "กลัว", "เครียด", "กังวล", "คิดถึง",
    "ไม่สบายใจ", "หงุดหงิด", "โกรธ", "ดีใจ", "ทุกข์",
})

_STORY_REQUEST_KEYWORDS = frozenset({
    "เล่าเรื่อง", "บอกเรื่อง", "เรื่องตลก", "นิทาน",
    "เล่าให้ฟัง", "บอกให้ฟัง", "เรื่อง",
})
_STORY_STRUCTURE_MARKERS = frozenset({
    "เมื่อ", "แล้ว", "ที่ว่า", "เพราะว่า", "ทีแรก", "จากนั้น",
})

# LLM role prefixes that must be stripped before shaping
_ROLE_PREFIX_PATTERNS = [
    re.compile(r"^\[ASSISTANT\]\s*", re.IGNORECASE),
    re.compile(r"^Assistant\s*:\s*", re.IGNORECASE),
    re.compile(r"^น้องเทียน\s*:\s*"),
    re.compile(r"^ผู้ช่วย\s*:\s*"),
    re.compile(r"^AI\s*:\s*", re.IGNORECASE),
]

# Redundant greeting patterns (suppressed after the first turn)
_GREETING_PREFIX_PATTERNS = [
    re.compile(r"^สวัสดีค่ะ\s+"),
    re.compile(r"^สวัสดีครับ\s+"),
    re.compile(r"^สวัสดี\s+"),
]

# Preaching substitutions — must not apply to emergency/medical responses
_PREACHING_PATTERNS = [
    (re.compile(r"คุณต้อง\s", re.IGNORECASE), "ลองพยายาม "),
    (re.compile(r"คุณควร\s", re.IGNORECASE), "ลองทำ "),
    (re.compile(r"คุณจะต้อง\s", re.IGNORECASE), "ลองทำ "),
    (re.compile(r"โปรด.*ทันที", re.IGNORECASE), "เมื่อสะดวก"),
]

# Technical jargon → plain Thai substitutions
_JARGON_PATTERNS = [
    (re.compile(r"API|algorithm|parameter|neural", re.IGNORECASE), "วิธี"),
    (re.compile(r"database|cache", re.IGNORECASE), "ข้อมูล"),
    (re.compile(r"latency|bandwidth", re.IGNORECASE), "ความเร็ว"),
    (re.compile(r"vulnerability|exploit", re.IGNORECASE), "ปัญหา"),
]

# Pronoun/polite-suffix tables — male persona corrects female defaults from Gemma
_MALE_PRONOUN_REPLACEMENTS = [
    # Longer compounds first to avoid partial replacement (longest-match rule)
    ("หนูสบายดีค่ะ", "ผมสบายดีครับ"),
    ("หนูเข้าใจเลยค่ะ", "ผมเข้าใจเลยครับ"),
    ("หนูเข้าใจค่ะ", "ผมเข้าใจค่ะ"),
    ("หนูช่วยค่ะ", "ผมช่วยครับ"),
    ("หนูพูดค่ะ", "ผมพูดครับ"),
    ("หนูไปค่ะ", "ผมไปครับ"),
    ("หนูก็ค่ะ", "ผมก็ครับ"),
    ("หนูนะคะ", "ผมนะครับ"),
    ("หนูค่ะ", "ผมครับ"),
    ("หนูเชื่อว่า", "ผมเชื่อว่า"),
    ("หนูว่า", "ผมว่า"),
    ("หนูเอง", "ผมเอง"),
    ("หนูนะ", "ผมนะ"),
    ("หนูสามารถ", "ผมสามารถ"),
    ("หนูเข้าใจ", "ผมเข้าใจ"),
    ("หนูได้", "ผมได้"),
    ("หนูเป็น", "ผมเป็น"),
    ("หนูอยู่", "ผมอยู่"),
    ("หนูจะ", "ผมจะ"),
    ("หนูแล้ว", "ผมแล้ว"),
    ("หนูแต่", "ผมแต่"),
    ("หนูหลาย", "ผมหลาย"),
    ("หนูยัง", "ผมยัง"),
    ("หนูมา", "ผมมา"),
    ("หนูให้", "ผมให้"),
    ("หนู", "ผม"),  # catch-all — must be last
]

_FEMALE_PRONOUN_REPLACEMENTS = [
    ("ผมสบายดีครับ", "หนูสบายดีค่ะ"),
    ("ผมเข้าใจเลยครับ", "หนูเข้าใจเลยค่ะ"),
    ("ผมเข้าใจครับ", "หนูเข้าใจค่ะ"),
    ("ผมช่วยครับ", "หนูช่วยค่ะ"),
    ("ผมพูดครับ", "หนูพูดค่ะ"),
    ("ผมไปครับ", "หนูไปค่ะ"),
    ("ผมก็ครับ", "หนูก็ค่ะ"),
    ("ผมนะครับ", "หนูนะคะ"),
    ("ผมครับ", "หนูค่ะ"),
    ("ผมเชื่อว่า", "หนูเชื่อว่า"),
    ("ผมว่า", "หนูว่า"),
    ("ผมเอง", "หนูเอง"),
    ("ผมนะ", "หนูนะ"),
    ("ผมสามารถ", "หนูสามารถ"),
    ("ผมเข้าใจ", "หนูเข้าใจ"),
    ("ผมได้", "หนูได้"),
    ("ผมเป็น", "หนูเป็น"),
    ("ผมอยู่", "หนูอยู่"),
    ("ผมจะ", "หนูจะ"),
    ("ผมแล้ว", "หนูแล้ว"),
    ("ผมแต่", "หนูแต่"),
    ("ผมหลาย", "หนูหลาย"),
    ("ผมยัง", "หนูยัง"),
    ("ผมมา", "หนูมา"),
    ("ผมให้", "หนูให้"),
    ("ผม", "หนู"),  # catch-all — must be last
]

# Lookahead that matches polite-particle word boundaries (space, end, punctuation)
_PARTICLE_BOUNDARY = r"(?=\s|$|[.!?,(\[])"

# Dangling particle at sentence start (Ollama artifact: "ครับคุณสบายดี")
_DANGLING_LEAD_PARTICLE_RE = re.compile(r"^(นะครับ|นะคะ|ครับ|ค่ะ)\s*(?=[ก-๙])")

# Word-count tokeniser (split on whitespace and Thai currency/bracket chars)
_WORD_SPLIT_RE = re.compile(r"[\s\u0E3F\u0E5B]+")


# ---------------------------------------------------------------------------
# ResponseShaper
# ---------------------------------------------------------------------------

class ResponseShaper:
    """
    Post-processor that transforms raw LLM output into voice-ready Thai text
    suitable for elderly users.

    Processing order in ``shape_response``:
        1. Clean          — strip artifacts (role prefix, markdown, URLs, lead particles)
        2. Greeting       — remove redundant "สวัสดี" on non-first turns
        3. Story / Emotion detection — controls truncation and sentence limits
        4. Truncate       — cap word count by intent/context type
        5. Tone           — soften preaching verbs (skipped for emergency/medical)
        6. Short sentences — cap at 3 sentences (skipped for stories/news/emotional)
        7. Jargon         — replace technical English with plain Thai
        8. Politeness     — normalise pronoun + ครับ/ค่ะ for the configured gender;
                            deduplicate stacked particles
        9. Metadata       — word/sentence/compliance counts for logging
    """

    def __init__(self, voice_gender: str = "female") -> None:
        """
        Args:
            voice_gender: ``"female"`` or ``"male"``. Controls pronoun (หนู/ผม)
                          and polite suffix (ค่ะ/ครับ) throughout all shaping steps.
        """
        self.voice_gender = voice_gender
        self.politeness_marker = ResponseShapeConfig.POLITE_MARKERS[voice_gender]
        self._greeting = "สวัสดีค่ะ" if voice_gender == "female" else "สวัสดีครับ"

    # ── Public API ─────────────────────────────────────────────────────────

    def shape_response(
        self,
        raw_response: str,
        intent: Intent,
        context: Optional[dict] = None,
    ) -> Tuple[str, dict]:
        """
        Apply the full shaping pipeline to a raw LLM response.

        Args:
            raw_response: Unprocessed text from the LLM or a canned response.
            intent:       Classified user intent — drives truncation and tone rules.
            context:      Optional dict with keys ``is_first_turn`` (bool) and
                          ``user_input`` (str) used for greeting suppression and
                          story/emotional detection.

        Returns:
            ``(shaped_response, metadata)`` where metadata contains compliance flags.
        """
        shaped = self._clean_response(raw_response)

        is_first_turn = bool(context and context.get("is_first_turn"))
        if not is_first_turn:
            shaped = self._remove_redundant_greeting(shaped)

        is_story = self._is_story_response(raw_response, context)
        is_emotional = (intent == Intent.SMALL_TALK) and self._is_emotional_context(context)

        shaped = self._truncate_to_brevity(shaped, intent=intent, is_story=is_story, is_emotional=is_emotional)
        shaped = self._apply_thai_tone(shaped, intent=intent)

        if intent not in _NO_SENTENCE_LIMIT_INTENTS and not is_story and not is_emotional:
            shaped = self._enforce_short_sentences(shaped)

        shaped = self._remove_jargon(shaped)
        shaped = self._apply_politeness(shaped)

        return shaped, self._calculate_metadata(shaped)

    def split_for_tts(self, response: str, max_chars_per_chunk: int = 150) -> List[str]:
        """
        Split a shaped response into TTS-safe chunks at Thai sentence boundaries.

        Thai TTS engines typically degrade quality above ~150 characters; chunking
        at particle boundaries avoids cut-off mid-phrase artefacts.

        Args:
            response:             Fully shaped response text.
            max_chars_per_chunk:  Character ceiling per chunk (default 150).

        Returns:
            List of non-empty text chunks in original order.
        """
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(response) if s.strip()]
        if not sentences:
            return [response]

        chunks: List[str] = []
        current = ""

        for sentence in sentences:
            if len(sentence) > max_chars_per_chunk:
                # Sentence alone exceeds the limit — flush current and emit as-is
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.append(sentence)
            elif len(current) + len(sentence) + 1 > max_chars_per_chunk:
                chunks.append(current.strip())
                current = sentence
            else:
                current = f"{current} {sentence}".strip() if current else sentence

        if current:
            chunks.append(current.strip())

        return chunks or [response]

    def get_time_greeting(self) -> str:
        """Return a time-appropriate Thai greeting for the current hour."""
        hour = datetime.now().hour
        if 5 <= hour < 12:
            period = "ยังเช้านี้"
        elif 12 <= hour < 17:
            period = "ยังบ่าย"
        else:
            period = "ยังเย็นแล้ว"
        return f"{self._greeting} {period} {self.politeness_marker}"

    def get_warmth_enhancer(self, base_response: str) -> str:
        """
        Apply lightweight warmth patterns to a response without increasing length.

        Only substitutes when the target particle is absent, preventing stacked
        duplicates (e.g. "ทำได้ค่ะ" → unchanged; "ทำได้" → "ทำได้ค่ะ").
        """
        p = self.politeness_marker
        patterns = [
            (re.compile(r"ได้(?!" + re.escape(p) + r")"), "ได้" + p),
            (re.compile(r"จะ(?!\s)"), "จะ "),
            (re.compile(r"สงสัย(?!" + re.escape(p) + r")"), "สงสัยนะ"),
        ]
        result = base_response
        for pattern, replacement in patterns:
            result = pattern.sub(replacement, result)
        return result

    # ── Shaping steps (private) ────────────────────────────────────────────

    def _clean_response(self, response: str) -> str:
        """
        Strip LLM artifacts before any other shaping:
        - Role-prefix lines (Gemma offline outputs "น้องเทียน: ...")
        - Markdown bold/italic/code/header characters
        - Inline URLs
        - Excess whitespace and newlines
        - Dangling leading polite particle ("ครับคุณสบายดี" → "คุณสบายดี")
        """
        cleaned = response
        for pattern in _ROLE_PREFIX_PATTERNS:
            cleaned = pattern.sub("", cleaned, count=1)

        cleaned = re.sub(r"[*_`#]", "", cleaned)
        cleaned = re.sub(r"\n+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = re.sub(r"http\S+|www\S+", "", cleaned)
        cleaned = _DANGLING_LEAD_PARTICLE_RE.sub("", cleaned)

        return cleaned.strip()

    def _remove_redundant_greeting(self, response: str) -> str:
        """
        Drop a leading "สวัสดีค่ะ/ครับ" on turns after the first.

        The greeting is appropriate only once per session; repeating it on every
        response sounds robotic to elderly users who rely on voice output.
        """
        result = response
        for pattern in _GREETING_PREFIX_PATTERNS:
            result = pattern.sub("", result, count=1)
        return result.strip()

    def _truncate_to_brevity(
        self,
        response: str,
        intent: Intent,
        is_story: bool,
        is_emotional: bool,
    ) -> str:
        """
        Cap the response at the appropriate word limit for the given context.

        Word limits by priority:
            1. No truncation   — intents in ``_NO_TRUNCATE_INTENTS``, stories, emotional SMALL_TALK
            2. News limit      — GENERAL_NEWS uses NEWS_MAX_WORDS to bound summaries
            3. Story limit     — MAX_STORY_WORDS (handled by priority 1 already; kept for stories
                                 that reach this branch via is_story=True)
            4. Default limit   — MAX_RESPONSE_WORDS for all other intents

        When truncation occurs and the cut point lacks a polite ending, the
        politeness marker is appended before "..." so that ``_apply_politeness``
        later detects a valid ending.
        """
        if intent in _NO_TRUNCATE_INTENTS or is_story or is_emotional:
            return response

        words = [w for w in _WORD_SPLIT_RE.split(response.strip()) if w]

        if intent == Intent.GENERAL_NEWS:
            max_words = ResponseShapeConfig.NEWS_MAX_WORDS
        else:
            max_words = ResponseShapeConfig.MAX_RESPONSE_WORDS

        if len(words) <= max_words:
            return response

        truncated = " ".join(words[:max_words]).rstrip()
        has_ending = any(truncated.endswith(e) for e in _POLITE_ENDINGS)
        suffix = "..." if has_ending else f"{self.politeness_marker}..."
        return truncated + suffix

    def _is_story_response(self, raw_response: str, context: Optional[dict]) -> bool:
        """
        Return True when the response is a story or narrative.

        Detection is intentionally permissive: either a story-request keyword in
        the user turn OR structural markers in the response body are sufficient.
        Over-detecting is safer than truncating a mid-sentence fable.
        """
        if not raw_response:
            return False
        user_input = (context.get("user_input", "") if context else "").lower()
        if any(kw in user_input for kw in _STORY_REQUEST_KEYWORDS):
            return True
        return any(marker in raw_response for marker in _STORY_STRUCTURE_MARKERS)

    def _is_emotional_context(self, context: Optional[dict]) -> bool:
        """Return True when the user's input contains an emotional keyword."""
        if not context:
            return False
        user_input = context.get("user_input", "")
        return any(kw in user_input for kw in _EMOTIONAL_KEYWORDS)

    def _apply_thai_tone(self, response: str, intent: Intent) -> str:
        """
        Soften directive/preaching language to an eldercare-appropriate tone.

        Emergency and medical responses are never rewritten: "โปรดติดต่อโรงพยาบาล
        ทันที" → "เมื่อสะดวก" would be dangerous in a real crisis scenario.
        """
        if intent in _SKIP_TONE_REWRITE_INTENTS:
            return response

        result = response
        for pattern, replacement in _PREACHING_PATTERNS:
            result = pattern.sub(replacement, result)
        return result

    def _enforce_short_sentences(self, response: str) -> str:
        """
        Keep at most the first 3 Thai sentences.

        Split at polite-particle word boundaries (lookbehind on full particles,
        not individual characters) to avoid cutting mid-word — the original
        character-class regex split "ค่ะ" into three separate split points.
        """
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(response) if s.strip()]
        return " ".join(sentences[:3])

    def _remove_jargon(self, response: str) -> str:
        """Replace English technical terms with plain Thai equivalents."""
        result = response
        for pattern, replacement in _JARGON_PATTERNS:
            result = pattern.sub(replacement, result)
        return result

    def _apply_politeness(self, response: str) -> str:
        """
        Normalise all pronoun and polite-suffix markers to the configured gender.

        Steps:
            1. Pronoun substitution (longest compound first to prevent partial match)
            2. Suffix regex substitution (นะคะ → นะครับ etc.) at word boundaries
            3. Duplicate-particle deduplication (ค่ะค่ะ, ครับ ครับ, นะครับครับ, etc.)
            4. Strip dangling "คุณ" after a polite particle ("ครับคุณ" → "ครับ")
        """
        cleaned = response

        if self.voice_gender == "male":
            for old, new in _MALE_PRONOUN_REPLACEMENTS:
                cleaned = cleaned.replace(old, new)
            cleaned = re.sub(r"นะคะ" + _PARTICLE_BOUNDARY, "นะครับ", cleaned)
            cleaned = re.sub(r"ค่ะ" + _PARTICLE_BOUNDARY, "ครับ", cleaned)
            cleaned = re.sub(r"คะ" + _PARTICLE_BOUNDARY, "ครับ", cleaned)
            cleaned = re.sub(r"จ้ะ" + _PARTICLE_BOUNDARY, "จ้า", cleaned)
        else:
            for old, new in _FEMALE_PRONOUN_REPLACEMENTS:
                cleaned = cleaned.replace(old, new)
            cleaned = re.sub(r"นะครับ" + _PARTICLE_BOUNDARY, "นะคะ", cleaned)
            cleaned = re.sub(r"ครับ" + _PARTICLE_BOUNDARY, "ค่ะ", cleaned)
            cleaned = re.sub(r"จ้า" + _PARTICLE_BOUNDARY, "จ้ะ", cleaned)

        cleaned = self._deduplicate_particles(cleaned)
        return cleaned

    @staticmethod
    def _deduplicate_particles(text: str) -> str:
        """
        Remove stacked polite particles produced by pronoun substitution or
        concatenation of two shaping passes.

        Covers four duplication patterns per particle:
            1. Adjacent  : "ครับครับ"
            2. Spaced    : "ครับ ครับ"
            3. Compound  : "นะครับครับ"
            4. Punctuated: "ครับ? ครับ"
        Also removes a trailing "คุณ" after a particle ("ครับคุณ" → "ครับ").
        """
        t = text
        # Adjacent
        t = re.sub(r"ค่ะค่ะ+", "ค่ะ", t)
        t = re.sub(r"ครับครับ+", "ครับ", t)
        t = re.sub(r"นะคะนะคะ+", "นะคะ", t)
        t = re.sub(r"นะครับนะครับ+", "นะครับ", t)
        # Spaced
        t = re.sub(r"(ค่ะ)\s+\1", r"\1", t)
        t = re.sub(r"(ครับ)\s+\1", r"\1", t)
        t = re.sub(r"(นะคะ)\s+(ค่ะ)", r"\1", t)
        t = re.sub(r"(นะครับ)\s+(ครับ)", r"\1", t)
        # Compound
        t = re.sub(r"นะคะค่ะ+", "นะคะ", t)
        t = re.sub(r"นะครับครับ+", "นะครับ", t)
        # Punctuated
        t = re.sub(r"(ครับ)([?!.])\s+ครับ", r"\1\2", t)
        t = re.sub(r"(ค่ะ)([?!.])\s+ค่ะ", r"\1\2", t)
        t = re.sub(r"(นะครับ)([?!.])\s+ครับ", r"\1\2", t)
        t = re.sub(r"(นะคะ)([?!.])\s+ค่ะ", r"\1\2", t)
        # Trailing "คุณ" after particle ("ครับคุณ" / "ครับคุณครับ")
        t = re.sub(r"((?:นะ)?ครับ)\s*คุณ(?:\s*ครับ)?(?=\s|$)", r"\1", t)
        t = re.sub(r"((?:นะ)?ค่ะ)\s*คุณ(?:\s*ค่ะ)?(?=\s|$)", r"\1", t)
        return t

    # ── Metadata ───────────────────────────────────────────────────────────

    def _calculate_metadata(self, response: str) -> dict:
        """
        Return shaping compliance metrics for downstream logging.

        ``all_compliant`` is True only when every individual check passes,
        allowing callers to trigger alerts without inspecting each flag.
        """
        words = [w for w in _WORD_SPLIT_RE.split(response.strip()) if w]
        word_count = len(words)

        # Count sentence endings as a proxy for sentence count
        sentence_endings = len(re.findall(r"(?:ค่ะ|ครับ|จ้า|นะคะ|นะครับ)(?:\s|$)", response))
        sentence_count = max(1, sentence_endings)

        is_brief = word_count <= ResponseShapeConfig.MAX_RESPONSE_WORDS
        has_politeness = response.endswith(_POLITE_ENDINGS)
        is_short_sentences = sentence_count <= 3

        return {
            "word_count": word_count,
            "max_words": ResponseShapeConfig.MAX_RESPONSE_WORDS,
            "sentence_count": sentence_count,
            "char_count": len(response),
            "is_brief": is_brief,
            "has_politeness_marker": has_politeness,
            "is_short_sentences": is_short_sentences,
            "all_compliant": is_brief and has_politeness and is_short_sentences,
        }