"""
Intent Classification Module for TCS Companion Assistant
Classifies Thai elderly speech input into predefined intent categories.

Classification pipeline (priority order):
  1. True distress phrases  → EMERGENCY_DISTRESS (0.95)
  2. Medical sensitivity    → MEDICAL_SENSITIVE  (0.90)
  3. Emergency symptoms     → EMERGENCY_DISTRESS (0.85)
  4. Regex pattern matching → matched intent     (0.85)
  5. Keyword matching       → matched intent     (0.70)
  6. Default fallback       → GENERAL_INFO       (0.60)
"""

import re
from typing import Dict, List, Tuple

from config import Intent, SafetyConfig


# ---------------------------------------------------------------------------
# Module-level compiled constants
#
# All regex patterns and keyword sets are defined here and compiled once at
# import time. Placing them at module scope (rather than inside __init__ or
# method bodies) means they are shared across all IntentClassifier instances
# and never reconstructed per request.
# ---------------------------------------------------------------------------

# Emergency: unambiguous calls for help — highest priority gate
_TRUE_DISTRESS_PHRASES: List[str] = [
    "ช่วยด้วย",
    "ล้มแล้ว",
    "ไม่ไหวแล้ว",
]

# Emergency: acute medical symptoms requiring immediate escalation
_EMERGENCY_SYMPTOMS: List[str] = [
    "ปวดหน้าอก",
    "เจ็บหน้าอก",
    "หายใจลำบาก",
    "หายใจไม่ออก",
    "หายใจไม่ค่อยออก",
    "เจ็บมาก",
    "ล้มแล้ว",       # Belt-and-suspenders: also caught by _TRUE_DISTRESS_PHRASES
    "หัวใจวาย",
    "เป็นลม",
    "ชักเกร็ง",
]

# Medical: symptom/drug/body patterns — broader than keyword lists.
# Regex strategy deliberately avoids \b because Thai chars are treated as
# non-word characters by Python's re engine, making \b unreliable.
_SYMPTOM_PATTERNS: List[re.Pattern] = [
    re.compile(r, re.IGNORECASE) for r in [
        r"ปวด(เข่า|หลัง|ท้อง|ศีรษะ|หัว|ฟัน|หู|ตา|คอ|ไหล่|แขน|ขา|อก|หน้าอก|กล้ามเนื้อ)",
        r"(เข่า|ข้อ|กระดูก|ข้อมือ|ข้อเท้า).*(ปวด|อักเสบ|บวม|แข็ง)",
        r"ยา(ความดัน|เบาหวาน|หัวใจ|ไต|ข้อ|ต้ม|สมุนไพร|แก้|ลด|เพิ่ม)",
        r"(กิน|หยุด|ลด|เพิ่ม|เปลี่ยน|ลืม).{0,8}ยา",
        r"ตา(ฝ้า|มัว|พร่า|แดง|บวม|แห้ง|ฝ้าฟาง|มองไม่ชัด)",
        r"มองไม่(ชัด|เห็น)",
        r"(ได้ยิน|หู).*(ไม่ดี|ตึง|อื้อ|หนวก)",
        r"(นอน|หลับ)ไม่(หลับ|ได้|ค่อยหลับ)",
        r"(เวียน|มึน)(หัว|ศีรษะ)",
        r"(หน้า|ตัว).*(มืด|ดำ|ชา)",
        r"(แขน|ขา|มือ|เท้า).*ชา",
        r"หัวใจ.*(เต้น|แรง|เร็ว|ผิดปกติ|วาย)",
        r"เบาหวาน|ความดัน(สูง|ต่ำ)|ไขมัน|ไต|มะเร็ง|หัวใจ",
        r"(ผ่าตัด|ฉีดวัคซีน|เคมีบำบัด|รังสี)",
        r"สูตร.{0,10}(ยา|สมุนไพร|แก้โรค)",
        r"(สมุนไพร|ต้มยา).{0,15}(แก้|รักษา|ลด|ช่วย)",
    ]
]

# Medical keywords that require exact Thai-boundary matching (see
# _thai_keyword_match) to avoid false positives — e.g. "ยา" inside "สนุกยามเย็น".
_MEDICAL_EXACT_KEYWORDS: List[str] = ["ยา", "หมอ"]

# Past-time markers that should prevent a time-related query from being
# classified as GENERAL_TIME. Future-time patterns ("อีก X ชั่วโมง จะกี่โมง")
# are intentionally excluded so the core pipeline can calculate them directly.
_NEGATIVE_TIME_PATTERNS: List[re.Pattern] = [
    re.compile(r, re.IGNORECASE) for r in [
        r"หรือยัง",
        r"รึยัง",
        r"หรือไง",
        r"\d+\s*(ชั่วโมง|นาที)\s*(ก่อน|ที่แล้ว)",   # e.g. "2 ชั่วโมงที่แล้ว"
    ]
]

# Intents routed to Route 1 (deterministic, no LLM) — these are never
# candidates for ask-back regardless of confidence.
_ROUTE_1_INTENTS = frozenset([
    Intent.GENERAL_TIME,
    Intent.GENERAL_DATE,
    Intent.REMINDER_QUERY,
])

# Intents routed to Route 2 (LLM) — asking back is always counterproductive;
# the model handles ambiguity better than a re-prompt loop.
_ROUTE_2_INTENTS = frozenset([
    Intent.GENERAL_INFO,
    Intent.GENERAL_NEWS,
    Intent.GENERAL_WEATHER,
    Intent.SMALL_TALK,
    Intent.REMINDER_SET,
    Intent.UNKNOWN,
])

# Safety-gated intents — handler owns the response strategy, not the classifier.
_SAFETY_INTENTS = frozenset([
    Intent.EMERGENCY_DISTRESS,
    Intent.MEDICAL_SENSITIVE,
])

_ROUTE_MAP: Dict[Intent, str] = {
    Intent.GENERAL_TIME:         "route_1_fast",
    Intent.GENERAL_DATE:         "route_1_fast",
    Intent.REMINDER_QUERY:       "route_1_fast",
    Intent.GENERAL_WEATHER:      "route_2_standard",
    Intent.GENERAL_INFO:         "route_2_standard",
    Intent.SMALL_TALK:           "route_2_standard",
    Intent.GENERAL_NEWS:         "route_2_standard",
    Intent.REMINDER_SET:         "route_2_standard",
    Intent.UNKNOWN:              "route_2_standard",
    Intent.MEDICAL_SENSITIVE:    "route_3_safety_gated",
    Intent.EMERGENCY_DISTRESS:   "route_3_safety_gated",
    Intent.CLARIFICATION_NEEDED: "route_4_deterministic",
}

# Intent patterns: compiled once, reused every classify() call.
# MEDICAL_SENSITIVE and EMERGENCY_DISTRESS are handled by dedicated methods
# above, so their pattern lists are intentionally empty here.
_INTENT_PATTERNS: Dict[Intent, List[re.Pattern]] = {
    intent: [re.compile(r, re.IGNORECASE) for r in raw_patterns]
    for intent, raw_patterns in {
        Intent.GENERAL_TIME: [
            r"กี่โมง",
            r"จักโมง",             # Colloquial Northern/Northeastern Thai
            r"^เวลา",
            r"ตอนนี้.*โมง",
            r"โมงแล้ว",
            r"เวลาเท่าไ(หร่|ร)",
            r"now.?time",
        ],
        Intent.GENERAL_DATE: [
            r"วันไหน",
            r"วันนี้\s*ว่า",
            r"วันนี้\s*กี่",
            r"วันนี้\s*\?",
            r"วันนี้\s*วันที่",
            r"วันนี้\s*(คือ\s*)?วัน(อะไร|ไหน|อะไรนะ)",
            r"วันนี้\s*เป็น\s*วัน(อะไร|ไหน)",
            r"วันที่เท่าไ(หร่|ร)",
            r"what.?date",
            r"what.?day",
        ],
        Intent.GENERAL_WEATHER: [
            r"อากาศ",
            r"ฝน.*ตกไหม|ฝน.*มั้ย|จะมีฝน|ฝนจะ|ฝนตก.*วัน",
            r"พรุ่งนี้.*ฝน|ฝน.*พรุ่งนี้",
            r"พรุ่งนี้.*อากาศ|อากาศ.*พรุ่งนี้",
            r"อบอุ่น",
            r"weather",
            r"วันนี้.*อากาศ|อากาศ.*วันนี้",
            r"ต้องพกร่ม|เอาร่มไปไหม",
            r"แดดออกไหม|แดด.*วันนี้",
            r"หนาวไหม|ร้อนไหม",
            r"ใส่เสื้อกันหนาวไหม",
        ],
        Intent.GENERAL_NEWS: [
            r"ข่าว",
            r"ข่าวสาร",
            r"เห็นข่าว",
            r"ได้ยินข่าว",
            r"เกิดอะไร",
            r"อยากฟัง(เรื่อง|เกี่ยวกับ)(ข่าว|หวย|สุขภาพ|สวัสดิการ|อากาศ|ศาสนา|บันเทิง|สังคม|การเมือง|กีฬา|เศรษฐกิจ)",
            r"ฟังข่าว",
            r"มีข่าวอะไร",
            r"ข่าววันนี้",
            r"บ้านเมืองเป็นยังไง",
            r"บ้านเมืองเป็นไง",
        ],
        Intent.GENERAL_INFO: [
            r"คือ\s*(อะไร|ไร|อะไรนะ|ยังไง|เป็นยังไง)",
            r"หมายความว่า(อะไร|ไร)?",
            r"แปลว่า(อะไร|ไร)?",
            r"สี(อะไร|ไหน|อะไรบ้าง)",
            r"มีสี",
            r"หน้าตา.*เป็น(ยังไง|ไง)",
            r"รูปร่าง.*เป็น(ยังไง|ไง)",
            r"มีลักษณะ",
            r"ทำ.*อะไร(?!อยู่)|ทำอะไร(?!อยู่)",
            r"ใช้ทำอะไร",
            r"ใช้.*ทำ(อะไร|ยังไง)",
            r"มาจาก(ไหน|ที่ไหน)",
            r"มีที่มา",
            r"ประวัติ",
            r"ราคา",
            r"บอก|บอกให้รู้",
            r"เป็นไง",
            r"(?<!วันนี้\s)(?<!วัน)วัน\s+อะไร(?!\s*(คือ|เป็น))",
            r"บอก.*เรื่อง",
            r"เล่า.*เรื่อง",
            r"เดือน\s*\d+\s*คือ",
            r"tell.*me|explain",
            r"ควร.*กี่|กี่.*ควร",
            r"วันละ\s*กี่",
            r"กี่\s*(ชั่วโมง|แก้ว|ครั้ง|มื้อ|ขั้น|นาที)\s*(ต่อวัน|วันละ|ดี|ควร)?",
            r"ดีต่อสุขภาพ|เป็นประโยชน์",
            r"ประโยชน์.*ของ|ดีอย่างไร",
            r"กิน.*ดีไหม|กินได้ไหม",
            r"อาหาร.*(ดี|แนะนำ|ควร)",
            r"สมุนไพร",
            r"ต้นไม้.*คือ|ดอกไม้.*คือ",
            r"นก.*คือ|สัตว์.*คือ",
            r"บุญ.*คือ|ทำบุญ.*ยังไง",
            r"วัด.*อยู่ที่ไหน",
            r"ประเพณี.*คือ|พิธี.*คือ",
            r"สวด.*ยังไง|บท.*สวด",
            r"โทรศัพท์.*ยังไง|ใช้.*โทรศัพท์",
            r"กด.*ยังไง|กดตรงไหน",
            r"วิธี.*ใช้|ใช้.*วิธีไหน",
            r"อยู่ที่ไหน|อยู่ตรงไหน",
            r"ไปยังไง|เดินทาง.*ยังไง",
            r"ใกล้.*ไหม|ห่าง.*แค่ไหน",
            r"รถ.*ไป.*ไหม|มีรถ.*ไหม",
            r"เปิด.*กี่โมง|ปิด.*กี่โมง",
            r"เปิด.*วันไหน|ปิด.*วันไหน",
            r"กี่วัน.*ถึง|อีก.*กี่วัน",
            r"ลูก.*เป็นยังไง",
            r"หลาน.*ทำอะไร",
            r"ใคร.*คือ|ใคร.*เป็น",
            r"ว่าด้วยเรื่อง",
            r"อยากรู้เรื่อง",
            r"สงสัยว่า",
            r"ถามว่า",
        ],
        Intent.SMALL_TALK: [
            r"สวัสดี",
            r"hello|hi\b|how.*are",
            r"สบายดี",
            r"จ้า|จ้าลูก|นะจ้า",
            r"เป็นไง|เป็นยังไง",
            r"ว่าไง|ว่าอะไร",
            r"ทำอะไรอยู่",
            r"กินข้าวหรือยัง",
            r"นอนหลับ.*ไหม|หลับสนิท",
            r"ตื่น.*แล้วหรือ|ตื่นแล้ว",
            r"ตื่นนอน.*แล้ว",
            r"ขอบคุณ",
            r"ขอบใจ",
            r"ได้ไหม",
            r"ลาก่อน|บ๊ายบาย|แล้วเจอกัน",
            r"ราตรีสวัสดิ์|ฝันดี",
            r"อรุณสวัสดิ์",
            r"เบื่อ(จัง|มาก|เลย|จ้า|นะ|หน่าย)?(เลย|มาก|จ้า|นะ|จัง)?",
            r"ไม่รู้จะทำอะไร(ดี)?",
            r"เหงา(จัง|มาก|เลย|นะ)?",
            r"อยู่คนเดียว",
            r"ไม่มีใครคุย",
            r"ว้าเหว่",
            r"^ดี(ครับ|ค่ะ|จ้า|นะ|มาก|จัง|เลย)?$",
            r"ดี.*มั้ย|ดีมาก",
            r"^โอเค|^โอเคครับ|^โอเคค่ะ",
            r"^ได้ครับ|^ได้ค่ะ|^ได้เลย",
            r"^เข้าใจ|^เข้าใจแล้ว",
            r"^ขอบคุณครับ|^ขอบคุณค่ะ|^ขอบคุณมาก",
            r"^ใช่ครับ|^ใช่ค่ะ|^ถูกต้อง",
            r"^ไม่เป็นไร",
            r"เก่ง",
            r"ชอบ.*มาก|ชอบ.*จัง",
            r"สุดยอด|เยี่ยม",
            r"ดีใจ",
            r"สนุก.*จัง|สนุกดี|สนุกมาก",
            r"มีความสุข|สุขใจ",
            r"ยินดี",
            r"ตื่นเต้น",
            r"เหงา",
            r"เศร้า",
            r"กลัว",
            r"เครียด",
            r"หงุดหงิด",
            r"ไม่สบายใจ",
            r"คิดถึง",
            r"โกรธ",
            r"กังวล",
            r"ท้อ|ท้อใจ",
            r"เบื่อ",
            r"อ้างว้าง",
            r"หดหู่",
            r"น้อยใจ",
            r"เสียใจ",
            r"เรื่องตลก",
            r"ตลก",
            r"นิทาน",
            r"เล่าให้ฟัง",
            r"คุยด้วย",
            r"เป็นเพื่อน",
            r"ร้องเพลง|เพลง.*เพราะ",
            r"ปริศนา|ทายปัญหา",
            r"สุภาษิต|คำคม",
            r"ชื่อ.*อะไร|เรียก.*ว่าอะไร",
            r"คุณ.*ใคร|แกเป็นใคร",
            r"เป็น.*หุ่นยนต์|เป็น.*AI|เป็น.*คอมพิวเตอร์",
            r"มีความรู้สึก.*ไหม",
            r"กิน.*ได้ไหม|นอน.*ได้ไหม",
            r"หิวข้าว|หิวน้ำ",
            r"เหนื่อย.*จัง|เหนื่อย.*มาก",
            r"ง่วงนอน|ง่วง",
            r"ปวดเมื่อย",
            r"อากาศ.*ดี|วันนี้.*ดี",
            r"ดูทีวี|ดูละคร",
            r"ฟังเพลง",
            r"ปลูกต้นไม้|รดน้ำต้นไม้",
            r"ทำสวน",
            r"ปรุงอาหาร|ทำอาหาร.*ง่ายๆ",
        ],
        # These intents are handled by dedicated methods; no patterns needed.
        Intent.MEDICAL_SENSITIVE:  [],
        Intent.EMERGENCY_DISTRESS: [],
    }.items()
}

# Keyword lists: substring fallback after pattern matching fails.
# Values must be plain strings — matching is done via _thai_keyword_match(),
# not re.search(), to handle Thai word-boundary semantics correctly.
_INTENT_KEYWORDS: Dict[Intent, List[str]] = {
    Intent.GENERAL_TIME: ["เวลา", "โมง", "นาฬิกา"],
    Intent.GENERAL_DATE: [
        "วันนี้", "วันจันทร์", "วันอังคาร", "วันพุธ",
        "วันพฤหัส", "วันศุกร์", "วันเสาร์", "วันอาทิตย์",
        "ปีนี้", "เดือนนี้",
    ],
    Intent.GENERAL_WEATHER: ["อากาศ", "แดด", "เย็น", "ร้อน", "หนาว", "ลม"],
    Intent.GENERAL_NEWS:    ["ข่าว", "ข่าวสาร"],
    Intent.GENERAL_INFO: [
        "บอก", "สอบถาม", "ข้อมูล", "อะไร", "ยังไง", "อย่างไร",
        "เพราะ", "ทำไม", "เหตุผล",
        "คือ", "หมายถึง", "แปลว่า",
        "ที่ไหน", "ตรงไหน", "อยู่ที่",
        "วิธี", "ขั้นตอน", "กด", "ใช้",
    ],
    Intent.SMALL_TALK: [
        "สวัสดี", "ขอบคุณ", "ขอบใจ", "ได้ไหม", "ดีไหม",
        "เป็นไง", "สบายดี", "จ้า", "ว่าไง", "เป็นยังไง",
        "เหงา", "เศร้า", "กลัว", "เครียด", "ดีใจ", "คิดถึง",
        "กังวล", "เบื่อ", "สนุก", "มีความสุข", "ท้อ",
        "ลาก่อน", "บ๊ายบาย", "ราตรี", "อรุณ",
        "ตลก", "นิทาน", "เพลง", "คุย",
    ],
    Intent.REMINDER_SET:   ["ตั้งเตือน", "เตือน", "จำไว้ว่า", "อย่าลืม"],
    Intent.REMINDER_QUERY: ["เตือน", "reminder", "ที่ตั้งไว้", "นัด"],
}

# Medical keywords from SafetyConfig that do NOT require boundary checking
# (safe to use as plain substrings because they are long/specific enough).
_MEDICAL_NORMAL_KEYWORDS: List[str] = [
    kw for kw in SafetyConfig.MEDICAL_KEYWORDS
    if kw not in _MEDICAL_EXACT_KEYWORDS
]


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class IntentClassifier:
    """
    Multi-strategy intent classifier for Thai elderly speech input.

    Strategy (in priority order):
      1. True distress phrases  — substring scan, O(k)
      2. Medical sensitivity    — compiled regex + Thai-boundary keyword match
      3. Emergency symptoms     — substring scan, O(k)
      4. Pattern matching       — compiled regex per intent, confidence 0.85
      5. Keyword matching       — Thai-boundary safe match, confidence 0.70
      6. Default                — GENERAL_INFO, confidence 0.60

    All patterns and keyword lists are module-level constants compiled once at
    import time. The classifier itself holds no mutable state after __init__.
    """

    def classify(self, user_input: str) -> Tuple[Intent, float]:
        """
        Classifies a raw user utterance into an Intent with a confidence score.

        Args:
            user_input: Raw text from STT or keyboard input.

        Returns:
            (Intent, confidence) where confidence is in [0.0, 1.0].
        """
        text = user_input.lower().strip()

        # --- Priority gates (order is load-bearing) -------------------------

        if self._is_true_distress(text):
            return Intent.EMERGENCY_DISTRESS, 0.95

        if self._is_medical_sensitive(text):
            return Intent.MEDICAL_SENSITIVE, 0.90

        if self._is_emergency(text):
            return Intent.EMERGENCY_DISTRESS, 0.85

        # --- Negative time marker pre-computation ---------------------------
        # Computed once and passed to both the pattern and keyword loops to
        # avoid running the same regex set twice.
        has_negative_time_marker = any(p.search(text) for p in _NEGATIVE_TIME_PATTERNS)

        # --- Pattern-based detection -----------------------------------------
        for intent, patterns in _INTENT_PATTERNS.items():
            if intent == Intent.GENERAL_TIME and has_negative_time_marker:
                continue
            for pattern in patterns:
                if pattern.search(text):
                    return intent, 0.85

        # --- Digit input: news item selection --------------------------------
        # Allowed after pattern matching so that numeric strings don't shadow
        # patterns that happen to be digit-based.
        if text.isdigit() and 1 <= int(text) <= 99:
            return Intent.GENERAL_INFO, 0.90

        # --- Garbage / too-short detection -----------------------------------
        if self._needs_clarification(text):
            return Intent.CLARIFICATION_NEEDED, 0.85

        # --- Keyword-based detection -----------------------------------------
        for intent, keywords in _INTENT_KEYWORDS.items():
            if intent == Intent.GENERAL_TIME and has_negative_time_marker:
                continue
            for keyword in keywords:
                if _thai_keyword_match(keyword, text):
                    return intent, 0.70

        # --- Default: forward to LLM -----------------------------------------
        # Asking back repeatedly degrades the elderly-user experience more than
        # occasionally sending an ambiguous query to the LLM.
        return Intent.GENERAL_INFO, 0.60

    # -----------------------------------------------------------------------
    # Emergency / medical gates
    # -----------------------------------------------------------------------

    @staticmethod
    def _is_true_distress(text: str) -> bool:
        """Returns True for unambiguous calls-for-help phrases."""
        return any(phrase in text for phrase in _TRUE_DISTRESS_PHRASES)

    @staticmethod
    def _is_emergency(text: str) -> bool:
        """Returns True when acute medical symptoms are present."""
        return any(symptom in text for symptom in _EMERGENCY_SYMPTOMS)

    @staticmethod
    def _is_medical_sensitive(text: str) -> bool:
        """
        Returns True when the input discusses medication, symptoms, or medical
        procedures. Uses three tiers:

        1. Compiled regex patterns — catches complex symptom phrases.
        2. Plain SafetyConfig keywords — faster substring scan for long/specific terms.
        3. Thai-boundary-safe exact match — for short ambiguous words ("ยา", "หมอ")
           that would produce false positives as plain substrings.
        """
        if any(p.search(text) for p in _SYMPTOM_PATTERNS):
            return True
        if any(kw in text for kw in _MEDICAL_NORMAL_KEYWORDS):
            return True
        if any(_thai_keyword_match(kw, text) for kw in _MEDICAL_EXACT_KEYWORDS):
            return True
        return False

    # -----------------------------------------------------------------------
    # Input quality checks
    # -----------------------------------------------------------------------

    @staticmethod
    def _needs_clarification(text: str) -> bool:
        """
        Returns True when the input is too short or structurally malformed to
        classify meaningfully. Digit-only strings are exempt because they may
        represent news-item selections (handled upstream).
        """
        if text.isdigit() and 1 <= int(text) <= 99:
            return False
        if len(text) < 2:
            return True
        if text.count("?") > 1:
            return True
        return False

    @staticmethod
    def _is_stt_garbage(text: str) -> bool:
        """
        Detects STT transcription errors via Unicode heuristics (~0 ms).

        Rules:
          1. Three or more consecutive identical Thai vowel/tone marks →
             STT loop artefact (e.g. "กิินน" from a stuck input buffer).
          2. Long string (> 8 non-whitespace chars) with zero Thai characters →
             likely pure noise or a non-Thai language injection.
        """
        if re.search(r"([\u0E30-\u0E45\u0E47-\u0E4B])\1{2,}", text):
            return True
        non_space  = sum(1 for c in text if not c.isspace())
        thai_chars = sum(1 for c in text if "\u0E00" <= c <= "\u0E7F")
        return non_space > 8 and thai_chars == 0

    # Backward-compatible alias retained for callers that use the old name.
    _is_gibberish = _is_stt_garbage

    # -----------------------------------------------------------------------
    # Routing helpers
    # -----------------------------------------------------------------------

    def should_ask_back(
        self,
        intent: Intent,
        intent_confidence: float,
        stt_confidence: float,
    ) -> bool:
        """
        Decides whether to ask the user to repeat themselves.

        Policy:
        - Safety intents, Route-1, and Route-2 intents never trigger ask-back;
          their handlers and the LLM respectively manage ambiguity better than
          a re-prompt loop.
        - CLARIFICATION_NEEDED always triggers ask-back.
        - Very low STT confidence (< 0.50) triggers ask-back as a last resort.
        """
        if intent in _SAFETY_INTENTS:
            return False
        if intent in _ROUTE_1_INTENTS:
            return False
        if intent in _ROUTE_2_INTENTS:
            return False
        if intent == Intent.CLARIFICATION_NEEDED:
            return True
        return stt_confidence < 0.50

    @staticmethod
    def get_route_recommendation(intent: Intent) -> str:
        """Returns a routing label for logging and orchestration."""
        return _ROUTE_MAP.get(intent, "route_2_standard")


# ---------------------------------------------------------------------------
# Module-level utility
# ---------------------------------------------------------------------------

def _thai_keyword_match(keyword: str, text: str) -> bool:
    """
    Thai-safe word-boundary check.

    Python's \\b word boundary does not work with Thai Unicode because the
    re engine classifies all Thai characters as non-word characters.  This
    function substitutes a lookahead/lookbehind that explicitly checks for
    the absence of a Thai character on either side of the keyword.

    Examples:
      _thai_keyword_match("ยา", "สนุกยามเย็น") → False  (Thai char before "ยา")
      _thai_keyword_match("ยา", "กินยาแล้ว")   → False  (Thai char after "ยา")
      _thai_keyword_match("ยา", "กิน ยา แล้ว") → True
      _thai_keyword_match("อะไร", "หมาคืออะไร") → True   (end of string)
    """
    pattern = rf"(?<![ก-๙]){re.escape(keyword)}(?![ก-๙])"
    return bool(re.search(pattern, text))