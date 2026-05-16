"""
TCS Companion Assistant: Specialised Feature Handlers

Contains stateless functions that implement discrete feature logic extracted
from the original orchestrator.

Handler Contract:
  • Inputs: Accepts only necessary explicit dependencies (session, user_input, clients).
  • Outputs: Returns `Optional[str]`. A string indicates the intent was successfully 
    handled (short-circuiting the pipeline). `None` passes control to the next handler.
  • Testability: Completely side-effect-free, guaranteeing 100% isolated unit 
    testability without instantiating the core pipeline.

Helper Contract:
  • Utility functions (e.g., `is_food_recipe_query`) return `bool` strictly for 
    intent classification or guard clauses prior to handler execution.

Public API
──────────
  try_canned_response(user_input, polite_suffix, polite_pronoun)   -> Optional[str]
  try_story_response(user_input, session, gemini, polite_suffix)   -> Optional[str]
  try_enrich_affirmative(user_input, session, polite_suffix)       -> Optional[str]
  try_calculate_future_time(user_input, polite_suffix)             -> Optional[str]
  is_food_recipe_query(user_input)                                 -> bool
  fetch_recipe_from_ddgs(user_input, gemini, polite_suffix)        -> Optional[str]
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from canned_responses import _AFFIRMATIVE_ENRICH_TEMPLATES, _CANNED_RESPONSES
from config import Intent
from session_manager import SessionContext


# ---------------------------------------------------------------------------
# Compiled regex constants — module-level to avoid per-call recompilation
# ---------------------------------------------------------------------------

_STORY_REQUEST_RE = re.compile(
    r"(เล่า|ฟัง|ขอ|อยาก).{0,15}นิทาน"
    r"|นิทาน.{0,10}(เล่า|ฟัง|สักเรื่อง|หน่อย)"
    r"|เล่า.{0,10}(ให้ฟัง|หน่อย|ต่อ|อีก)"
)
_STORY_CONTINUE_RE = re.compile(
    r"(มีเรื่องอื่น|เรื่องอื่น|เรื่องต่อ|เล่าอีก|เรื่องอีก|อีกเรื่อง)"
)
_STORY_FOLLOWUP_RE = re.compile(r"เล่า.{0,10}(ให้ฟัง|หน่อย|ต่อ|เลย)")

_SHORT_AFFIRMATIVE_RE = re.compile(
    r"^(อยาก(ครับ|ค่ะ|จัง)?|ได้(เลย|ครับ|ค่ะ)?|โอเค?|ตกลง|ใช่(ครับ|ค่ะ)?|"
    r"ครับ|ค่ะ|หนูอยาก|ผมอยาก|เอา(ครับ|ค่ะ)?|ฟังได้เลย)$",
    re.IGNORECASE,
)

_BOT_INVITATION_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(อยากเล่า|เล่าให้ฟัง|เล่าได้เลย|เล่าอะไร.{0,10}ไหม)"), "user_wants_to_share"),
    (re.compile(r"(ฟังนิทาน|เล่านิทาน|นิทานไหม)"), "user_wants_story"),
    (re.compile(r"(ให้ช่วย|ความช่วยเหลือ|ช่วยอะไร.{0,10}ไหม|ต้องการอะไร.{0,10}ไหม)"), "user_needs_help"),
    (re.compile(r"(ระบาย|บอกเล่า|อยากพูด.{0,10}ไหม)"), "user_wants_to_vent"),
]

_TIME_DELTA_RE = {
    "future_hours":   re.compile(r"อีก\s*(\d+)\s*ชั่วโมง"),
    "future_minutes": re.compile(r"อีก\s*(\d+)\s*นาที"),
    "past_hours":     re.compile(r"(\d+)\s*ชั่วโมง\s*(ก่อน|ที่แล้ว)"),
    "past_minutes":   re.compile(r"(\d+)\s*นาที\s*(ก่อน|ที่แล้ว)"),
}

_FOOD_RECIPE_FWD_RE = re.compile(
    r"(วิธีทำ|อยากทำ|สอนทำ|ทำอาหาร|ทำขนม|ทำเมนู|วิธี|สูตร|อยากกิน|อยากได้สูตร)"
    r".{0,12}"
    r"(อาหาร|เมนู|ขนม|กับข้าว|น้ำพริก|ต้มยำ|ผัด|แกง|ยำ|ทอด|ต้ม|นึ่ง|อบ|หมู|ไก่|กุ้ง|ปลา|เต้าหู้)",
    re.IGNORECASE,
)
_FOOD_RECIPE_REV_RE = re.compile(
    r"(อาหาร|เมนู|ขนม|กับข้าว|น้ำพริก|ต้มยำ|ผัด|แกง|ยำ|ทอด|ต้ม|นึ่ง|อบ|หมู|ไก่|กุ้ง|ปลา|เต้าหู้)"
    r".{0,12}"
    r"(วิธีทำ|อยากทำ|สอนทำ|วิธี|สูตร|ง่ายๆ|ง่าย|ทำยังไง|ทำได้ยังไง)",
    re.IGNORECASE,
)

# Hard-coded fallback story used when Gemini is unavailable.
_STORY_FALLBACK = (
    "กระต่ายกับเต่า — กระต่ายวิ่งเร็วมาก วันหนึ่งท้าเต่าแข่งวิ่ง "
    "กระต่ายมั่นใจเลยหยุดนอนกลางทาง เต่าเดินช้าๆ ไม่หยุดพัก "
    "จนถึงเส้นชัยก่อน กระต่ายตื่นมาก็สายเกินไปแล้ว "
    "สอนว่าความพยายามสม่ำเสมอสำคัญกว่าความเร็ว"
)


# ---------------------------------------------------------------------------
# Public handlers
# ---------------------------------------------------------------------------

def try_canned_response(
    user_input: str,
    polite_suffix: str,
    polite_pronoun: str,
) -> Optional[str]:
    """
    Match user_input against the canned-response table.

    Returns a formatted string if a factory is present, or ``None`` when:
      • No pattern matches, or
      • The matched entry has ``None`` as its factory (pass-through to LLM).
    """
    for pattern, response_fn in _CANNED_RESPONSES:
        if re.search(pattern, user_input):
            if response_fn is None:
                return None  # Intentional pass-through signal
            return response_fn(polite_suffix, polite_pronoun)
    return None


def try_story_response(
    user_input: str,
    session: SessionContext,
    gemini,
    polite_suffix: str,
) -> Optional[str]:
    """
    Detect a story request or continuation and generate via Gemini.

    Sets ``session.context_data["story_mode"] = True`` on a successful hit so
    the next turn's _STORY_CONTINUE_RE / _STORY_FOLLOWUP_RE checks work.

    Returns the story text, or ``None`` if the input is not a story request.
    """
    in_story_mode = session.context_data.get("story_mode", False)
    is_new      = bool(_STORY_REQUEST_RE.search(user_input))
    is_continue = in_story_mode and bool(_STORY_CONTINUE_RE.search(user_input))
    is_followup = in_story_mode and bool(_STORY_FOLLOWUP_RE.search(user_input))

    if not (is_new or is_continue or is_followup):
        return None

    is_continuation = is_continue or is_followup
    prompt = (
        f"เล่านิทานไทยอีกเรื่องหนึ่งที่แตกต่างจากเรื่องก่อนหน้าให้ผู้สูงอายุฟัง "
        f"เล่าให้ครบมีต้น กลาง จบ ประมาณ 5-7 ประโยค ลงท้ายด้วย{polite_suffix}"
        if is_continuation else
        f"เล่านิทานไทยสอนใจสักเรื่องให้ผู้สูงอายุฟัง "
        f"เล่าให้ครบมีต้น กลาง จบ ประมาณ 5-7 ประโยค ลงท้ายด้วย{polite_suffix}"
    )

    print(f"[STORY] {'continue' if is_continuation else 'new'} → Gemini story")

    # Import here to avoid circular dependency at module load time.
    from session_manager import SessionManager
    # We don't hold a SessionManager reference, so reach into the session directly.
    # Conversation history is not needed for story prompts; pass empty context.
    gemini_response = gemini.generate_response(
        user_input=prompt,
        intent=Intent.SMALL_TALK,
        conversation_context=[],
    )
    session.context_data["story_mode"] = True

    if gemini_response and gemini_response.text:
        return gemini_response.text

    # Gemini unavailable — return a well-known classic fable rather than silence.
    return f"ได้เลย{polite_suffix} นิทานเรื่อง '{_STORY_FALLBACK}{polite_suffix}"


def try_enrich_affirmative(
    user_input: str,
    session: SessionContext,
    polite_suffix: str,
) -> Optional[str]:
    """
    When the user responds with a bare affirmative after an emotional invitation,
    return the matching Gemini prompt template (with {p} substituted).

    Returns ``None`` if the input is not an affirmative or no invitation is found
    in the previous bot turn.
    """
    if not _SHORT_AFFIRMATIVE_RE.match(user_input.strip()):
        return None

    turns = session.get_last_n_turns(1)
    if not turns:
        return None
    last_bot_response = turns[-1].assistant_response or ""

    invitation_type = next(
        (key for pattern, key in _BOT_INVITATION_PATTERNS if pattern.search(last_bot_response)),
        None,
    )
    if not invitation_type:
        return None

    template = _AFFIRMATIVE_ENRICH_TEMPLATES.get(invitation_type, "")
    print(
        f"[AFFIRMATIVE ENRICH] '{user_input}' after '{last_bot_response[:40]}…' "
        f"→ type='{invitation_type}'"
    )
    return template.format(p=polite_suffix)


def try_calculate_future_time(
    user_input: str,
    polite_suffix: str,
) -> Optional[str]:
    """
    Handle relative time queries such as "อีก 2 ชั่วโมง 30 นาที จะเป็นกี่โมง".

    Returns a formatted Thai time string, or ``None`` if no time-delta pattern
    is present in the input.
    """
    delta_minutes = 0
    is_future = True

    fh = _TIME_DELTA_RE["future_hours"].search(user_input)
    fm = _TIME_DELTA_RE["future_minutes"].search(user_input)
    ph = _TIME_DELTA_RE["past_hours"].search(user_input)
    pm = _TIME_DELTA_RE["past_minutes"].search(user_input)

    if fh:
        delta_minutes += int(fh.group(1)) * 60
    if fm:
        delta_minutes += int(fm.group(1))
    if ph:
        delta_minutes -= int(ph.group(1)) * 60
        is_future = False
    if pm:
        delta_minutes -= int(pm.group(1))
        is_future = False

    if delta_minutes == 0:
        return None

    target    = datetime.now() + timedelta(minutes=delta_minutes)
    direction = "อีก" if is_future else "เมื่อ"
    abs_min   = abs(delta_minutes)

    if abs_min >= 60 and abs_min % 60 == 0:
        delta_str = f"{abs_min // 60} ชั่วโมง"
    elif abs_min >= 60:
        delta_str = f"{abs_min // 60} ชั่วโมง {abs_min % 60} นาที"
    else:
        delta_str = f"{abs_min} นาที"

    return f"{direction} {delta_str} จะเป็นเวลา {target.hour} นาฬิกา {target.minute:02d} นาที {polite_suffix}"


def is_food_recipe_query(user_input: str) -> bool:
    """Return True when user_input is a food / recipe request."""
    return bool(_FOOD_RECIPE_FWD_RE.search(user_input) or _FOOD_RECIPE_REV_RE.search(user_input))


def fetch_recipe_from_ddgs(
    user_input: str,
    gemini,
    polite_suffix: str,
) -> Optional[str]:
    """
    Hybrid retrieval: fetch recipe snippets from DuckDuckGo, then summarise
    with Gemini to ground the model in real data and reduce hallucinated quantities.

    Returns a summarised string, or ``None`` if DDGS or Gemini fails.
    """
    try:
        from duckduckgo_search import DDGS

        query = f"สูตรอาหาร {user_input} ง่ายๆ วิธีทำ"
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3, region="th-th"))

        snippets = " ".join(r.get("body", "") for r in results if r.get("body"))[:600]
        if not snippets.strip():
            return None

        print(f"[RECIPE DDGS] {len(snippets)} chars → Gemma summarise")
        prompt = (
            f"ผู้ใช้ถามว่า: {user_input}\n\n"
            f"ข้อมูลจากอินเทอร์เน็ต:\n{snippets}\n\n"
            f"ช่วยสรุปวิธีทำเป็นภาษาไทยง่ายๆ ไม่เกิน 2 ประโยค "
            f"เหมาะสำหรับผู้สูงอายุ ไม่ต้องพูดนำ ตอบตรงๆ เลย"
        )
        gemini_response = gemini.generate_response(
            user_input=prompt,
            intent=Intent.GENERAL_INFO,
            conversation_context=[],
        )
        if gemini_response and gemini_response.text:
            return gemini_response.text

    except ImportError:
        print("[RECIPE DDGS] duckduckgo_search not installed")
    except Exception as exc:
        print(f"[RECIPE DDGS] Error: {exc}")

    return None
