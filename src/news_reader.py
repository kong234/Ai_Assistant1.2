"""
Multi-step Conversational News Reader for TCS Companion Assistant.

Flow: category selection → headline fetch → headline display → LLM summary.

News fetching requires internet access and is disabled when OFFLINE_MODE=True.
Primary source: DuckDuckGo News (DDGS). Fallback: Google News RSS.
"""

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote
from urllib.request import urlopen

from config import APIConfig, Intent, OFFLINE_MODE
from gemini_integration import GeminiIntegration

logger = logging.getLogger(__name__)

try:
    from ddgs import DDGS
except ImportError:
    logger.warning("ddgs not installed. Run: pip install ddgs")
    DDGS = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_RETRIES    = 3
_INITIAL_BACKOFF = 2    # seconds
_MAX_BACKOFF     = 30   # seconds

# Minimum alias length to match against user input.
# Thai has no inter-word spaces, so a length floor substitutes for word-boundary
# checking and prevents short strings from producing false-positive category hits.
_MIN_ALIAS_LENGTH = 3

# news categories: key → metadata used for search queries and display
_NEWS_CATEGORIES: Dict[str, Dict[str, str]] = {
    "1": {"name": "ข่าวสุขภาพ",    "keywords": "สุขภาพ เพศ สตรี ผู้สูงอายุ",      "short": "สุขภาพ"},
    "2": {"name": "สวัสดิการรัฐ",  "keywords": "สวัสดิการ เบี้ยความชรา บำนาญ",    "short": "สวัสดิการ"},
    "3": {"name": "พยากรณ์อากาศ",  "keywords": "อากาศ ฝน แดด ร้อน",               "short": "อากาศ"},
    "4": {"name": "เลขเด็ด",        "keywords": "หวย ลอตเตอรี่ เลขเด็ด",           "short": "หวย"},
    "5": {"name": "ศาสนา",          "keywords": "พระพุทธศาสนา ศาสนา ธรรม สงกรรม", "short": "ศาสนา"},
    "6": {"name": "บันเทิง/กีฬา",  "keywords": "บันเทิง กีฬา ฟุตบอล ดนตรี",       "short": "บันเทิง"},
    "7": {"name": "สังคม",          "keywords": "สังคม ข่าวประชาชน เหตุการณ์",     "short": "สังคม"},
}

# Alias map: category key → list of Thai strings a user might say.
# Only distinctive terms are listed — short or generic substrings like "ยา"
# or "ข่าว" are intentionally excluded to prevent false-positive matching.
_CATEGORY_ALIASES: Dict[str, List[str]] = {
    "1": ["สุขภาพ", "ข่าวสุขภาพ", "ร่างกาย", "โรคภัย", "การรักษา"],
    "2": ["สวัสดิการ", "เบี้ยผู้สูงอายุ", "บำนาญ", "เบี้ยความชรา"],
    "3": ["อากาศ", "พยากรณ์อากาศ", "ฝนตก", "ร้อนมาก", "เย็น", "พยากรณ์"],
    "4": ["หวย", "เลขเด็ด", "ลอตเตอรี่", "โชคลาภ", "สลากกินแบ่ง"],
    "5": ["ศาสนา", "พุทธศาสนา", "ธรรมะ", "สวดมนต์", "วัด"],
    "6": ["บันเทิง", "กีฬา", "ฟุตบอล", "ดนตรี", "ซีรีส์", "ดาราข่าว"],
    "7": ["สังคม", "เหตุการณ์บ้านเมือง", "ข่าวสังคม"],
}

# Keywords that signal the user wants to exit news mode entirely.
_NEWS_EXIT_KEYWORDS = frozenset([
    "ไม่อยาก", "ไม่ฟัง", "พอแล้ว", "ออก", "หยุด", "เลิก", "ไม่เอา",
    "จบแล้ว", "แค่นี้", "พักก่อน", "ขอบคุณ",
])

# Pre-built reverse lookup tables derived from _NEWS_CATEGORIES so that
# _normalize_category_input() does not reconstruct them on every call.
_CATEGORY_BY_NAME:  Dict[str, str] = {v["name"]:  k for k, v in _NEWS_CATEGORIES.items()}
_CATEGORY_BY_SHORT: Dict[str, str] = {v["short"]: k for k, v in _NEWS_CATEGORIES.items()}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class NewsResult:
    """Immutable container for a single fetched news item."""
    title:   str
    snippet: str
    source:  Optional[str] = None
    rank:    int = 0

    def to_dict(self) -> Dict:
        return {"title": self.title, "snippet": self.snippet,
                "source": self.source, "rank": self.rank}

    @staticmethod
    def from_dict(data: Dict) -> "NewsResult":
        return NewsResult(
            title=data.get("title", ""),
            snippet=data.get("snippet", ""),
            source=data.get("source"),
            rank=data.get("rank", 0),
        )


# ---------------------------------------------------------------------------
# Voice persona helper (mirrors gemini_integration pattern)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _VoicePersona:
    particle: str   # ค่ะ / ครับ
    pronoun:  str   # หนู / ผม

    @classmethod
    def from_gender(cls, gender: str) -> "_VoicePersona":
        female = gender == "female"
        return cls(
            particle="ค่ะ"  if female else "ครับ",
            pronoun= "หนู"  if female else "ผม",
        )


# ---------------------------------------------------------------------------
# News reader
# ---------------------------------------------------------------------------

class ConversationalNewsReader:
    """
    Multi-step news reader designed for elderly Thai users.

    Conversation flow:
      1. ``ask_category()``             — prompts user to pick a news category
      2. ``fetch_headlines_from_ddg()`` — fetches and returns headline list
      3. ``read_headlines()``           — formats headlines for selection
      4. ``generate_specific_news_summary()`` — LLM-summarises selected item

    The class is intentionally stateless between flow steps; the core pipeline
    owns session state (selected category, news list, etc.).

    Requires internet access. All public methods return a safe Thai-language
    error string when ``OFFLINE_MODE`` is True or a network failure occurs.
    """

    def __init__(self, voice_gender: str = "female") -> None:
        self._offline_mode = OFFLINE_MODE
        self._voice_gender = voice_gender
        self._persona      = _VoicePersona.from_gender(voice_gender)

        # Gemini is lazy-loaded only when summary generation is actually needed,
        # keeping __init__ fast and free of network I/O.
        self._gemini: Optional[GeminiIntegration] = None

        if self._offline_mode:
            logger.info("ConversationalNewsReader: offline mode — news fetching disabled")

    # -----------------------------------------------------------------------
    # Lazy dependency
    # -----------------------------------------------------------------------

    @property
    def _gemini_client(self) -> GeminiIntegration:
        """Instantiates GeminiIntegration on first access."""
        if self._gemini is None:
            self._gemini = GeminiIntegration(voice_gender=self._voice_gender)
        return self._gemini

    # -----------------------------------------------------------------------
    # Public API — flow steps
    # -----------------------------------------------------------------------

    def ask_category(self) -> str:
        """
        Step 1: Returns a conversational prompt asking the user to pick a
        news category. Returns an offline notice when OFFLINE_MODE is active.
        """
        p       = self._persona.particle
        pronoun = self._persona.pronoun

        if self._offline_mode:
            return f"ขออนุญาต{p} ระบบออฟไลน์อยู่ ข่าวจึงไม่สามารถอ่านได้ในตอนนี้{p}"

        categories_list = ", ".join(cat["short"] for cat in _NEWS_CATEGORIES.values())
        return (
            f"วันนี้อยากอัปเดตข่าวเรื่องอะไรดี{p} มีทั้ง {categories_list}{p} "
            f"อยากฟังเรื่องไหน บอก{pronoun}ได้เลย{p}"
        )

    def fetch_headlines_from_ddg(
        self, user_category_input: str
    ) -> Tuple[List[NewsResult], Optional[str]]:
        """
        Step 2: Resolves the user's natural-language category input and fetches
        up to 3 headlines from DuckDuckGo (with Google RSS fallback).

        Args:
            user_category_input: Free-text or numeric category choice from the user.

        Returns:
            (news_list, category_name) — news_list is empty on failure;
            category_name is None when the input cannot be resolved.
        """
        category_key = self._normalize_category_input(user_category_input)
        if not category_key:
            return [], None

        news_list     = self._fetch_with_retry(category_key)
        category_name = _NEWS_CATEGORIES[category_key]["name"]
        return news_list, category_name

    def read_headlines(self, news_results: List[NewsResult]) -> str:
        """
        Step 3: Formats a numbered headline list for the user to choose from.
        """
        p       = self._persona.particle
        pronoun = self._persona.pronoun

        if not news_results:
            return f"ขอโทษ{p} ไม่พบข่าวในหมวดที่เลือก{p}"

        lines = [f"มีข่าว {len(news_results)} เรื่อง{p} อยากฟังเรื่องไหน{p}"]
        for news in news_results:
            title = news.title[:60] + "…" if len(news.title) > 60 else news.title
            lines.append(f"  {news.rank}. {title}")
        lines.append(
            f"บอก{pronoun}เลยนะ{p} พูดตัวเลข 1-{len(news_results)} ได้เลย{p}"
        )
        return " ".join(lines)

    def generate_specific_news_summary(self, selected_news: NewsResult) -> str:
        """
        Step 4: Uses the LLM to produce an elderly-friendly Thai summary of
        the selected news item.

        The system prompt enforces a fixed 3-part structure (what happened /
        details / advice) and a 150-word ceiling to keep TTS output concise.
        """
        p = self._persona.particle
        system_prompt = (
            f'คุณเป็นผู้ช่วยดูแลผู้สูงอายุของ "Tech Care" สมาร์ทเท้าทรง\n'
            f"เป้าหมาย: อธิบายข่าวให้ผู้สูงอายุเข้าใจง่าย ใช้ภาษาไทยธรรมชาติ ไม่มีศัพท์ยุ่งยาก\n\n"
            f"ข่าวที่ต้องสรุป:\n"
            f"หัวข้อ: {selected_news.title}\n"
            f"รายละเอียด: {selected_news.snippet}\n\n"
            f"โครงสร้างการตอบที่บังคับ (3 ส่วน):\n"
            f"1. เกิดอะไรขึ้น: บอกเรื่องหลัก 1 ประโยค\n"
            f"2. รายละเอียด: อธิบายเพิ่มเติม 2-3 ประโยค\n"
            f"3. คำแนะนำ/ระวัง: ให้คำแนะนำถ้ามี 1 ประโยค\n\n"
            f"กฎเพิ่มเติม:\n"
            f"- ใช้ภาษาง่ายๆ เหมาะสำหรับผู้สูงอายุ\n"
            f"- ไม่ใช้ศัพท์เทคนิค\n"
            f"- ใช้คำเรียก 'คุณตา/คุณยาย' บ้าง\n"
            f"- ทั้งหมด 150 คำสูงสุด\n"
            f'- ลงท้ายด้วย: "อยากฟังข่าวอื่นต่อไหม{p}"\n'
            f'- อย่าลืมใช้คำลงท้าย "{p}" ท้ายประโยค'
        )
        response = self._gemini_client.generate_response(
            user_input=f"สรุปข่าว: {selected_news.title}",
            intent=Intent.GENERAL_NEWS,
            system_override=system_prompt,
        )
        return response.text

    # -----------------------------------------------------------------------
    # Input resolution
    # -----------------------------------------------------------------------

    def is_exit_request(self, user_input: str) -> bool:
        """Returns True when the user signals they want to leave news mode."""
        return any(kw in user_input.lower() for kw in _NEWS_EXIT_KEYWORDS)

    def _normalize_category_input(self, user_input: str) -> Optional[str]:
        """
        Maps free-text user input to a category key ("1"–"7").

        Resolution order:
          1. Direct numeric key ("1"–"7")
          2. Full category name (e.g. "ข่าวสุขภาพ")
          3. Short name (e.g. "สุขภาพ")
          4. Alias substring match (≥ _MIN_ALIAS_LENGTH chars)

        Returns None when no match is found.
        """
        text = user_input.strip()

        if text in _NEWS_CATEGORIES:
            return text
        if text in _CATEGORY_BY_NAME:
            return _CATEGORY_BY_NAME[text]
        if text in _CATEGORY_BY_SHORT:
            return _CATEGORY_BY_SHORT[text]

        text_lower = text.lower()
        for cat_key, aliases in _CATEGORY_ALIASES.items():
            for alias in aliases:
                if len(alias) >= _MIN_ALIAS_LENGTH and alias in text_lower:
                    return cat_key

        return None

    def get_top_news(
        self, news_results: List[NewsResult], category_name: str = ""
    ) -> Optional[NewsResult]:
        """Returns the highest-ranked (first) item, or None for an empty list."""
        return news_results[0] if news_results else None

    # -----------------------------------------------------------------------
    # Network fetch
    # -----------------------------------------------------------------------

    def _fetch_with_retry(self, category_key: str) -> List[NewsResult]:
        """
        Fetches headlines from DuckDuckGo with exponential-backoff retry.

        On exhausted retries or when DDGS is unavailable, falls back to
        ``_fetch_from_google_rss()``.

        Rate-limit errors (HTTP 403 / "Ratelimit") use a longer wait than
        generic errors to reduce the chance of repeated throttling.
        """
        if DDGS is None:
            logger.error("DDGS module unavailable — skipping to RSS fallback")
            return self._fetch_from_google_rss(category_key)

        category = _NEWS_CATEGORIES.get(category_key)
        if not category:
            logger.error("Invalid category key: %s", category_key)
            return []

        search_query = f"{category['keywords']} ข่าว"
        backoff      = _INITIAL_BACKOFF

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                logger.debug(
                    "Fetching '%s' from DDGS (attempt %d/%d)…",
                    category["name"], attempt, _MAX_RETRIES,
                )
                ddgs    = DDGS()
                raw     = list(ddgs.news(search_query, region="th-th", timelimit="w", max_results=3))
                results = self._parse_ddgs_results(raw)

                if not results:
                    logger.warning("DDGS returned 0 results for '%s'", category["name"])
                    if attempt < _MAX_RETRIES:
                        time.sleep(backoff)
                        backoff = min(backoff * 2, _MAX_BACKOFF)
                        continue
                    break   # Fall through to RSS

                logger.debug("DDGS returned %d results", len(results))
                return results

            except Exception as exc:
                error_msg = str(exc)
                is_rate_limited = "403" in error_msg or "Ratelimit" in error_msg

                if is_rate_limited:
                    # Longer wait for rate-limit to avoid re-triggering immediately
                    wait = backoff + (attempt - 1) * 5
                    logger.warning("DDGS rate-limited — waiting %ds (attempt %d)", wait, attempt)
                else:
                    wait = backoff
                    logger.warning("DDGS error: %.100s (attempt %d)", error_msg, attempt)

                if attempt < _MAX_RETRIES:
                    time.sleep(wait)
                    backoff = min(backoff * 2, _MAX_BACKOFF)

        logger.warning("DDGS exhausted retries — falling back to Google RSS")
        return self._fetch_from_google_rss(category_key)

    @staticmethod
    def _parse_ddgs_results(raw: list) -> List[NewsResult]:
        """Converts raw DDGS dicts to NewsResult objects with 1-based ranking."""
        return [
            NewsResult(
                title=   item.get("title", "ไม่มีหัวข้อ"),
                snippet= item.get("body",  "ไม่มีรายละเอียด")[:200],
                source=  item.get("source", "Unknown"),
                rank=    idx,
            )
            for idx, item in enumerate(raw, 1)
        ]

    def _fetch_from_google_rss(self, category_key: str) -> List[NewsResult]:
        """
        Fallback news source when DuckDuckGo is unavailable.
        Parses the top 3 items from the Google News RSS feed for the category.
        """
        category = _NEWS_CATEGORIES.get(category_key)
        if not category:
            return []

        query   = quote(category["keywords"] + " ข่าว")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=th&gl=TH&ceid=TH:th"

        try:
            logger.debug("Fetching Google RSS for '%s'…", category["name"])
            with urlopen(rss_url, timeout=8) as resp:
                raw = resp.read()

            root    = ET.fromstring(raw)
            results = []
            for idx, item in enumerate(root.findall(".//item")[:3], 1):
                title = (item.findtext("title")       or "").strip()
                desc  = (item.findtext("description") or "").strip()[:200]
                src   = (item.findtext("source")      or "Google News").strip()
                if title:
                    results.append(NewsResult(title=title, snippet=desc, source=src, rank=idx))

            logger.debug("Google RSS returned %d results", len(results))
            return results

        except Exception:
            logger.exception("Google RSS fetch failed for category '%s'", category_key)
            return []