"""
weather_service.py — TCS Companion Assistant: Weather Service

Single responsibility: fetch weather data and return a Thai-language advisory string.

Extracted from gemini_integration.py (SRP fix).  GeminiIntegration no longer owns
weather logic; it delegates to WeatherService via a thin backward-compat alias.

Public API:
    WeatherService(voice_gender).get_weather_data(location, user_input) → Optional[str]

Dependencies: requests, ddgs / duckduckgo_search (both optional — each path degrades
gracefully when unavailable).

All persona-aware particles are injected by the caller (GeminiIntegration or tests)
via the constructor so this module has no import dependency on GeminiIntegration.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Location map (Thai city name → wttr.in query string)
# ---------------------------------------------------------------------------

_LOCATION_MAP: Dict[str, str] = {
    "กรุงเทพ":    "Bangkok",
    "เชียงใหม่":  "Chiang Mai",
    "ภูเก็ต":     "Phuket",
    "พัทยา":      "Pattaya",
    "ขอนแก่น":   "Khon Kaen",
    "หาดใหญ่":   "Hat Yai",
    "นครราชสีมา": "Nakhon Ratchasima",
    "อุดรธานี":   "Udon Thani",
}


# ---------------------------------------------------------------------------
# WeatherService
# ---------------------------------------------------------------------------

class WeatherService:
    """
    Stateless weather fetcher that produces Thai-language advisories.

    ``voice_gender`` controls the politeness particles embedded in every
    response string, so callers never need to post-process the return value.

    Source priority:
      1. wttr.in  — preferred; provides hourly breakdown for rain-period analysis.
      2. DuckDuckGo weather  — fallback; current-condition only, no hourly data.
    """

    # Minimum precipitation (mm) for a period to be considered real rain rather
    # than a trace / near-zero API artefact.
    _SIGNIFICANT_PRECIP_MM: float = 0.5

    def __init__(self, voice_gender: str = "female") -> None:
        female = voice_gender == "female"
        self._p   = "ค่ะ"   if female else "ครับ"
        self._np_ = "นะคะ"  if female else "นะครับ"

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def get_weather_data(
        self,
        location: str = "Bangkok",
        user_input: str = "",
    ) -> Optional[str]:
        """
        Return a Thai-language weather advisory for ``location``.

        Three response modes selected from ``user_input`` keywords:
          - "ตอนนี้/ขณะนี้"  → current-condition only (no hourly analysis)
          - "พรุ่งนี้"        → full-day overview for tomorrow
          - default           → full-day overview for today

        Returns None when both upstream sources are unavailable.
        """
        if user_input:
            location = self._extract_location_from_input(user_input) or location

        lower       = user_input.lower() if user_input else ""
        is_rain     = bool(re.search(r"ฝน|ตก|rain|ร่ม",          lower))
        is_tomorrow = bool(re.search(r"พรุ่งนี้|วันพรุ่ง|tomorrow", lower))
        is_current  = bool(re.search(r"ตอนนี้|ขณะนี้|เดี๋ยวนี้|now", lower))
        day_label   = "พรุ่งนี้" if is_tomorrow else "วันนี้"
        day_idx     = 1 if is_tomorrow else 0

        p, np_ = self._p, self._np_

        try:
            result = self._fetch_wttr(
                location, day_idx, day_label, is_rain, is_current, p, np_
            )
            if result is not None:
                return result

            return self._fetch_ddgs_weather(
                location, day_label, is_rain, is_current, p, np_
            )

        except Exception:
            logger.exception("Weather fetch failed")
            return None

    # ------------------------------------------------------------------
    # Source 1: wttr.in
    # ------------------------------------------------------------------

    def _fetch_wttr(
        self,
        location: str,
        day_idx: int,
        day_label: str,
        is_rain: bool,
        is_current: bool,
        p: str,
        np_: str,
    ) -> Optional[str]:
        """Fetch from wttr.in JSON API; return None on any failure."""
        try:
            url  = f"https://wttr.in/{location}?format=j1"
            resp = requests.get(
                url, timeout=6, headers={"User-Agent": "TCSCompanion/1.0"}
            )
            resp.raise_for_status()
            data    = resp.json()
            current = data["current_condition"][0]

            temp_c   = int(current["temp_C"])
            humidity = int(current["humidity"])
            desc_en  = current["weatherDesc"][0]["value"]

            logger.debug(
                "[DEBUG] weather_source=wttr.in location=%s temp=%dC humidity=%d%% desc='%s'",
                location, temp_c, humidity, desc_en,
            )
            print(
                f"[DEBUG] weather_source=wttr.in location={location} "
                f"temp={temp_c}C humidity={humidity}% desc='{desc_en}'",
                flush=True,
            )

            current_rain_chance = int(current.get("chanceofrain", 0))
            current_precip_mm   = float(current.get("precipMM", 0))
            has_rain = (
                bool(re.search(r"rain|shower|drizzle|thunder", desc_en.lower()))
                and (current_rain_chance >= 40 or current_precip_mm >= 0.1)
            )
            has_wind = bool(re.search(r"wind|storm|squall|gale",      desc_en.lower()))
            has_fog  = bool(re.search(r"fog|mist|haze",               desc_en.lower()))

            if is_rain:
                try:
                    periods = self._parse_rain_periods(
                        data["weather"][day_idx]["hourly"],
                        is_today=(day_idx == 0),
                    )
                    return self._build_rain_answer(periods, day_label, p, np_)
                except (KeyError, IndexError):
                    if has_rain:
                        return f"{day_label}มีฝน{p} ถ้าจะออกไปข้างนอกอย่าลืมพกร่ม{np_}"
                    return f"{day_label}ฝนไม่น่าจะตก{np_} ท้องฟ้าโปร่ง{p}"

            if is_current:
                return self._build_current_weather_response(
                    temp_c, humidity, desc_en, has_rain, has_wind, has_fog, p, np_
                )

            return self._build_day_overview_response(
                data, day_idx, day_label, temp_c, humidity,
                desc_en, has_rain, has_wind, has_fog, p, np_,
            )

        except Exception:
            logger.warning(
                "wttr.in unavailable for location=%s — falling back to DDGS",
                location,
                exc_info=True,
            )
            return None

    # ------------------------------------------------------------------
    # Source 2: DuckDuckGo weather (fallback)
    # ------------------------------------------------------------------

    def _fetch_ddgs_weather(
        self,
        location: str,
        day_label: str,
        is_rain: bool,
        is_current: bool,
        p: str,
        np_: str,
    ) -> Optional[str]:
        """Fetch from DuckDuckGo weather; return None on any failure."""
        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS

            ddgs = DDGS()
            wd   = ddgs.weather(location)
        except Exception:
            logger.warning("DDGS weather unavailable", exc_info=True)
            return None

        if not wd:
            return None

        temp = wd.get("temperature")
        cond = self._extract_weather_condition(wd.get("description", ""))
        wind = wd.get("wind_speed", 0)

        logger.debug(
            "DDGS | location=%s temp=%s wind=%s cond_th='%s'",
            location, temp, wind, cond,
        )
        print(
            f"[DEBUG] weather_source=ddgs location={location} "
            f"temp={temp} wind={wind} cond='{cond}'",
            flush=True,
        )

        has_rain_cond = "ฝน" in cond or "พายุ" in cond
        has_wind_cond = wind and wind > 30

        # DDGS provides current-condition only — no hourly breakdown.
        if is_rain:
            if has_rain_cond:
                return f"{day_label}มีโอกาสฝนตก{p} ข้อมูลโดยประมาณ ถ้าจะออกไปข้างนอกพกร่มไว้ก่อนนะ{np_}"
            return f"{day_label}ฝนไม่น่าจะตก{p} แต่ขอแนะนำตรวจสอบสภาพอากาศอีกครั้งก่อนออกไปนะ{np_}"

        if has_rain_cond:
            if is_current:
                return f"ข้างนอกฝนตก พื้นลื่น{p} เวลาเดินก้าวช้าๆ และจับไม้เท้าให้มั่นคง{np_}"
            return f"{day_label}อาจมีฝนตก อย่าลืมพกร่มด้วย{np_}"
        if has_wind_cond:
            if is_current:
                return f"ตอนนี้ข้างนอกลมพัดแรง{p} แนะนำพักผ่อนอยู่ในบ้านปลอดภัยกว่า{np_}"
            return f"{day_label}ข้างนอกลมพัดแรงมาก แนะนำให้พักผ่อนทำกิจกรรมอยู่ข้างในบ้านปลอดภัยกว่า{p}"
        if temp and temp >= 35:
            if is_current:
                return f"ตอนนี้แดดร้อนมาก{p} ถ้าจะออกไปข้างนอกอย่าลืมจิบน้ำบ่อยๆ {np_}"
            return f"{day_label}อากาศร้อนมาก แนะนำให้อยู่ในร่ม และหมั่นจิบน้ำบ่อยๆ {np_}"
        if temp and temp <= 22:
            if is_current:
                return f"ตอนนี้อากาศเย็นสบาย แดดไม่ร้อน{p} เหมาะกับการเดินยืดเส้นยืดสาย{np_}"
            return f"{day_label}อากาศเย็นลงกว่าปกติ{p} อย่าลืมสวมเสื้อคลุมให้อุ่นๆ รักษาสุขภาพด้วย{np_}"
        if is_current:
            return f"ตอนนี้อากาศอบอุ่นสบาย{p} เดินออกกำลังกายได้เลย{np_}"
        return f"{day_label}อากาศแจ่มใสและเย็นสบาย{p} เหมาะกับการออกไปเดินยืดเส้นยืดสายรับลมข้างนอก{np_}"

    # ------------------------------------------------------------------
    # Rain analysis (wttr.in hourly data)
    # ------------------------------------------------------------------

    def _parse_rain_periods(self, hourly: list, is_today: bool = True) -> list:
        """
        Analyse wttr.in hourly slots to identify confirmed rain windows.

        wttr.in web UI uses ONE representative slot per display column:
          เย็น → slot 18h   (Evening)
          เช้า → slot 06h   (Morning)
          วัน  → slot 15h   (Afternoon — NOT 12h)
          กลางคืน → slot 21h   (Night)

        A column is rainy when its representative slot has chanceofrain ≥ 60 %.
        """
        slot_by_hour: dict[int, dict] = {
            int(h.get("time", "0")) // 100: h for h in hourly
        }

        _REPRESENTATIVE: list[tuple[str, int]] = [
            ("เย็น",      18),
            ("เช้า",       6),
            ("กลางวัน",  15),
            ("กลางคืน",  21),
        ]

        periods = []
        for period_name, rep_hour in _REPRESENTATIVE:
            h      = slot_by_hour.get(rep_hour, {})
            chance = int(h.get("chanceofrain", 0))
            precip = float(h.get("precipMM", 0))
            if chance >= 60:
                periods.append({
                    "time":   rep_hour,
                    "chance": chance,
                    "precip": precip,
                    "period": period_name,
                })
        return periods

    def _build_rain_answer(
        self, periods: list, day_label: str, p: str, np_: str
    ) -> str:
        """
        Convert a list of confirmed rain slots into a Thai advisory sentence.

        Decision table (after deduplication):
          • 0 periods                       → "ไม่น่าจะมีฝน"
          • ≥ 3 significant periods         → "ฝนทั้งวัน"
          • 4 columns hit, < 3 significant  → report significant periods only
          • < 4 columns hit, chance ≥ 70 %  → "มีโอกาสฝนตกสูงช่วง…"
          • < 4 columns hit, chance < 70 %  → "อาจมีฝนช่วง…"
        """
        # DEBUG: log all 4 representative slots — rainy (T) and dry (F) alike
        # so the output matches the format:
        #   [DEBUG] rain_periods | เย็น=T(100%,2.0mm) เช้า=T(100%,0.1mm) ...
        _REPRESENTATIVE_NAMES = ["เย็น", "เช้า", "กลางวัน", "กลางคืน"]
        _period_lookup = {pd["period"]: pd for pd in periods}
        _all_slot_debug = []
        for _pname in _REPRESENTATIVE_NAMES:
            if _pname in _period_lookup:
                pd = _period_lookup[_pname]
                _all_slot_debug.append(f"{_pname}=T({pd['chance']}%,{pd['precip']:.1f}mm)")
            else:
                _all_slot_debug.append(f"{_pname}=F")
        _rain_debug_str = " ".join(_all_slot_debug)
        logger.debug("[DEBUG] rain_periods | %s", _rain_debug_str)
        print(f"[DEBUG] rain_periods | {_rain_debug_str}", flush=True)
        
        if not periods:
            return f"{day_label}ไม่น่าจะมีฝน{p} ท้องฟ้าโปร่งดี{p}"

        seen: set = set()
        unique_periods = [
            pd for pd in periods
            if pd["period"] not in seen and not seen.add(pd["period"])  # type: ignore[func-returns-value]
        ]
        unique_period_names = [pd["period"] for pd in unique_periods]
        significant = [pd for pd in unique_periods if pd["precip"] >= self._SIGNIFICANT_PRECIP_MM]
        sig_names   = [pd["period"] for pd in significant]

        if len(unique_period_names) >= 4:
            if len(significant) >= 3:
                return f"{day_label}มีฝนทั้งวัน{p} ถ้าจะออกไปข้างนอกอย่าลืมพกร่ม{np_}"
            if significant:
                period_str = "และ".join(sig_names)
                max_chance = max(pd["chance"] for pd in significant)
                if max_chance >= 70:
                    return (
                        f"{day_label}มีโอกาสฝนตกสูงช่วง{period_str}{p} "
                        f"ถ้าจะออกไปข้างนอกอย่าลืมพกร่ม{np_}"
                    )
                return (
                    f"{day_label}อาจมีฝนช่วง{period_str}{p} "
                    f"ถ้าจะออกไปข้างนอกอย่าลืมพกร่ม{np_}"
                )
            return f"{day_label}อาจมีฝนประปรายเล็กน้อย{p} แต่ไม่น่าจะตกหนัก{np_}"

        period_str = "และ".join(unique_period_names)
        max_chance = max(pd["chance"] for pd in unique_periods)
        if max_chance >= 70:
            return f"{day_label}มีโอกาสฝนตกสูงช่วง{period_str}{p} ถ้าจะออกไปข้างนอกอย่าลืมพกร่ม{np_}"
        return f"{day_label}อาจมีฝนช่วง{period_str}{p} ถ้าจะออกไปข้างนอกอย่าลืมพกร่ม{np_}"

    # ------------------------------------------------------------------
    # Weather response builders (wttr.in)
    # ------------------------------------------------------------------

    def _build_current_weather_response(
        self,
        temp_c: int, humidity: int, desc_en: str,
        has_rain: bool, has_wind: bool, has_fog: bool,
        p: str, np_: str,
    ) -> str:
        """One-sentence current-condition advisory. Priority: rain > wind > fog > temp."""
        if has_rain:
            return f"ข้างนอกฝนตก พื้นลื่น{p} เวลาเดินก้าวช้าๆ และจับไม้เท้าให้มั่นคง{np_}"
        if has_wind:
            return f"ตอนนี้ข้างนอกลมพัดแรง{p} แนะนำพักผ่อนทำกิจกรรมอยู่ข้างในบ้านปลอดภัยกว่า{np_}"
        if has_fog:
            return f"ตอนนี้มีหมอกบางๆ{p} ขับรถระวังทัศนวิสัยด้วยนะ{np_}"
        if humidity >= 85:
            return f"ตอนนี้อากาศชื้นมาก{p} ดื่มน้ำบ่อยๆ และพักในที่ร่มถ้าออกไปข้างนอก{np_}"
        if temp_c >= 35:
            return f"ตอนนี้แดดร้อนมาก{p} ถ้าจะออกไปข้างนอกอย่าลืมจิบน้ำบ่อยๆ {np_}"
        if temp_c <= 22:
            return f"ตอนนี้อากาศเย็นสบาย แดดไม่ร้อน{p} เหมาะกับการเดินยืดเส้นยืดสาย{np_}"
        return f"ตอนนี้อากาศอบอุ่นสบาย{p} เดินออกกำลังกายได้เลย{np_}"

    def _build_day_overview_response(
        self,
        data: dict, day_idx: int, day_label: str,
        temp_c: int, humidity: int, desc_en: str,
        has_rain: bool, has_wind: bool, has_fog: bool,
        p: str, np_: str,
    ) -> str:
        """
        All-day weather advisory using hourly slot analysis.
        Priority: persistent fog > heavy humidity > rain > wind > hot > cold > clear.
        """
        try:
            hourly = data["weather"][day_idx]["hourly"]
        except (KeyError, IndexError):
            hourly = []

        # กรอง slot 0h ออกเมื่อเป็นวันนี้ เพราะ wttr.in slot 0h = เที่ยงคืนที่ผ่านมาแล้ว
        _is_today = (day_idx == 0)
        relevant_hourly = [
            h for h in hourly
            if not (_is_today and int(h.get("time", "0")) // 100 == 0)
        ]

        max_temp = min_temp = temp_c
        max_wind_kmph = 0

        for h in relevant_hourly:
            t_temp = int(h.get("tempC",         temp_c))
            t_wind = int(h.get("windspeedKmph", 0))
            max_temp      = max(max_temp,      t_temp)
            min_temp      = min(min_temp,      t_temp)
            max_wind_kmph = max(max_wind_kmph, t_wind)

        # ใช้ _parse_rain_periods เหมือนกับ path ถามฝนโดยตรง
        # เพื่อให้คำตอบสอดคล้องกัน ไม่ขัดแย้งกัน (ไม่ดู slot 0h)
        rain_period_dicts = self._parse_rain_periods(hourly, is_today=_is_today)
        rain_periods: List[str] = [pd["period"] for pd in rain_period_dicts]

        hourly_fog_count = sum(
            1 for h in hourly
            if re.search(r"\b(fog|mist|haze)\b",
                         h.get("weatherDesc", [{}])[0].get("value", "").lower())
        )
        day_has_persistent_fog = (
            hourly_fog_count > len(hourly) / 2 if hourly else has_fog
        )

        if day_has_persistent_fog and humidity >= 85:
            return f"{day_label}อากาศชื้นและมีหมอก{p} ถ้าต้องออกไปข้างนอกอย่าลืมใส่แมสก์และระวังพื้นลื่น{np_}"
        if humidity >= 90 and not has_rain and not rain_periods and not day_has_persistent_fog and max_temp < 36:
            return f"{day_label}อากาศอบอ้าวชื้นมาก{p} ดื่มน้ำบ่อยๆ และพักในที่ร่มถ้าออกไปข้างนอก{np_}"

        # ใช้ rain_periods จาก _parse_rain_periods เป็นตัวตัดสินเดียว
        # สอดคล้องกับ path ถามฝนโดยตรง และไม่นับ slot 0h (เที่ยงคืนที่ผ่านมา)
        if rain_periods:
            period_str = "และ".join(rain_periods)
            return f"{day_label}มีฝนช่วง{period_str}{p} ถ้าจะออกไปข้างนอกอย่าลืมพกร่ม{np_}"

        if has_wind or max_wind_kmph >= 40:
            return f"{day_label}ข้างนอกลมพัดแรงมาก แนะนำให้พักผ่อนทำกิจกรรมอยู่ข้างในบ้านปลอดภัยกว่า{p}"
        if max_temp >= 36:
            return f"{day_label}อากาศร้อนมาก แนะนำให้อยู่ในร่ม และหมั่นจิบน้ำบ่อยๆ {np_}"
        if min_temp <= 20:
            return f"{day_label}อากาศเย็นลงกว่าปกติ{p} อย่าลืมสวมเสื้อคลุมให้อุ่นๆ รักษาสุขภาพด้วย{np_}"
        return f"{day_label}อากาศแจ่มใสและเย็นสบาย{p} เหมาะกับการออกไปเดินยืดเส้นยืดสายรับลมข้างนอก{np_}"

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    def _extract_location_from_input(self, user_input: str) -> str:
        """Map Thai city names in user input to wttr.in-compatible English strings."""
        for thai_name, english_name in _LOCATION_MAP.items():
            if thai_name in user_input:
                return english_name
        return "Bangkok"

    def _extract_weather_condition(self, text: str) -> str:
        """Map an English weather description to a Thai condition label."""
        t = text.lower()
        if re.search(r"\b(heavy rain|moderate rain|torrential|shower|drizzle)\b", t): return "ฝน"
        if re.search(r"\bthunderstorm\b|พายุ", t):                                    return "พายุฝน"
        if re.search(r"\bpatchy rain|light rain\b", t):                               return "อาจมีฝนบางพื้นที่"
        if re.search(r"\bovercast\b", t):                                             return "ครึ้มฟ้า"
        if re.search(r"\bpartly cloudy|cloudy\b", t):                                 return "มีเมฆ"
        if re.search(r"\bsunny|clear\b|แดด", t):                                     return "แดดออก"
        if re.search(r"\bfog|mist\b|หมอก", t):                                       return "หมอก"
        if "ร้อน" in t or "hot" in t:                                                 return "ร้อน"
        if "เย็น" in t or "cold" in t:                                                return "เย็น"
        return "อากาศปกติ"

    @staticmethod
    def _hour_to_period(hour: int) -> str:
        """Map a local hour (0–23) to a Thai time-of-day label."""
        if 6 <= hour < 12:  return "เช้า"
        if 12 <= hour < 18: return "กลางวัน"
        if 18 <= hour < 21: return "เย็น"
        return "กลางคืน"

    @staticmethod
    def _hour_to_thai(hour: int) -> str:
        """Convert a 24h integer to a colloquial Thai time phrase."""
        if hour < 12:   return f"{hour} โมงเช้า"
        if hour == 12:  return "เที่ยงวัน"
        if hour < 19:   return f"บ่าย {hour - 12} โมง"
        return f"{hour - 18} ทุ่ม"

    def _generate_weather_advice(
        self, condition: str, temp: Optional[float], wind: float
    ) -> str:
        """Compose a short comma-joined advice string from weather parameters."""
        parts: List[str] = []
        if temp is not None:
            if temp >= 32: parts.append("ดื่มน้ำเยอะๆ")
            elif temp <= 15: parts.append("ใส่เสื้อให้พอ")
        if "ฝน" in condition:      parts.append("พกร่มไว้")
        elif "หมอก" in condition:  parts.append("ระวังการมองเห็น")
        elif "พายุ" in condition:  parts.append("หลีกเลี่ยงการออกไป")
        if wind > 30:              parts.append("ระวังลมแรง")
        return " ".join(parts)