"""
Demo entry-point: TCS Companion Assistant (Project ElderVoice)

Responsibilities:
    - Bootstrap the assistant (offline-aware)
    - Own the CLI input loop (voice / text)
    - Handle emergency-mode branching before forwarding input to the orchestrator

This module is intentionally thin: all routing, safety, and session logic
lives in the orchestrator and its sub-components. demo.py only handles
I/O and the emergency UX state machine.
"""

import asyncio
import os
import re
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr

# ---------------------------------------------------------------------------
# Environment bootstrap — must happen before any src import so that config
# modules that read os.environ at import time get the correct values.
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path)
except ImportError:
    pass  # dotenv is optional; production deployments inject env vars directly

sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.connection_aware import (
    print_connection_status,
    speak_text as ca_speak,
    transcribe_audio as ca_transcribe,
)
from src.config import RouteType

try:
    from src.pipeline import TCSCompanionAssistant
except ImportError:
    print("[ERROR] ไม่พบโมดูล src.pipeline โปรดตรวจสอบโครงสร้างโฟลเดอร์")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SAMPLE_RATE_HZ: int = 16_000        # 16 kHz is sufficient for Thai speech; lower than
                                      # 44.1 kHz reduces buffer pressure on the Pi
_CHUNK_DURATION_S: float = 0.1       # 100 ms chunks balance latency and CPU usage
_SILENCE_CUTOFF_S: float = 1.5       # Stop recording after 1.5 s of post-speech silence
_DEFAULT_SILENCE_THRESHOLD: int = 500
_MAX_RECORD_DURATION_S: int = 10

_TEMP_AUDIO_FILE: str = "temp_mic.wav"

# Thai digit → Arabic digit for the emergency counting check.
_THAI_DIGIT_MAP: dict[str, str] = {
    "หนึ่ง": "1", "สอง": "2", "สาม": "3", "สี่": "4", "ห้า": "5",
}

_EXIT_KEYWORDS: frozenset[str] = frozenset({"exit", "quit", "ออก"})


# ---------------------------------------------------------------------------
# Voice setup
# ---------------------------------------------------------------------------

def select_voice_gender() -> str:
    """
    Prompt the user to choose a TTS voice gender.

    Loops until a valid choice is made so that the rest of the program can
    treat voice_gender as a guaranteed non-None string.
    """
    while True:
        print("\n" + "=" * 60)
        print("[VOICE] เลือกเพศของเสียง Assistant:")
        print("  [1] Female — ผู้หญิง (ตอบด้วย 'ค่ะ')")
        print("  [2] Male   — ผู้ชาย  (ตอบด้วย 'ครับ')")
        choice = input("\n[INPUT] กรุณาเลือก (1 หรือ 2): ").strip()

        if choice == "1":
            return "female"
        if choice == "2":
            return "male"
        print("[ERROR] โปรดเลือก 1 หรือ 2")


def _polite_particle(voice_gender: str) -> str:
    """Return the Thai polite particle matching the chosen voice gender."""
    return "ค่ะ" if voice_gender == "female" else "ครับ"


# ---------------------------------------------------------------------------
# Audio recording
# ---------------------------------------------------------------------------

def record_with_silence_detection(
    duration: int = _MAX_RECORD_DURATION_S,
    silence_threshold: int = _DEFAULT_SILENCE_THRESHOLD,
) -> str | None:
    """
    Record from the microphone until post-speech silence or max duration.

    Uses sd.InputStream (not sd.rec) so the stream stays open continuously.
    This avoids the device re-open latency that caused mic hangs on embedded
    hardware during earlier testing.

    Returns:
        Path to the written WAV file, or None on hardware / write failure.
    """
    chunk_size = int(_SAMPLE_RATE_HZ * _CHUNK_DURATION_S)
    max_chunks = int(duration / _CHUNK_DURATION_S)

    chunks: list[np.ndarray] = []
    silence_accumulated_s: float = 0.0
    has_speech: bool = False
    peak_amplitude: int = 0

    print("\n[MIC] ไมค์พร้อมแล้ว! พูดได้เลย...")

    try:
        with sd.InputStream(samplerate=_SAMPLE_RATE_HZ, channels=1, dtype="int16") as stream:
            for _ in range(max_chunks):
                chunk, _ = stream.read(chunk_size)
                chunks.append(chunk)

                amplitude = int(np.max(np.abs(chunk)))
                peak_amplitude = max(peak_amplitude, amplitude)

                if amplitude > silence_threshold:
                    has_speech = True
                    silence_accumulated_s = 0.0
                    print(f"  [AUDIO] เสียง: {amplitude:5d}  ", end="\r")
                elif has_speech:
                    # Only count silence after speech has been detected;
                    # pre-speech silence should not trigger early termination.
                    silence_accumulated_s += _CHUNK_DURATION_S
                    print(f"  [SILENT] เงียบ: {silence_accumulated_s:.1f}s  ", end="\r")
                    if silence_accumulated_s >= _SILENCE_CUTOFF_S:
                        print("\n[DONE] หยุดพูดแล้ว บันทึกเสร็จ")
                        break

        print(f"\n[STATS] ระดับเสียงสูงสุด: {peak_amplitude}")

        if not chunks:
            return None

        recording = np.concatenate(chunks, axis=0)
        sf.write(_TEMP_AUDIO_FILE, recording, _SAMPLE_RATE_HZ)
        return _TEMP_AUDIO_FILE

    except Exception as exc:
        print(f"[ERROR] ระบบไมค์มีปัญหา: {exc}")
        if os.path.exists(_TEMP_AUDIO_FILE):
            os.remove(_TEMP_AUDIO_FILE)
        return None


# ---------------------------------------------------------------------------
# Speech-to-text
# ---------------------------------------------------------------------------

def transcribe_audio(filename: str) -> tuple[str, float]:
    """
    Transcribe a WAV file to Thai text via Google STT.

    Always cleans up the temp file in the finally block so that a failed
    recognition does not leave stale audio on disk.

    Returns:
        (transcript, confidence) — confidence is a fixed 0.85 because the
        Google STT free tier does not expose per-utterance confidence scores.
        Returning 0.0 on failure lets the router classify it as low-confidence.
    """
    try:
        recognizer = sr.Recognizer()
        with sr.AudioFile(filename) as source:
            audio = recognizer.record(source)
        text: str = recognizer.recognize_google(audio, language="th-TH")
        return text, 0.85
    except sr.UnknownValueError:
        return "", 0.0
    except Exception as exc:
        print(f"[ERROR] STT error: {exc}")
        return "", 0.0
    finally:
        if os.path.exists(filename):
            os.remove(filename)


# ---------------------------------------------------------------------------
# Emergency assessment
# ---------------------------------------------------------------------------

def _normalise_digits(text: str) -> str:
    """
    Replace Thai digit words with their Arabic equivalents.

    Performed as a pre-processing step so that the digit-boundary regex
    operates uniformly on ASCII digits regardless of input language.
    """
    for thai, arabic in _THAI_DIGIT_MAP.items():
        text = text.replace(thai, f" {arabic} ")
    return text


def check_count_response(user_input: str) -> bool:
    """
    Return True if the user successfully counted 1–5 (at least 4 of 5).

    Uses word-boundary-aware matching to prevent "134" from satisfying
    multiple digits simultaneously.
    """
    normalised = _normalise_digits(user_input)

    found: set[str] = {
        digit
        for digit in ("1", "2", "3", "4", "5")
        if re.search(rf"(?<!\d){re.escape(digit)}(?!\d)", normalised)
    }

    print(f"[INFO] ตรวจพบตัวเลข: {sorted(found)}")
    return len(found) >= 4


def handle_emergency_response(user_input: str, voice_gender: str) -> bool:
    """
    Evaluate the user's response to the emergency counting prompt.

    Returns:
        True  — user counted correctly; system returns to normal mode.
        False — escalation required.
    """
    p = _polite_particle(voice_gender)

    if check_count_response(user_input):
        print("\n[SUCCESS] นับได้ครบ กลับสู่โหมดปกติ")
        ca_speak(
            f"ดีใจที่ได้ยินว่าคุณปกติดี{p} ถ้าต้องการความช่วยเหลืออีก พูดได้เลยนะ{p}",
            voice_gender=voice_gender,
        )
        return True

    print("\n[EMERGENCY] นับไม่ครบ หรือไม่ตอบสนอง — Escalate")
    ca_speak(
        f"กำลังติดต่อผู้ดูแลของคุณทันที{p} กรุณารักษาท่าทีให้ปลอดภัยไว้ก่อนนะ{p}",
        voice_gender=voice_gender,
    )
    print("[ESCALATE] ติดต่อผู้ดูแล...")
    return False


# ---------------------------------------------------------------------------
# Input acquisition (voice / text)
# ---------------------------------------------------------------------------

def _acquire_voice_input(voice_gender: str, emergency_mode: bool) -> tuple[str, float]:
    """
    Record and transcribe a single voice utterance.

    Returns:
        (transcript, stt_confidence).
        On recording or transcription failure, speaks an appropriate error
        and returns ("", 0.0) so the caller can decide how to proceed.
    """
    if emergency_mode:
        print("\n[EMERGENCY] เปิดไมค์รอฟังคำตอบ...")

    p = _polite_particle(voice_gender)
    filename = record_with_silence_detection()

    if filename is None:
        msg = f"ขออภัย{p} ไมค์ไม่พร้อม กรุณาลองใหม่{p}"
        print(f"\n[WARNING] {msg}")
        ca_speak(msg, voice_gender=voice_gender)
        return "", 0.0

    print("[PROCESSING] ประมวลผลเสียง...")
    text, confidence = ca_transcribe(filename)

    if not text:
        msg = f"ขออภัย{p} เสียงไม่ชัดนัก ลองพูดใหม่อีกครั้งได้ไหม{p}"
        print(f"[ERROR] {msg}")
        ca_speak(msg, voice_gender=voice_gender)
        return "", 0.0

    print(f"[USER] คุณ (พูด): {text}")
    return text, confidence


def _acquire_text_input(voice_gender: str, emergency_mode: bool) -> str | None:
    """
    Read a line of text from stdin.

    Returns:
        The stripped input string, or None to signal the caller to break the
        main loop (user requested exit).
    Raises:
        Nothing — KeyboardInterrupt is caught internally and treated as an
        empty emergency response so the escalation path is always exercised.
    """
    if emergency_mode:
        print("\n[EMERGENCY] พิมพ์คำตอบได้เลย (นับ 1 ถึง 5):")
        try:
            return input("[USER] คุณ: ").strip()
        except KeyboardInterrupt:
            print("\n[INFO] ยกเลิก")
            return ""

    text = input("\n[USER] คุณ (พิมพ์): ").strip()
    if text.lower() in _EXIT_KEYWORDS:
        return None  # Sentinel: caller should exit the loop
    return text


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _initialise_assistant(voice_gender: str) -> "TCSCompanionAssistant":
    """
    Construct and return a ready-to-use assistant instance.

    Clears any sessions left over from a previous run in the same process.
    Exits the process on failure — the assistant is non-optional for the demo.
    """
    try:
        assistant = TCSCompanionAssistant(
            voice_gender=voice_gender,
        )
        # Wipe any sessions that survived from a previous run in this process;
        # the session manager is in-process and does not auto-clear on restart.
        assistant.session_manager.clear_all_sessions()
        print("[SUCCESS] Assistant initialized!")
        return assistant
    except Exception as exc:
        print(f"[ERROR] Error initializing assistant: {exc}")
        sys.exit(1)


def main() -> None:
    print("=" * 60)
    print("[SYSTEM] TCS Companion Assistant")
    print("=" * 60)
    print_connection_status()

    voice_gender = select_voice_gender()
    assistant = _initialise_assistant(voice_gender)

    # session_id starts as None; the orchestrator creates and returns a real
    # ID on the first turn so we do not pre-create orphaned sessions.
    session_id: str | None = None
    emergency_mode: bool = False
    input_mode: str | None = None  # Persists across turns so emergency mode
                                   # reuses the same modality the user chose.

    while True:

        # ------------------------------------------------------------------
        # Mode selection (skipped during emergency to avoid breaking flow)
        # ------------------------------------------------------------------
        if not emergency_mode:
            print("\n" + "=" * 40)
            print("เลือกวิธีพูดคุย:")
            print("  [1] [VOICE] พูดด้วยไมค์")
            print("  [2] [TEXT]  พิมพ์ข้อความ")
            print("  [0] [EXIT]  ออกจากโปรแกรม")

            input_mode = input("\n[INPUT] กรุณากดเลือก (1, 2 หรือ 0): ").strip()

            if input_mode == "0":
                print("[INFO] บ๊ายบายครับ")
                break
            if input_mode not in ("1", "2"):
                continue

        mode = input_mode  # In emergency mode, mode is unchanged from last selection

        # ------------------------------------------------------------------
        # Acquire user input
        # ------------------------------------------------------------------
        user_input: str = ""
        stt_conf: float = 0.95

        if mode == "1":
            user_input, stt_conf = _acquire_voice_input(voice_gender, emergency_mode)

        elif mode == "2":
            result = _acquire_text_input(voice_gender, emergency_mode)
            if result is None:
                break  # User typed an exit keyword
            user_input = result

        # ------------------------------------------------------------------
        # Empty input handling
        # ------------------------------------------------------------------
        if not user_input:
            if emergency_mode:
                p = _polite_particle(voice_gender)
                msg = f"กรุณาตอบคำถามหนูสิ{p}"
                print(f"\n[WARNING] {msg}")
                ca_speak(msg, voice_gender=voice_gender)
                handle_emergency_response("", voice_gender)
                emergency_mode = False
            continue

        # ------------------------------------------------------------------
        # Emergency branch — assess counting response; skip the LLM entirely
        # ------------------------------------------------------------------
        if emergency_mode:
            handle_emergency_response(user_input, voice_gender)
            emergency_mode = False
            continue

        # ------------------------------------------------------------------
        # Normal branch — forward to orchestrator
        # ------------------------------------------------------------------
        try:
            result = assistant.process_user_input(
                user_input=user_input,
                session_id=session_id,
                stt_confidence=stt_conf,
            )

            if result.success:
                print(f"\n[ASSISTANT] {result.response}")
                print(f"[ROUTE] {result.route_decision.route.value}")
                session_id = result.session_id

                if input_mode in ("1", "2"):
                    ca_speak(result.response, voice_gender=voice_gender)

                if result.emergency:
                    emergency_mode = True
                    p = _polite_particle(voice_gender)
                    print(f"\n[EMERGENCY MODE] กรุณานับ 1 ถึง 5 {p}")
            else:
                print(f"\n[ERROR] {result.error}")

        except Exception as exc:
            print(f"\n[ERROR] Error processing input: {exc}")


if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("[WARNING] ไม่พบ GEMINI_API_KEY ในไฟล์ .env")
        print()
    main()