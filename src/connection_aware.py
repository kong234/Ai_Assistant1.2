"""
connection_aware.py — TCS Companion Assistant: Hybrid I/O Provider

Provider matrix:
  STT  — primary:  Google Speech Recognition (requires internet)
          fallback: faster-whisper (local, CPU int8)
  TTS  — primary:  edge-tts / Microsoft Neural TTS (requires internet, no API key)
          fallback: transformers with facebook/mms-tts-tha (local, offline)
  LLM  — Ollama (local only, always offline)

Internet is probed once per call; Whisper and MMS TTS models are lazy-loaded
and cached for the process lifetime to avoid repeated cold-start latency.
"""

from __future__ import annotations

import asyncio
import io
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from typing import Optional, Tuple
from transformers import logging

# ---------------------------------------------------------------------------
# Windows console — must run before any Thai text is written to stdout/stderr.
# Reconfiguring the stream wrappers is only safe when the underlying buffer
# actually exists (pythonw.exe has no console and buffer is None).
# ---------------------------------------------------------------------------
if os.name == "nt":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if sys.stdout and sys.stdout.encoding != "utf-8" and hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    if sys.stderr and sys.stderr.encoding != "utf-8" and hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")


# ---------------------------------------------------------------------------
# Connectivity probe
# ---------------------------------------------------------------------------

_DNS_PROBE_HOST = "8.8.8.8"
_DNS_PROBE_PORT = 53
_DNS_PROBE_TIMEOUT_SECONDS = 2


def is_online() -> bool:
    """
    Return True when a TCP connection to a public DNS resolver succeeds.

    DNS port 53 is used because it responds to SYN without requiring a full
    HTTP handshake, making the probe ~10× faster than an HTTP HEAD request.
    Only used to gate STT/TTS provider selection; LLM always uses Ollama.
    """
    try:
        socket.setdefaulttimeout(_DNS_PROBE_TIMEOUT_SECONDS)
        with socket.create_connection((_DNS_PROBE_HOST, _DNS_PROBE_PORT)):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Connection status display
# ---------------------------------------------------------------------------

_LLM_MODEL_NAME = "scb10x/typhoon2.1-gemma3-4b"


def print_connection_status() -> None:
    """Print active provider selection to stdout for operator visibility."""
    online = is_online()
    net_label = "online" if online else "offline"
    stt_label = "Google Speech Recognition" if online else "faster-whisper (local)"
    tts_label = "edge-tts (Microsoft Neural)" if online else "MMS TTS (facebook/mms-tts-tha, local)"

    separator = "=" * 60
    print(f"\n{separator}")
    print(f"  Network : {net_label}")
    print(f"  STT     : {stt_label}")
    print(f"  TTS     : {tts_label}")
    print(f"  LLM     : Ollama {_LLM_MODEL_NAME} (always local)")
    print(f"{separator}\n")


# ---------------------------------------------------------------------------
# STT — Speech-to-Text
# ---------------------------------------------------------------------------

def transcribe_audio(filename: str) -> Tuple[str, float]:
    """
    Transcribe a WAV/FLAC audio file to Thai text.

    Returns:
        (text, confidence) — text is empty string on total failure.

    Provider waterfall:
        1. Google Speech Recognition when online (no API key required).
        2. faster-whisper as fallback when offline or when Google returns empty.
    """
    if is_online():
        text, confidence = _transcribe_google(filename)
        if text:
            return text, confidence
        # Google returned empty; do not probe connectivity again — go straight
        # to Whisper so the user is not blocked by a second round-trip.
        print("[STT] Google returned empty — falling back to Whisper")
        return _transcribe_whisper(filename)

    print("[STT] Offline — using Whisper")
    return _transcribe_whisper(filename)


# -- Google ----------------------------------------------------------------

# Thresholds tuned for elderly speakers: lower energy sensitivity,
# longer pause tolerance to avoid mid-sentence cutoffs.
_GOOGLE_ENERGY_THRESHOLD = 300
_GOOGLE_PAUSE_THRESHOLD = 1.0
_GOOGLE_NON_SPEAKING_DURATION = 0.8
_GOOGLE_AMBIENT_NOISE_DURATION = 0.3
_GOOGLE_CONFIDENCE = 0.90   # Google free endpoint returns no confidence score;
                             # this constant represents the empirical floor from
                             # internal testing on Thai speech.


def _transcribe_google(filename: str) -> Tuple[str, float]:
    """
    Transcribe using the Google Speech Recognition free endpoint via the
    ``speechrecognition`` library.

    Does not require an API key but is subject to Google's undocumented rate
    limits; treat 0.90 confidence as a conservative lower-bound estimate.
    """
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        recognizer.energy_threshold = _GOOGLE_ENERGY_THRESHOLD
        recognizer.pause_threshold = _GOOGLE_PAUSE_THRESHOLD
        recognizer.non_speaking_duration = _GOOGLE_NON_SPEAKING_DURATION

        with sr.AudioFile(filename) as source:
            recognizer.adjust_for_ambient_noise(source, duration=_GOOGLE_AMBIENT_NOISE_DURATION)
            audio = recognizer.record(source)

        text: str = recognizer.recognize_google(audio, language="th-TH")
        print(f"[STT Google] {text!r}")
        return text.strip(), _GOOGLE_CONFIDENCE

    except ImportError:
        print("[STT Google] 'speechrecognition' not installed — pip install speechrecognition")
        return "", 0.0
    except Exception as exc:
        print(f"[STT Google] {type(exc).__name__}: {exc}")
        return "", 0.0
    finally:
        _safe_remove(filename)


# -- Whisper (lazy-loaded singleton) ---------------------------------------

_whisper_model: Optional[object] = None
_whisper_lock = threading.Lock()

_WHISPER_MODEL_SIZE = "small"
_WHISPER_CONFIDENCE = 0.82   # Empirical average for Thai on the small model.


def _get_whisper_model() -> Optional[object]:
    """
    Return the cached WhisperModel instance, initialising it on first call.

    A module-level lock prevents duplicate initialisation under concurrent
    calls, which can happen when multiple audio segments arrive in quick
    succession.
    
    In offline mode, attempts to load from local cache with local_files_only=True
    to prevent downloading from internet.
    """
    global _whisper_model

    if _whisper_model is not None:
        return _whisper_model

    with _whisper_lock:
        # Double-checked locking: another thread may have initialised the
        # model while this thread was waiting for the lock.
        if _whisper_model is not None:
            return _whisper_model
        try:
            from faster_whisper import WhisperModel

            print(f"[STT Whisper] Loading '{_WHISPER_MODEL_SIZE}' model (first call only)…")
            
            # Offline mode: try local cache first with local_files_only=True
            try:
                print("[STT Whisper] Attempting to load from local cache (offline mode)…")
                
                # Suppress all warnings during model loading
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    
                    _whisper_model = WhisperModel(
                        _WHISPER_MODEL_SIZE, 
                        device="cpu", 
                        compute_type="int8",
                        local_files_only=True,
                    )
                print("[STT Whisper] Model loaded from local cache")
            except Exception as local_exc:
                # If local cache fails and online is available, download
                if is_online():
                    print(f"[STT Whisper] Local cache unavailable ({local_exc}) — downloading from internet…")
                    _whisper_model = WhisperModel(
                        _WHISPER_MODEL_SIZE, 
                        device="cpu", 
                        compute_type="int8"
                    )
                    print("[STT Whisper] Model downloaded and cached")
                else:
                    print(f"[STT Whisper] Offline and no local cache available: {local_exc}")
                    raise
            
            print("[STT Whisper] Model ready")
        except ImportError:
            print("[STT Whisper] 'faster-whisper' not installed — pip install faster-whisper")
        except Exception as exc:
            print(f"[STT Whisper] Failed to load model: {exc}")

    return _whisper_model


def _transcribe_whisper(filename: str) -> Tuple[str, float]:
    """Transcribe using faster-whisper (CPU int8, local, no internet required)."""
    model = _get_whisper_model()
    if model is None:
        _safe_remove(filename)
        return "", 0.0
    try:
        segments, _ = model.transcribe(filename, language="th")
        text = "".join(seg.text for seg in segments).strip()
        print(f"[STT Whisper] {text!r}")
        return text, _WHISPER_CONFIDENCE
    except Exception as exc:
        print(f"[STT Whisper] {type(exc).__name__}: {exc}")
        return "", 0.0
    finally:
        _safe_remove(filename)


# ---------------------------------------------------------------------------
# TTS — Text-to-Speech
# ---------------------------------------------------------------------------

_EDGE_VOICES: dict[str, str] = {
    "female": "th-TH-PremwadeeNeural",
    "male":   "th-TH-NiwatNeural",
}
# Slowed by 35 % from the neutral rate; keeps pace appropriate for elderly
# listeners without requiring per-call configuration.
_EDGE_RATE = "-35%"


def speak_text(text: str, voice_gender: str = "female") -> None:
    """
    Synthesise ``text`` to audio and block until playback completes.

    Provider waterfall:
        1. edge-tts (online, Microsoft Neural — best Thai quality).
        2. MMS TTS (offline fallback, local VITS using transformers).
    """
    if not is_online():
        print("[TTS] Offline — falling back to MMS TTS")
        _speak_mms_tts(text, voice_gender)
        return

    try:
        # asyncio.run() creates a new event loop; if a loop is already running
        # (Jupyter, some test runners) it raises RuntimeError — caught below.
        asyncio.run(_speak_edge_tts(text, voice_gender))
    except RuntimeError:
        # Existing event loop detected; schedule as a coroutine instead.
        try:
            loop = asyncio.get_event_loop()
            loop.run_until_complete(_speak_edge_tts(text, voice_gender))
        except Exception as exc:
            print(f"[TTS] asyncio scheduling failed ({exc}) — using MMS TTS")
            _speak_mms_tts(text, voice_gender)


async def _speak_edge_tts(text: str, voice_gender: str = "female") -> None:
    """
    Synthesise speech via edge-tts and play back the resulting MP3.

    Uses a NamedTemporaryFile in the system temp directory to avoid
    collisions and permission issues. Falls back to MMS TTS on any failure.
    """
    tmp_file = None
    try:
        import edge_tts

        # Create temp file in system temp directory (automatically cleaned by OS)
        tmp_file = tempfile.NamedTemporaryFile(mode='wb', suffix='.mp3', delete=False)
        tmp_path = tmp_file.name
        tmp_file.close()  # Close to allow edge-tts to write

        voice = _EDGE_VOICES.get(voice_gender, _EDGE_VOICES["female"])

        communicate = edge_tts.Communicate(text, voice, rate=_EDGE_RATE)
        await communicate.save(tmp_path)

        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            _play_audio_file(tmp_path)
        else:
            # edge-tts can produce a zero-byte file when the service is
            # temporarily unavailable without raising an exception.
            print("[TTS edge-tts] Empty output file — falling back to MMS TTS")
            _safe_remove(tmp_path)
            _speak_mms_tts(text, voice_gender)

    except ImportError:
        print("[TTS edge-tts] 'edge-tts' not installed — pip install edge-tts")
        if tmp_file:
            _safe_remove(tmp_file.name)
        _speak_mms_tts(text, voice_gender)
    except Exception as exc:
        print(f"[TTS edge-tts] {type(exc).__name__}: {exc} — falling back to MMS TTS")
        if tmp_file:
            _safe_remove(tmp_file.name)
        _speak_mms_tts(text, voice_gender)


# -- Meta MMS TTS (lazy-loaded singleton) ----------------------------------

_mms_model: Optional[object] = None
_mms_tokenizer: Optional[object] = None
_mms_lock = threading.Lock()

_MMS_MODEL_ID = "facebook/mms-tts-tha"
_MMS_LOCAL_PATH = os.path.expanduser("~/.cache/huggingface/hub/models--facebook--mms-tts-tha")


def _get_mms_model() -> Tuple[Optional[object], Optional[object]]:
    """
    Return the cached VitsModel and AutoTokenizer instances, initialising
    them on first call to prevent blocking on every offline TTS request.
    
    In offline mode, attempts to load from local cache first with 
    local_files_only=True to avoid downloading from internet.
    """
    global _mms_model, _mms_tokenizer

    if _mms_model is not None and _mms_tokenizer is not None:
        return _mms_model, _mms_tokenizer

    with _mms_lock:
        if _mms_model is not None and _mms_tokenizer is not None:
            return _mms_model, _mms_tokenizer
        try:
            from transformers import VitsModel, AutoTokenizer
            import torch

            print(f"[TTS MMS] Loading '{_MMS_MODEL_ID}' model (first call only)…")
            
            # Offline mode: try local cache first with local_files_only=True
            # This prevents downloading from internet if model is already cached
            try:
                print("[TTS MMS] Attempting to load from local cache (offline mode)…")
                
                # Suppress all warnings during model loading — these are known/harmless
                # (weights format mismatch: old checkpoint weight_g/v → new parametrizations)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    
                    _mms_tokenizer = AutoTokenizer.from_pretrained(
                        _MMS_MODEL_ID,
                        local_files_only=True,
                        cache_dir=os.path.dirname(_MMS_LOCAL_PATH)
                    )
                    _mms_model = VitsModel.from_pretrained(
                        _MMS_MODEL_ID,
                        local_files_only=True,
                        cache_dir=os.path.dirname(_MMS_LOCAL_PATH)
                    )
                print("[TTS MMS] Model loaded from local cache")
            except Exception as local_exc:
                # If local cache fails and online is available, try downloading
                if is_online():
                    print(f"[TTS MMS] Local cache unavailable ({local_exc}) — downloading from internet…")
                    _mms_tokenizer = AutoTokenizer.from_pretrained(_MMS_MODEL_ID)
                    _mms_model = VitsModel.from_pretrained(_MMS_MODEL_ID)
                    print("[TTS MMS] Model downloaded and cached")
                else:
                    # Offline and no local cache
                    print(f"[TTS MMS] Offline and no local cache available: {local_exc}")
                    raise
            
            print("[TTS MMS] Model ready")
        except ImportError:
            print("[TTS MMS] 'transformers' or 'torch' not installed — pip install transformers torch scipy")
        except Exception as exc:
            print(f"[TTS MMS] Failed to load model: {exc}")

    return _mms_model, _mms_tokenizer


def _speak_mms_tts(text: str, voice_gender: str = "male") -> None:
    """
    Local TTS via transformers (facebook/mms-tts-tha) — offline fallback.

    Meta MMS uses the VITS architecture, which provides high-quality,
    natural-sounding Thai speech locally without requiring internet access.
    The official Thai model supports only male voice; requests for female
    voice are intercepted with a polite offline status notification.
    """
    model, tokenizer = _get_mms_model()
    if model is None or tokenizer is None:
        print(f"[TTS] TEXT ONLY: {text}")
        return

    # Handle graceful offline fallback for female voice requests
    if voice_gender == "female":
        apology_msg = "ขออภัยครับ ระบบเสียงผู้หญิงไม่พร้อมใช้งานในโหมดออฟไลน์ ขออนุญาตใช้เสียงผู้ชายแทนนะครับ"
        print(f"[TTS MMS] {apology_msg}")
        text = f"{apology_msg} {text}"

    tmp_file = None
    try:
        import torch
        import scipy.io.wavfile

        # Create temp file in system temp directory (automatically cleaned by OS)
        tmp_file = tempfile.NamedTemporaryFile(mode='wb', suffix='.wav', delete=False)
        tmp_path = tmp_file.name
        tmp_file.close()  # Close to allow scipy to write

        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs)
            waveform = output.waveform[0].numpy()

        scipy.io.wavfile.write(tmp_path, rate=model.config.sampling_rate, data=waveform)

        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            _play_audio_file(tmp_path)

    except Exception as exc:
        print(f"[TTS MMS] {type(exc).__name__}: {exc}")
        print(f"[TTS] TEXT ONLY: {text}")
        if tmp_file:
            _safe_remove(tmp_file.name)


# ---------------------------------------------------------------------------
# Audio Playback
# ---------------------------------------------------------------------------

def _play_audio_file(filename: str) -> None:
    """
    Play an audio file and block until playback finishes.

    Tries sounddevice + soundfile first (cross-platform, low latency).
    Falls back to OS-native player commands if sounddevice is unavailable,
    which is common on headless/embedded deployments.
    """
    try:
        import sounddevice as sd
        import soundfile as sf

        data, samplerate = sf.read(filename)
        sd.play(data, samplerate)
        sd.wait()
        return
    except Exception:
        pass  # sounddevice unavailable — try OS player below

    try:
        if sys.platform == "darwin":
            subprocess.run(["afplay", filename], check=True)
        elif sys.platform.startswith("linux"):
            # mpg123 handles MP3; aplay is PCM/WAV only
            player = "mpg123" if filename.endswith(".mp3") else "aplay"
            subprocess.run([player, filename], check=True)
        elif sys.platform == "win32":
            # Use Windows Media Player via VBScript to play and wait for completion
            if filename.endswith(".mp3"):
                # Create VBScript to play audio and wait for it to finish
                vbs_script = f"""
Set objWMP = CreateObject("WMPlayer.OCX")
Set objPlaylist = objWMP.playlistCollection.newPlaylist("")
objWMP.currentPlaylist = objPlaylist
objPlaylist.appendItem(objWMP.mediaCollection.add("{filename}"))
objWMP.controls.play()
While objWMP.playState = 3
    WScript.Sleep 100
Wend
"""
                vbs_path = os.path.join(tempfile.gettempdir(), f"play_{int(time.time() * 1000)}.vbs")
                try:
                    with open(vbs_path, 'w', encoding='utf-8') as f:
                        f.write(vbs_script)
                    subprocess.run(["cscript", vbs_path], check=True, 
                                 capture_output=True, timeout=30)
                finally:
                    _safe_remove(vbs_path)
            else:
                # WAV files: use winsound (synchronous)
                import winsound
                winsound.PlaySound(filename, winsound.SND_FILENAME)
    except Exception as exc:
        print(f"[Audio] Playback failed: {exc} — text-only mode")
        # Do not re-raise; a missing audio device must not crash the assistant.
    finally:
        # Clean up audio file after playback is complete
        _safe_remove(filename)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _safe_remove(filename: str) -> bool:
    """Delete a temporary file, silently ignoring all OS-level errors.
    
    Attempts multiple times with small delays to handle cases where file
    handles are still open (common on Windows with media players).
    
    Returns True if the file was successfully deleted, False if it still exists.
    """
    if not filename or not os.path.exists(filename):
        return True  # File doesn't exist or path is empty — success
    
    # Retry up to 5 times with 100ms delay between attempts
    for attempt in range(5):
        try:
            os.remove(filename)
            return True  # Success
        except OSError:
            if attempt < 4:  # Don't sleep on the last attempt
                time.sleep(0.1)  # 100ms delay before retry
    
    # File could not be deleted after 5 attempts
    return False