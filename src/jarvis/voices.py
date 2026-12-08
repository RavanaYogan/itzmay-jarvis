"""Text-to-speech voices. JARVIS_VOICE in .env picks one:

  stock  (default)  open-source male voice (Kokoro), runs locally on the CPU, no server needed
  clone             my cloned voice through the GPT-SoVITS server (python -m jarvis.voice_server)

Stock voice options: KOKORO_VOICE (am_michael, am_adam, am_eric, am_liam, am_onyx, bm_george,
bm_lewis, bm_daniel ...; am_ = American, bm_ = British) and VOICE_SPEED (1.0 = normal).
VOICE_FX=ultron (default) runs the voice through an "Ultron" effect: pitched down, a metallic double
and a touch of room, so it sounds like a powerful machine. VOICE_FX=off gives the plain voice.
"""

import io
import logging
import os
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from dotenv import load_dotenv
from kokoro_onnx import Kokoro

from jarvis import ROOT

log = logging.getLogger(__name__)

KOKORO_DIR = ROOT / "engines" / "kokoro"
TTS_URL = "http://127.0.0.1:9880"
# Ultron effect: how much slower the audio plays (0.85 = pitch down ~2.8 semitones, formants too, so the
# voice sounds bigger, not just lower) and how much faster to generate to keep the pace natural
ULTRON_DEPTH = 0.85
ULTRON_PACE = 1.1


def ultron_fx(audio: np.ndarray, sr: int, depth: float = ULTRON_DEPTH) -> np.ndarray:
    """Make a voice sound like a powerful machine: deeper, metallic, with a short room behind it."""
    audio = audio.astype(np.float32)
    # 1. deeper: play it slower (pitch and formants drop together)
    n = int(len(audio) / depth)
    x = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    t = np.arange(n, dtype=np.float32)
    # 2. metallic double: a copy 8 ms behind (comb) plus a slowly wobbling copy (chorus) for the inhuman shimmer
    comb = np.interp(t - 0.008 * sr, t, x)
    chorus = np.interp(t - sr * (0.012 + 0.0025 * np.sin(2 * np.pi * 0.4 * t / sr)), t, x)
    x = x + 0.35 * comb + 0.25 * chorus
    # 3. growl: light saturation adds harmonics and presence
    x = np.tanh(1.6 * x) / np.tanh(1.6)
    # 4. room: a few decaying early reflections
    for delay_s, gain in ((0.045, 0.22), (0.095, 0.14), (0.17, 0.08)):
        d = int(delay_s * sr)
        x[d:] += gain * x[:-d]
    peak = np.max(np.abs(x)) or 1.0
    return (0.9 * x / peak).astype(np.float32)


def pick_reference(lang: str = "en") -> tuple[str, str]:
    """Longest clean clip of my voice (GPT-SoVITS wants a 3-10 s reference)."""
    best = ("", "", 0.0)
    for line in (ROOT / "data/voice" / lang / "train.list").read_text(encoding="utf-8").splitlines():
        path, _, _, text = line.split("|", 3)
        d = sf.info(path).duration
        if best[2] < d <= 10:
            best = (path, text, d)
    return best[0], best[1]


class StockVoice:
    """Kokoro (Apache-2.0): about 1 s to make 3 s of speech on the CPU."""

    name = "stock"

    def __init__(self, voice: str = "am_michael", speed: float = 1.0, fx: str = "off", model: Kokoro | None = None) -> None:
        self.voice, self.speed, self.fx = voice, speed, fx
        self.lang = "en-gb" if voice.startswith("b") else "en-us"
        self.model = model or Kokoro(str(KOKORO_DIR / "kokoro-v1.0.onnx"), str(KOKORO_DIR / "voices-v1.0.bin"))
        self.label = f"Kokoro {voice}" + (f" + {fx} effect" if fx != "off" else "")

    def ready(self) -> bool:
        return True

    def synth(self, text: str) -> tuple[np.ndarray, int] | None:
        if self.fx == "ultron":  # generate a little faster, the effect slows it down again
            audio, sr = self.model.create(text, voice=self.voice, speed=self.speed * ULTRON_PACE, lang=self.lang)
            return ultron_fx(audio, sr), sr
        audio, sr = self.model.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
        return audio, sr


class CloneVoice:
    """My trained voice, served by GPT-SoVITS api_v2 on port 9880."""

    name = "clone"

    def __init__(self) -> None:
        self.ref_path, self.ref_text = pick_reference()
        self.label = f"Cloned voice ({Path(self.ref_path).name or 'no reference'})"

    def ready(self) -> bool:
        try:
            requests.get(f"{TTS_URL}/docs", timeout=2)
            return True
        except requests.RequestException:
            log.warning("Voice server not running - replies will be text only. Start: uv run python -m jarvis.voice_server")
            return False

    def synth(self, text: str) -> tuple[np.ndarray, int] | None:
        # long timeout: the server's first request warms up for up to a minute
        r = requests.post(f"{TTS_URL}/tts", timeout=180, json={
            "text": text, "text_lang": "en", "ref_audio_path": self.ref_path,
            "prompt_text": self.ref_text, "prompt_lang": "en", "text_split_method": "cut5",
            "media_type": "wav", "speed_factor": 1.0, "temperature": 0.8, "top_k": 15,
        })
        if r.status_code != 200:
            log.error("Voice server error %s: %s", r.status_code, r.text[:200])
            return None
        audio, sr = sf.read(io.BytesIO(r.content), dtype="float32")
        return audio, sr


def make_voice() -> StockVoice | CloneVoice:
    load_dotenv(ROOT / ".env")
    kind = os.getenv("JARVIS_VOICE", "stock").strip().lower()
    voice = CloneVoice() if kind == "clone" else StockVoice(os.getenv("KOKORO_VOICE", "am_onyx"),
                                                            float(os.getenv("VOICE_SPEED", "1.0")),
                                                            os.getenv("VOICE_FX", "ultron").strip().lower())
    log.info("Voice: %s", voice.label)
    return voice


def make_chat_voice(base: StockVoice | CloneVoice) -> StockVoice:
    """The chat character's own voice: a man's Kokoro voice (CHAT_VOICE, plain, no effect), sharing the loaded model."""
    voice = StockVoice(os.getenv("CHAT_VOICE", "am_michael").strip() or "am_michael",
                       float(os.getenv("CHAT_VOICE_SPEED", "1.0")), "off",
                       base.model if isinstance(base, StockVoice) else None)
    log.info("Chat voice: %s", voice.label)
    return voice
