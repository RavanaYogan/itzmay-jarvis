"""Live mic meter: run `uv run python -m jarvis.mic_check`, stay quiet, then talk."""

import logging
import sys
import time

import numpy as np
import sounddevice as sd

from jarvis.log import setup_logging

log = logging.getLogger(__name__)

SR = 48000
BLOCK = 1200  # 25 ms


def db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)


def bar(level: float) -> str:
    n = int(max(0, min(60, (level + 70) * 1)))  # -70 dBFS .. -10 dBFS
    return "#" * n + "." * (60 - n)


def record(seconds: float, label: str) -> np.ndarray:
    chunks = []
    log.info(">>> %s (%.0fs)", label, seconds)
    with sd.InputStream(samplerate=SR, channels=1, blocksize=BLOCK, dtype="float32") as s:
        end = time.time() + seconds
        while time.time() < end:
            x, _ = s.read(BLOCK)
            chunks.append(x[:, 0].copy())
            lv = db(x)
            sys.stdout.write(f"\r  {lv:6.1f} dBFS |{bar(lv)}|")
            sys.stdout.flush()
    sys.stdout.write("\n")
    return np.concatenate(chunks)


def main() -> None:
    setup_logging()
    log.info("Mic: %s", sd.query_devices(kind="input")["name"])
    input("\nPress Enter, then stay SILENT for 4 seconds...")
    quiet = record(4, "Stay silent")
    input("\nPress Enter, then TALK normally for 8 seconds (calm voice, ~30 cm from laptop)...")
    talk = record(8, "Talk now")

    noise = db(quiet)
    frames = talk[: len(talk) // BLOCK * BLOCK].reshape(-1, BLOCK)
    speech = float(np.percentile([db(f) for f in frames], 90))
    peak = 20 * np.log10(np.abs(talk).max() + 1e-9)
    snr = speech - noise

    log.info("Noise floor : %6.1f dBFS   (want below -55)", noise)
    log.info("Speech level: %6.1f dBFS   (want -30 .. -15)", speech)
    log.info("Peak        : %6.1f dBFS   (want below -3)", peak)
    log.info("SNR         : %6.1f dB     (want 25+, 30+ is great)", snr)
    verdict = "GOOD for voice cloning" if snr >= 25 and peak < -1 else "NOT good enough yet"
    log.info("Verdict: %s", verdict)

    input("\nPress Enter to play back your recording...")
    sd.play(talk, SR)
    sd.wait()


if __name__ == "__main__":
    main()
