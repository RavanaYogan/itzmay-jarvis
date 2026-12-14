"""Record voice-clone training clips, one sentence at a time.

Run:  uv run python -m kumbha.record_voice en
Saves data/voice/<lang>/wavs/*.wav and data/voice/<lang>/train.list
(GPT-SoVITS format: wav_path|speaker|LANG|text). Safe to stop and resume.
"""

import logging
import msvcrt
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from kumbha import ROOT
from kumbha.log import setup_logging

log = logging.getLogger(__name__)

SR = 48000
BLOCK = 1200  # 25 ms
SPEAKER = "yogan"
LANG_TAG = {"en": "EN"}
WARMUP_S = 0.6  # laptop mic delivers ~200 ms of digital silence after opening
END_SILENCE_S = 0.9  # auto-stop after this much silence following speech


def db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)


def frame_db(x: np.ndarray) -> np.ndarray:
    f = x[: len(x) // BLOCK * BLOCK].reshape(-1, BLOCK)
    return 20 * np.log10(np.sqrt((f**2).mean(1)) + 1e-9)


def record_clip(noise_db: float) -> np.ndarray:
    """Record one sentence; stops by itself when you go quiet (Enter also stops)."""
    chunks: list[np.ndarray] = []

    def cb(indata, frames, t, status):
        chunks.append(indata[:, 0].copy())

    warm = int(WARMUP_S * SR / BLOCK)
    quiet_needed = int(END_SILENCE_S * SR / BLOCK)
    with sd.InputStream(samplerate=SR, channels=1, blocksize=BLOCK, dtype="float32", callback=cb):
        while len(chunks) < warm:
            time.sleep(0.02)
        while msvcrt.kbhit():  # drop stray keypresses
            msvcrt.getwch()
        log.info(">>> SPEAK NOW")
        heard, quiet, seen = False, 0, warm
        while True:
            time.sleep(0.05)
            if msvcrt.kbhit() and msvcrt.getwch() == "\r":
                break
            new = chunks[seen:]
            seen += len(new)
            for c in new:
                lv = db(c)
                if lv > noise_db + 12:
                    heard, quiet = True, 0
                elif heard:
                    quiet += 1
            if new:
                lv = db(new[-1])
                n = int(max(0, min(40, (lv + 70) * 40 / 60)))
                sys.stdout.write(f"\r  REC {lv:6.1f} dBFS |{'#' * n}{'.' * (40 - n)}|  (stops when you pause)")
                sys.stdout.flush()
            if heard and quiet >= quiet_needed:
                break
    sys.stdout.write("\n")
    return np.concatenate(chunks[warm:]) if len(chunks) > warm else np.zeros(0, np.float32)


def trim(x: np.ndarray, noise_db: float) -> np.ndarray:
    """Cut leading/trailing silence, keep 200 ms padding."""
    lv = frame_db(x)
    voiced = np.where(lv > noise_db + 10)[0]
    if len(voiced) == 0:
        return x[:0]
    pad = int(0.2 * SR / BLOCK)
    a = max(0, voiced[0] - pad) * BLOCK
    b = min(len(lv), voiced[-1] + 1 + pad) * BLOCK
    return x[a:b]


def check(x: np.ndarray, noise_db: float) -> list[str]:
    issues = []
    dur = len(x) / SR
    if dur < 0.8:
        issues.append("too short / no speech detected")
    if dur > 15:
        issues.append("too long (keep under 15 s)")
    if len(x) and np.abs(x).max() > 0.98:
        issues.append("CLIPPING - speak softer or move back")
    if len(x):
        speech = float(np.percentile(frame_db(x), 90))
        if speech - noise_db < 20:
            issues.append(f"low SNR ({speech - noise_db:.0f} dB) - closer / quieter room")
        if speech < -40:
            issues.append(f"too quiet ({speech:.0f} dBFS) - move closer")
    return issues


def write_list(lang: str, lines: list[str], wav_dir: Path) -> None:
    rows = []
    for i, text in enumerate(lines, 1):
        p = wav_dir / f"{lang}_{i:04d}.wav"
        if p.exists():
            rows.append(f"{p}|{SPEAKER}|{LANG_TAG[lang]}|{text}")
    (wav_dir.parent / "train.list").write_text("\n".join(rows) + "\n", encoding="utf-8")


def total_minutes(wav_dir: Path) -> float:
    return sum(sf.info(p).duration for p in wav_dir.glob("*.wav")) / 60


def main() -> None:
    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    lines = [l.strip() for l in (ROOT / "data/scripts" / f"{lang}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    wav_dir = ROOT / "data/voice" / lang / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    setup_logging()
    log.info("Mic: %s", sd.query_devices(kind="input")["name"])
    input("\nStay SILENT and press Enter - measuring room noise for 3 s...")
    noise_db = db(sd.rec(3 * SR, samplerate=SR, channels=1, dtype="float32", blocking=True)[:, 0])
    log.info("Room noise: %.1f dBFS %s", noise_db, "(good)" if noise_db < -55 else "(noisy - try a quieter spot)")

    i = 0
    while i < len(lines):
        out = wav_dir / f"{lang}_{i + 1:04d}.wav"
        if out.exists():
            i += 1
            continue
        done = sum(1 for _ in wav_dir.glob("*.wav"))
        log.info("[%d/%d] done %d, %.1f min recorded", i + 1, len(lines), done, total_minutes(wav_dir))
        log.info('Read:  "%s"', lines[i])
        cmd = input("Enter = record (wait for SPEAK NOW) | s = skip | q = quit > ").strip().lower()
        if cmd == "q":
            break
        if cmd == "s":
            i += 1
            continue

        clip = trim(record_clip(noise_db), noise_db)
        issues = check(clip, noise_db)
        if issues:
            log.warning("%.1f s  %s", len(clip) / SR, "; ".join(issues))
        else:
            log.info("%.1f s  OK", len(clip) / SR)

        while True:
            c = input("Enter = keep | r = redo | p = play > ").strip().lower()
            if c == "p":
                sd.play(clip, SR)
                sd.wait()
                continue
            break
        if c == "r" or len(clip) == 0:
            continue
        sf.write(out, clip, SR, subtype="PCM_16")
        write_list(lang, lines, wav_dir)
        i += 1

    write_list(lang, lines, wav_dir)
    log.info("Saved. Total: %.1f min in %s", total_minutes(wav_dir), wav_dir)


if __name__ == "__main__":
    main()
