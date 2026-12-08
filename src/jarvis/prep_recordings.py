"""Turn long read-aloud recordings into training clips.

Run:  uv run python -m jarvis.prep_recordings      (data/voice/raw -> data/voice/en_long)
Name each file by what it contains: A.mp3 (a section), A1.mp3 (one paragraph), or anything
else for the whole English script. Clips are cut at sentence pauses and labelled with the
script text, so misread or repeated sentences are dropped instead of mislabelled.
"""

import argparse
import difflib
import logging
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from jarvis import ROOT
from jarvis.log import setup_logging
from jarvis.record_voice import SPEAKER

log = logging.getLogger(__name__)

SR = 48000
HOP = 960  # 20 ms
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac"}


@dataclass
class Sent:
    para: int
    solo: bool  # short line: always its own clip
    text: str
    words: list[str]
    first: float | None = None  # time of the first / last word Whisper matched
    last: float | None = None
    start: float = 0.0  # cut points (middle of the pauses around it)
    end: float = 0.0
    ok: bool = False


def norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
           "nine": "ninth", "twelve": "twelfth"}


def say_int(n: int) -> list[str]:
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [ONES[n // 100], "hundred"] + (say_int(n % 100) if n % 100 else [])
    if n < 1_000_000:
        return say_int(n // 1000) + ["thousand"] + (say_int(n % 1000) if n % 1000 else [])
    return [str(n)]


def spell(tok: str) -> list[str]:
    """Whisper writes numbers as digits ('9:30', '1,250', '18%'); the script spells them out."""
    t = tok.lower().strip(".,!?;:\"'()").replace(",", "")
    if m := re.fullmatch(r"(\d{1,2}):(\d{2})", t):
        return say_int(int(m.group(1))) + (say_int(int(m.group(2))) if int(m.group(2)) else [])
    if m := re.fullmatch(r"(\d+)(st|nd|rd|th)", t):
        w = say_int(int(m.group(1)))
        w[-1] = ORDINAL.get(w[-1], w[-1][:-1] + "ieth" if w[-1].endswith("y") else w[-1] + "th")
        return w
    if m := re.fullmatch(r"(?:rs\.?)?(\d+)(?:\.(\d+))?(%?)", t):
        w = say_int(int(m.group(1)))
        if m.group(2):
            w += ["point"] + [ONES[int(d)] for d in m.group(2)]
        return w + (["percent"] if m.group(3) else [])
    return [tok]


def load_script(path: Path) -> list[tuple[str, str]]:
    """[(label, text)], e.g. ('A1', 'Good morning...') or ('F', 'Yes.')."""
    rows = (re.match(r"^([A-Z]\d*): (.+)$", l) for l in path.read_text(encoding="utf-8").splitlines())
    return [(m.group(1), m.group(2)) for m in rows if m]


def pick(stem: str, script: list[tuple[str, str]]) -> list[Sent]:
    """Sentences the file should contain, from its name."""
    s = stem.upper()
    if re.fullmatch(r"[A-Z]\d+", s) and any(l == s for l, _ in script):
        items = [(l, t) for l, t in script if l == s]
    elif re.fullmatch(r"[A-Z]", s) and any(l[0] == s for l, _ in script):
        items = [(l, t) for l, t in script if l[0] == s]
    else:
        items = [(l, t) for l, t in script if l[0] != "T"]
    sents = []
    for i, (label, text) in enumerate(items):
        solo = not label[-1].isdigit()
        for part in [text] if solo else re.split(r"(?<=[.!?])\s+", text):
            words = [n for w in part.replace("-", " ").split() if (n := norm(w))]
            if words:
                sents.append(Sent(i, solo, part, words))
    return sents


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def frame_db(x: np.ndarray) -> np.ndarray:
    f = x[: len(x) // HOP * HOP].reshape(-1, HOP)
    return 20 * np.log10(np.sqrt((f**2).mean(1)) + 1e-9)


def transcribe(model: WhisperModel, path: Path) -> list[tuple[str, float, float]]:
    segs, _ = model.transcribe(str(path), language="en", beam_size=5, word_timestamps=True, vad_filter=True)
    return [(n, w.start, w.end) for s in segs for w in s.words or []
            for part in w.word.replace("-", " ").split() for sp in spell(part) if (n := norm(sp))]


def align(sents: list[Sent], hyp: list[tuple[str, float, float]]) -> None:
    """Give each sentence the times of the words Whisper heard for it."""
    flat = [(w, k) for k, s in enumerate(sents) for w in s.words]
    sm = difflib.SequenceMatcher(None, [w for w, _ in flat], [w for w, _, _ in hyp], autojunk=False)
    hits: dict[int, list[int]] = {}
    for i, j, n in sm.get_matching_blocks():
        for d in range(n):
            hits.setdefault(flat[i + d][1], []).append(j + d)
    for k, s in enumerate(sents):
        if js := hits.get(k):
            s.first, s.last = hyp[js[0]][1], hyp[js[-1]][2]
            s.ok = len(js) >= 0.5 * len(s.words)  # numbers are heard as digits, so not 1.0


def pause_between(lv: np.ndarray, quiet: float, t0: float, t1: float) -> float:
    """Middle of the longest quiet stretch between t0 and t1; the quietest frame if there is none."""
    a = min(max(int(t0 * SR / HOP), 0), len(lv) - 1)
    b = min(max(int(t1 * SR / HOP), a + 1), len(lv))
    seg = lv[a:b]
    best_len, mid, run = 0, float(np.argmin(seg)), None
    for i, q in enumerate(np.append(seg < quiet, False)):
        if q and run is None:
            run = i
        elif not q and run is not None:
            if i - run > best_len:
                best_len, mid = i - run, (run + i) / 2
            run = None
    return (a + mid) * HOP / SR


def trim(x: np.ndarray, quiet: float, pad: float = 0.2) -> np.ndarray:
    lv = frame_db(x)
    voiced = np.where(lv > quiet)[0]
    if len(voiced) == 0:
        return x[:0]
    p = int(pad * SR / HOP)
    return x[max(0, voiced[0] - p) * HOP: min(len(lv), voiced[-1] + 1 + p) * HOP]


def process(path: Path, sents: list[Sent], model: WhisperModel) -> tuple[list[tuple[np.ndarray, str]], list[str]]:
    audio = decode(path)
    lv = frame_db(audio)
    speech, noise = float(np.percentile(lv, 90)), float(np.percentile(lv, 5))
    quiet = max(speech - 30, noise + 6)
    peak = 20 * np.log10(np.abs(audio).max() + 1e-9)
    log.info("%s: %.1f min | speech %.0f dBFS | noise %.0f | SNR %.0f dB | peak %.1f",
             path.name, len(audio) / SR / 60, speech, noise, speech - noise, peak)

    hyp = transcribe(model, path)
    align(sents, hyp)
    timed = [s for s in sents if s.first is not None]
    for n, s in enumerate(timed):
        s.start = pause_between(lv, quiet, timed[n - 1].last if n else 0.0, s.first)
        s.end = pause_between(lv, quiet, s.last, timed[n + 1].first if n + 1 < len(timed) else len(audio) / SR)
        heard = sum(1 for _, a, b in hyp if s.start <= (a + b) / 2 < s.end)
        if heard > 1.3 * len(s.words) + 1:  # extra words in the clip: a re-read or an ad-lib
            s.ok = False

    spans, group, dropped = [], [], []

    def flush() -> None:
        if group:
            spans.append((group[0].start, group[-1].end, " ".join(s.text for s in group)))
            group.clear()

    for s in sents:
        if not s.ok:
            flush()
            dropped.append(s.text)
            continue
        if group and (s.solo or s.para != group[-1].para or s.first - group[-1].last > 1.5
                      or s.end - group[0].start > 10):
            flush()
        group.append(s)
        if s.solo or s.end - group[0].start >= 4:  # GPT-SoVITS likes 4-10 s clips
            flush()
    flush()

    clips = []
    for a0, a1, text in spans:
        x = trim(audio[int(a0 * SR): int(a1 * SR)], quiet)
        if 0.6 <= len(x) / SR <= 15:
            clips.append((x, text))
        else:
            dropped.append(text)
    return clips, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data/voice/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data/voice/en_long")
    ap.add_argument("--script", type=Path, default=ROOT / "data/scripts/read_aloud.txt")
    ap.add_argument("--whisper", default="small.en")
    a = ap.parse_args()
    setup_logging()

    script = load_script(a.script)
    files = sorted(p for p in a.raw.iterdir() if p.suffix.lower() in AUDIO_EXT)
    if not files:
        sys.exit(f"No recordings found in {a.raw}")
    wav_dir = a.out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(a.whisper, device="cuda", compute_type="float16")

    rows, dropped, seconds = [], [], 0.0
    for path in files:
        if re.fullmatch(r"T\d*", path.stem.upper()):
            log.info("%s: skipped (Tanglish is trained separately)", path.name)
            continue
        clips, bad = process(path, pick(path.stem, script), model)
        dropped += bad
        for n, (x, text) in enumerate(clips, 1):
            out = wav_dir / f"{path.stem}_{n:03d}.wav"
            sf.write(out, x, SR, subtype="PCM_16")
            rows.append(f"{out}|{SPEAKER}|EN|{text}")
            seconds += len(x) / SR
    (a.out / "train.list").write_text("\n".join(rows) + "\n", encoding="utf-8")

    log.info("%d clips, %.1f min -> %s", len(rows), seconds / 60, a.out)
    if dropped:
        log.warning("%d sentences dropped (misread, repeated or unclear):", len(dropped))
        for t in dropped[:12]:
            log.warning("  - %s", t[:80])


if __name__ == "__main__":
    main()
