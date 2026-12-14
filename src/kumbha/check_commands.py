"""How well speech recognition hears the owner's own commands: the recordings of data/scripts/commands.txt.

Run:  uv run python -m kumbha.check_commands [--models medium.en,large-v3-turbo]
Put A.m4a ... M.m4a (one per section of Kumbha_Command_Recordings.pdf) in data/voice/commands/. Each file is cut
at the pauses between lines, every piece is transcribed the way Kumbha does it live, and the pieces are matched to
the script in order (a re-read or a skipped line doesn't throw the rest off). Writes report.txt next to the
recordings, and each line's clip with its correct text to clips/ (for fine-tuning Whisper on this voice later).
"""

import argparse
import difflib
import logging
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel, decode_audio

from kumbha import ROOT
from kumbha.log import setup_logging

log = logging.getLogger(__name__)

SCRIPT = ROOT / "data" / "scripts" / "commands.txt"
REC_DIR = ROOT / "data" / "voice" / "commands"
CLIPS = REC_DIR / "clips"
SR = 16000
FRAME = 320  # 20 ms
GAP_S, MIN_SPEECH_S, PAD_S = 0.7, 0.25, 0.15  # a pause this long ends a line; shorter blips are noise
AUDIO_EXT = (".m4a", ".mp3", ".wav", ".aac", ".ogg", ".flac")
HOTWORDS = "Kumbha, Kumbhakarna"  # what the app gives Whisper while Kumbha is the only brain
SKIP, MATCH_MIN = -0.35, 0.3  # alignment: cost of leaving a clip or a line unmatched; weakest acceptable match
CONTRACTIONS = {"it's": "it is", "what's": "what is", "i'm": "i am", "can't": "cannot", "don't": "do not", "that's": "that is",
                "how's": "how is", "let's": "let us", "you're": "you are", "i've": "i have", "isn't": "is not"}


def parse_script() -> list[tuple[str, str, list[str]]]:
    """[(letter, title, lines)] from commands.txt."""
    sections = []
    for raw in SCRIPT.read_text(encoding="utf-8").splitlines():
        if raw.startswith("# "):
            letter, title = (s.strip() for s in raw[2:].split("|", 1))
            sections.append((letter, title, []))
        elif raw.strip():
            sections[-1][2].append(raw.strip())
    return sections


def norm(text: str) -> list[str]:
    """Words for comparing: lower case, no punctuation, contractions spelled out, digit groups joined."""
    t = re.sub(r"(?<=\d)[ ,](?=\d)", "", text.lower())  # "98765 43210" and "9,876" -> one number
    t = re.sub(r"[^\w' ]+", " ", t.replace("’", "'"))
    return [w for word in t.split() for w in CONTRACTIONS.get(word, word).split()]


def wer(ref: list[str], hyp: list[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(1, len(ref))


def pieces(audio: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) samples of each spoken stretch, split at pauses of GAP_S or more."""
    n = len(audio) // FRAME
    rms = np.sqrt(np.mean(audio[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    floor = np.percentile(db, 10)
    loud = db > max(floor + 12, np.percentile(db, 95) - 35)
    out, start, quiet = [], None, 0
    for i, on in enumerate(loud):
        if on:
            start = i if start is None else start
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet * FRAME / SR >= GAP_S:
                out.append((start, i - quiet + 1))
                start, quiet = None, 0
    if start is not None:
        out.append((start, n))
    pad = int(PAD_S * SR / FRAME)
    return [(max(0, a - pad) * FRAME, min(n, b + pad) * FRAME) for a, b in out if (b - a) * FRAME / SR >= MIN_SPEECH_S]


def align(heard: list[str], lines: list[str]) -> list[int | None]:
    """For each line, the clip that is its reading (in order), or None. Best total similarity; a clip may be left
    out (a re-read, a cough) and so may a line (skipped)."""
    sim = [[difflib.SequenceMatcher(None, " ".join(norm(h)), " ".join(norm(ln))).ratio() for ln in lines] for h in heard]
    H, L = len(heard), len(lines)
    best = np.full((H + 1, L + 1), -1e9)
    best[0, :] = np.arange(L + 1) * SKIP
    best[:, 0] = np.arange(H + 1) * SKIP
    move = np.zeros((H + 1, L + 1), dtype=int)
    for i in range(1, H + 1):
        for j in range(1, L + 1):
            options = [best[i - 1, j - 1] + (sim[i - 1][j - 1] if sim[i - 1][j - 1] >= MATCH_MIN else -1), best[i - 1, j] + SKIP,
                       best[i, j - 1] + SKIP]
            move[i, j] = int(np.argmax(options))
            best[i, j] = options[move[i, j]]
    which: list[int | None] = [None] * L
    i, j = H, L
    while i > 0 and j > 0:
        if move[i, j] == 0:
            which[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif move[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return which


def transcribe(stt: WhisperModel, clip: np.ndarray) -> str:
    segs = stt.transcribe(clip, language="en", beam_size=5, vad_filter=True, hotwords=HOTWORDS)[0]
    return " ".join(s.text for s in segs).strip()


def check(model_name: str, sections, files: dict[str, Path], save_clips: bool) -> list[str]:
    stt = WhisperModel(model_name, device="cuda", compute_type="float16")
    report, words, errors, right, total = [f"== {model_name}"], 0, 0.0, 0, 0
    for letter, title, lines in sections:
        if letter not in files:
            continue
        audio = decode_audio(str(files[letter]), sampling_rate=SR)
        cuts = pieces(audio)
        heard = [transcribe(stt, audio[a:b]) for a, b in cuts]
        which = align(heard, lines)
        report.append(f"\n-- {letter}: {title} ({len(cuts)} clips for {len(lines)} lines)")
        for n, (line, k) in enumerate(zip(lines, which), 1):
            got = heard[k] if k is not None else ""
            w = wer(norm(line), norm(got)) if k is not None else 1.0
            ok = k is not None and norm(got) == norm(line)
            right, total, words, errors = right + ok, total + 1, words + len(norm(line)), errors + w * len(norm(line))
            report.append(f"{'  ok' if ok else 'MISS'} {letter}{n:<3} {line:<55} | {got if k is not None else '(not found)'}")
            if save_clips and k is not None:
                CLIPS.mkdir(parents=True, exist_ok=True)
                a, b = cuts[k]
                sf.write(CLIPS / f"{letter}{n:02d}.wav", audio[a:b], SR, subtype="PCM_16")
                (CLIPS / f"{letter}{n:02d}.txt").write_text(line, encoding="utf-8")
    report.insert(1, f"lines heard exactly: {right}/{total} ({100 * right / max(1, total):.0f}%), word error rate "
                     f"{100 * errors / max(1, words):.1f}%")
    log.info("%s: %s", model_name, report[1])
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="medium.en", help="comma-separated Whisper models to compare")
    args = ap.parse_args()
    setup_logging()
    sections = parse_script()
    files = {p.stem.upper(): p for p in sorted(REC_DIR.glob("*")) if p.suffix.lower() in AUDIO_EXT and len(p.stem) == 1}
    if not files:
        raise SystemExit(f"No recordings in {REC_DIR} (A.m4a ... M.m4a)")
    log.info("Recordings: %s", ", ".join(sorted(files)))
    report = []
    for i, name in enumerate(m.strip() for m in args.models.split(",")):
        report += check(name, sections, files, save_clips=i == 0) + [""]
    (REC_DIR / "report.txt").write_text("\n".join(report), encoding="utf-8")
    log.info("Report: %s", REC_DIR / "report.txt")


if __name__ == "__main__":
    main()
