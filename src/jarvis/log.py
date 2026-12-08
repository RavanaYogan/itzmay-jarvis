"""Shared logging: short lines on the console, full detail in logs/jarvis.log.

Every script calls setup_logging() once in main(), then uses log = logging.getLogger(__name__).
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from jarvis import ROOT

LOG_FILE = ROOT / "logs" / "jarvis.log"
QUIET = ("huggingface_hub","httpx", "httpcore", "httpx2", "httpcore2", "urllib3", "google_genai", "faster_whisper", "phonemizer", "kokoro_onnx")


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:  # already set up
        return
    LOG_FILE.parent.mkdir(exist_ok=True)
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s %(message)s", "%H:%M:%S"))
    file = RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file.setLevel(logging.DEBUG)
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s:%(lineno)d  %(message)s"))
    root.setLevel(logging.DEBUG)
    root.addHandler(console)
    root.addHandler(file)
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
