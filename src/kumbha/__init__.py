"""Kumbha voice assistant package."""

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# faster-whisper (ctranslate2) loads cuBLAS/cuDNN from torch's bundled DLLs; find them without importing torch
_torch = importlib.util.find_spec("torch")
if os.name == "nt" and _torch and _torch.origin:
    _lib = os.path.join(os.path.dirname(_torch.origin), "lib")
    os.add_dll_directory(_lib)
    # ctranslate2 loads cublas64_12.dll itself at the first transcription via the plain search path, which
    # ignores add_dll_directory, so the folder must be on PATH too
    os.environ["PATH"] = _lib + os.pathsep + os.environ.get("PATH", "")
