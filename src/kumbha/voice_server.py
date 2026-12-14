"""Start the GPT-SoVITS TTS server (port 9880) with my newest trained voice.

Run:  uv run python -m kumbha.voice_server [--exp yogan_en] [--base]
--base uses the untrained v2Pro model (zero-shot from the reference clip only).
"""

import argparse
import logging
import os
import re
import subprocess
from pathlib import Path

from kumbha import ROOT
from kumbha.log import setup_logging

log = logging.getLogger(__name__)

GSV = ROOT / "engines" / "GPT-SoVITS"
PY = GSV / ".venv" / "Scripts" / "python.exe"
PM = "GPT_SoVITS/pretrained_models"


def newest(folder: str, pattern: str) -> str | None:
    """Highest-epoch checkpoint, e.g. yogan_en_e12_s96.pth / yogan_en-e15.ckpt."""
    files = list((GSV / folder).glob(pattern))
    if not files:
        return None
    epoch = lambda p: int(m.group(1)) if (m := re.search(r"[_-]e(\d+)", p.stem)) else -1
    return str(max(files, key=epoch).relative_to(GSV)).replace("\\", "/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="yogan_en")
    ap.add_argument("--base", action="store_true")
    a = ap.parse_args()
    setup_logging()

    sovits = None if a.base else newest("SoVITS_weights_v2Pro", f"{a.exp}_e*.pth")
    gpt = None if a.base else newest("GPT_weights_v2Pro", f"{a.exp}-e*.ckpt")
    sovits = sovits or f"{PM}/v2Pro/s2Gv2Pro.pth"
    gpt = gpt or f"{PM}/s1v3.ckpt"
    log.info("SoVITS: %s", sovits)
    log.info("GPT   : %s", gpt)

    cfg = ROOT / "engines" / "tts_yogan.yaml"
    cfg.write_text(
        "custom:\n"
        f"  bert_base_path: {PM}/chinese-roberta-wwm-ext-large\n"
        f"  cnhuhbert_base_path: {PM}/chinese-hubert-base\n"
        "  device: cuda\n  is_half: true\n  version: v2Pro\n"
        f"  t2s_weights_path: {gpt}\n  vits_weights_path: {sovits}\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": f"{GSV};{GSV / 'GPT_SoVITS'}", "PYTHONIOENCODING": "utf-8"}
    # torchaudio needs FFmpeg *shared* DLLs (winget Gyan.FFmpeg.Shared)
    for b in Path(os.environ["LOCALAPPDATA"], "Microsoft/WinGet/Packages").glob("Gyan.FFmpeg.Shared*/ffmpeg-*/bin"):
        env["PATH"] = f"{b};{env['PATH']}"
    log.info("Starting GPT-SoVITS api_v2 on 127.0.0.1:9880")
    subprocess.run([str(PY), "api_v2.py", "-a", "127.0.0.1", "-p", "9880", "-c", str(cfg)], cwd=GSV, env=env)


if __name__ == "__main__":
    main()
