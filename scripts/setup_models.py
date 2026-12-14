"""Download lightweight local ONNX models for Silero VAD and Piper TTS."""
from __future__ import annotations

import logging
import subprocess
import sys
import urllib.request
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("setup_models")

SILERO_ONNX_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)
DEFAULT_VOICE = "en_US-lessac-medium"


def download_silero(models_dir: Path) -> Path:
    dest = models_dir / "silero_vad.onnx"
    if dest.exists() and dest.stat().st_size > 100_000:
        logger.info("Silero VAD ONNX already exists at %s", dest)
        return dest
    logger.info("Downloading Silero VAD ONNX -> %s", dest)
    urllib.request.urlretrieve(SILERO_ONNX_URL, dest)
    logger.info("Downloaded %s (%.1f KB)", dest, dest.stat().st_size / 1024)
    return dest


def download_piper_voice(models_dir: Path, voice: str = DEFAULT_VOICE) -> Path:
    dest = models_dir / f"{voice}.onnx"
    cfg = models_dir / f"{voice}.onnx.json"
    if dest.exists() and cfg.exists():
        logger.info("Piper voice already exists at %s", dest)
        return dest
    logger.info("Downloading Piper voice '%s' -> %s", voice, models_dir)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "piper.download_voices",
            "--data-dir",
            str(models_dir),
            voice,
        ],
        check=True,
    )
    return dest


def main() -> None:
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    download_silero(models_dir)
    voice = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VOICE
    download_piper_voice(models_dir, voice)
    logger.info("All models ready in %s", models_dir.resolve())


if __name__ == "__main__":
    main()
