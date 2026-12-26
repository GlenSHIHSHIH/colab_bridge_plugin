"""Kokoro / Bark NPC 語音台詞合成 (TTS) 外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "kokoro_tts",
    "display_name": "Kokoro / Bark NPC 語音台詞合成 (TTS)",
    "category": "intelligence",
    "description": "讀取輸入台詞 .txt 合成 NPC 語音草稿 .wav 音檔",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Kokoro / Bark NPC TTS (kokoro_tts)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_kokoro_tts")


def _ensure_disk_space(min_free_gb: float = 15.0) -> None:
    target = Path("/content") if Path("/content").exists() else Path(".")
    free_gb = shutil.disk_usage(target).free / (1024 ** 3)
    if free_gb >= min_free_gb:
        return
    hf_cache = Path("/root/.cache/huggingface/hub")
    if hf_cache.exists():
        print(f"[disk_guard] Free disk {free_gb:.2f} GB < {min_free_gb:.1f} GB; clearing {hf_cache}")
        shutil.rmtree(hf_cache, ignore_errors=True)
        hf_cache.mkdir(parents=True, exist_ok=True)


def _fast_pip_install(*args: str) -> None:
    """Install dependencies via `uv pip install --system --quiet` with pip fallback."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
        uv_bin = shutil.which("uv")
    if uv_bin:
        try:
            subprocess.run([uv_bin, "pip", "install", "--system", "--quiet", *args], check=True)
            return
        except (subprocess.CalledProcessError, OSError) as exc:
            print(f"[fast_pip] uv pip install --system failed ({exc}); fallback to pip", file=sys.stderr)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


def ensure_dependencies() -> None:
    _ensure_disk_space()
    DEPS_DIR.mkdir(parents=True, exist_ok=True)
    marker = DEPS_DIR / ".deps_installed"
    if marker.exists():
        return
    _fast_pip_install(
        "kokoro>=0.9.2",
        "soundfile>=0.12.1",
        "transformers>=4.46.0",
        "numpy>=1.26.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_inputs() -> tuple[list[str], str, str, float]:
    lines = ["Welcome, traveler. The ancient gate opens only at dusk."]
    voice = "af_heart"
    lang_code = "a"
    speed = 1.0

    if INPUT_DIR.exists():
        cfg_file = INPUT_DIR / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            voice = str(cfg.get("voice", voice))
            lang_code = str(cfg.get("lang_code", lang_code))
            speed = float(cfg.get("speed", speed))
            if isinstance(cfg.get("lines"), list) and cfg["lines"]:
                lines = [str(x).strip() for x in cfg["lines"] if str(x).strip()]

        txt_files = sorted(p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        if txt_files:
            parsed = [
                line.strip()
                for line in txt_files[0].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if parsed:
                lines = parsed

    return lines, voice, lang_code, speed


def synthesize_with_kokoro(lines: list[str], voice: str, lang_code: str, speed: float) -> tuple[list[str], int]:
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    pipeline = KPipeline(lang_code=lang_code)
    wav_paths: list[str] = []
    sample_rate = 24000

    for idx, line in enumerate(lines, start=1):
        chunks = [audio for _, _, audio in pipeline(line, voice=voice, speed=speed)]
        combined = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        out_wav = OUTPUT_DIR / f"npc_line_{idx:03d}.wav"
        sf.write(str(out_wav), combined, sample_rate)
        wav_paths.append(str(out_wav))
    return wav_paths, sample_rate


def synthesize_with_bark(lines: list[str]) -> tuple[list[str], int]:
    import scipy.io.wavfile as wavfile
    import torch
    from transformers import AutoProcessor, BarkModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained("suno/bark-small")
    model = BarkModel.from_pretrained("suno/bark-small").to(device)
    sample_rate = int(model.generation_config.sample_rate)

    wav_paths: list[str] = []
    for idx, line in enumerate(lines, start=1):
        inputs = processor(line, return_tensors="pt").to(device)
        with torch.no_grad():
            audio_array = model.generate(**inputs).cpu().numpy().squeeze()
        out_wav = OUTPUT_DIR / f"npc_line_{idx:03d}.wav"
        wavfile.write(str(out_wav), rate=sample_rate, data=audio_array)
        wav_paths.append(str(out_wav))
    return wav_paths, sample_rate


def run_inference() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines, voice, lang_code, speed = load_inputs()
    backend = "kokoro"
    try:
        wav_paths, sample_rate = synthesize_with_kokoro(lines, voice, lang_code, speed)
    except Exception as exc:
        print(f"[kokoro_tts] Kokoro fallback to Bark due to: {exc}", file=sys.stderr)
        backend = "bark-small"
        wav_paths, sample_rate = synthesize_with_bark(lines)

    manifest = OUTPUT_DIR / "tts_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "plugin": "kokoro_tts",
                "backend": backend,
                "voice": voice,
                "sample_rate": sample_rate,
                "lines": lines,
                "wav_files": wav_paths,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    primary_wav = Path(wav_paths[0])
    if OUTPUT_PATH != primary_wav:
        shutil.copy2(primary_wav, OUTPUT_PATH)
    print(f"[kokoro_tts] Synthesized {len(wav_paths)} WAV file(s); synced {primary_wav} -> {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class KokoroTtsRunner:
    """RunnerPlugin implementation for Kokoro / Bark NPC TTS."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = KokoroTtsRunner()
