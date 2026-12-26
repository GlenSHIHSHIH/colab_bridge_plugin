"""OpenAI Whisper large-v3-turbo 語音辨識轉字幕與 JSON 外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "whisper_asr",
    "display_name": "Whisper large-v3-turbo ASR",
    "category": "recognition",
    "description": "多語系高精度語音辨識，自動產出時間軸 JSON、純文字逐字稿與 .srt 字幕檔",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Whisper large-v3-turbo (whisper_asr)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_whisper_asr")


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
        "faster-whisper>=1.1.0",
        "transformers>=4.46.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def collect_media() -> list[Path]:
    exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".mkv", ".webm"}
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")
    media = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if not media:
        raise FileNotFoundError(f"No audio/video files found in {INPUT_DIR}")
    return media


def format_srt_ts(seconds: float) -> str:
    ms_total = max(int(round(seconds * 1000)), 0)
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def run_inference() -> None:
    import torch
    from faster_whisper import WhisperModel

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    media_files = collect_media()
    target_media = media_files[0]

    language: str | None = None
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        language = cfg.get("language")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel("large-v3-turbo", device=device, compute_type=compute_type)

    segments_iter, info = model.transcribe(
        str(target_media),
        language=language,
        vad_filter=True,
        beam_size=5,
    )

    segments = []
    srt_lines = []
    txt_lines = []
    for idx, seg in enumerate(segments_iter, start=1):
        text = seg.text.strip()
        segments.append(
            {
                "id": idx,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": text,
            }
        )
        srt_lines.append(f"{idx}\\n{format_srt_ts(seg.start)} --> {format_srt_ts(seg.end)}\\n{text}\\n")
        txt_lines.append(text)

    json_out = OUTPUT_DIR / "transcript.json"
    srt_out = OUTPUT_DIR / "transcript.srt"
    txt_out = OUTPUT_DIR / "transcript.txt"

    payload = {
        "plugin": "whisper_asr",
        "model": "large-v3-turbo",
        "source_file": target_media.name,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration_seconds": round(float(info.duration), 3),
        "text": " ".join(txt_lines),
        "segments": segments,
    }
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    srt_out.write_text("\\n".join(srt_lines), encoding="utf-8")
    txt_out.write_text("\\n".join(txt_lines) + "\\n", encoding="utf-8")

    if OUTPUT_PATH != json_out:
        shutil.copy2(json_out, OUTPUT_PATH)
    print(f"[whisper_asr] Transcript saved to {json_out} and synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class WhisperAsrRunner:
    """RunnerPlugin implementation for Whisper large-v3-turbo ASR."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = WhisperAsrRunner()
