"""EasyOCR 多語系文字辨識外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "easy_ocr",
    "display_name": "EasyOCR 多語系文字辨識",
    "category": "recognition",
    "description": "支援繁體中文與英文之圖片文字辨識與座標 JSON 匯出",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for EasyOCR (easy_ocr)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_easy_ocr")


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
        "easyocr>=1.7.2",
        "Pillow>=10.4.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def collect_images() -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")
    images = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if not images:
        raise FileNotFoundError(f"No input images found in {INPUT_DIR}")
    return images


def run_inference() -> None:
    import easyocr
    import torch

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    languages = ["ch_tra", "en"]
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if isinstance(cfg.get("languages"), list) and cfg["languages"]:
            languages = [str(x) for x in cfg["languages"]]

    reader = easyocr.Reader(languages, gpu=torch.cuda.is_available())
    images = collect_images()

    all_files = []
    plain_lines = []
    for img_path in images:
        raw_results = reader.readtext(str(img_path))
        items = []
        for bbox, text, conf in raw_results:
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in bbox]
            items.append(
                {
                    "text": text,
                    "confidence": round(float(conf), 4),
                    "bbox": pts,
                }
            )
            plain_lines.append(text)
        all_files.append({"image": img_path.name, "count": len(items), "items": items})

    json_out = OUTPUT_DIR / "ocr_results.json"
    txt_out = OUTPUT_DIR / "ocr_text.txt"
    json_out.write_text(
        json.dumps(
            {
                "plugin": "easy_ocr",
                "languages": languages,
                "files": all_files,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )
    txt_out.write_text("\\n".join(plain_lines) + "\\n", encoding="utf-8")

    if OUTPUT_PATH != json_out:
        shutil.copy2(json_out, OUTPUT_PATH)
    print(f"[easy_ocr] OCR results saved to {json_out} and synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class EasyOcrRunner:
    """RunnerPlugin implementation for EasyOCR."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = EasyOcrRunner()
