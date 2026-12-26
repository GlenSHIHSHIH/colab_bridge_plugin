"""BiRefNet / rembg 精靈圖與立繪自動去背外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "rembg_art",
    "display_name": "BiRefNet / rembg Background Removal",
    "category": "art",
    "description": "高精度角色立繪、道具貼圖與概念圖透明底（RGBA）批次自動去背",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for rembg / BiRefNet (rembg_art)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_rembg_art")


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
        "rembg[gpu]>=2.0.59",
        "onnxruntime-gpu>=1.19.0",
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
    from PIL import Image
    from rembg import new_session, remove

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    images = collect_images()
    session = new_session("birefnet-general")
    outputs: list[str] = []

    for img_path in images:
        with Image.open(img_path) as im:
            rgba = remove(im.convert("RGBA"), session=session)
            out_file = OUTPUT_DIR / f"{img_path.stem}_nobg.png"
            rgba.save(out_file, format="PNG")
            outputs.append(str(out_file))
            print(f"[rembg_art] Saved transparent PNG: {out_file}")

    manifest_path = OUTPUT_DIR / "rembg_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "plugin": "rembg_art",
                "model": "birefnet-general",
                "count": len(outputs),
                "outputs": outputs,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    primary_file = Path(outputs[0])
    if OUTPUT_PATH != primary_file:
        shutil.copy2(primary_file, OUTPUT_PATH)
    print(f"[rembg_art] Primary output synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class RembgArtRunner:
    """RunnerPlugin implementation for BiRefNet / rembg background removal."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = RembgArtRunner()
