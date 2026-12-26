"""Depth Anything V2 深度圖估計外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "depth_anything",
    "display_name": "Depth Anything V2 深度圖估計",
    "category": "art",
    "description": "由單張圖片產出高精度 16-bit/8-bit 深度圖供 2.5D 視差與法線貼圖製作",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Depth Anything V2 (depth_anything)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_depth_anything")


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
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
        "Pillow>=10.4.0",
        "numpy>=1.26.0",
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
    import numpy as np
    import torch
    from PIL import Image
    from transformers import pipeline

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_id = "depth-anything/Depth-Anything-V2-Base-hf"
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        model_id = str(cfg.get("model_id", model_id))

    device = 0 if torch.cuda.is_available() else -1
    depth_pipe = pipeline(task="depth-estimation", model=model_id, device=device)

    images = collect_images()
    outputs: list[dict[str, str]] = []

    for img_path in images:
        pil_img = Image.open(img_path).convert("RGB")
        result = depth_pipe(pil_img)
        depth_tensor = np.array(result["predicted_depth"], dtype=np.float32)

        d_min = float(depth_tensor.min())
        d_max = float(depth_tensor.max())
        norm = (depth_tensor - d_min) / max(d_max - d_min, 1e-6)

        depth_8bit = Image.fromarray((norm * 255.0).clip(0, 255).astype(np.uint8), mode="L")
        depth_16bit = Image.fromarray((norm * 65535.0).clip(0, 65535).astype(np.uint16), mode="I;16")

        out_8 = OUTPUT_DIR / f"{img_path.stem}_depth8.png"
        out_16 = OUTPUT_DIR / f"{img_path.stem}_depth16.png"
        depth_8bit.resize(pil_img.size, Image.Resampling.BILINEAR).save(out_8)
        depth_16bit.resize(pil_img.size, Image.Resampling.BILINEAR).save(out_16)

        outputs.append(
            {
                "source": img_path.name,
                "depth_8bit": str(out_8),
                "depth_16bit": str(out_16),
            }
        )
        print(f"[depth_anything] Generated 8-bit & 16-bit depth maps for {img_path.name}")

    manifest = OUTPUT_DIR / "depth_manifest.json"
    manifest.write_text(
        json.dumps(
            {"plugin": "depth_anything", "model_id": model_id, "outputs": outputs},
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    primary_depth = Path(outputs[0]["depth_16bit"])
    if OUTPUT_PATH != primary_depth:
        shutil.copy2(primary_depth, OUTPUT_PATH)
    print(f"[depth_anything] Primary 16-bit depth map synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class DepthAnythingRunner:
    """RunnerPlugin implementation for Depth Anything V2."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = DepthAnythingRunner()
