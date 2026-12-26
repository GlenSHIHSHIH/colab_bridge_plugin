"""SDXL ControlNet Canny 線稿上色外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "controlnet_canny",
    "display_name": "SDXL ControlNet Canny 線稿上色",
    "category": "art",
    "description": "讀取輸入線稿／草圖，透過 OpenCV Canny + SDXL ControlNet 生成精準構圖概念圖",
    "default_gpu": "L4",
    "default_high_mem": True,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for SDXL ControlNet Canny (controlnet_canny)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_controlnet_canny")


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
        "diffusers>=0.31.0",
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
        "opencv-python-headless>=4.10.0",
        "Pillow>=10.4.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_inputs() -> tuple[Path, str, str, int, float, int, int]:
    prompt = "game concept art, clean cel-shaded coloring, rich lighting, crisp silhouette, high detail"
    negative_prompt = "lowres, blurry, watermark, text, distorted anatomy"
    steps = 28
    conditioning_scale = 0.55
    low_threshold = 100
    high_threshold = 200

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")

    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        prompt = str(cfg.get("prompt", prompt))
        negative_prompt = str(cfg.get("negative_prompt", negative_prompt))
        steps = int(cfg.get("steps", steps))
        conditioning_scale = float(cfg.get("controlnet_conditioning_scale", conditioning_scale))
        low_threshold = int(cfg.get("low_threshold", low_threshold))
        high_threshold = int(cfg.get("high_threshold", high_threshold))

    for txt_name in ("prompt.txt", "input.txt"):
        txt_file = INPUT_DIR / txt_name
        if txt_file.is_file():
            text = txt_file.read_text(encoding="utf-8").strip()
            if text:
                prompt = text
            break

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in img_exts
    )
    if not images:
        raise FileNotFoundError(f"No lineart/sketch image found in {INPUT_DIR}")
    return images[0], prompt, negative_prompt, steps, conditioning_scale, low_threshold, high_threshold


def run_inference() -> None:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    image_path, prompt, negative_prompt, steps, cond_scale, low_t, high_t = load_inputs()
    raw_img = np.array(Image.open(image_path).convert("RGB").resize((1024, 1024)))
    edges = cv2.Canny(raw_img, low_t, high_t)
    edges_rgb = np.stack([edges, edges, edges], axis=-1)
    canny_pil = Image.fromarray(edges_rgb)
    canny_path = OUTPUT_DIR / f"{image_path.stem}_canny.png"
    canny_pil.save(canny_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    controlnet = ControlNetModel.from_pretrained(
        "diffusers/controlnet-canny-sdxl-1.0",
        torch_dtype=dtype,
    )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        use_safetensors=True,
    ).to(device)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=canny_pil,
        num_inference_steps=steps,
        controlnet_conditioning_scale=cond_scale,
    ).images[0]

    out_png = OUTPUT_DIR / f"{image_path.stem}_colored.png"
    result.save(out_png)

    meta_json = OUTPUT_DIR / "controlnet_canny_meta.json"
    meta_json.write_text(
        json.dumps(
            {
                "plugin": "controlnet_canny",
                "source_image": image_path.name,
                "canny_image": str(canny_path),
                "output_image": str(out_png),
                "prompt": prompt,
                "steps": steps,
                "conditioning_scale": cond_scale,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != out_png:
        shutil.copy2(out_png, OUTPUT_PATH)
    print(f"[controlnet_canny] Colored image saved to {out_png} (synced to {OUTPUT_PATH})")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class ControlNetCannyRunner:
    """RunnerPlugin implementation for SDXL ControlNet Canny."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = ControlNetCannyRunner()
