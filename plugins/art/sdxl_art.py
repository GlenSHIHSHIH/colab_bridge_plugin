"""Stable Diffusion XL (SDXL) 概念圖與無縫貼圖生成外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "sdxl_art",
    "display_name": "Stable Diffusion XL (SDXL 1.0)",
    "category": "art",
    "description": "高品質遊戲概念美術圖、角色立繪與 PBR 貼圖生成（支援文生圖與圖生圖）",
    "default_gpu": "L4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Stable Diffusion XL (sdxl_art)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_sdxl_art")


def ensure_dependencies() -> None:
    DEPS_DIR.mkdir(parents=True, exist_ok=True)
    marker = DEPS_DIR / ".deps_installed"
    if marker.exists():
        return
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "diffusers>=0.31.0",
            "transformers>=4.46.0",
            "accelerate>=1.0.0",
            "safetensors>=0.4.5",
            "Pillow>=10.4.0",
        ],
        check=True,
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_job_inputs() -> tuple[str, str, int, int, int, float, Path | None]:
    prompt = "game concept art, stylized fantasy prop, studio lighting, ultra detailed, 4k"
    negative_prompt = "blurry, low quality, watermark, deformed, text, artifacts"
    steps = 30
    width = 1024
    height = 1024
    guidance_scale = 7.5
    ref_image: Path | None = None

    if INPUT_DIR.exists():
        config_file = INPUT_DIR / "config.json"
        if config_file.is_file():
            cfg = json.loads(config_file.read_text(encoding="utf-8"))
            prompt = str(cfg.get("prompt", prompt))
            negative_prompt = str(cfg.get("negative_prompt", negative_prompt))
            steps = int(cfg.get("steps", steps))
            width = int(cfg.get("width", width))
            height = int(cfg.get("height", height))
            guidance_scale = float(cfg.get("guidance_scale", guidance_scale))

        for txt_name in ("prompt.txt", "input.txt"):
            txt_file = INPUT_DIR / txt_name
            if txt_file.is_file():
                text = txt_file.read_text(encoding="utf-8").strip()
                if text:
                    prompt = text
                break

        img_exts = {".png", ".jpg", ".jpeg", ".webp"}
        images = sorted(
            p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in img_exts
        )
        if images:
            ref_image = images[0]

    return prompt, negative_prompt, steps, width, height, guidance_scale, ref_image


def run_inference() -> None:
    import torch
    from PIL import Image
    from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    prompt, negative_prompt, steps, width, height, guidance_scale, ref_image = load_job_inputs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = "stabilityai/stable-diffusion-xl-base-1.0"

    if ref_image is not None:
        pipe = AutoPipelineForImage2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
            use_safetensors=True,
        ).to(device)
        init_image = Image.open(ref_image).convert("RGB").resize((width, height))
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=init_image,
            strength=0.65,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
        ).images[0]
    else:
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
            use_safetensors=True,
        ).to(device)
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
        ).images[0]

    primary_png = OUTPUT_DIR / "sdxl_output.png"
    result.save(primary_png)

    meta_json = OUTPUT_DIR / "sdxl_meta.json"
    meta_json.write_text(
        json.dumps(
            {
                "plugin": "sdxl_art",
                "model_id": model_id,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": width,
                "height": height,
                "steps": steps,
                "reference_image": ref_image.name if ref_image else None,
                "output_image": str(primary_png),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != primary_png:
        shutil.copy2(primary_png, OUTPUT_PATH)
    print(f"[sdxl_art] Generated image at {primary_png} (synced to {OUTPUT_PATH})")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class SdxlArtRunner:
    """RunnerPlugin implementation for Stable Diffusion XL."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = SdxlArtRunner()
