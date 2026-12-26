"""Seamless PBR 無縫材質貼圖生成外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "seamless_pbr",
    "display_name": "Seamless PBR 無縫材質貼圖生成",
    "category": "art",
    "description": "利用循環卷積（Circular Conv2d）生成無縫貼圖，並計算對應 Normal / Roughness 貼圖組",
    "default_gpu": "L4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Seamless PBR textures (seamless_pbr)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_seamless_pbr")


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
        "Pillow>=10.4.0",
        "numpy>=1.26.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_inputs() -> tuple[str, str, int, int]:
    prompt = "seamless mossy stone brick wall texture, top-down flat orthogonal lighting, PBR albedo, 4k"
    negative_prompt = "perspective, horizon, shadows, text, watermark, seam, border"
    size = 1024
    steps = 28

    if INPUT_DIR.exists():
        cfg_file = INPUT_DIR / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            prompt = str(cfg.get("prompt", prompt))
            negative_prompt = str(cfg.get("negative_prompt", negative_prompt))
            size = int(cfg.get("size", size))
            steps = int(cfg.get("steps", steps))

        for txt_name in ("prompt.txt", "input.txt"):
            txt_file = INPUT_DIR / txt_name
            if txt_file.is_file():
                text = txt_file.read_text(encoding="utf-8").strip()
                if text:
                    prompt = text
                break

    return prompt, negative_prompt, size, steps


def patch_circular_conv(module) -> int:
    import torch.nn as nn

    patched = 0
    for child in module.modules():
        if isinstance(child, nn.Conv2d) and child.padding != (0, 0):
            child.padding_mode = "circular"
            patched += 1
    return patched


def derive_normal_and_roughness(albedo_pil):
    import numpy as np
    from PIL import Image

    arr = np.asarray(albedo_pil, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    gx = np.roll(gray, -1, axis=1) - np.roll(gray, 1, axis=1)
    gy = np.roll(gray, -1, axis=0) - np.roll(gray, 1, axis=0)
    strength = 2.5
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(gray)
    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normal_rgb = np.stack(
        [
            ((nx / norm_len) * 0.5 + 0.5),
            ((ny / norm_len) * 0.5 + 0.5),
            ((nz / norm_len) * 0.5 + 0.5),
        ],
        axis=-1,
    )
    normal_pil = Image.fromarray((normal_rgb * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")

    rough_val = (1.0 - np.clip(gray * 0.65 + np.abs(gx) + np.abs(gy), 0.05, 0.95))
    rough_pil = Image.fromarray((rough_val * 255.0).clip(0, 255).astype(np.uint8), mode="L")
    return normal_pil, rough_pil


def run_inference() -> None:
    import torch
    from diffusers import AutoPipelineForText2Image

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    prompt, negative_prompt, size, steps = load_inputs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        use_safetensors=True,
    ).to(device)

    conv_count = patch_circular_conv(pipe.unet) + patch_circular_conv(pipe.vae)
    albedo = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=size,
        height=size,
        num_inference_steps=steps,
        guidance_scale=7.5,
    ).images[0]

    normal_pil, rough_pil = derive_normal_and_roughness(albedo)

    albedo_path = OUTPUT_DIR / "pbr_albedo.png"
    normal_path = OUTPUT_DIR / "pbr_normal.png"
    rough_path = OUTPUT_DIR / "pbr_roughness.png"
    albedo.save(albedo_path)
    normal_pil.save(normal_path)
    rough_pil.save(rough_path)

    manifest = OUTPUT_DIR / "pbr_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "plugin": "seamless_pbr",
                "circular_conv_patched": conv_count,
                "prompt": prompt,
                "size": size,
                "maps": {
                    "albedo": str(albedo_path),
                    "normal": str(normal_path),
                    "roughness": str(rough_path),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != albedo_path:
        shutil.copy2(albedo_path, OUTPUT_PATH)
    print(f"[seamless_pbr] Generated seamless PBR set at {OUTPUT_DIR} (synced {OUTPUT_PATH})")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class SeamlessPbrRunner:
    """RunnerPlugin implementation for Seamless PBR texture generation."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = SeamlessPbrRunner()
