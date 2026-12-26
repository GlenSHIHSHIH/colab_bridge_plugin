"""Shap-E 快速白箱 3D 原型外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "shap_e_mesh",
    "display_name": "Shap-E 快速白箱 3D 原型",
    "category": "modeling",
    "description": "極省 CU 的文字／圖片轉白箱 3D 網格 .glb 原型工具",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for OpenAI Shap-E (shap_e_mesh)."""

import json
import os
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_GLB = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_shap_e_mesh")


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
            "trimesh>=4.4.0",
            "Pillow>=10.4.0",
        ],
        check=True,
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_inputs() -> tuple[str, Path | None, int, float]:
    prompt = "a low-poly stylized wooden treasure chest game prop"
    steps = 64
    guidance_scale = 15.0
    ref_image: Path | None = None

    if INPUT_DIR.exists():
        cfg_file = INPUT_DIR / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            prompt = str(cfg.get("prompt", prompt))
            steps = int(cfg.get("steps", steps))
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

    return prompt, ref_image, steps, guidance_scale


def run_inference() -> None:
    import torch
    import trimesh
    from PIL import Image
    from diffusers import ShapEImg2ImgPipeline, ShapEPipeline
    from diffusers.utils import export_to_ply

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_GLB.parent.mkdir(parents=True, exist_ok=True)

    prompt, ref_image, steps, guidance_scale = load_inputs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if ref_image is not None:
        pipe = ShapEImg2ImgPipeline.from_pretrained("openai/shap-e-img2img", torch_dtype=dtype).to(device)
        init_image = Image.open(ref_image).convert("RGB").resize((256, 256))
        mesh_data = pipe(
            init_image,
            guidance_scale=3.0,
            num_inference_steps=steps,
            frame_size=256,
            output_type="mesh",
        ).images[0]
    else:
        pipe = ShapEPipeline.from_pretrained("openai/shap-e", torch_dtype=dtype).to(device)
        mesh_data = pipe(
            prompt,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
            frame_size=256,
            output_type="mesh",
        ).images[0]

    ply_path = OUTPUT_DIR / "shap_e_raw.ply"
    export_to_ply(mesh_data, str(ply_path))
    mesh = trimesh.load(ply_path, force="mesh")
    mesh.export(str(OUTPUT_GLB))
    print(f"[shap_e_mesh] Exported prototype 3D GLB to {OUTPUT_GLB}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class ShapEMeshRunner:
    """RunnerPlugin implementation for OpenAI Shap-E."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = ShapEMeshRunner()
