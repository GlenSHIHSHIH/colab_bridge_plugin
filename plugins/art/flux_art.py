"""FLUX.1-schnell 高速概念圖與遊戲原型視覺生成外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "flux_art",
    "display_name": "FLUX.1-schnell Fast Art",
    "category": "art",
    "description": "Black Forest Labs FLUX.1-schnell 4 步極速高品質概念圖生成（建議 High-RAM）",
    "default_gpu": "L4",
    "default_high_mem": True,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for FLUX.1-schnell (flux_art)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_flux_art")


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
            "sentencepiece>=0.2.0",
            "protobuf>=4.25.0",
            "Pillow>=10.4.0",
        ],
        check=True,
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_job_inputs() -> tuple[str, int, int, int]:
    prompt = "isometric game asset concept sheet, clean neutral background, crisp silhouette, hand-painted PBR"
    steps = 4
    width = 1024
    height = 1024

    if INPUT_DIR.exists():
        config_file = INPUT_DIR / "config.json"
        if config_file.is_file():
            cfg = json.loads(config_file.read_text(encoding="utf-8"))
            prompt = str(cfg.get("prompt", prompt))
            steps = int(cfg.get("steps", steps))
            width = int(cfg.get("width", width))
            height = int(cfg.get("height", height))

        for txt_name in ("prompt.txt", "input.txt"):
            txt_file = INPUT_DIR / txt_name
            if txt_file.is_file():
                text = txt_file.read_text(encoding="utf-8").strip()
                if text:
                    prompt = text
                break

    return prompt, steps, width, height


def run_inference() -> None:
    import torch
    from diffusers import FluxPipeline

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    prompt, steps, width, height = load_job_inputs()
    model_id = "black-forest-labs/FLUX.1-schnell"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype)
    if torch.cuda.is_available():
        pipe.enable_model_cpu_offload()

    image = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=0.0,
        max_sequence_length=256,
    ).images[0]

    primary_png = OUTPUT_DIR / "flux_output.png"
    image.save(primary_png)

    meta_json = OUTPUT_DIR / "flux_meta.json"
    meta_json.write_text(
        json.dumps(
            {
                "plugin": "flux_art",
                "model_id": model_id,
                "prompt": prompt,
                "width": width,
                "height": height,
                "steps": steps,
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
    print(f"[flux_art] Generated image at {primary_png} (synced to {OUTPUT_PATH})")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class FluxArtRunner:
    """RunnerPlugin implementation for FLUX.1-schnell."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = FluxArtRunner()
