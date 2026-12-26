"""StabilityAI TripoSR 單圖極速轉 3D .glb 外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "triposr",
    "display_name": "StabilityAI TripoSR",
    "category": "modeling",
    "description": "單張圖像秒級快速重建 3D 網格模型與頂點色彩並匯出 .glb（適合原型白模與道具）",
    "default_gpu": "L4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for StabilityAI TripoSR (triposr)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_GLB = Path(__OUTPUT_PATH__)
REPO_DIR = Path("/content/TripoSR")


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
    if not REPO_DIR.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/VAST-AI-Research/TripoSR.git", str(REPO_DIR)],
            check=True,
        )
    marker = REPO_DIR / ".deps_installed"
    if marker.exists():
        return
    _fast_pip_install("-r", str(REPO_DIR / "requirements.txt"))
    _fast_pip_install("trimesh>=4.4.0", "rembg>=2.0.59")
    marker.write_text("ok\\n", encoding="utf-8")


def collect_images() -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")
    images = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if not images:
        raise FileNotFoundError(f"No input images found in {INPUT_DIR}")
    return images


def run_inference(image_path: Path) -> None:
    sys.path.insert(0, str(REPO_DIR))
    import numpy as np
    import rembg
    import torch
    from PIL import Image
    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_GLB.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)

    raw_image = Image.open(image_path).convert("RGBA")
    rembg_session = rembg.new_session()
    fg_image = remove_background(raw_image, rembg_session)
    fg_image = resize_foreground(fg_image, 0.85)
    image_arr = np.array(fg_image).astype(np.float32) / 255.0
    rgb = image_arr[:, :, :3] * image_arr[:, :, 3:4] + (1.0 - image_arr[:, :, 3:4]) * 0.5
    input_pil = Image.fromarray((rgb * 255.0).astype(np.uint8))

    with torch.no_grad():
        scene_codes = model([input_pil], device=device)
        meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=256)

    meshes[0].export(str(OUTPUT_GLB))
    print(f"[triposr] Exported 3D GLB to {OUTPUT_GLB}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    images = collect_images()
    print(f"[triposr] Using primary image: {images[0].name} (total={len(images)})")
    run_inference(images[0])


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class TripoSRRunner:
    """RunnerPlugin implementation for StabilityAI TripoSR."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = TripoSRRunner()
