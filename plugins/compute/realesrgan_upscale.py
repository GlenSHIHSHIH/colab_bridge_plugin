"""Real-ESRGAN 2x/4x 遊戲貼圖與立繪超解析運算外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "realesrgan_upscale",
    "display_name": "Real-ESRGAN 4x Upscaler",
    "category": "compute",
    "description": "遊戲貼圖、UI 圖示與二次元立繪 2x/4x 高畫質超解析放大與降噪運算",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Real-ESRGAN (realesrgan_upscale)."""

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_realesrgan_upscale")
WEIGHTS_DIR = DEPS_DIR / "weights"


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
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    marker = DEPS_DIR / ".deps_installed"
    if marker.exists():
        return
    _fast_pip_install(
        "realesrgan>=0.3.0",
        "basicsr>=1.4.2",
        "opencv-python-headless>=4.10.0",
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


def ensure_weights(model_name: str) -> Path:
    urls = {
        "RealESRGAN_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "RealESRGAN_x4plus_anime_6B": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    }
    target = WEIGHTS_DIR / f"{model_name}.pth"
    if not target.is_file():
        urllib.request.urlretrieve(urls[model_name], target)
    return target


def run_inference() -> None:
    import cv2
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    outscale = 4
    anime_mode = False
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        outscale = int(cfg.get("scale", outscale))
        anime_mode = bool(cfg.get("anime", anime_mode))

    model_name = "RealESRGAN_x4plus_anime_6B" if anime_mode else "RealESRGAN_x4plus"
    num_block = 6 if anime_mode else 23
    weights_path = ensure_weights(model_name)

    rrdb = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=num_block,
        num_grow_ch=32,
        scale=4,
    )
    upsampler = RealESRGANer(
        scale=4,
        model_path=str(weights_path),
        model=rrdb,
        tile=512,
        tile_pad=10,
        pre_pad=0,
        half=torch.cuda.is_available(),
    )

    images = collect_images()
    outputs: list[str] = []
    for img_path in images:
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to read image: {img_path}")
        enhanced, _ = upsampler.enhance(img, outscale=outscale)
        out_file = OUTPUT_DIR / f"{img_path.stem}_{outscale}x.png"
        cv2.imwrite(str(out_file), enhanced)
        outputs.append(str(out_file))
        print(f"[realesrgan_upscale] Upscaled ({outscale}x): {out_file}")

    manifest_path = OUTPUT_DIR / "upscale_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "plugin": "realesrgan_upscale",
                "model": model_name,
                "scale": outscale,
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
    print(f"[realesrgan_upscale] Primary output synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class RealEsrganUpscaleRunner:
    """RunnerPlugin implementation for Real-ESRGAN 2x/4x Upscaling."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = RealEsrganUpscaleRunner()
