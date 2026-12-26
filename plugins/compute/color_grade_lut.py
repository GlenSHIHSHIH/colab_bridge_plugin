"""GPU 色調統一與色彩分析外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "color_grade_lut",
    "display_name": "GPU 色調統一與色彩分析 (Color Grade)",
    "category": "compute",
    "description": "執行批次色彩分布分析、主色票提取與目標色調映射",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for GPU Color Grading & Palette Analysis (color_grade_lut)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_color_grade_lut")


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
        "opencv-python-headless>=4.10.0",
        "Pillow>=10.4.0",
        "numpy>=1.26.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def collect_inputs() -> tuple[list[Path], Path | None, int, float]:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")

    k_colors = 6
    strength = 0.85
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        k_colors = max(2, int(cfg.get("palette_colors", k_colors)))
        strength = float(cfg.get("strength", strength))

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if not images:
        raise FileNotFoundError(f"No input images found in {INPUT_DIR}")

    ref_img = next((p for p in images if "ref" in p.stem.lower()), images[0])
    return images, ref_img, k_colors, strength


def extract_palette_torch(img_rgb_np, k: int) -> list[dict[str, object]]:
    import numpy as np
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flat = torch.from_numpy(img_rgb_np.reshape(-1, 3)).float().to(device)
    if flat.shape[0] > 40000:
        idx = torch.linspace(0, flat.shape[0] - 1, steps=40000, device=device).long()
        flat = flat[idx]

    perm = torch.randperm(flat.shape[0], device=device)[:k]
    centroids = flat[perm].clone()
    for _ in range(12):
        dists = torch.cdist(flat, centroids)
        assign = torch.argmin(dists, dim=1)
        for ci in range(k):
            mask = assign == ci
            if mask.any():
                centroids[ci] = flat[mask].mean(dim=0)

    counts = torch.bincount(assign, minlength=k).cpu().numpy()
    order = np.argsort(-counts)
    total = max(int(counts.sum()), 1)
    centers = centroids.cpu().numpy().clip(0, 255).astype(int)

    palette = []
    for ci in order:
        r, g, b = int(centers[ci][0]), int(centers[ci][1]), int(centers[ci][2])
        palette.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "ratio": round(float(counts[ci]) / total, 4),
            }
        )
    return palette


def reinhard_color_transfer(src_bgr, ref_bgr, strength: float):
    import cv2
    import numpy as np

    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    s_mean, s_std = src_lab.mean(axis=(0, 1)), src_lab.std(axis=(0, 1)) + 1e-6
    r_mean, r_std = ref_lab.mean(axis=(0, 1)), ref_lab.std(axis=(0, 1)) + 1e-6

    transferred = ((src_lab - s_mean) / s_std) * r_std + r_mean
    blended = src_lab * (1.0 - strength) + transferred * strength
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_LAB2BGR)


def run_inference() -> None:
    import cv2
    from PIL import Image, ImageDraw

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    images, ref_path, k_colors, strength = collect_inputs()
    ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
    if ref_bgr is None:
        raise ValueError(f"Failed to read reference image: {ref_path}")

    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    ref_palette = extract_palette_torch(ref_rgb, k_colors)

    swatch = Image.new("RGB", (k_colors * 120, 120))
    draw = ImageDraw.Draw(swatch)
    for idx, entry in enumerate(ref_palette):
        rgb = tuple(entry["rgb"])
        draw.rectangle([idx * 120, 0, (idx + 1) * 120, 120], fill=rgb)
    swatch_path = OUTPUT_DIR / "palette_swatch.png"
    swatch.save(swatch_path)

    file_reports = []
    for img_path in images:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        palette = extract_palette_torch(rgb, k_colors)
        graded_bgr = reinhard_color_transfer(bgr, ref_bgr, strength)
        graded_out = OUTPUT_DIR / f"{img_path.stem}_graded.png"
        cv2.imwrite(str(graded_out), graded_bgr)

        file_reports.append(
            {
                "image": img_path.name,
                "graded_image": str(graded_out),
                "rgb_mean": [round(float(x), 2) for x in rgb.mean(axis=(0, 1))],
                "rgb_std": [round(float(x), 2) for x in rgb.std(axis=(0, 1))],
                "palette": palette,
            }
        )

    json_out = OUTPUT_DIR / "color_analysis.json"
    json_out.write_text(
        json.dumps(
            {
                "plugin": "color_grade_lut",
                "reference_image": ref_path.name,
                "strength": strength,
                "palette_swatch": str(swatch_path),
                "reference_palette": ref_palette,
                "files": file_reports,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != json_out:
        shutil.copy2(json_out, OUTPUT_PATH)
    print(f"[color_grade_lut] Color analysis & graded PNGs saved to {OUTPUT_DIR} (synced {OUTPUT_PATH})")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class ColorGradeLutRunner:
    """RunnerPlugin implementation for GPU Color Grading & Palette Analysis."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = ColorGradeLutRunner()
