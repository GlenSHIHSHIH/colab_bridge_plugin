"""SAM 2 自動物件分割遮罩外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "sam2_segment",
    "display_name": "SAM 2 自動物件分割遮罩",
    "category": "recognition",
    "description": "自動分割圖片前景與物件遮罩，輸出透明 PNG 與遮罩 JSON",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Segment Anything 2 (sam2_segment)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_sam2_segment")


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
        "ultralytics>=8.3.0",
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
    from PIL import Image
    from ultralytics import SAM

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    weights = "sam2.1_b.pt"
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        weights = str(cfg.get("weights", weights))

    model = SAM(weights)
    images = collect_images()
    summaries = []

    for img_path in images:
        pil_img = Image.open(img_path).convert("RGBA")
        w, h = pil_img.size
        preds = model(str(img_path), verbose=False)
        res = preds[0]

        mask_records = []
        combined_mask = np.zeros((h, w), dtype=bool)
        if res.masks is not None and len(res.masks.data) > 0:
            masks_np = res.masks.data.cpu().numpy()
            for idx, m in enumerate(masks_np):
                m_bool = m > 0.5
                combined_mask |= m_bool
                ys, xs = np.where(m_bool)
                if len(xs) == 0:
                    continue
                bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                cut_path = OUTPUT_DIR / f"{img_path.stem}_mask_{idx}.png"
                mask_img = Image.fromarray((m_bool.astype(np.uint8) * 255), mode="L")
                mask_img.save(cut_path)
                mask_records.append(
                    {
                        "id": idx,
                        "area_px": int(m_bool.sum()),
                        "bbox_xyxy": bbox,
                        "mask_file": str(cut_path),
                    }
                )

        rgba_arr = np.array(pil_img)
        if combined_mask.any():
            rgba_arr[:, :, 3] = np.where(combined_mask, 255, 0)
        fg_out = OUTPUT_DIR / f"{img_path.stem}_segmented.png"
        Image.fromarray(rgba_arr, mode="RGBA").save(fg_out)

        summaries.append(
            {
                "image": img_path.name,
                "segmented_png": str(fg_out),
                "mask_count": len(mask_records),
                "masks": mask_records,
            }
        )

    json_out = OUTPUT_DIR / "sam2_masks.json"
    json_out.write_text(
        json.dumps(
            {"plugin": "sam2_segment", "weights": weights, "files": summaries},
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != json_out:
        shutil.copy2(json_out, OUTPUT_PATH)
    print(f"[sam2_segment] Masks saved to {json_out} and synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class Sam2SegmentRunner:
    """RunnerPlugin implementation for SAM 2 segmentation."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = Sam2SegmentRunner()
