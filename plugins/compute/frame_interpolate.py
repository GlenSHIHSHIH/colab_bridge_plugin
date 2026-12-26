"""光流動畫補幀運算外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "frame_interpolate",
    "display_name": "光流動畫補幀運算 (Frame Interpolate)",
    "category": "compute",
    "description": "讀取輸入影格序列進行平滑插幀運算，適合 2D 精靈圖與過場動畫補幀",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Optical Flow Frame Interpolation (frame_interpolate)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_frame_interpolate")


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


def collect_frames() -> tuple[list[Path], int, int]:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")

    factor = 2
    fps = 24
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        factor = max(2, int(cfg.get("factor", factor)))
        fps = max(1, int(cfg.get("fps", fps)))

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    frames = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if len(frames) < 2:
        raise FileNotFoundError(
            f"Need at least 2 ordered frame images in {INPUT_DIR} (found {len(frames)})"
        )
    return frames, factor, fps


def interpolate_pair(frame_a, frame_b, alpha: float):
    import cv2
    import numpy as np

    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGRA2GRAY if frame_a.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGRA2GRAY if frame_b.shape[2] == 4 else cv2.COLOR_BGR2GRAY)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_ab = dis.calc(gray_a, gray_b, None)
    flow_ba = dis.calc(gray_b, gray_a, None)

    h, w = gray_a.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    map_ab_x = grid_x - alpha * flow_ab[:, :, 0]
    map_ab_y = grid_y - alpha * flow_ab[:, :, 1]
    map_ba_x = grid_x - (1.0 - alpha) * flow_ba[:, :, 0]
    map_ba_y = grid_y - (1.0 - alpha) * flow_ba[:, :, 1]

    warped_a = cv2.remap(frame_a, map_ab_x, map_ab_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped_b = cv2.remap(frame_b, map_ba_x, map_ba_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    blended = cv2.addWeighted(warped_a, 1.0 - alpha, warped_b, alpha, 0.0)
    return blended


def run_inference() -> None:
    import cv2
    from PIL import Image

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    frames, factor, fps = collect_frames()
    frames_dir = OUTPUT_DIR / "interpolated_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    loaded = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in frames]
    base_h, base_w = loaded[0].shape[:2]
    channels = loaded[0].shape[2] if loaded[0].ndim == 3 else 1

    normalized = []
    for img in loaded:
        if img.shape[:2] != (base_h, base_w):
            img = cv2.resize(img, (base_w, base_h), interpolation=cv2.INTER_AREA)
        if channels == 4 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        normalized.append(img)

    out_sequence = []
    for i in range(len(normalized) - 1):
        out_sequence.append(normalized[i])
        for step in range(1, factor):
            alpha = step / float(factor)
            out_sequence.append(interpolate_pair(normalized[i], normalized[i + 1], alpha))
    out_sequence.append(normalized[-1])

    saved_files = []
    pil_frames = []
    for idx, frame in enumerate(out_sequence):
        out_file = frames_dir / f"frame_{idx:04d}.png"
        cv2.imwrite(str(out_file), frame)
        saved_files.append(str(out_file))
        if frame.shape[2] == 4:
            rgba = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA)
            pil_frames.append(Image.fromarray(rgba, mode="RGBA"))
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(rgb, mode="RGB"))

    gif_out = OUTPUT_DIR / "interpolated.gif"
    duration_ms = max(16, int(round(1000.0 / (fps * factor))))
    pil_frames[0].save(
        gif_out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )

    manifest = OUTPUT_DIR / "interpolate_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "plugin": "frame_interpolate",
                "input_frames": len(frames),
                "output_frames": len(saved_files),
                "factor": factor,
                "gif_preview": str(gif_out),
                "frames": saved_files,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != gif_out:
        shutil.copy2(gif_out, OUTPUT_PATH)
    print(f"[frame_interpolate] Exported {len(saved_files)} frames & GIF to {gif_out} (synced {OUTPUT_PATH})")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class FrameInterpolateRunner:
    """RunnerPlugin implementation for Optical Flow Frame Interpolation."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = FrameInterpolateRunner()
