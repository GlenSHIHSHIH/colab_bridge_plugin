"""InstantMesh 多視角稀疏重建 3D .glb 外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "instantmesh",
    "display_name": "InstantMesh Multi-View 3D",
    "category": "modeling",
    "description": "Zero123++ 多視角擴散與 LRM 稀疏重建生成結構完整 3D .glb 網格（建議 High-RAM）",
    "default_gpu": "L4",
    "default_high_mem": True,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for InstantMesh (instantmesh)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_GLB = Path(__OUTPUT_PATH__)
REPO_DIR = Path("/content/InstantMesh")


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
            ["git", "clone", "--depth", "1", "https://github.com/TencentARC/InstantMesh.git", str(REPO_DIR)],
            check=True,
        )
    marker = REPO_DIR / ".deps_installed"
    if marker.exists():
        return
    _fast_pip_install("-r", str(REPO_DIR / "requirements.txt"))
    _fast_pip_install("trimesh>=4.4.0")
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_GLB.parent.mkdir(parents=True, exist_ok=True)

    run_out = OUTPUT_DIR / "instantmesh_raw"
    run_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(REPO_DIR / "run.py"),
        str(REPO_DIR / "configs" / "instant-mesh-large.yaml"),
        str(image_path),
        "--output_path",
        str(run_out),
        "--export_texmap",
    ]
    subprocess.run(cmd, cwd=str(REPO_DIR), check=True)

    candidates = sorted(run_out.rglob("*.glb")) or sorted(run_out.rglob("*.obj"))
    if not candidates:
        raise FileNotFoundError(f"InstantMesh did not produce any mesh under {run_out}")

    chosen = candidates[0]
    if chosen.suffix.lower() == ".glb":
        shutil.copy2(chosen, OUTPUT_GLB)
    else:
        import trimesh

        mesh = trimesh.load(chosen, force="mesh")
        mesh.export(str(OUTPUT_GLB))

    print(f"[instantmesh] Exported 3D GLB to {OUTPUT_GLB}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    images = collect_images()
    print(f"[instantmesh] Using primary image: {images[0].name} (total={len(images)})")
    run_inference(images[0])


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class InstantMeshRunner:
    """RunnerPlugin implementation for InstantMesh."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = InstantMeshRunner()
