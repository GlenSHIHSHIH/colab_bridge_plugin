"""100% 開源免 Token Tencent Hunyuan3D-2.1 (3.3B 幾何 + 2B PBR) 3D .glb 外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "hunyuan3d_21",
    "display_name": "Tencent Hunyuan3D-2.1 (PBR)",
    "category": "modeling",
    "description": (
        "100% 開源免 Token：Hunyuan3D-2.1 3.3B 幾何 + 2B PBR 貼圖"
        "（BaseColor + Metallic + Roughness），自動支援 4-View Sheet 裁切正面與兩階段防 OOM。"
    ),
    "default_gpu": "L4",
    "default_high_mem": True,
    "version": "1.0.0",
}

HUNYUAN3D_21_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Tencent Hunyuan3D-2.1 (PBR)."""

import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_GLB = Path({output_path!r})
REPO_DIR = Path("/content/Hunyuan3D-2.1")
VENV_DIR = Path("/content/venvs/hunyuan3d_21")


def _ensure_disk_space(min_free_gb: float = 15.0) -> None:
    usage = shutil.disk_usage("/content")
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        hf_hub_cache = Path("/root/.cache/huggingface/hub")
        if hf_hub_cache.exists():
            print(
                f"[hunyuan3d_21_runner] Low disk ({{free_gb:.1f}} GB < {{min_free_gb:.1f}} GB); "
                "cleaning HuggingFace hub cache..."
            )
            shutil.rmtree(hf_hub_cache, ignore_errors=True)


def _ensure_venv() -> Path:
    venv_python = VENV_DIR / "bin" / "python"
    if venv_python.exists():
        return venv_python
    VENV_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not shutil.which("uv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
    uv_bin = shutil.which("uv")
    if uv_bin:
        try:
            print(f"[hunyuan3d_21_runner] Creating isolated venv with uv at {{VENV_DIR}}...")
            subprocess.run(
                [uv_bin, "venv", "--system-site-packages", str(VENV_DIR)],
                check=True,
            )
            if venv_python.exists():
                return venv_python
        except (subprocess.CalledProcessError, OSError) as exc:
            print(
                f"[hunyuan3d_21_runner] uv venv failed ({{exc}}); falling back to python -m venv...",
                file=sys.stderr,
            )
            shutil.rmtree(VENV_DIR, ignore_errors=True)
    print(f"[hunyuan3d_21_runner] Creating isolated venv with python -m venv at {{VENV_DIR}}...")
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(VENV_DIR)],
        check=True,
    )
    return venv_python


def _fast_pip_install(venv_python: Path, *args: str) -> None:
    """Install dependencies via `uv pip install --python` with venv pip fallback."""
    if not shutil.which("uv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
    uv_bin = shutil.which("uv")
    if uv_bin:
        try:
            _run_checked(
                [uv_bin, "pip", "install", "--python", str(venv_python), "--quiet", *args],
                label="uv pip install",
            )
            return
        except RuntimeError as exc:
            print(
                f"[hunyuan3d_21_runner] uv pip install failed ({{exc}}); falling back to venv pip...",
                file=sys.stderr,
            )
    _run_checked(
        [str(venv_python), "-m", "pip", "install", "-q", *args],
        label="venv pip install",
    )


def _uninstall_packages(venv_python: Path, *pkgs: str) -> None:
    if not pkgs:
        return
    uv_bin = shutil.which("uv")
    if uv_bin:
        res = subprocess.run(
            [uv_bin, "pip", "uninstall", "--python", str(venv_python), *pkgs],
            check=False,
        )
        if res.returncode == 0:
            return
    subprocess.run([str(venv_python), "-m", "pip", "uninstall", "-y", *pkgs], check=False)


def _run_checked(
    cmd: list[str],
    cwd: Path | None = None,
    label: str = "",
    env: dict[str, str] | None = None,
) -> None:
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0:
        lines = (res.stdout or "").splitlines()
        err_markers = ("error:", "fatal error:", "failed:", "nvcc fatal")
        key_lines = [
            ln for ln in lines
            if any(m in ln.lower() for m in err_markers)
        ][:40]
        tail_lines = lines[-30:]
        key_text = "\\n".join(key_lines)[:2200]
        tail_text = "\\n".join(tail_lines)[-1700:]
        if key_text:
            summary = f"=== KEY ERRORS ===\\n{{key_text}}\\n=== TAIL ===\\n{{tail_text}}"
        else:
            summary = tail_text
        raise RuntimeError(
            f"[hunyuan3d_21_runner] {{label or cmd}} failed (exit {{res.returncode}}):\\n{{summary[:4000]}}"
        )
    if res.stdout:
        print(res.stdout, end="", flush=True)


def _patch_cpp20(setup_py: Path, name: str) -> None:
    if setup_py.is_file():
        setup_text = setup_py.read_text(encoding="utf-8")
        if "c++17" in setup_text:
            setup_py.write_text(setup_text.replace("c++17", "c++20"), encoding="utf-8")
            print(f"[hunyuan3d_21_runner] Patched {{name}}/setup.py: c++17 -> c++20")


def _install_local_ext(venv_python: Path, ext_dir: Path, name: str) -> None:
    _patch_cpp20(ext_dir / "setup.py", name)
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [
            uv_bin,
            "pip",
            "install",
            "-v",
            "--python",
            str(venv_python),
            "--no-build-isolation",
            "--no-deps",
            ".",
        ]
    else:
        cmd = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "-v",
            "--no-build-isolation",
            "--no-deps",
            ".",
        ]
    print(f"[hunyuan3d_21_runner] Installing {{name}} in {{ext_dir}}...")
    _run_checked(cmd, cwd=ext_dir, label=f"{{name}} install")


def _build_paint_extensions(venv_python: Path) -> None:
    custom_rasterizer_dir = REPO_DIR / "hy3dpaint" / "custom_rasterizer"
    _install_local_ext(venv_python, custom_rasterizer_dir, "custom_rasterizer")

    diff_renderer_dir = REPO_DIR / "hy3dpaint" / "DifferentiableRenderer"
    _patch_cpp20(diff_renderer_dir / "setup.py", "DifferentiableRenderer")
    env = {{
        **os.environ,
        "PYTHON": str(venv_python),
        "PATH": f"{{venv_python.parent}}:{{os.environ.get('PATH', '')}}",
    }}
    print("[hunyuan3d_21_runner] Compiling DifferentiableRenderer via compile_mesh_painter.sh...")
    _run_checked(
        ["bash", "hy3dpaint/DifferentiableRenderer/compile_mesh_painter.sh"],
        cwd=REPO_DIR,
        label="DifferentiableRenderer compile_mesh_painter.sh",
        env=env,
    )


def _install_basicsr_pure(venv_python: Path) -> None:
    res = subprocess.run(
        [str(venv_python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    site_packages = Path(res.stdout.strip())
    target_dir = site_packages / "basicsr"
    if (target_dir / "archs" / "rrdbnet_arch.py").exists():
        return

    tar_path = Path("/tmp/basicsr-1.4.2.tar.gz")
    print("[hunyuan3d_21_runner] Downloading BasicSR 1.4.2 source tarball...")
    urllib.request.urlretrieve(
        "https://github.com/XPixelGroup/BasicSR/archive/refs/tags/v1.4.2.tar.gz",
        str(tar_path),
    )
    extract_root = Path("/tmp/basicsr_extract")
    shutil.rmtree(extract_root, ignore_errors=True)
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_root)

    src_dir = extract_root / "BasicSR-1.4.2" / "basicsr"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(src_dir, target_dir)

    (target_dir / "version.py").write_text(
        "__version__ = '1.4.2'\\n__gitsha__ = 'unknown'\\nversion_info = (1, 4, 2)\\n",
        encoding="utf-8",
    )

    degradations_py = target_dir / "data" / "degradations.py"
    if degradations_py.is_file():
        deg_text = degradations_py.read_text(encoding="utf-8")
        old_import = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
        new_import = "from torchvision.transforms.functional import rgb_to_grayscale"
        if old_import in deg_text:
            degradations_py.write_text(
                deg_text.replace(old_import, new_import),
                encoding="utf-8",
            )

    shutil.rmtree(extract_root, ignore_errors=True)
    print(f"[hunyuan3d_21_runner] Installed pure-Python basicsr 1.4.2 into {{target_dir}}")


def ensure_dependencies() -> Path:
    if not REPO_DIR.exists():
        _run_checked(
            ["git", "clone", "--depth", "1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git", str(REPO_DIR)],
            label="git clone Hunyuan3D-2.1",
        )
    venv_python = _ensure_venv()
    req_marker = REPO_DIR / ".deps_installed_v2"
    if not (req_marker.exists() and venv_python.exists()):
        try:
            _fast_pip_install(venv_python, "hf_transfer")
        except Exception:
            pass
        _fast_pip_install(
            venv_python,
            "setuptools",
            "wheel",
            "ninja",
            "pybind11",
            "transformers==4.46.3",
            "diffusers==0.31.0",
            "huggingface_hub==0.27.1",
            "accelerate==1.1.1",
            "safetensors",
            "einops",
            "omegaconf",
            "pyyaml",
            "configargparse",
            "timm",
            "tqdm",
            "psutil",
            "torchmetrics",
            "pytorch-lightning",
            "trimesh",
            "fast-simplification",
            "pygltflib",
            "xatlas",
            "imageio",
            "scikit-image",
            "opencv-python-headless",
            "Pillow",
            "addict",
            "future",
            "lmdb",
            "yapf",
        )
        _fast_pip_install(venv_python, "--no-deps", "realesrgan==0.3.0")
        _install_basicsr_pure(venv_python)
        for opt_pkg in ("pymeshlab", "rembg"):
            try:
                _fast_pip_install(venv_python, opt_pkg)
            except Exception as opt_err:
                print(f"[hunyuan3d_21_runner] Optional package {{opt_pkg}} skipped ({{opt_err}})")
        _uninstall_packages(venv_python, "kernels")
        _build_paint_extensions(venv_python)

        ckpt_path = REPO_DIR / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth"
        if not ckpt_path.exists():
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[hunyuan3d_21_runner] Downloading RealESRGAN_x4plus.pth to {{ckpt_path}}...")
            urllib.request.urlretrieve(
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                str(ckpt_path),
            )
        req_marker.write_text("ok\\n", encoding="utf-8")
    return venv_python


def collect_images() -> list[Path]:
    exts = {{".png", ".jpg", ".jpeg", ".webp"}}
    images = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )
    if not images:
        raise FileNotFoundError(f"No input images found in {{INPUT_DIR}}")
    return images


_INFER_WORKER_CODE = """import argparse
from collections import deque
import gc
import json
import os
import re
import sys
from pathlib import Path

_VIEW_PATTERN = re.compile(r"(?:^|[^a-z])(front|back|left|right)(?:[^a-z]|$)")


def detect_view_map(image_paths: list[Path]) -> dict[str, Path]:
    view_map: dict[str, Path] = {{}}
    for path in image_paths:
        stem = path.stem.lower()
        match = _VIEW_PATTERN.search(stem)
        if match:
            view = match.group(1)
        else:
            view = next((v for v in ("front", "back", "left", "right") if v in stem), None)
        if view is not None and view not in view_map:
            view_map[view] = path
    return view_map


def select_primary_image(image_paths: list[Path], view_map: dict[str, Path]) -> Path:
    if not image_paths:
        raise ValueError("image_paths must not be empty")
    return view_map.get("front", image_paths[0])


def is_four_view_sheet(path: Path, width: int, height: int) -> bool:
    stem = path.stem.lower()
    if _VIEW_PATTERN.search(stem):
        return False
    if height <= 0:
        return False
    aspect = width / height
    if aspect >= 2.2:
        return True
    sheet_keywords = ("4view", "4_view", "turnaround", "sheet")
    if any(kw in stem for kw in sheet_keywords) and aspect >= 1.8:
        return True
    return False


def _detect_header_crop_y(img) -> int:
    width, height = img.size
    if width <= 0 or height <= 0:
        return 0
    max_y = max(1, int(height * 0.15))
    raw = img.convert("L").tobytes()
    seen_dark = False
    white_run = 0
    white_start = 0

    for y in range(max_y):
        row = raw[y * width : (y + 1) * width]
        min_px = min(row)
        if not seen_dark:
            if min_px < 200:
                seen_dark = True
        else:
            if min_px >= 245:
                if white_run == 0:
                    white_start = y
                white_run += 1
            else:
                if white_run >= 4:
                    return white_start + min(10, white_run // 2)
                white_run = 0

    if seen_dark and white_run >= 4:
        return white_start + min(10, white_run // 2)
    return 0


def split_four_view_sheet(sheet_path: Path, out_dir: Path) -> dict[str, Path]:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(sheet_path) as img:
        img.load()
        width, height = img.size
        crop_top = _detect_header_crop_y(img)
        views = ("front", "left", "right", "back")
        view_map: dict[str, Path] = {{}}
        for idx, view in enumerate(views):
            x0 = (width * idx) // 4
            x1 = (width * (idx + 1)) // 4
            cropped = img.crop((x0, crop_top, x1, height))
            out_path = out_dir / f"{{sheet_path.stem}}_split_{{view}}.png"
            cropped.save(out_path)
            view_map[view] = out_path
        return view_map


def _is_uniform_border_background(img, tolerance: int = 24) -> tuple[bool, tuple[int, int, int]]:
    rgb_img = img if img.mode == "RGB" else img.convert("RGB")
    width, height = rgb_img.size
    if width <= 0 or height <= 0:
        return (False, (255, 255, 255))
    pts = [
        (0, 0),
        (width - 1, 0),
        (0, height - 1),
        (width - 1, height - 1),
        (width // 2, 0),
        (width // 2, height - 1),
        (0, height // 2),
        (width - 1, height // 2),
    ]
    samples = [rgb_img.getpixel(p)[:3] for p in pts]
    mid = len(samples) // 2
    br = sorted(c[0] for c in samples)[mid]
    bg = sorted(c[1] for c in samples)[mid]
    bb = sorted(c[2] for c in samples)[mid]
    matches = sum(
        1
        for r, g, b in samples
        if max(abs(r - br), abs(g - bg), abs(b - bb)) <= tolerance
    )
    return (matches >= 6, (br, bg, bb))


def _flood_fill_remove_background(
    img,
    bg_rgb: tuple[int, int, int],
    tolerance: int = 28,
):
    from PIL import Image

    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    w, h = rgba.size
    if w <= 0 or h <= 0:
        return rgba
    if max(w, h) > 1024:
        scale = 1024.0 / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        rgba = rgba.resize((new_w, new_h), resample)
        w, h = rgba.size

    buf = bytearray(rgba.tobytes())
    visited = bytearray(w * h)
    queue: deque[int] = deque()
    br, bg, bb = bg_rgb

    def _matches(idx: int) -> bool:
        off = idx * 4
        return (
            abs(buf[off] - br) <= tolerance
            and abs(buf[off + 1] - bg) <= tolerance
            and abs(buf[off + 2] - bb) <= tolerance
        )

    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx] and _matches(idx):
                visited[idx] = 1
                queue.append(idx)
    for y in range(1, h - 1):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx] and _matches(idx):
                visited[idx] = 1
                queue.append(idx)

    while queue:
        idx = queue.popleft()
        buf[idx * 4 + 3] = 0
        x = idx % w
        y = idx // w
        if x > 0:
            n = idx - 1
            if not visited[n] and _matches(n):
                visited[n] = 1
                queue.append(n)
        if x + 1 < w:
            n = idx + 1
            if not visited[n] and _matches(n):
                visited[n] = 1
                queue.append(n)
        if y > 0:
            n = idx - w
            if not visited[n] and _matches(n):
                visited[n] = 1
                queue.append(n)
        if y + 1 < h:
            n = idx + w
            if not visited[n] and _matches(n):
                visited[n] = 1
                queue.append(n)

    return Image.frombytes("RGBA", (w, h), bytes(buf))


def _has_existing_transparency(img) -> bool:
    if img.mode != "RGBA":
        return False
    alpha_bytes = img.tobytes()[3::4]
    return bool(alpha_bytes) and min(alpha_bytes) < 250


def _prepare_rgba_image(path: Path):
    from PIL import Image

    with Image.open(path) as raw_img:
        raw_img.load()
        img = raw_img.copy()

    if _has_existing_transparency(img):
        return img

    is_uniform, bg_rgb = _is_uniform_border_background(img)
    if is_uniform:
        out = _flood_fill_remove_background(img, bg_rgb)
        print(
            f"[hunyuan3d_21_runner] Removed uniform background via flood-fill for {{path.name}} "
            f"(bg={{bg_rgb}})"
        )
        return out

    return img.convert("RGBA")


def _patch_low_ram_torch_load(torch_mod) -> None:
    if getattr(torch_mod, "_hy3d_mmap_patched", False):
        return
    orig_load = torch_mod.load

    def _low_ram_load(f, *args, **kwargs):
        if "mmap" not in kwargs and isinstance(f, (str, os.PathLike)):
            try:
                return orig_load(f, *args, mmap=True, **kwargs)
            except (TypeError, RuntimeError) as exc:
                if "mmap" not in str(exc).lower():
                    raise
        return orig_load(f, *args, **kwargs)

    torch_mod.load = _low_ram_load
    torch_mod._hy3d_mmap_patched = True
    print("[hunyuan3d_21_runner] Patched torch.load with mmap=True fallback for low-RAM loading")


def _run_shape_stage(repo_dir: Path, output_dir: Path, image_paths: list[Path]) -> None:
    if not image_paths:
        raise ValueError("No input image paths provided to shape stage")

    os.chdir(str(repo_dir))
    sys.path.insert(0, str(repo_dir / "hy3dshape"))
    import torch
    from PIL import Image
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    view_map = detect_view_map(image_paths)
    if len(image_paths) == 1 and len(view_map) == 0:
        with Image.open(image_paths[0]) as probe_img:
            width, height = probe_img.size
            if is_four_view_sheet(image_paths[0], width, height):
                header_crop_y = _detect_header_crop_y(probe_img)
                view_map = split_four_view_sheet(image_paths[0], Path("/content/job_input_split_hy3d21"))
                print(
                    f"[hunyuan3d_21_runner] Detected 4-view sheet {{image_paths[0].name}} "
                    f"({{width}}x{{height}}) -> split into front/left/right/back "
                    f"(header_crop_y={{header_crop_y}})"
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    primary_image_path = select_primary_image(image_paths, view_map)
    primary_rgba_path = output_dir / "_primary_rgba.png"
    primary_rgba_img = _prepare_rgba_image(primary_image_path)
    primary_rgba_img.save(primary_rgba_path)

    print(
        f"[hunyuan3d_21_runner] Stage 1 (shape) tencent/Hunyuan3D-2.1 | "
        f"primary={{primary_image_path.name}} (total={{len(image_paths)}})"
    )
    _patch_low_ram_torch_load(torch)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
    finally:
        torch.set_default_dtype(prev_dtype)
    mesh = shape_pipeline(image=primary_rgba_img)[0]

    del shape_pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    face_count = len(getattr(mesh, "faces", ()))
    if face_count > 40000:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=40000)
        except TypeError:
            mesh = mesh.simplify_quadric_decimation(40000)
        new_faces = len(getattr(mesh, "faces", ()))
        print(f"[hunyuan3d_21_runner] Decimated mesh: {{face_count}} -> {{new_faces}} faces")

    shape_mesh_path = output_dir / "_shape_mesh.glb"
    stage_meta_path = output_dir / "_stage_meta.json"
    mesh.export(str(shape_mesh_path))
    stage_meta_path.write_text(
        json.dumps({{"primary_image": str(primary_rgba_path)}}),
        encoding="utf-8",
    )
    print(f"[hunyuan3d_21_runner] Stage 1 (shape) saved white mesh to {{shape_mesh_path}}")


def _find_pbr_textures(obj_path: Path) -> tuple[Path | None, Path | None, Path | None, Path | None, list[Path]]:
    tex_dir = obj_path.parent
    stem_lower = obj_path.stem.lower()
    exts = {{".png", ".jpg", ".jpeg", ".webp"}}
    candidates = sorted(
        p for p in tex_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in exts
        and p.name != "_primary_rgba.png"
        and p.stem.lower().startswith(stem_lower)
    )
    if not candidates:
        candidates = sorted(
            p for p in tex_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in exts
            and p.name != "_primary_rgba.png"
        )

    albedo_path: Path | None = None
    metallic_path: Path | None = None
    roughness_path: Path | None = None
    mr_path: Path | None = None

    for p in candidates:
        s = p.stem.lower()
        if "metallic" in s and metallic_path is None:
            metallic_path = p
        elif "roughness" in s and roughness_path is None:
            roughness_path = p
        elif (s.endswith("_mr") or "_mr_" in s) and mr_path is None:
            mr_path = p

    for ext in (".jpg", ".jpeg", ".png"):
        exact = obj_path.with_suffix(ext)
        if exact.is_file():
            albedo_path = exact
            break

    if albedo_path is None:
        for p in candidates:
            s = p.stem.lower()
            if any(k in s for k in ("albedo", "basecolor", "base_color", "diffuse")):
                albedo_path = p
                break

    if albedo_path is None:
        excluded = {{metallic_path, roughness_path, mr_path}}
        for p in candidates:
            s = p.stem.lower()
            if p not in excluded and "normal" not in s and "bump" not in s:
                albedo_path = p
                break

    return albedo_path, metallic_path, roughness_path, mr_path, candidates


def _run_paint_stage(repo_dir: Path, output_dir: Path, output_glb: Path) -> None:
    os.chdir(str(repo_dir))
    sys.path.insert(0, str(repo_dir / "hy3dpaint"))
    try:
        from torchvision_fix import apply_fix
        apply_fix()
    except Exception as fix_err:
        print(f"[hunyuan3d_21_runner] torchvision_fix skipped ({{fix_err}})")

    from PIL import Image
    import torch
    import trimesh
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    _patch_low_ram_torch_load(torch)

    shape_mesh_path = output_dir / "_shape_mesh.glb"
    stage_meta_path = output_dir / "_stage_meta.json"
    stage_meta = json.loads(stage_meta_path.read_text(encoding="utf-8"))
    primary_image_path = Path(stage_meta["primary_image"])

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    if vram_gb >= 20.0:
        max_num_view = 6
        render_size = 1024
        texture_size = 2048
    else:
        max_num_view = 4
        render_size = 1024
        texture_size = 1024

    config = Hunyuan3DPaintConfig(max_num_view=max_num_view, resolution=512)
    config.render_size = render_size
    config.texture_size = texture_size
    config.realesrgan_ckpt_path = str(repo_dir / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth")
    print(
        f"[hunyuan3d_21_runner] Stage 2 (paint) GPU VRAM={{vram_gb:.1f}}GB | "
        f"views={{max_num_view}} render={{render_size}} tex={{texture_size}}"
    )
    paint_pipeline = Hunyuan3DPaintPipeline(config)

    painted_obj_target = output_dir / "_painted.obj"
    print(f"[hunyuan3d_21_runner] Stage 2 (paint PBR) starting with primary image: {{primary_image_path.name}}")
    try:
        painted_ret = paint_pipeline(
            mesh_path=str(shape_mesh_path),
            image_path=str(primary_image_path),
            output_mesh_path=str(painted_obj_target),
            use_remesh=False,
            save_glb=False,
        )
    except Exception as paint_err:
        raise RuntimeError(
            f"Hunyuan3D-2.1 PBR texture pipeline failed for {{primary_image_path.name}}: {{paint_err}}"
        ) from paint_err

    obj_path = Path(painted_ret) if painted_ret else painted_obj_target
    if not obj_path.is_file():
        raise FileNotFoundError(f"Painted OBJ not found at {{obj_path}}")

    mesh = trimesh.load(str(obj_path), force="mesh")
    albedo_path, metallic_path, roughness_path, mr_path, candidates = _find_pbr_textures(obj_path)
    print(f"[hunyuan3d_21_runner] Discovered PBR texture files: {{[p.name for p in candidates]}}")

    albedo_img = None
    if albedo_path is not None and albedo_path.is_file():
        with Image.open(albedo_path) as raw_alb:
            albedo_img = raw_alb.convert("RGB")
    else:
        existing_mat = getattr(mesh.visual, "material", None)
        albedo_img = getattr(existing_mat, "baseColorTexture", None)
        if albedo_img is None:
            albedo_img = getattr(existing_mat, "image", None)

    if albedo_img is None:
        raise RuntimeError(
            f"No albedo/baseColorTexture produced for {{obj_path.name}} (candidates={{[p.name for p in candidates]}})"
        )

    mr_img = None
    if mr_path is not None and mr_path.is_file():
        with Image.open(mr_path) as raw_mr:
            mr_img = raw_mr.convert("RGB")
    elif metallic_path is not None or roughness_path is not None:
        size = albedo_img.size
        if roughness_path is not None and roughness_path.is_file():
            with Image.open(roughness_path) as raw_r:
                rough_L = raw_r.convert("L").resize(size)
        else:
            rough_L = Image.new("L", size, 255)
        if metallic_path is not None and metallic_path.is_file():
            with Image.open(metallic_path) as raw_m:
                metal_L = raw_m.convert("L").resize(size)
        else:
            metal_L = Image.new("L", size, 0)
        mr_img = Image.merge("RGB", (Image.new("L", size, 255), rough_L, metal_L))

    if mr_img is not None:
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=albedo_img,
            metallicRoughnessTexture=mr_img,
            metallicFactor=1.0,
            roughnessFactor=1.0,
        )
    else:
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=albedo_img,
            metallicFactor=0.0,
            roughnessFactor=1.0,
        )

    mesh.visual.material = material
    output_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_glb))
    print(
        f"[hunyuan3d_21_runner] Exported PBR GLB to {{output_glb}} "
        f"(albedo={{albedo_path.name if albedo_path else 'material'}}, "
        f"metallic={{metallic_path.name if metallic_path else None}}, "
        f"roughness={{roughness_path.name if roughness_path else None}}, "
        f"mr={{mr_path.name if mr_path else None}})"
    )

    for tmp_file in [shape_mesh_path, stage_meta_path, output_dir / "_primary_rgba.png", obj_path, obj_path.with_suffix(".mtl"), *candidates]:
        try:
            if tmp_file != output_glb:
                tmp_file.unlink(missing_ok=True)
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("shape", "paint"), required=True)
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-glb", required=True)
    parser.add_argument("images", nargs="*")
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir)
    output_dir = Path(args.output_dir)
    output_glb = Path(args.output_glb)
    if args.stage == "shape":
        _run_shape_stage(repo_dir, output_dir, [Path(p) for p in args.images])
    else:
        _run_paint_stage(repo_dir, output_dir, output_glb)


if __name__ == "__main__":
    main()
"""


def _run_worker_stage(cmd: list[str], stage_name: str) -> None:
    print(f"[hunyuan3d_21_runner] Launching stage '{{stage_name}}'...")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Hunyuan3D-2.1 stage '{{stage_name}}' subprocess exited with code {{ret}}")


def run_inference(venv_python: Path, image_paths: list[Path]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    worker_path = Path("/content/_hy3d21_infer_worker.py")
    worker_path.write_text(_INFER_WORKER_CODE, encoding="utf-8")

    _run_worker_stage(
        [
            str(venv_python),
            "-u",
            str(worker_path),
            "--stage",
            "shape",
            "--repo-dir",
            str(REPO_DIR),
            "--output-dir",
            str(OUTPUT_DIR),
            "--output-glb",
            str(OUTPUT_GLB),
            *(str(p) for p in image_paths),
        ],
        "shape",
    )
    _run_worker_stage(
        [
            str(venv_python),
            "-u",
            str(worker_path),
            "--stage",
            "paint",
            "--repo-dir",
            str(REPO_DIR),
            "--output-dir",
            str(OUTPUT_DIR),
            "--output-glb",
            str(OUTPUT_GLB),
        ],
        "paint",
    )


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    _ensure_disk_space()
    venv_python = ensure_dependencies()
    images = collect_images()
    print(f"[hunyuan3d_21_runner] Collected {{len(images)}} input image(s): {{[p.name for p in images]}}")
    run_inference(venv_python, images)


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class Hunyuan3D21Runner:
    """RunnerPlugin implementation for Tencent Hunyuan3D-2.1 (PBR)."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render remote Tencent Hunyuan3D-2.1 (PBR) runner script for execution on Colab."""
        return HUNYUAN3D_21_SCRIPT_TEMPLATE.format(output_path=output_path)


RUNNER = Hunyuan3D21Runner()
