"""Offline validation suite for all 22 colab_bridge_plugin runners and registry.json."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_registry import (
    CATEGORIES,
    RAW_BASE_URL,
    check_registry,
    discover_plugin_files,
)

EXPECTED_PLUGINS = {
    "sdxl_art": ("art", "L4", False),
    "flux_art": ("art", "L4", True),
    "rembg_art": ("art", "T4", False),
    "controlnet_canny": ("art", "L4", True),
    "depth_anything": ("art", "T4", False),
    "seamless_pbr": ("art", "L4", False),
    "triposr": ("modeling", "L4", False),
    "instantmesh": ("modeling", "L4", True),
    "sf3d_mesh": ("modeling", "L4", True),
    "shap_e_mesh": ("modeling", "T4", False),
    "hunyuan3d_21": ("modeling", "L4", True),
    "whisper_asr": ("recognition", "T4", False),
    "yolo_detect": ("recognition", "T4", False),
    "sam2_segment": ("recognition", "T4", False),
    "easy_ocr": ("recognition", "T4", False),
    "clip_tagger": ("recognition", "T4", False),
    "realesrgan_upscale": ("compute", "T4", False),
    "frame_interpolate": ("compute", "T4", False),
    "color_grade_lut": ("compute", "T4", False),
    "qwen_vlm": ("intelligence", "L4", True),
    "qwen_coder": ("intelligence", "L4", True),
    "kokoro_tts": ("intelligence", "T4", False),
}

MODEL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VALID_GPUS = {"T4", "L4", "A100", None}
ALLOWED_STDLIB_IMPORTS = {"__future__", "dataclasses", "typing"}


def _plugin_files() -> list[Path]:
    return discover_plugin_files(REPO_ROOT)


def test_expected_twenty_two_plugins_exist() -> None:
    files = _plugin_files()
    names = {p.stem for p in files}
    assert len(files) == 22
    assert names == set(EXPECTED_PLUGINS)


@pytest.mark.parametrize("plugin_path", _plugin_files(), ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_plugin_is_zero_dependency_stdlib_only(plugin_path: Path) -> None:
    tree = ast.parse(plugin_path.read_text(encoding="utf-8"), filename=str(plugin_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert imported <= ALLOWED_STDLIB_IMPORTS, (
        f"{plugin_path.name} imports non-allowed modules: {imported - ALLOWED_STDLIB_IMPORTS}"
    )


@pytest.mark.parametrize("plugin_path", _plugin_files(), ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_plugin_protocol_metadata_and_rendered_script_ast(plugin_path: Path) -> None:
    rel = plugin_path.relative_to(REPO_ROOT).as_posix()
    category = plugin_path.parent.name
    mod_name = f"plugins.{category}.{plugin_path.stem}"
    module = importlib.import_module(mod_name)

    meta = getattr(module, "PLUGIN_META", None)
    runner = getattr(module, "RUNNER", None)

    assert isinstance(meta, dict), f"{rel} missing PLUGIN_META dict"
    for key in (
        "name",
        "display_name",
        "category",
        "description",
        "default_gpu",
        "default_high_mem",
        "version",
    ):
        assert key in meta, f"{rel} PLUGIN_META missing key {key!r}"

    assert runner is not None, f"{rel} missing RUNNER"
    assert not isinstance(runner, type), f"{rel} RUNNER must be an instance, not a class"

    expected_cat, expected_gpu, expected_hm = EXPECTED_PLUGINS[plugin_path.stem]
    assert meta["category"] == expected_cat
    assert category in CATEGORIES
    assert runner.name == meta["name"] == plugin_path.stem
    assert MODEL_NAME_RE.fullmatch(runner.name)
    assert isinstance(runner.display_name, str) and runner.display_name.strip()
    assert isinstance(runner.description, str) and runner.description.strip()
    assert runner.default_gpu in VALID_GPUS
    assert runner.default_gpu == expected_gpu
    assert runner.default_high_mem is expected_hm
    assert meta["version"] == "1.0.0"

    default_script = runner.render_script()
    custom_script = runner.render_script("/content/job_output/custom_artifact.glb")
    for script, target in (
        (default_script, "/content/job_output/model.glb"),
        (custom_script, "/content/job_output/custom_artifact.glb"),
    ):
        assert isinstance(script, str) and len(script) > 100
        ast.parse(script)
        assert "/content/job_input" in script
        assert "/content/job_output" in script
        assert ".deps_installed" in script
        assert "HF_HUB_ENABLE_HF_TRANSFER" in script
        assert "_ensure_disk_space" in script
        assert ("uv pip install --system" in script or "uv pip install --python" in script)
        assert "/root/.cache/huggingface/hub" in script
        assert target in script


def test_pyproject_entry_points_cover_all_plugins() -> None:
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    entry_points = pyproject_data["project"]["entry-points"]["colab_bridge.runners"]
    assert set(entry_points) == set(EXPECTED_PLUGINS)

    for name, target in entry_points.items():
        mod_path, attr = target.split(":", maxsplit=1)
        module = importlib.import_module(mod_path)
        runner = getattr(module, attr)
        assert runner.name == name


def test_registry_json_matches_plugins_and_sha256() -> None:
    registry_path = REPO_ROOT / "registry.json"
    assert registry_path.is_file(), "registry.json must exist at repository root"
    assert check_registry(REPO_ROOT, registry_path) == 0

    data = json.loads(registry_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["repository"] == "https://github.com/GlenSHIHSHIH/colab_bridge_plugin"
    assert data["categories"] == CATEGORIES

    items = data["plugins"]
    assert len(items) == 22
    assert {item["name"] for item in items} == set(EXPECTED_PLUGINS)

    for item in items:
        file_path = REPO_ROOT / item["path"]
        assert file_path.is_file()
        raw = file_path.read_bytes()
        assert item["sha256"] == hashlib.sha256(raw).hexdigest()
        assert item["size_bytes"] == len(raw)
        assert item["download_url"] == f"{RAW_BASE_URL}/{item['path']}"


def test_hunyuan3d_21_worker_script_ast_and_pbr_contract() -> None:
    module = importlib.import_module("plugins.modeling.hunyuan3d_21")
    code = module.RUNNER.render_script("/content/job_output/model.glb")
    tree = ast.parse(code)

    worker_code: str | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_INFER_WORKER_CODE":
                    worker_code = ast.literal_eval(node.value)
                    break

    assert isinstance(worker_code, str)
    ast.parse(worker_code)

    assert "/content/venvs/hunyuan3d_21" in code
    assert ".deps_installed_v2" in code
    assert "fast-simplification" in code
    assert "_install_basicsr_pure" in code
    assert "compile_mesh_painter.sh" in code
    assert "RealESRGAN_x4plus.pth" in code
    assert '"--stage"' in code
    assert '"shape"' in code
    assert '"paint"' in code
    assert "tencent/Hunyuan3D-2.1" in worker_code
    assert "_patch_low_ram_torch_load" in worker_code
    assert "set_default_dtype" in worker_code
    assert "simplify_quadric_decimation" in worker_code
    assert "use_remesh=False" in worker_code
    assert "PBRMaterial" in worker_code
    assert "metallicRoughnessTexture" in worker_code
    assert "is_four_view_sheet" in worker_code
    assert "_flood_fill_remove_background" in worker_code
