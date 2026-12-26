#!/usr/bin/env python3
"""Scan plugins/*/*.py, compute SHA256 digests, and generate or verify registry.json."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/GlenSHIHSHIH/colab_bridge_plugin"
RAW_BASE_URL = "https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main"

CATEGORIES: dict[str, str] = {
    "art": "美術與圖像生成",
    "modeling": "3D 建模生成",
    "recognition": "辨識與分析",
    "compute": "影像與科學運算",
    "intelligence": "智能與多模態 LLM",
}
_CATEGORY_ORDER = {key: idx for idx, key in enumerate(CATEGORIES)}


def _load_module(path: Path) -> Any:
    mod_name = f"_registry_scan_{path.parent.name}_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)
    return module


def discover_plugin_files(repo_root: Path) -> list[Path]:
    """Return sorted plugin files under plugins/*/*.py excluding '_' prefixed files."""
    plugins_root = repo_root / "plugins"
    if not plugins_root.is_dir():
        return []
    files = [
        p
        for p in plugins_root.glob("*/*.py")
        if p.is_file() and not p.name.startswith("_") and not p.parent.name.startswith("_")
    ]
    return sorted(
        files,
        key=lambda p: (_CATEGORY_ORDER.get(p.parent.name, 999), p.parent.name, p.name),
    )


def build_registry_payload(repo_root: Path) -> dict[str, Any]:
    """Build deterministic registry.json dictionary from plugins/*/*.py."""
    plugin_entries: list[dict[str, Any]] = []

    for file_path in discover_plugin_files(repo_root):
        rel_path = file_path.relative_to(repo_root).as_posix()
        category = file_path.parent.name
        if category not in CATEGORIES:
            raise ValueError(f"Unknown plugin category '{category}' in {rel_path}")

        module = _load_module(file_path)
        meta = getattr(module, "PLUGIN_META", None)
        runner = getattr(module, "RUNNER", None)

        if not isinstance(meta, dict):
            raise ValueError(f"{rel_path} must define dict PLUGIN_META")
        if runner is None or not callable(getattr(runner, "render_script", None)):
            raise ValueError(f"{rel_path} must define RUNNER with render_script()")

        name = str(meta.get("name", "")).strip()
        if not name or name != str(getattr(runner, "name", "")).strip():
            raise ValueError(f"{rel_path}: PLUGIN_META['name'] must match RUNNER.name")
        if meta.get("category") != category:
            raise ValueError(
                f"{rel_path}: PLUGIN_META['category']={meta.get('category')!r} != folder {category!r}"
            )

        raw_bytes = file_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        entry_point = f"plugins.{category}.{file_path.stem}:RUNNER"

        plugin_entries.append(
            {
                "name": name,
                "display_name": str(meta.get("display_name") or runner.display_name),
                "category": category,
                "category_label": CATEGORIES[category],
                "description": str(meta.get("description") or runner.description),
                "version": str(meta.get("version", "1.0.0")),
                "default_gpu": meta.get("default_gpu", getattr(runner, "default_gpu", None)),
                "default_high_mem": meta.get(
                    "default_high_mem", getattr(runner, "default_high_mem", None)
                ),
                "path": rel_path,
                "filename": file_path.name,
                "entry_point": entry_point,
                "sha256": sha256,
                "size_bytes": len(raw_bytes),
                "download_url": f"{RAW_BASE_URL}/{rel_path}",
            }
        )

    return {
        "schema_version": "1.0",
        "repository": REPO_URL,
        "categories": CATEGORIES,
        "plugins": plugin_entries,
    }


def render_registry_json(payload: dict[str, Any]) -> str:
    """Serialize registry payload with deterministic pretty formatting."""
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def check_registry(repo_root: Path, registry_path: Path) -> int:
    """Verify existing registry.json matches plugins/*/*.py content and SHA256 digests."""
    if not registry_path.is_file():
        print(f"ERROR: {registry_path} does not exist.", file=sys.stderr)
        return 1

    expected_payload = build_registry_payload(repo_root)
    expected_text = render_registry_json(expected_payload)
    actual_text = registry_path.read_text(encoding="utf-8")

    if actual_text != expected_text:
        print(
            "ERROR: registry.json is out of date. Run `python3 scripts/build_registry.py` to update.",
            file=sys.stderr,
        )
        return 1

    actual_data = json.loads(actual_text)
    for item in actual_data.get("plugins", []):
        target = repo_root / item["path"]
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != item["sha256"]:
            print(
                f"ERROR: SHA256 mismatch for {item['path']}: {actual_sha} != {item['sha256']}",
                file=sys.stderr,
            )
            return 1

    print(f"OK: {registry_path.name} is up-to-date ({len(expected_payload['plugins'])} plugins verified).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check colab_bridge_plugin registry.json.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify registry.json is up-to-date and all SHA256 checksums match without writing.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom output path (defaults to <repo_root>/registry.json).",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    registry_path = args.output or (repo_root / "registry.json")

    if args.check:
        return check_registry(repo_root, registry_path)

    payload = build_registry_payload(repo_root)
    registry_path.write_text(render_registry_json(payload), encoding="utf-8")
    print(f"Generated {registry_path} with {len(payload['plugins'])} plugins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
