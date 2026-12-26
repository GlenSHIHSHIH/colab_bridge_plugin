"""OpenCLIP 美術素材自動分類打標外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "clip_tagger",
    "display_name": "OpenCLIP 美術素材自動分類打標",
    "category": "recognition",
    "description": "針對美術資產自動輸出風格、題材、材質相似度標籤 JSON",
    "default_gpu": "T4",
    "default_high_mem": False,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for OpenCLIP Asset Tagger (clip_tagger)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_clip_tagger")

DEFAULT_TAXONOMY = {
    "style": [
        "pixel art",
        "hand-painted stylized",
        "cel-shaded anime",
        "photorealistic PBR",
        "low-poly 3D",
        "dark gothic fantasy",
        "cyberpunk sci-fi",
        "watercolor concept art",
    ],
    "subject": [
        "character portrait",
        "weapon or melee prop",
        "armor or wearable gear",
        "environment building or architecture",
        "natural foliage or rock",
        "UI icon or badge",
        "creature or monster",
        "seamless surface texture",
    ],
    "material": [
        "weathered metal",
        "carved wood",
        "mossy stone",
        "glowing magic crystal",
        "woven fabric or leather",
        "ceramic or glass",
    ],
}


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
        "open_clip_torch>=2.29.0",
        "Pillow>=10.4.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_inputs() -> tuple[list[Path], dict[str, list[str]], int]:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")

    taxonomy = dict(DEFAULT_TAXONOMY)
    top_k = 3
    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        top_k = int(cfg.get("top_k", top_k))
        if isinstance(cfg.get("taxonomy"), dict):
            taxonomy = {str(k): [str(v) for v in vals] for k, vals in cfg["taxonomy"].items()}

    labels_txt = INPUT_DIR / "labels.txt"
    if labels_txt.is_file():
        custom = [line.strip() for line in labels_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        if custom:
            taxonomy["custom"] = custom

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in img_exts
    )
    if not images:
        raise FileNotFoundError(f"No input images found in {INPUT_DIR}")
    return images, taxonomy, top_k


def run_inference() -> None:
    import open_clip
    import torch
    from PIL import Image

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    images, taxonomy, top_k = load_inputs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    encoded_groups = {}
    with torch.no_grad():
        for group, labels in taxonomy.items():
            tokens = tokenizer([f"game art asset, {lbl}" for lbl in labels]).to(device)
            text_feat = model.encode_text(tokens)
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
            encoded_groups[group] = (labels, text_feat)

    results = []
    for img_path in images:
        image_input = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            img_feat = model.encode_image(image_input)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        tags_by_group = {}
        for group, (labels, text_feat) in encoded_groups.items():
            probs = (100.0 * img_feat @ text_feat.T).softmax(dim=-1)[0]
            scores, indices = torch.topk(probs, k=min(top_k, len(labels)))
            tags_by_group[group] = [
                {"label": labels[int(idx)], "score": round(float(sc), 4)}
                for sc, idx in zip(scores.tolist(), indices.tolist())
            ]

        results.append({"image": img_path.name, "tags": tags_by_group})

    json_out = OUTPUT_DIR / "clip_tags.json"
    json_out.write_text(
        json.dumps(
            {
                "plugin": "clip_tagger",
                "model": "ViT-B-32/laion2b_s34b_b79k",
                "files": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != json_out:
        shutil.copy2(json_out, OUTPUT_PATH)
    print(f"[clip_tagger] Asset tags saved to {json_out} and synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class ClipTaggerRunner:
    """RunnerPlugin implementation for OpenCLIP Asset Tagger."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = ClipTaggerRunner()
