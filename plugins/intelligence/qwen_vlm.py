"""Qwen2.5-VL-7B 多模態圖像理解與資產描述外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "qwen_vlm",
    "display_name": "Qwen2.5-VL-7B Multimodal VLM",
    "category": "intelligence",
    "description": "多模態視覺語言模型：自動解析遊戲美術圖、UI 截圖、材質結構與資產中繼描述（建議 High-RAM）",
    "default_gpu": "L4",
    "default_high_mem": True,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Qwen2.5-VL-7B-Instruct (qwen_vlm)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_qwen_vlm")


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
        "transformers>=4.49.0",
        "accelerate>=1.0.0",
        "qwen-vl-utils>=0.0.10",
        "Pillow>=10.4.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_inputs() -> tuple[list[Path], str, int]:
    prompt = (
        "請用繁體中文詳細分析這張遊戲開發相關圖片，包含：主體物件、材質與光影特徵、"
        "構圖風格、建議的 3D 建模拆件重點，以及適用的遊戲資產標籤（JSON/條列皆可）。"
    )
    max_new_tokens = 768

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")

    cfg_file = INPUT_DIR / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        prompt = str(cfg.get("prompt", prompt))
        max_new_tokens = int(cfg.get("max_new_tokens", max_new_tokens))

    for txt_name in ("prompt.txt", "input.txt"):
        txt_file = INPUT_DIR / txt_name
        if txt_file.is_file():
            text = txt_file.read_text(encoding="utf-8").strip()
            if text:
                prompt = text
            break

    img_exts = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in img_exts
    )
    if not images:
        raise FileNotFoundError(f"No input images found in {INPUT_DIR}")
    return images, prompt, max_new_tokens


def run_inference() -> None:
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    images, prompt, max_new_tokens = load_inputs()
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)

    analyses = []
    for img_path in images:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{img_path}"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        analyses.append({"image": img_path.name, "analysis": output_text})

    json_out = OUTPUT_DIR / "vlm_analysis.json"
    md_out = OUTPUT_DIR / "vlm_analysis.md"

    json_out.write_text(
        json.dumps(
            {
                "plugin": "qwen_vlm",
                "model_id": model_id,
                "prompt": prompt,
                "results": analyses,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    md_sections = [
        f"## {item['image']}\\n\\n{item['analysis']}\\n" for item in analyses
    ]
    md_out.write_text("\\n".join(md_sections), encoding="utf-8")

    if OUTPUT_PATH != json_out:
        shutil.copy2(json_out, OUTPUT_PATH)
    print(f"[qwen_vlm] Analysis saved to {json_out} and synced to {OUTPUT_PATH}")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class QwenVlmRunner:
    """RunnerPlugin implementation for Qwen2.5-VL-7B."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = QwenVlmRunner()
