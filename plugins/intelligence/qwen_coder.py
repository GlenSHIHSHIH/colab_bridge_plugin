"""Qwen2.5-Coder-7B 程式碼與 Shader 生成外掛（零外部依賴）。"""

from __future__ import annotations

from dataclasses import dataclass

PLUGIN_META: dict[str, object] = {
    "name": "qwen_coder",
    "display_name": "Qwen2.5-Coder-7B 程式碼與 Shader 生成",
    "category": "intelligence",
    "description": "讀取輸入指令／程式碼檔執行生成、重構或 Godot Shader 撰寫，輸出 Markdown/JSON（建議 High-RAM）",
    "default_gpu": "L4",
    "default_high_mem": True,
    "version": "1.0.0",
}

_SCRIPT_TEMPLATE = '''"""Auto-generated Colab runner for Qwen2.5-Coder-7B-Instruct (qwen_coder)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_DIR = Path("/content/job_input")
OUTPUT_DIR = Path("/content/job_output")
OUTPUT_PATH = Path(__OUTPUT_PATH__)
DEPS_DIR = Path("/content/.deps_qwen_coder")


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
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
    )
    marker.write_text("ok\\n", encoding="utf-8")


def load_inputs() -> tuple[str, str, int]:
    system_prompt = (
        "You are a senior game engine & shader engineer (Godot 4 GDScript/GLSL, Python, Go). "
        "Provide clean, production-ready code with concise explanation."
    )
    instruction = "請撰寫一個 Godot 4 2D 精靈圖邊緣發光（Outline + Dissolve）gdshader，附參數註解與使用範例。"
    max_new_tokens = 1536
    code_snippets: list[str] = []

    if INPUT_DIR.exists():
        cfg_file = INPUT_DIR / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            instruction = str(cfg.get("prompt", instruction))
            system_prompt = str(cfg.get("system_prompt", system_prompt))
            max_new_tokens = int(cfg.get("max_new_tokens", max_new_tokens))

        for txt_name in ("prompt.txt", "input.txt"):
            txt_file = INPUT_DIR / txt_name
            if txt_file.is_file():
                text = txt_file.read_text(encoding="utf-8").strip()
                if text:
                    instruction = text
                break

        code_exts = {".py", ".gd", ".gdshader", ".glsl", ".go", ".ts", ".js", ".cs", ".md"}
        for p in sorted(INPUT_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in code_exts and p.name not in {"prompt.txt", "input.txt"}:
                content = p.read_text(encoding="utf-8", errors="replace")
                code_snippets.append(f"### File: {p.name}\\n```\\n{content}\\n```")

    full_user_prompt = instruction
    if code_snippets:
        full_user_prompt = f"{instruction}\\n\\n## Context Files\\n" + "\\n\\n".join(code_snippets)
    return system_prompt, full_user_prompt, max_new_tokens


def run_inference() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    system_prompt, user_prompt, max_new_tokens = load_inputs()
    model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            do_sample=True,
        )

    trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response_text = tokenizer.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    md_out = OUTPUT_DIR / "coder_output.md"
    json_out = OUTPUT_DIR / "coder_output.json"

    md_out.write_text(response_text + "\\n", encoding="utf-8")
    json_out.write_text(
        json.dumps(
            {
                "plugin": "qwen_coder",
                "model_id": model_id,
                "prompt": user_prompt,
                "markdown_file": str(md_out),
                "response": response_text,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )

    if OUTPUT_PATH != json_out:
        shutil.copy2(json_out, OUTPUT_PATH)
    print(f"[qwen_coder] Output saved to {md_out} & {json_out} (synced {OUTPUT_PATH})")


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_dependencies()
    run_inference()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class QwenCoderRunner:
    """RunnerPlugin implementation for Qwen2.5-Coder-7B."""

    name: str = str(PLUGIN_META["name"])
    display_name: str = str(PLUGIN_META["display_name"])
    description: str = str(PLUGIN_META["description"])
    default_gpu: str | None = str(PLUGIN_META["default_gpu"])
    default_high_mem: bool | None = bool(PLUGIN_META["default_high_mem"])

    def render_script(self, output_path: str = "/content/job_output/model.glb") -> str:
        """Render the standalone Colab Python execution script."""
        return _SCRIPT_TEMPLATE.replace("__OUTPUT_PATH__", repr(output_path))


RUNNER = QwenCoderRunner()
