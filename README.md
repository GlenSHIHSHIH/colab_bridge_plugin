# `colab_bridge_plugin`

官方多領域 AI Runner 外掛庫，專為 [`colab_bridge`](https://github.com/GlenSHIHSHIH/colab_bridge) 設計。涵蓋 **美術、3D 建模、辨識、運算、智能** 5 大領域共 **22 個零依賴（Zero-Dependency）自包含外掛**，支援單檔熱丟入 `plugins/`、Dashboard / CLI 一鍵安裝，以及透過 `uv pip install` 以 Python `entry_points` 一次安裝全部外掛。

---

## 📦 外掛分類總表（5 大領域 × 22 個外掛）

| 領域 | 外掛名稱 (`name`) | 顯示名稱 | 預設 GPU | High-RAM | 說明 | Raw 下載網址 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **美術 (`art`)** | `sdxl_art` | Stable Diffusion XL (SDXL 1.0) | `L4` | `false` | 高品質遊戲概念美術圖、角色立繪與 PBR 貼圖生成（文生圖 / 圖生圖） | [sdxl_art.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/art/sdxl_art.py) |
| **美術 (`art`)** | `flux_art` | FLUX.1-schnell Fast Art | `L4` | `true` | FLUX.1-schnell 4 步極速高品質概念圖生成 | [flux_art.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/art/flux_art.py) |
| **美術 (`art`)** | `rembg_art` | BiRefNet / rembg Background Removal | `T4` | `false` | 角色立繪、道具與貼圖透明底（RGBA）批次自動去背 | [rembg_art.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/art/rembg_art.py) |
| **美術 (`art`)** | `controlnet_canny` | SDXL ControlNet Canny 線稿上色 | `L4` | `true` | 讀取線稿／草圖，透過 OpenCV Canny + SDXL ControlNet 生成精準構圖概念圖 | [controlnet_canny.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/art/controlnet_canny.py) |
| **美術 (`art`)** | `depth_anything` | Depth Anything V2 深度圖估計 | `T4` | `false` | 由單張圖片產出高精度 16-bit/8-bit 深度圖供 2.5D 視差與法線貼圖製作 | [depth_anything.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/art/depth_anything.py) |
| **美術 (`art`)** | `seamless_pbr` | Seamless PBR 無縫材質貼圖生成 | `L4` | `false` | 利用循環卷積（Circular Conv2d）生成無縫貼圖與 Normal / Roughness 貼圖組 | [seamless_pbr.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/art/seamless_pbr.py) |
| **建模 (`modeling`)** | `triposr` | StabilityAI TripoSR | `L4` | `false` | 單張圖像秒級重建 3D 網格模型與頂點色彩並匯出 `.glb` | [triposr.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/modeling/triposr.py) |
| **建模 (`modeling`)** | `instantmesh` | InstantMesh Multi-View 3D | `L4` | `true` | Zero123++ 多視角擴散與 LRM 稀疏重建生成結構完整 3D `.glb` | [instantmesh.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/modeling/instantmesh.py) |
| **建模 (`modeling`)** | `sf3d_mesh` | Stable Fast 3D (SF3D) 極速網格 | `L4` | `true` | 單圖極速重建含 UV 展開與材質之 `.glb` 3D 模型 | [sf3d_mesh.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/modeling/sf3d_mesh.py) |
| **建模 (`modeling`)** | `shap_e_mesh` | Shap-E 快速白箱 3D 原型 | `T4` | `false` | 極省 CU 的文字／圖片轉白箱 3D 網格 `.glb` 原型工具 | [shap_e_mesh.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/modeling/shap_e_mesh.py) |
| **建模 (`modeling`)** | `hunyuan3d_21` | Tencent Hunyuan3D-2.1 (PBR) | `L4` | `true` | 100% 開源免 Token：Hunyuan3D-2.1 3.3B 幾何 + 2B PBR 貼圖（BaseColor + Metallic + Roughness），自動支援 4-View Sheet 裁切正面與兩階段防 OOM。 | [hunyuan3d_21.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/modeling/hunyuan3d_21.py) |
| **辨識 (`recognition`)** | `whisper_asr` | Whisper large-v3-turbo ASR | `T4` | `false` | 多語系高精度語音辨識，自動產出時間軸 JSON、逐字稿與 `.srt` 字幕 | [whisper_asr.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/recognition/whisper_asr.py) |
| **辨識 (`recognition`)** | `yolo_detect` | Ultralytics YOLOv11 Detection | `T4` | `false` | 高速影像物件偵測、邊界框 JSON 與標註圖產生 | [yolo_detect.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/recognition/yolo_detect.py) |
| **辨識 (`recognition`)** | `sam2_segment` | SAM 2 自動物件分割遮罩 | `T4` | `false` | 自動分割圖片前景與物件遮罩，輸出透明 PNG 與遮罩 JSON | [sam2_segment.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/recognition/sam2_segment.py) |
| **辨識 (`recognition`)** | `easy_ocr` | EasyOCR 多語系文字辨識 | `T4` | `false` | 支援繁體中文與英文之圖片文字辨識與座標 JSON 匯出 | [easy_ocr.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/recognition/easy_ocr.py) |
| **辨識 (`recognition`)** | `clip_tagger` | OpenCLIP 美術素材自動分類打標 | `T4` | `false` | 針對美術資產自動輸出風格、題材、材質相似度標籤 JSON | [clip_tagger.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/recognition/clip_tagger.py) |
| **運算 (`compute`)** | `realesrgan_upscale` | Real-ESRGAN 4x Upscaler | `T4` | `false` | 遊戲貼圖、UI 圖示與立繪 2x / 4x 超解析放大與降噪運算 | [realesrgan_upscale.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/compute/realesrgan_upscale.py) |
| **運算 (`compute`)** | `frame_interpolate` | 光流動畫補幀運算 (Frame Interpolate) | `T4` | `false` | 讀取輸入影格序列進行平滑插幀運算，產出影格與 GIF 預覽 | [frame_interpolate.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/compute/frame_interpolate.py) |
| **運算 (`compute`)** | `color_grade_lut` | GPU 色調統一與色彩分析 (Color Grade) | `T4` | `false` | 執行批次色彩分布分析、主色票提取與目標色調映射 | [color_grade_lut.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/compute/color_grade_lut.py) |
| **智能 (`intelligence`)** | `qwen_vlm` | Qwen2.5-VL-7B Multimodal VLM | `L4` | `true` | 多模態圖像理解：解析遊戲美術圖、材質結構與資產描述 | [qwen_vlm.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/intelligence/qwen_vlm.py) |
| **智能 (`intelligence`)** | `qwen_coder` | Qwen2.5-Coder-7B 程式碼與 Shader 生成 | `L4` | `true` | 讀取輸入指令／程式碼檔執行生成、重構或 Godot Shader 撰寫 | [qwen_coder.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/intelligence/qwen_coder.py) |
| **智能 (`intelligence`)** | `kokoro_tts` | Kokoro / Bark NPC 語音台詞合成 (TTS) | `T4` | `false` | 讀取輸入台詞 `.txt` 合成 NPC 語音草稿 `.wav` 音檔 | [kokoro_tts.py](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/intelligence/kokoro_tts.py) |

> 完整外掛清單與 SHA-256 校驗資訊亦收錄於根目錄 [`registry.json`](https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/registry.json)。

---

## 🚀 安裝與使用方式

### 方式一：`uv pip install` 全家桶一鍵安裝（`entry_points` 自動探索）

所有 22 個外掛已註冊於 `pyproject.toml` 的 `[project.entry-points."colab_bridge.runners"]`，直接在 `colab_bridge` 虛擬環境安裝本套件即可自動載入：

```bash
uv pip install git+https://github.com/GlenSHIHSHIH/colab_bridge_plugin.git
```

安裝完成後重啟 `colab-bridge serve`，即可透過 `GET /api/v1/3d/models` 或 Dashboard 下拉選單看到全部 22 個 `entry_point` 外掛。

---

### 方式二：在 `colab_bridge` Dashboard / 本機 `plugins/` 單檔熱載入

每個 `.py` 外掛皆**零外部依賴**（僅使用 Python 標準庫 `dataclasses` / `typing`），可單獨下載任一檔案放入 `colab_bridge/plugins/`：

```bash
# 例如只安裝 SDXL 與 Real-ESRGAN 到 colab_bridge/plugins/
curl -fsSL https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/art/sdxl_art.py \
  -o /path/to/colab_bridge/plugins/sdxl_art.py

curl -fsSL https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/plugins/compute/realesrgan_upscale.py \
  -o /path/to/colab_bridge/plugins/realesrgan_upscale.py
```

若使用支援 `registry.json` 的 `colab_bridge` Dashboard 外掛商店，直接貼上以下 Registry URL 即可一鍵瀏覽分類並安裝＋校驗 SHA-256：

```text
https://raw.githubusercontent.com/GlenSHIHSHIH/colab_bridge_plugin/main/registry.json
```

或前往 [GitHub Releases (`plugins-latest`)](https://github.com/GlenSHIHSHIH/colab_bridge_plugin/releases/tag/plugins-latest) 直接下載單檔 `.py` 或 `colab-bridge-plugins-all.tar.gz`。

---

## 🧩 外掛設計規範（相容 `colab_bridge` 雙軌機制）

1. **自包含零依賴**：外掛檔僅依賴 Python 3.11+ 標準庫，定義 `PLUGIN_META`、`RunnerPlugin` 實作類別與模組層級 `RUNNER` 實例。
2. **遠端依賴快取**：`render_script()` 生成的 Colab 執行腳本皆具備 `.deps_installed` 標記檔機制，同一 GPU Session 複用時不重複執行 `pip install`。
3. **輸入輸出契約相容**：
   - 統一從 `/content/job_input` 讀取輸入資產（圖片、音訊/影片、`prompt.txt` 或 `config.json`）。
   - 建模類（`triposr`、`instantmesh`）將 `.glb` 輸出至 `output_path`（預設 `/content/job_output/model.glb`）。
   - 其餘類別（美術、辨識、運算、智能）於 `/content/job_output/` 產出完整結果檔（PNG / JSON / SRT / MD），同時將主結果同步寫入 `output_path`，確保相容 `colab_bridge` 單檔拉回機制。

---

## 🛠️ 開發、測試與 `registry.json` 生成

```bash
# 安裝開發測試依賴
uv sync --dev

# 執行完整離線測試（含 zero-dependency AST 檢查、RunnerPlugin 協定與 SHA256 驗證）
uv run pytest -v

# 重新掃描 plugins/*/*.py 並更新 registry.json
python3 scripts/build_registry.py

# 檢查 registry.json 是否與外掛檔案及 SHA256 一致
python3 scripts/build_registry.py --check
```

---

## ⚙️ GitHub Actions CI/CD 運作說明

Workflow 定義於 [`.github/workflows/release-plugins.yml`](.github/workflows/release-plugins.yml)：

1. **`validate` Job**（於每次 `push` 到 `main`、發佈 `v*` tag 或手動觸發時執行）：
   - 使用 Python 3.11 與 `uv` 安裝測試依賴並執行 `uv run pytest -v`
   - 執行 `uv run python scripts/build_registry.py --check` 確保 `registry.json` 為最新且所有 SHA-256 吻合
2. **`release` Job**（`validate` 通過後自動觸發）：
   - 打包 `dist/colab-bridge-plugins-all.tar.gz`、複製全部單檔 `dist/*.py` 與 `dist/registry.json`
   - 透過 `softprops/action-gh-release@v2` 自動發佈 Release（`v*` tag 建立對應版本；推送 `main` 則自動更新 rolling release `plugins-latest`）
