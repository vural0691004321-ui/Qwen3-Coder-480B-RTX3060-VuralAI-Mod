---
language:
- en
- tr
- code
license: other
license_name: polyform-noncommercial-1.0.0
license_link: LICENSE
library_name: pytorch
pipeline_tag: text-generation
base_model: Qwen/Qwen3-Coder-480B-A35B-Instruct
base_model_relation: quantized
tags:
- vuralai
- vuralai-mod
- qwen3
- qwen3-coder
- qwen3-coder-480b
- 480b
- moe
- mixture-of-experts
- e8-lattice
- viazovska-e8
- hadamard
- 1-bit
- quantized
- zero-pruning
- 12gb-vram
- low-vram
- rtx3060
- local-llm
- nvrtc
- cuda
- pytorch
---

# Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod (67.69 GB · 160/160 Experts · 4.25–5.70 t/s on 12 GB RTX 3060)

> **Noncommercial Use Only / Ticari Kullanıma Kapalı:** Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`Copyright 2026 VuralAI`, https://www.vuralai.com). Upstream base model [Qwen/Qwen3-Coder-480B-A35B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct) is attributed under Apache 2.0 (see [NOTICE](NOTICE)).

**English:** **Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod** is a standalone **`67.69 GB` (`-61.2%` vs `174.66 GB Q2_K`)** Viazovska-$E_8$ (`1.06 bpw`) quantized edition of **Qwen3-Coder-480B-A35B-Instruct** with **ALL `160/160` MoE experts preserved (zero pruning)**. Paired with the included **VuralAI V5.5 Ultra NVRTC `SM_86` engine**, it runs live on a consumer **12 GB RTX 3060 + 32 GB RAM + NVMe SSD** at **`4.25 t/s` average / `5.70 t/s` peak** — **`8.2x–11.0x` faster than C++ `llama.cpp` (`0.52 t/s`)** — with **zero external C++/CUDA compiler required**!

**Türkçe:** **Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod**, **Qwen3-Coder-480B-A35B-Instruct** modelinin **hiçbir uzman silmeden (`160/160` uzman tam)** Viazovska-$E_8$ (`1.06 bpw`) kafes sıkıştırmasıyla **`67.69 GB`** boyutuna indirilmiş bağımsız **VuralAI Mod** sürümüdür. Dahili **V5.5 Ultra NVRTC `SM_86`** motoruyla tek bir **RTX 3060 (12 GB VRAM) + 32 GB RAM** bilgisayarda ortalama **`4.25 t/s`**, tepe **`5.70 t/s`** hızda çalışır.

- **GitHub Source, Experiments & Full Test Suite:** [vural0691004321-ui/Qwen3-Coder-480B-RTX3060-VuralAI-Mod](https://github.com/vural0691004321-ui/Qwen3-Coder-480B-RTX3060-VuralAI-Mod)

---

## Model Files (`67.69 GB` Total — Zero Re-Merging Required!)

| File | Size | Description |
| :--- | :---: | :--- |
| `qwen3_480b_e8_1bit.part00.ve8` | `16.17 GB` | Layers `0–15` (`blk.1` lossless `SVD-128`, others `VP-H256-E8` 1.06 bpw, 160 experts/layer) |
| `qwen3_480b_e8_1bit.part01.ve8` | `16.11 GB` | Layers `16–31` (`VP-H256-E8` 1.06 bpw, 160 experts/layer) |
| `qwen3_480b_e8_1bit.part02.ve8` | `16.11 GB` | Layers `32–47` (`VP-H256-E8` 1.06 bpw, 160 experts/layer) |
| `qwen3_480b_e8_1bit.part03.ve8` | `14.09 GB` | Layers `48–61` (`VP-H256-E8` 1.06 bpw, 160 experts/layer) |
| `qwen3_480b_e8_1bit.core.pt` | `5.22 GB` | 62L Attention, Embedding, LM Head, 62 Routers, Norms + Qwen3 BPE Tokenizer |
| `qwen3_480b_e8_1bit.meta.json` | `10 KB` | Architecture metadata & exact 4096-byte aligned layer offsets |

*(The VuralAI engine reads the 4 `.part00..03.ve8` shards directly via multi-threaded `QD=4` zero-copy Direct-I/O — no file merging needed!)*

---

## Verified Benchmarks (RTX 3060 12 GB · 32 GB RAM · Ryzen 7 5700X · NVMe SSD)

| Engine | Disk Size | Startup | Avg Prefill | Avg Decode | Peak Decode | vs `llama.cpp` | Quality (4 Tasks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp` C++ (`Q2_K`)** | `174.66 GB` | ~`15 s` | `2.11 t/s` | `0.52 t/s` | `0.52 t/s` | `1.00x` | 4/4 |
| **VuralAI Mod V2 Turbo** | `67.69 GB` | `8.4 s` | `2.57 t/s` | `1.23 t/s` | `1.30 t/s` | `2.37x–2.50x` | 4/4 |
| **VuralAI Mod V4 NVRTC (`62L INT8`)** | `67.69 GB` | `10.2 s` | `2.70 t/s` | `2.46–2.60 t/s` | `2.82–3.34 t/s` | `4.73x–6.42x` | 4/4 |
| **VuralAI Mod V5 Ultra (`720` VRAM Exp)** | **`67.69 GB`** | **`9.8 s`** | **`3.58 t/s`** | **`4.25 t/s`** | **`5.70 t/s`** | **`8.17x–10.96x`** | **4/4 Clean** |
| **VuralAI Mod V5.5 Ultra (Fused Router)** | **`67.69 GB`** | `11.1 s` | `3.44 t/s` | **`4.24 t/s`** | **`4.60–5.70 t/s`** | **`8.15x–10.96x`** | **4/4 Clean (Cold `3.74→4.60 t/s`)** |

### Quality Transparency (`1.06 bpw` Viazovska-$E_8$ + `H256+INT4-g64` Attention)

| Component / Task | Accuracy / Rating | Notes |
| :--- | :---: | :--- |
| Attention `Q, O` (`62/62L`, `H256+INT4-g64`) | `0.9950` cos | Matches source `Q4_K`; fits 100% in `4.63 GiB` VRAM |
| Attention `K, V` + LM Head (`INT8`) | `0.99995` cos | Lossless vs source |
| `blk.1` Experts (`SVD-128`) | `1.0000` cos | Preserves extreme outlier layer (`kurt=4689.7`) |
| `blk.0, 2..61` Experts (`1.06 bpw E8`) | `0.9781` SwiGLU cos | 62-layer end-to-end logit cos `0.730` |
| Short/Medium English Python Coding | **~8.5/10** | Clean algorithms, type hints, edge-case bug fixes |
| Long Multi-Turn Code (`180+ tok`) | **~7.5/10** | Strong structure & context; occasional minor 1-bit syntax glitch |
| Turkish Prose | **~6.5/10** | Understands prompt & generates code; occasional 1-bit spelling quirks |
| Expert Collapse Resistance | **10/10** | All `160/160` experts intact (zero pruning collapse) |

---

## How to Run — One-Click Launcher / Tek Tıkla Çalıştır (Windows & Linux, 12 GB+ VRAM, 32 GB RAM)

### Option A: One-Click Run (Auto-Install + Auto-Download + Auto-Open Web UI)
- **Windows:** Double-click **`start_480b_ve8.bat`**
- **Linux:** Run **`bash start_480b_ve8.sh`**

Automatically installs CUDA PyTorch (if needed), downloads the `67.69 GB` model shards (if not already present), launches the V5.5 Ultra engine, and opens **http://127.0.0.1:8091** in your browser!

### Option B: Manual CLI
```bash
git clone https://github.com/vural0691004321-ui/Qwen3-Coder-480B-RTX3060-VuralAI-Mod.git
cd Qwen3-Coder-480B-RTX3060-VuralAI-Mod
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 1. Verify NVRTC SM_86 CUDA kernels & E8 codec on your GPU
pytest -v

# 2. Download the 67.69 GB sharded VE8 weights
python download_model.py

# 3. Start OpenAI API + Dark Web Chat UI (auto-opens http://127.0.0.1:8091)
python vuralai_e8_480b_engine.py --serve --port 8091 --top-k 4 --open-browser
```

---

## License — Noncommercial Use Only

**PolyForm Noncommercial License 1.0.0** — Copyright 2026 **VuralAI** ([https://www.vuralai.com](https://www.vuralai.com)).  
Free for personal, educational, and noncommercial research use. **Commercial use is prohibited** without a commercial license.  
**Commercial Licensing / Ticari Lisans:** **[https://www.vuralai.com](https://www.vuralai.com)** (`www.vuralai.com`).
