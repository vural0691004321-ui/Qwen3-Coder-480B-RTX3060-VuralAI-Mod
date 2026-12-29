# Qwen3-Coder-480B-VuralAI-Mod — Run 480B (160/160 Experts, Zero Pruning) on a 12 GB RTX 3060 at 4.25–5.70 t/s

> **License / Lisans:** **PolyForm Noncommercial License 1.0.0** — Strictly **Noncommercial Use Only** (`Copyright 2026 VuralAI`, https://www.vuralai.com). Commercial use is prohibited without prior written permission. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-red.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-Qwen3--Coder--480B--VE8--1Bit--VuralAI--Mod-yellow.svg)](https://huggingface.co/vural6634/Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod)
[![GPU](https://img.shields.io/badge/GPU-RTX%203060%2012GB%20VRAM-76b900.svg)](#benchmarks)
[![Speed](https://img.shields.io/badge/Decode-4.25%20avg%20%7C%205.70%20peak%20t%2Fs-brightgreen.svg)](#benchmarks)

**English:** **VuralAI Mod** compresses and accelerates **Qwen3-Coder-480B-A35B-Instruct** from **`174.66 GB` (`Q2_K`) → `67.69 GB` (`-61.2%`)** with **ALL `160/160` MoE experts intact (zero pruning)** and runs it live on a single consumer **NVIDIA RTX 3060 (12 GB VRAM) + 32 GB DDR4 RAM + NVMe SSD** at **`4.25 t/s` average / `5.70 t/s` peak** — **`8.2x–11.0x` faster than C++ `llama.cpp` (`0.52 t/s`)** — using **PyTorch-embedded NVRTC `SM_86` fused CUDA kernels** (no `nvcc`, no Visual Studio, no `triton`, no Ollama required!).

**Türkçe:** **VuralAI Mod**, **Qwen3-Coder-480B-A35B-Instruct** modelini **hiçbir uzman silmeden (`160/160` uzman tam)** **`174.66 GB`'dan `67.69 GB`'a (`-%61.2`)** sıkıştırır ve tek bir **RTX 3060 (12 GB VRAM) + 32 GB RAM + NVMe SSD** üzerinde harici derleyici (`nvcc`/`cl`/`triton`) gerekmeden ortalama **`4.25 t/s`**, tepe **`5.70 t/s`** hızda (C++ `llama.cpp` `0.52 t/s`'den **`8.2x–11.0x` daha hızlı**) çalıştırır.

- **Hugging Face Weights (67.69 GB Standalone, 4 Shards):** [vural6634/Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod](https://huggingface.co/vural6634/Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod)
- **GitHub Engine, CUDA Kernels, Experiments & Tests:** [vural0691004321-ui/Qwen3-Coder-480B-RTX3060-VuralAI-Mod](https://github.com/vural0691004321-ui/Qwen3-Coder-480B-RTX3060-VuralAI-Mod)

---

## Key Innovations (V5.5 Ultra — VuralAI Mod)

1. **Viazovska $E_8$ Universal Lattice 1.06 bpw Compression (`67.69 GB`, Zero Pruning):**
   - Compresses all `62 × 160 = 9,920` experts (`468.08B` expert params) using **2-sided blockwise Hadamard (`H_256`) + Zero-Bit Variance-Preserving (VP) rescaling + Viazovska's 256-point 8D $E_8$ root codebook** (`240` $E_8$ roots + `16` signed axes = `4 KB` universal codebook, `0` training required!).
   - **U-Adaptive Outlier Protection:** `blk.1` (`kurtosis = 4689.7`, `R128 cos = 1.0000`) is preserved losslessly in `SVD-128` (`6.38 MiB/expert`); all other 61 layers pack into exact 4096-byte aligned `6.0000 MiB` `.ve8` slots.
2. **Zero-Compiler Embedded NVRTC `SM_86` Fused CUDA Kernels (`vuralai_cuda_kernels.py`):**
   - Compiles native Ampere PTX in `~1.3s` directly through PyTorch's bundled `nvrtc64_120_0.dll` / `libnvrtc.so` + CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) — zero `nvcc`, zero `cl.exe`, zero `triton`!
   - **Zero-Alloc `BATCH-4` Shared-Memory `E_8 LUT-GEMM` + Fused `VP/SwiGLU`:** Runs all 4 active experts per layer in **`0.483 ms/layer` → `30.0 ms` for all 62 layers** (`rel_diff = 5.58e-07`, **`7.8x` faster** than eager PyTorch).
   - **62/62L `H_256 + Group-64 INT4` VRAM Attention (`0.9950` cos, `4.63 GiB` total):** Frees `4.09 GiB` VRAM vs `INT8` (`Q: 7.8 ms, O: 7.9 ms` across 62L) so **ALL 62 Attention layers + LM Head stay 100% in RTX 3060 VRAM (`0.0 ms` Attention PCIe DMA)** alongside **`720` Decode-Pure VRAM Experts**!
   - **Fused `T=1` `QK-Norm + RoPE + Static-KV + Online-Softmax GQA Flash-Decode`:** **`60.5 ms → 2.3 ms`** across 62 layers (**`26.3x` faster**, `rel_kv = 0.00e+00`).
   - **Fused Dual Router + `L+1` Speculative Lookahead:** **`37.3 ms → 3.9 ms`** across 62 layers (**`9.6x` faster**).
   - **Total 480B Pure GPU Compute Ceiling:** **`54.8 ms/token` (`18.2 t/s`)**!
3. **3-Tier Exclusive Zero-Copy Memory Hierarchy (`3,920` Cached Experts):**
   - **Tier 1:** `720` Decode-Pure Per-Layer-Fair TinyLFU VRAM Experts (`~4.22 GiB`)
   - **Tier 2:** `1,400` Pinned RAM Experts (`20.9 GB/s` async PCIe 4.0 DMA, **50 ns zero-copy pointer swap** with `DirectIOExpertReader`)
   - **Tier 3:** `1,800` Reusable Zero-Malloc Pageable RAM Experts + `QD=4` Windows `FILE_FLAG_NO_BUFFERING` NVMe Prefetch (`3,434 MB/s`)
   - Transparently reads **either** a single `.ve8` file **or** the 4 Hugging Face `.part00..03.ve8` shards with zero merging!

---

## Benchmarks (RTX 3060 12 GB · 32 GB DDR4 · Ryzen 7 5700X · NVMe SSD)

All tests run on **Qwen3-Coder-480B-A35B-Instruct** (`Top-4`, `160/160` experts intact) across 4 live coding + Turkish tasks (`01_hello_world`, `02_binary_search`, `03_bug_fix`, `04_turkish_explain`):

| Version / Engine | Disk Size | Startup | Avg Prefill | Avg Decode | Peak Decode | Speedup vs `llama.cpp` | Quality (4 Tasks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp` C++ (`Q2_K` baseline)** | `174.66 GB` | ~`15 s` | `2.11 t/s` | `0.52 t/s` | `0.52 t/s` | `1.00x` | 4/4 |
| **VuralAI Mod V1 (FP32 Eager)** | **`67.69 GB`** | `6.5 s` | `2.42 t/s` | `0.48 t/s` | `0.49 t/s` | `0.92x` | 4/4 |
| **VuralAI Mod V2 Turbo (`INT8→BF16`)** | **`67.69 GB`** | `8.4 s` | `2.57 t/s` | `1.23 t/s` | `1.30 t/s` | `2.37x–2.50x` | 4/4 |
| **VuralAI Mod V3 Spec (`K=4`, `0.6B`)** | **`67.69 GB`** | `15.6 s` | `3.02 t/s` | `1.14 t/s` | `1.36 t/s` | `2.19x–2.62x` | 4/4 (`54.9%` accept) |
| **VuralAI Mod V4 NVRTC (`62L INT8` Attn)** | **`67.69 GB`** | `10.2 s` | `2.70 t/s` | `2.46–2.60 t/s` | `2.82–3.34 t/s` | `4.73x–6.42x` | 4/4 |
| **VuralAI Mod V5 Spec (`K=2` / `K=4`)** | **`67.69 GB`** | `18.5 s` | `2.79 t/s` | `2.01 t/s` | `2.30 t/s` | `3.87x–4.42x` | 4/4 (`64.5%` accept at K=2) |
| **VuralAI Mod V5 Ultra (`720` VRAM Exp)** | **`67.69 GB`** | **`9.8 s`** | **`3.58 t/s`** | **`4.25 t/s`** | **`5.70 t/s`** | **`8.17x–10.96x`** | **4/4 Clean** |
| **VuralAI Mod V5.5 Ultra (Fused Router)** | **`67.69 GB`** | `11.1 s` | `3.44 t/s` | **`4.24 t/s`** | **`4.60–5.70 t/s`** | **`8.15x–10.96x`** | **4/4 Clean (Cold `3.74→4.60 t/s`)** |

### Live OpenAI API + Web UI End-to-End Test (`http://127.0.0.1:8091`)

| Request | HTTP | Prefill | Decode | Cache (`VRAM / RAM`) |
| :--- | :---: | :---: | :---: | :---: |
| `GET /health` & `GET /` (Built-in Dark Web UI) | `200` | — | — | Startup `12.27 s` (`720` VRAM + `1400` Pinned) |
| Turn 1: `ThreadSafeLRU` (`180` max tokens, cold) | `200` | **`4.81 t/s`** | **`3.82 t/s`** | `35.8% / 47.1%` |
| Turn 2: Multi-turn follow-up (`~280+` prompt tokens) | `200` | **`4.57 t/s`** | **`3.22 t/s`** | `29.4% / 52.6%` |

---

## Honest Quality Assessment (`1.06 bpw` Viazovska-$E_8$)

| Category | Rating | Observed Behavior |
| :--- | :---: | :--- |
| **Short / Medium English Coding** | **Good (~8.5/10)** | Clean Python functions, type hints, `Binary Search`, bug fixes (`ZeroDivisionError + TypeError`). |
| **Long / Multi-Turn Code (`180+ tok`)** | **Good-Fair (~7.5/10)** | Strong architecture & multi-turn context (`ThreadSafeLRU`); occasional rare 1-bit typo in long generations. |
| **Turkish Prose** | **Fair (~6.5/10)** | Understands prompt & writes valid code; occasional spelling/morphology artifacts from `1.06 bpw` compression. |
| **Stability (Zero Expert Pruning)** | **10/10** | Zero collapse (`160/160` experts preserved — unlike pruned baselines that collapse into `\\\\`). |

---

## Quick Start — One-Click Run / Tek Tıkla Çalıştır

### Option A: True One-Click Launcher (Recommended / Önerilen)
- **Windows:** Double-click **`start_480b_ve8.bat`**
- **Linux:** Run **`bash start_480b_ve8.sh`**

What it does automatically in one click:
1. Checks for CUDA PyTorch (or automatically creates `.venv` and installs PyTorch CUDA 12.4 + `requirements.txt`).
2. Checks for the `67.69 GB` `.ve8` model (or automatically downloads the 4 shards from Hugging Face — resumable!).
3. Starts the V5.5 Ultra OpenAI API server (`~11s` startup) and **automatically opens the built-in Dark Web Chat UI at `http://127.0.0.1:8091`**.

### Option B: Manual CLI & Automated Tests
```bash
# 1. Install dependencies (PyTorch CUDA 12.4+)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. Run Automated Tests (No 67.69 GB Model Needed!)
pytest -v

# 3. Download Standalone 67.69 GB Model from Hugging Face (or convert your own Q2_K via convert_480b_to_ve8.py)
python download_model.py

# 4. Launch Server + Web UI / CLI Chat / 4-Task Benchmark
python vuralai_e8_480b_engine.py --serve --port 8091 --top-k 4 --open-browser
python vuralai_e8_480b_engine.py --chat
python vuralai_e8_480b_engine.py --bench --top-k 4
```

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `vuralai_cuda_kernels.py` | Embedded NVRTC `SM_86` fused CUDA kernels (`E8 SMEM`, `INT4-g64`, `INT8`, `GQA`, `Dual Router`) |
| `vuralai_ve8_codec.py` | Viazovska-$E_8$ 1.06 bpw encoder/decoder, `C_mat_tc` Tensor Core & zero-alloc `BATCH-4` wrappers |
| `vuralai_e8_480b_engine.py` | V5.5 Ultra inference engine (OpenAI API, Web UI, CLI chat, benchmark, sharded `.ve8` Direct-I/O) |
| `cuda_gguf_dequant.py` | Bit-exact (`max_abs_diff = 0.0`) CUDA GGUF dequantizer (`Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`) |
| `convert_480b_to_ve8.py` | Standalone `174.7 GB GGUF → 67.69 GB .ve8` converter (22.3 min on RTX 3060) |
| `qwen3_draft_cuda.py` | Optional `<think>`-aligned `Qwen3-0.6B` CUDA speculative draft runner |
| `start_480b_ve8.bat` / `start_480b_ve8.sh` | True one-click launcher (auto-venv + CUDA PyTorch + auto-download + auto-open Web UI) |
| `download_model.py` / `shard_ve8_for_hf.py` | Hugging Face downloader & 4-shard 4096-aligned splitter |
| `tests/` | Automated `pytest` verification suite (CUDA kernels, codec, sharded I/O, tokenizer, license) |
| `experiments/` & `benchmarks/` | Full roadmap experiments 1–7 (`SVD`, `Hadamard`, `TT/MPO`, `JL/Router`, `RVQ`, `NVMe QD=4`, `E8`) + raw JSON logs |
| `docs/roadmap_480b_experiment_results.md` | Complete scientific report (Turkish) |

---

## License — Noncommercial Use Only

This project (**VuralAI Mod** engine, CUDA kernels, codec, benchmarks, and `.ve8` quantized weights) is released under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**:
- **Allowed:** Personal use, academic/public research, education, benchmarking, noncommercial experimentation.
- **Prohibited:** Commercial use, paid SaaS/API hosting, proprietary internal business deployment without a commercial license.
- **Commercial Licensing / Ticari Lisans:** For commercial licensing inquiries, please contact **VuralAI** at **[https://www.vuralai.com](https://www.vuralai.com)** (`www.vuralai.com`).
- **Upstream Base Model:** Derived from [Qwen/Qwen3-Coder-480B-A35B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct) (Apache License 2.0, Alibaba Cloud / Qwen Team). See [NOTICE](NOTICE).
