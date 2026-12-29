#!/usr/bin/env bash
# VuralAI Mod — Qwen3-Coder-480B V5.5 Ultra One-Click Launcher (Linux)
# Noncommercial Use Only · Commercial Licensing: https://www.vuralai.com
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================================"
echo "  VuralAI Mod — Qwen3-Coder-480B-A35B V5.5 Ultra (67.69 GB · 160/160 Experts)"
echo "  Noncommercial Use Only · Commercial Licensing: https://www.vuralai.com"
echo "============================================================================"

# 1. Pick Python with CUDA PyTorch or auto-create .venv
if [ -x "$ROOT/.venv/bin/python" ]; then
    PY_EXE="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import torch, numpy, huggingface_hub; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    PY_EXE="python3"
    echo "[OK] Existing CUDA PyTorch environment detected."
else
    echo "[1/3] Creating .venv and installing PyTorch CUDA 12.4 + requirements..."
    python3 -m venv "$ROOT/.venv"
    PY_EXE="$ROOT/.venv/bin/python"
fi

if ! "$PY_EXE" -c "import torch, numpy, huggingface_hub; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    "$PY_EXE" -m pip install --upgrade pip
    "$PY_EXE" -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    "$PY_EXE" -m pip install -r "$ROOT/requirements.txt"
fi

# 2. Locate 67.69 GB VE8 model or auto-download from Hugging Face
has_model() {
    local d="$1"
    [ -f "$d/qwen3_480b_e8_1bit.meta.json" ] && [ -f "$d/qwen3_480b_e8_1bit.core.pt" ] && (
        [ -f "$d/qwen3_480b_e8_1bit.ve8" ] || (
            [ -f "$d/qwen3_480b_e8_1bit.part00.ve8" ] &&
            [ -f "$d/qwen3_480b_e8_1bit.part01.ve8" ] &&
            [ -f "$d/qwen3_480b_e8_1bit.part02.ve8" ] &&
            [ -f "$d/qwen3_480b_e8_1bit.part03.ve8" ]
        )
    )
}

MODEL_DIR=""
for cand in "$ROOT/ve8_480b_1bit" "$ROOT"; do
    if has_model "$cand"; then
        MODEL_DIR="$cand"
        break
    fi
done

if [ -z "$MODEL_DIR" ]; then
    MODEL_DIR="$ROOT/ve8_480b_1bit"
    echo "[2/3] Downloading 67.69 GB VuralAI Mod weights from Hugging Face (resumable)..."
    "$PY_EXE" "$ROOT/download_model.py" --out-dir "$MODEL_DIR"
else
    echo "[OK] Found 67.69 GB VE8 model in $MODEL_DIR"
fi

# 3. Launch server + auto-open built-in Dark Web UI
echo "[3/3] Starting VuralAI Mod V5.5 Ultra (~11s startup) -> http://127.0.0.1:8091"
exec "$PY_EXE" "$ROOT/vuralai_e8_480b_engine.py" --serve --port 8091 --top-k 4 --open-browser --model-dir "$MODEL_DIR"
