"""Optional live 480B metadata & file integrity smoke test.
Automatically skipped on machines without the 67.69 GB `.ve8` model downloaded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def _find_model_dir() -> Path | None:
    candidates = [
        Path(os.environ.get("VURALAI_VE8_MODEL_DIR", "")),
        Path(__file__).resolve().parent.parent / "ve8_480b_1bit",
        Path(r"C:\model_lab\ve8_480b_1bit"),
    ]
    for p in candidates:
        if p and (p / "qwen3_480b_e8_1bit.meta.json").is_file():
            return p
    return None


MODEL_DIR = _find_model_dir()


@pytest.mark.skipif(MODEL_DIR is None, reason="67.69 GB VE8 model directory not present locally")
def test_live_ve8_model_package_integrity():
    meta = json.loads((MODEL_DIR / "qwen3_480b_e8_1bit.meta.json").read_text(encoding="utf-8"))
    assert meta["architecture"]["n_layers"] == 62
    assert meta["architecture"]["n_experts"] == 160
    assert len(meta["layers"]) == 62
    assert (MODEL_DIR / meta["files"]["core"]).is_file()
    single = MODEL_DIR / meta["files"]["ve8"]
    shards = sorted(MODEL_DIR.glob("qwen3_480b_e8_1bit.part*.ve8"))
    assert single.is_file() or len(shards) >= 1, "Missing .ve8 weight file(s)"
