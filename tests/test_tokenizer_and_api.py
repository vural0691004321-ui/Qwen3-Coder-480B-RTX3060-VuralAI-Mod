"""Unit tests for Qwen3 BPE ChatML formatting, multi-turn OpenAI API message formatter,
and Noncommercial License / Upstream Attribution integrity.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_openai_multiturn_chatml_formatting():
    from vuralai_e8_480b_engine import _format_openai_messages

    msgs = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "Write binary search"},
    ]
    out = _format_openai_messages(msgs)
    assert out.startswith("<|im_start|>system\n")
    assert "<|im_start|>user\nHello<|im_end|>\n" in out
    assert "<|im_start|>assistant\nHi there!<|im_end|>\n" in out
    assert out.endswith("<|im_start|>user\nWrite binary search<|im_end|>\n<|im_start|>assistant\n")


def test_bpe_roundtrip_mini_vocab():
    from vuralai_e8_480b_engine import Qwen3BPETokenizer, _bytes_to_unicode

    b2u = _bytes_to_unicode()
    # Build minimal valid byte-level vocab + special tokens
    tokens = [b2u[i] for i in range(256)] + ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    tok = Qwen3BPETokenizer(tokens, merges=[])
    sample = "def hello(): print('Merhaba 480B!')"
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample
    chat = tok.format_chat("test")
    cids = tok.encode(chat)
    assert tok.tok2id["<|im_start|>"] in cids
    assert tok.tok2id["<|im_end|>"] in cids


def test_noncommercial_license_and_notice_present():
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "PolyForm Noncommercial License 1.0.0" in lic
    assert "Copyright 2026 VuralAI" in lic
    assert "www.vuralai.com" in lic
    assert "Noncommercial Purposes" in lic

    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Qwen3-Coder-480B-A35B-Instruct" in notice
    assert "Apache License 2.0" in notice
    assert "www.vuralai.com" in notice

    for doc in ("README.md", "HF_MODEL_CARD.md"):
        txt = (ROOT / doc).read_text(encoding="utf-8")
        assert "www.vuralai.com" in txt
        assert "VuralAI Mod" in txt
        assert "PolyForm Noncommercial" in txt


def test_one_click_launchers_present():
    bat = (ROOT / "start_480b_ve8.bat").read_text(encoding="utf-8")
    sh = (ROOT / "start_480b_ve8.sh").read_text(encoding="utf-8")
    for script in (bat, sh):
        assert "VuralAI Mod" in script
        assert "www.vuralai.com" in script
        assert "download_model.py" in script
        assert "--open-browser" in script
        assert "part03.ve8" in script
