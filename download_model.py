"""Download the standalone 67.69 GB VuralAI VE8-480B (160/160 Experts, 1.06 bpw) model from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_REPO = "vural6634/Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod"


def main():
    parser = argparse.ArgumentParser(description="Download VuralAI VE8-480B model files from Hugging Face")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "ve8_480b_1bit"))
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} -> {out} ...")
    snapshot_download(
        repo_id=args.repo,
        local_dir=str(out),
        allow_patterns=["qwen3_480b_e8_1bit.*"],
    )
    print("Download complete! Run:")
    print(f"  python vuralai_e8_480b_engine.py --serve --port 8091 --model-dir \"{out}\"")


if __name__ == "__main__":
    main()
