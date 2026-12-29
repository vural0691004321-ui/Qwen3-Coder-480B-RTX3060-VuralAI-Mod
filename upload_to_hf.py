"""Publish VuralAI Mod model card, inference scripts, tests, meta.json, and (optionally) sharded 67.69 GB weights to Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi

REPO_ID = "vural6634/Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod"
RELEASE_DIR = Path(r"C:\model_lab\release_qwen3_480b_ve8")
MODEL_DIR = Path(r"C:\model_lab\ve8_480b_1bit")
SHARD_DIR = Path(r"C:\model_lab\ve8_480b_1bit_shards")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=REPO_ID)
    p.add_argument("--upload-weights", action="store_true", help="Also upload core.pt (5.22 GB) and 4 .ve8 shards (62.47 GB)")
    args = p.parse_args()

    api = HfApi()
    url = api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True, private=False)
    print(f"Hugging Face repo ready: {url}", flush=True)

    # 1. Upload Model Card, Noncommercial License, Notice, Meta, Inference Code, and Tests
    files_to_upload = [
        (RELEASE_DIR / "HF_MODEL_CARD.md", "README.md"),
        (RELEASE_DIR / "LICENSE", "LICENSE"),
        (RELEASE_DIR / "NOTICE", "NOTICE"),
        (RELEASE_DIR / "requirements.txt", "requirements.txt"),
        (RELEASE_DIR / "vuralai_cuda_kernels.py", "vuralai_cuda_kernels.py"),
        (RELEASE_DIR / "vuralai_ve8_codec.py", "vuralai_ve8_codec.py"),
        (RELEASE_DIR / "vuralai_e8_480b_engine.py", "vuralai_e8_480b_engine.py"),
        (RELEASE_DIR / "cuda_gguf_dequant.py", "cuda_gguf_dequant.py"),
        (RELEASE_DIR / "qwen3_draft_cuda.py", "qwen3_draft_cuda.py"),
        (RELEASE_DIR / "download_model.py", "download_model.py"),
        (RELEASE_DIR / "start_480b_ve8.bat", "start_480b_ve8.bat"),
        (RELEASE_DIR / "start_480b_ve8.sh", "start_480b_ve8.sh"),
        (MODEL_DIR / "qwen3_480b_e8_1bit.meta.json", "qwen3_480b_e8_1bit.meta.json"),
        (RELEASE_DIR / "tests" / "test_cuda_kernels.py", "tests/test_cuda_kernels.py"),
        (RELEASE_DIR / "tests" / "test_ve8_codec.py", "tests/test_ve8_codec.py"),
        (RELEASE_DIR / "tests" / "test_tokenizer_and_api.py", "tests/test_tokenizer_and_api.py"),
        (RELEASE_DIR / "tests" / "test_live_smoke.py", "tests/test_live_smoke.py"),
        (RELEASE_DIR / "benchmarks" / "ve8_live_benchmark_v5_ultra_direct.json", "benchmarks/ve8_live_benchmark_v5_ultra_direct.json"),
        (RELEASE_DIR / "benchmarks" / "ve8_live_benchmark_v55_ultra_direct.json", "benchmarks/ve8_live_benchmark_v55_ultra_direct.json"),
        (RELEASE_DIR / "benchmarks" / "ve8_live_api_test_results.json", "benchmarks/ve8_live_api_test_results.json"),
    ]
    for src, dst in files_to_upload:
        if not src.is_file():
            raise FileNotFoundError(f"Missing release file: {src}")
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=args.repo, repo_type="model", commit_message=f"Upload {dst} (VuralAI Mod V5.5)")
        print(f"  Uploaded {dst}", flush=True)

    if args.upload_weights:
        core_pt = MODEL_DIR / "qwen3_480b_e8_1bit.core.pt"
        print(f"Uploading {core_pt.name} (5.22 GB)...", flush=True)
        api.upload_file(path_or_fileobj=str(core_pt), path_in_repo=core_pt.name, repo_id=args.repo, repo_type="model", commit_message="Upload core.pt (5.22 GB)")
        for sp in sorted(SHARD_DIR.glob("qwen3_480b_e8_1bit.part*.ve8")):
            print(f"Uploading {sp.name} ({sp.stat().st_size / (1024**3):.2f} GiB)...", flush=True)
            api.upload_file(path_or_fileobj=str(sp), path_in_repo=sp.name, repo_id=args.repo, repo_type="model", commit_message=f"Upload {sp.name}")
        print("All 67.69 GB weights uploaded to Hugging Face!", flush=True)


if __name__ == "__main__":
    main()
