"""Split a single 62.47 GB `.ve8` file into 4 exact layer-boundary shards (`~14–16 GB` each)
for Hugging Face Hub compatibility (well under HF's 50 GB single-file limit).

The VuralAI engine (`DirectIOExpertReader`) reads EITHER the single `.ve8` file OR the
`*.part00.ve8..part03.ve8` shards transparently with zero re-merging required!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LAYER_RANGES = [(0, 16), (16, 32), (32, 48), (48, 62)]
CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB streaming copy


def shard_ve8(model_dir: Path, out_dir: Path):
    meta = json.loads((model_dir / "qwen3_480b_e8_1bit.meta.json").read_text(encoding="utf-8"))
    ve8_path = model_dir / meta["files"]["ve8"]
    layers = {m["layer"]: m for m in meta["layers"]}
    total_size = ve8_path.stat().st_size
    out_dir.mkdir(parents=True, exist_ok=True)

    with ve8_path.open("rb") as src:
        for sidx, (l0, l1) in enumerate(LAYER_RANGES):
            start_off = layers[l0]["offset"]
            end_off = layers[l1]["offset"] if l1 in layers else total_size
            shard_len = end_off - start_off
            assert start_off % 4096 == 0 and shard_len % 4096 == 0, "Shard must stay 4096-byte aligned!"
            dst_path = out_dir / f"qwen3_480b_e8_1bit.part{sidx:02d}.ve8"
            print(f"Writing {dst_path.name}: layers {l0}..{l1-1} | {shard_len / (1024**3):.2f} GiB ({shard_len:,} B)...", flush=True)
            src.seek(start_off)
            rem = shard_len
            with dst_path.open("wb") as dst:
                while rem > 0:
                    buf = src.read(min(CHUNK_BYTES, rem))
                    if not buf:
                        raise EOFError(f"Unexpected EOF in {ve8_path}")
                    dst.write(buf)
                    rem -= len(buf)
    print("All 4 shards created cleanly (4096-byte aligned)!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=r"C:\model_lab\ve8_480b_1bit")
    p.add_argument("--out-dir", default=r"C:\model_lab\ve8_480b_1bit_shards")
    args = p.parse_args()
    shard_ve8(Path(args.model_dir), Path(args.out_dir))
