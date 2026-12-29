"""Full 62-Layer Converter: Qwen3-Coder-480B-A35B-Instruct (174.7 GB Q2_K) -> VuralAI VE8 1.06 bpw (~67.7 GB).

Produces a standalone, 4096-byte sector-aligned package in C:\\model_lab\\ve8_480b_1bit\\:
  1. qwen3_480b_e8_1bit.ve8       (~62.47 GB, 9,920 experts: blk.1 SVD-128 [6.38 MiB], blk.0 & 2..61 VP-H256-E8 [6.00 MiB])
  2. qwen3_480b_e8_1bit.core.pt   (~5.21 GB, all non-expert raw GGUF bytes + token_embd + tokenizer vocab)
  3. qwen3_480b_e8_1bit.meta.json (exact slot byte offsets, architecture params, conversion report)
"""

from __future__ import annotations

import glob
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader

from cuda_gguf_dequant import dequant_cuda
from vuralai_ve8_codec import (
    D_FF,
    D_MODEL,
    E8_EXPERT_SLOT_BYTES,
    GROUP_SIZE,
    SVD_EXPERT_SLOT_BYTES,
    SVD_RANK,
    VE8Tables,
    pack_e8_expert_slot,
    pack_svd128_expert_slot,
)

SHARD_GLOB = r"C:\model_lab\qwen3_480b_q2k\Q2_K\*.gguf"
OUT_DIR = Path(r"C:\model_lab\ve8_480b_1bit")
VE8_PATH = OUT_DIR / "qwen3_480b_e8_1bit.ve8"
CORE_PATH = OUT_DIR / "qwen3_480b_e8_1bit.core.pt"
META_PATH = OUT_DIR / "qwen3_480b_e8_1bit.meta.json"

N_LAYERS = 62
N_EXPERTS = 160
DEVICE = torch.device("cuda")


def save_standalone_core(readers: list[GGUFReader], tmap: dict) -> float:
    """Save all non-expert tensors + token_embd + tokenizer vocab in one fast-loading .core.pt file."""
    t0 = time.perf_counter()
    print(f"[1/3] Saving standalone core + tokenizer to {CORE_PATH}...", flush=True)
    raw_tensors = {}
    f32_tensors = {}
    qtypes = {}

    for name, t in tmap.items():
        if "_exps." in name:
            continue
        qname = t.tensor_type.name
        qtypes[name] = qname
        if qname == "F32":
            f32_tensors[name] = torch.from_numpy(np.array(t.data, dtype=np.float32, copy=True))
        else:
            raw_tensors[name] = torch.from_numpy(np.array(t.data, dtype=np.uint8, copy=True))

    tokens = readers[0].fields["tokenizer.ggml.tokens"].contents()
    # Convert any bytes tokens to str cleanly
    tokens_str = [tk.decode("utf-8", errors="replace") if isinstance(tk, bytes) else str(tk) for tk in tokens]
    merges = readers[0].fields["tokenizer.ggml.merges"].contents() if "tokenizer.ggml.merges" in readers[0].fields else []
    merges_str = [m.decode("utf-8", errors="replace") if isinstance(m, bytes) else str(m) for m in merges]

    payload = {
        "f32": f32_tensors,
        "raw": raw_tensors,
        "qtypes": qtypes,
        "tokens": tokens_str,
        "merges": merges_str,
    }
    torch.save(payload, CORE_PATH)
    gb = CORE_PATH.stat().st_size / 1e9
    print(f"      Saved core ({gb:.2f} GB) in {time.perf_counter() - t0:.1f}s!", flush=True)
    return gb


def convert_all_experts(tmap: dict, tables: VE8Tables) -> tuple[list[dict], float, float]:
    """Stream all 62 layers x 160 experts -> GPU VP-H256-E8 / SVD-128 -> 4096-aligned .ve8 file.
    Uses a background disk-writer thread so NVMe write overlaps with GPU encoding!
    """
    print(f"[2/3] Converting all {N_LAYERS} layers x {N_EXPERTS} experts ({N_LAYERS*N_EXPERTS:,} experts) to {VE8_PATH}...", flush=True)
    t_start = time.perf_counter()
    layer_meta = []

    write_q: queue.Queue[bytes | None] = queue.Queue(maxsize=16)
    write_err: list[Exception] = []

    def writer_worker():
        try:
            with open(VE8_PATH, "wb", buffering=32 * 1024 * 1024) as fh:
                while True:
                    chunk = write_q.get()
                    if chunk is None:
                        break
                    fh.write(chunk)
        except Exception as exc:
            write_err.append(exc)

    wt = threading.Thread(target=writer_worker, daemon=True)
    wt.start()

    offset = 0
    for layer in range(N_LAYERS):
        t_l = time.perf_counter()
        tg = tmap[f"blk.{layer}.ffn_gate_exps.weight"]
        tu = tmap[f"blk.{layer}.ffn_up_exps.weight"]
        td = tmap[f"blk.{layer}.ffn_down_exps.weight"]

        is_svd = (layer == 1)
        slot_bytes = SVD_EXPERT_SLOT_BYTES if is_svd else E8_EXPERT_SLOT_BYTES
        kind = "svd128" if is_svd else "vp_h256_e8_1bit"
        layer_offset = offset

        for e in range(N_EXPERTS):
            if write_err:
                raise write_err[0]
            wg = dequant_cuda(tg.data[e], tg.tensor_type.name, DEVICE)
            wu = dequant_cuda(tu.data[e], tu.tensor_type.name, DEVICE)
            wd = dequant_cuda(td.data[e], td.tensor_type.name, DEVICE)
            if is_svd:
                packed = pack_svd128_expert_slot(wg, wu, wd)
            else:
                packed = pack_e8_expert_slot(wg, wu, wd, tables)
            del wg, wu, wd
            write_q.put(packed)
            offset += slot_bytes

        layer_meta.append({
            "layer": layer,
            "kind": kind,
            "offset": layer_offset,
            "slot_bytes": slot_bytes,
            "n_experts": N_EXPERTS,
        })

        elapsed = time.perf_counter() - t_start
        done_layers = layer + 1
        eta_min = (elapsed / done_layers) * (N_LAYERS - done_layers) / 60.0
        if done_layers % 2 == 0 or done_layers == 1 or done_layers == N_LAYERS:
            print(
                f"      Layer {done_layers:2d}/{N_LAYERS} ({kind:15s}) | "
                f"written={offset / 1e9:5.2f} GB | layer={time.perf_counter() - t_l:4.1f}s | "
                f"elapsed={elapsed / 60:4.1f}m | ETA={eta_min:4.1f}m",
                flush=True,
            )

    write_q.put(None)
    wt.join()
    if write_err:
        raise write_err[0]

    total_s = time.perf_counter() - t_start
    ve8_gb = VE8_PATH.stat().st_size / 1e9
    print(f"      Finished .ve8 ({ve8_gb:.2f} GB) in {total_s / 60:.2f} min!", flush=True)
    return layer_meta, ve8_gb, total_s


def main():
    torch.set_grad_enabled(False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"VuralAI VE8 Full Converter on {torch.cuda.get_device_name(0)}", flush=True)

    shards = sorted(glob.glob(SHARD_GLOB))
    assert len(shards) == 4, f"Expected 4 shards, got {len(shards)}"
    readers = [GGUFReader(s) for s in shards]
    tmap = {}
    for r in readers:
        for t in r.tensors:
            tmap[t.name] = t

    core_gb = save_standalone_core(readers, tmap)
    tables = VE8Tables(DEVICE, seed=2026)
    layer_meta, ve8_gb, conv_s = convert_all_experts(tmap, tables)

    meta = {
        "format": "vuralai_ve8_v1",
        "model_name": "Qwen3-Coder-480B-A35B-Instruct",
        "architecture": {
            "n_layers": N_LAYERS,
            "n_experts": N_EXPERTS,
            "default_top_k": 4,
            "orig_top_k": 8,
            "d_model": D_MODEL,
            "d_ff": D_FF,
            "n_heads": 96,
            "n_kv_heads": 8,
            "head_dim": 128,
            "rope_base": 10000000.0,
            "rms_eps": 1e-6,
            "eos_tokens": [151645, 151643],
        },
        "codec": {
            "hadamard_block": 256,
            "hadamard_seed": 2026,
            "group_size": GROUP_SIZE,
            "e8_slot_bytes": E8_EXPERT_SLOT_BYTES,
            "svd_rank": SVD_RANK,
            "svd_slot_bytes": SVD_EXPERT_SLOT_BYTES,
            "vp_rescaling": True,
        },
        "files": {
            "ve8": VE8_PATH.name,
            "core": CORE_PATH.name,
            "ve8_gb": round(ve8_gb, 3),
            "core_gb": round(core_gb, 3),
            "total_gb": round(ve8_gb + core_gb, 3),
        },
        "conversion_seconds": round(conv_s, 1),
        "layers": layer_meta,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[3/3] Saved metadata to {META_PATH} | TOTAL STANDALONE SIZE: {ve8_gb + core_gb:.2f} GB!", flush=True)


if __name__ == "__main__":
    main()
