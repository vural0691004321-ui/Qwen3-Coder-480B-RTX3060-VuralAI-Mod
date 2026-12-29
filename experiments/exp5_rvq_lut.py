"""Experiment 5: Shannon & Lloyd-Max Residual Vector Quantization (VQ-LUT / AQLM / QuIP#-style Hadamard+RVQ).

Tests on Qwen3-Coder-480B-A35B-Instruct (blk.0 gate/up/down + blk.30 gate):
  1. Vector Quantization & Residual VQ (C1[idx1] + C2[idx2]) with Shape-Gain normalization:
     - 0.50 bpw (d=16, 1x uint8 codebook, K=256)  -> ~29-33 GB for ALL 160 experts x 62 layers!
     - 0.75 bpw (d=16, 1x uint8 + 1x uint4)       -> ~44-47 GB
     - 1.00 bpw (d=8,  1x uint8 codebook, K=256)  -> ~58-62 GB
     - 1.00 bpw (d=16, 2x uint8 RVQ)              -> ~58-62 GB
     - 1.50 bpw (d=8,  1x uint8 + 1x uint4 RVQ)   -> ~88-92 GB
     - 2.00 bpw (d=8,  2x uint8 RVQ)              -> ~117-121 GB
  2. Compares RAW vs HADAMARD-ROTATED (QuIP# incoherence + RVQ) on both weight fidelity and SwiGLU output!
  3. Benchmarks RTX 3060 CUDA LUT-GEMM (X @ Codebook.T + indexed gather-sum) vs dense FP16!
"""

from __future__ import annotations

import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, quants

SHARD_GLOB = r"C:\model_lab\qwen3_480b_q2k\Q2_K\*.gguf"
OUT_JSON = Path(r"C:\model_lab\exp5_rvq_lut_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LAYERS = 62
N_EXPERTS = 160
TOTAL_EXPERT_PARAMS = N_LAYERS * N_EXPERTS * 3 * 6144 * 2560  # 468.08B


def find_tensor(readers: list[GGUFReader], name: str):
    for r in readers:
        for t in r.tensors:
            if t.name == name:
                return t
    raise KeyError(f"Tensor not found: {name}")


def dequant_expert(tensor, idx: int) -> torch.Tensor:
    arr = quants.dequantize(tensor.data[idx], tensor.tensor_type)
    return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(DEVICE)


def make_hadamard(n: int, device=DEVICE) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


def block_rht_2d(w: torch.Tensor, H: torch.Tensor, s_r: torch.Tensor, s_c: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    rows, cols = w.shape
    b = H.shape[0]
    if not inverse:
        x = (w * s_r.unsqueeze(1)).view(rows // b, b, cols)
        x = torch.einsum("ij,njk->nik", H, x).reshape(rows, cols)
        x = (x * s_c.unsqueeze(0)).view(rows, cols // b, b)
        x = torch.einsum("nmj,kj->nmk", x, H).reshape(rows, cols)
        return x
    else:
        x = w.view(rows, cols // b, b)
        x = torch.einsum("nmj,jk->nmk", x, H).reshape(rows, cols)
        x = (x * s_c.unsqueeze(0)).view(rows // b, b, cols)
        x = torch.einsum("ji,njk->nik", H, x).reshape(rows, cols)
        return x * s_r.unsqueeze(1)


def gpu_kmeans(x: torch.Tensor, k: int, iters: int = 20, sample_n: int = 131072, seed: int = 42) -> torch.Tensor:
    """Fast GPU Lloyd-Max k-means for vectors x of shape (N, d)."""
    N, d = x.shape
    gen = torch.Generator(device=x.device).manual_seed(seed)
    if N > sample_n:
        perm = torch.randperm(N, generator=gen, device=x.device)[:sample_n]
        xs = x[perm]
    else:
        xs = x
    # Init centroids from random samples
    init_idx = torch.randperm(xs.shape[0], generator=gen, device=x.device)[:k]
    C = xs[init_idx].clone()  # (k, d)
    xs_norm2 = (xs * xs).sum(dim=1, keepdim=True)  # (S, 1)

    for _ in range(iters):
        c_norm2 = (C * C).sum(dim=1).unsqueeze(0)  # (1, k)
        dists = xs_norm2 + c_norm2 - 2.0 * (xs @ C.T)
        assign = torch.argmin(dists, dim=1)  # (S,)
        # Accumulate new centroids
        new_C = torch.zeros_like(C)
        counts = torch.zeros((k,), device=x.device, dtype=torch.float32)
        new_C.index_add_(0, assign, xs)
        counts.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))
        dead = counts < 1.0
        C = new_C / counts.clamp(min=1.0).unsqueeze(1)
        if dead.any():
            r_idx = torch.randint(0, xs.shape[0], (int(dead.sum().item()),), generator=gen, device=x.device)
            C[dead] = xs[r_idx]
    return C


def assign_nearest(x: torch.Tensor, C: torch.Tensor, chunk: int = 262144) -> torch.Tensor:
    N = x.shape[0]
    c_norm2 = (C * C).sum(dim=1).unsqueeze(0)
    out = torch.empty((N,), dtype=torch.int64, device=x.device)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        xb = x[i0:i1]
        dists = (xb * xb).sum(dim=1, keepdim=True) + c_norm2 - 2.0 * (xb @ C.T)
        out[i0:i1] = torch.argmin(dists, dim=1)
    return out


def rvq_compress(w: torch.Tensor, d: int, codebooks_k: list[int], scale_group: int = 128, seed: int = 42) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Shape-Gain Residual Vector Quantization:
    Normalizes each group of `scale_group` weights by RMS (FP16 gain), then encodes d-dim vectors with M residual codebooks.
    """
    orig_shape = w.shape
    # Groupwise RMS gain normalization (so codebook sees unit-variance vectors -> optimal Shannon sphere packing)
    g = w.reshape(-1, scale_group)
    gain = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True)).clamp(min=1e-8)
    gn = (g / gain).reshape(-1, d)

    residual = gn.clone()
    recon_n = torch.zeros_like(gn)
    cbs, idxs = [], []

    for stage, k in enumerate(codebooks_k):
        C = gpu_kmeans(residual, k=k, iters=22, sample_n=163840, seed=seed + stage * 17)
        idx = assign_nearest(residual, C)
        approx = C[idx]
        recon_n += approx
        residual = residual - approx
        cbs.append(C)
        idxs.append(idx)

    # Optimal LS rescale per scale_group
    rec_g = recon_n.reshape(-1, scale_group)
    alpha = (g * rec_g).sum(dim=-1, keepdim=True) / (rec_g * rec_g).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    w_hat = (rec_g * alpha).reshape(orig_shape)
    return w_hat, cbs, idxs


def bpw_of(d: int, codebooks_k: list[int], scale_group: int = 128) -> float:
    idx_bits = sum(math.log2(k) for k in codebooks_k) / d
    scale_bits = 16.0 / scale_group  # FP16 gain per group (or 8-bit gain -> 8/128 = 0.0625)
    return idx_bits + scale_bits


def main():
    print(f"Experiment 5 (Residual VQ / VQ-LUT / Hadamard+RVQ) on {torch.cuda.get_device_name(0)}", flush=True)
    shards = sorted(glob.glob(SHARD_GLOB))
    readers = [GGUFReader(s) for s in shards]

    t_gate = find_tensor(readers, "blk.0.ffn_gate_exps.weight")
    t_up = find_tensor(readers, "blk.0.ffn_up_exps.weight")
    t_down = find_tensor(readers, "blk.0.ffn_down_exps.weight")
    t_b30 = find_tensor(readers, "blk.30.ffn_gate_exps.weight")

    H256 = make_hadamard(256)
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    s6144 = torch.randint(0, 2, (6144,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    s2560 = torch.randint(0, 2, (2560,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0

    configs = [
        ("0.50bpw_d16_1x256", 16, [256]),
        ("0.75bpw_d16_256+16", 16, [256, 16]),
        ("1.00bpw_d8_1x256", 8, [256]),
        ("1.00bpw_d16_2x256", 16, [256, 256]),
        ("1.50bpw_d8_256+16", 8, [256, 16]),
        ("2.00bpw_d8_2x256", 8, [256, 256]),
    ]

    results = {"gate_blk0": {}, "gate_blk30": {}, "swiglu_blk0": {}, "cuda_lut_gemm": {}}

    print("\n=== [1. blk.0.ffn_gate_exps (avg 4 experts): RAW RVQ vs HADAMARD+RVQ] ===")
    print(f"  {'Config':>20s} | {'BPW':>5s} | {'62L GB':>7s} | {'RAW Err':>7s} {'Cos':>6s} | {'RHT+RVQ Err':>11s} {'Cos':>6s}")
    for cname, d, cks in configs:
        bpw = bpw_of(d, cks, scale_group=256)
        gb62 = TOTAL_EXPERT_PARAMS * (bpw / 8.0) / 1e9
        re_raw, rc_raw, re_rht, rc_rht = [], [], [], []
        for e in [0, 35, 90, 145]:
            w = dequant_expert(t_gate, e)
            wn = torch.linalg.norm(w)
            # Raw RVQ
            wh, _, _ = rvq_compress(w, d, cks, scale_group=256, seed=42 + e)
            re_raw.append(float((torch.linalg.norm(w - wh) / wn).item()))
            rc_raw.append(float(F.cosine_similarity(w.reshape(1, -1), wh.reshape(1, -1)).item()))
            # Hadamard + RVQ
            wr = block_rht_2d(w, H256, s2560, s6144, inverse=False)
            wr_h, _, _ = rvq_compress(wr, d, cks, scale_group=256, seed=42 + e)
            wh2 = block_rht_2d(wr_h, H256, s2560, s6144, inverse=True)
            re_rht.append(float((torch.linalg.norm(w - wh2) / wn).item()))
            rc_rht.append(float(F.cosine_similarity(w.reshape(1, -1), wh2.reshape(1, -1)).item()))
        results["gate_blk0"][cname] = {
            "eff_bpw": round(bpw, 3),
            "all62_gb": round(gb62, 2),
            "raw_rel_err": round(float(np.mean(re_raw)), 5),
            "raw_cos": round(float(np.mean(rc_raw)), 5),
            "rht_rel_err": round(float(np.mean(re_rht)), 5),
            "rht_cos": round(float(np.mean(rc_rht)), 5),
        }
        v = results["gate_blk0"][cname]
        print(f"  {cname:>20s} | {v['eff_bpw']:5.2f} | {v['all62_gb']:6.1f}G | {v['raw_rel_err']:7.4f} {v['raw_cos']:6.4f} | {v['rht_rel_err']:11.4f} {v['rht_cos']:6.4f}")

    # Sanity check on blk.30 gate for 0.50, 1.00, 1.50, 2.00 bpw
    print("\n=== [2. blk.30.ffn_gate_exps (expert 0) sanity check: RHT+RVQ] ===")
    w30 = dequant_expert(t_b30, 0)
    w30n = torch.linalg.norm(w30)
    w30r = block_rht_2d(w30, H256, s2560, s6144, inverse=False)
    for cname, d, cks in [("0.50bpw_d16_1x256", 16, [256]), ("1.00bpw_d8_1x256", 8, [256]), ("1.50bpw_d8_256+16", 8, [256, 16]), ("2.00bpw_d8_2x256", 8, [256, 256])]:
        wr_h, _, _ = rvq_compress(w30r, d, cks, scale_group=256, seed=77)
        wh = block_rht_2d(wr_h, H256, s2560, s6144, inverse=True)
        err = float((torch.linalg.norm(w30 - wh) / w30n).item())
        cos = float(F.cosine_similarity(w30.reshape(1, -1), wh.reshape(1, -1)).item())
        results["gate_blk30"][cname] = {"rht_rel_err": round(err, 5), "rht_cos": round(cos, 5)}
        print(f"  {cname:>20s}: RHT+RVQ err={err:.4f}, cos={cos:.4f}")

    # 3. End-to-End SwiGLU FFN Output Fidelity for RHT+RVQ across bitwidths
    torch.manual_seed(42)
    x = torch.randn((64, 6144), device=DEVICE, dtype=torch.float32)
    outlier_ch = torch.randperm(6144, device=DEVICE)[:120]
    x[:, outlier_ch] *= 5.0
    x = x / x.norm(dim=-1, keepdim=True) * math.sqrt(6144)

    print("\n=== [3. blk.0 End-to-End SwiGLU FFN Output Fidelity (RHT+RVQ, 3 experts)] ===")
    for cname, d, cks in configs:
        coss, errs = [], []
        for e in [0, 35, 90]:
            wg = dequant_expert(t_gate, e)
            wu = dequant_expert(t_up, e)
            wd = dequant_expert(t_down, e)
            y_ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
            yn = torch.linalg.norm(y_ref)

            wg_h = block_rht_2d(rvq_compress(block_rht_2d(wg, H256, s2560, s6144), d, cks, 256, 11 + e)[0], H256, s2560, s6144, inverse=True)
            wu_h = block_rht_2d(rvq_compress(block_rht_2d(wu, H256, s2560, s6144), d, cks, 256, 22 + e)[0], H256, s2560, s6144, inverse=True)
            wd_h = block_rht_2d(rvq_compress(block_rht_2d(wd, H256, s6144, s2560), d, cks, 256, 33 + e)[0], H256, s6144, s2560, inverse=True)
            y_h = (F.silu(x @ wg_h.T) * (x @ wu_h.T)) @ wd_h.T
            coss.append(float(F.cosine_similarity(y_ref.reshape(-1), y_h.reshape(-1), dim=0).item()))
            errs.append(float((torch.linalg.norm(y_ref - y_h) / yn).item()))
        bpw = bpw_of(d, cks, 256)
        gb62 = TOTAL_EXPERT_PARAMS * (bpw / 8.0) / 1e9
        mc, me = float(np.mean(coss)), float(np.mean(errs))
        results["swiglu_blk0"][cname] = {"eff_bpw": round(bpw, 3), "all62_gb": round(gb62, 2), "swiglu_cos": round(mc, 5), "swiglu_rel_err": round(me, 5)}
        print(f"  {cname:>20s} ({gb62:5.1f} GB): SwiGLU cos={mc:.4f}, rel L2 err={me:.4f}")

    # 4. CUDA LUT-GEMM latency proof-of-concept (X @ Codebook.T + indexed gather-sum)
    # For single token decode (B=1): x is (768, 8) for d=8, C is (256, 8) -> LUT = x @ C.T is (768, 256) [only 384 KB!]
    # Then output[row] = sum_g LUT[g, idx[row, g]]!
    print("\n=== [4. RTX 3060 CUDA LUT-GEMM (PyTorch Prototype vs Dense FP16, B=1, 2560x6144)] ===")
    x1 = torch.randn((1, 6144), device=DEVICE, dtype=torch.float16)
    w_dense = torch.randn((2560, 6144), device=DEVICE, dtype=torch.float16)
    torch.cuda.synchronize()
    for _ in range(30):
        _ = x1 @ w_dense.T
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 300
    for _ in range(iters):
        _ = x1 @ w_dense.T
    torch.cuda.synchronize()
    dense_ms = (time.perf_counter() - t0) * 1000 / iters
    results["cuda_lut_gemm"]["dense_fp16_ms"] = round(dense_ms, 5)
    print(f"  Dense FP16 (31.5 MB read):     {dense_ms:.4f} ms")

    for d_lut in [8, 16]:
        n_groups = 6144 // d_lut
        C_lut = torch.randn((256, d_lut), device=DEVICE, dtype=torch.float16)
        # uint8 indices: (2560, n_groups) -> only 1.97 MB for d=8, 0.98 MB for d=16!
        idx_mat = torch.randint(0, 256, (2560, n_groups), device=DEVICE, dtype=torch.int64)
        g_arange = torch.arange(n_groups, device=DEVICE).unsqueeze(0)  # (1, n_groups)
        torch.cuda.synchronize()
        for _ in range(30):
            lut = x1.view(n_groups, d_lut) @ C_lut.T  # (n_groups, 256)
            _ = lut[g_arange, idx_mat].sum(dim=-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            lut = x1.view(n_groups, d_lut) @ C_lut.T
            _ = lut[g_arange, idx_mat].sum(dim=-1)
        torch.cuda.synchronize()
        lut_ms = (time.perf_counter() - t0) * 1000 / iters
        bytes_mb = (2560 * n_groups) / 1e6
        results["cuda_lut_gemm"][f"pytorch_lut_d{d_lut}_ms"] = round(lut_ms, 5)
        results["cuda_lut_gemm"][f"idx_matrix_d{d_lut}_MB"] = round(bytes_mb, 2)
        print(f"  PyTorch LUT d={d_lut:2d} ({bytes_mb:.2f} MB idx): {lut_ms:.4f} ms (theoretical BW speedup vs FP16: {31.46/bytes_mb:.1f}x; note custom CUDA kernel eliminates int64 overhead)")

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
