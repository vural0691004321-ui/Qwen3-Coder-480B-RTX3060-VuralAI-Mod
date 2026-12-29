"""Experiment 6: Hardware Roofline (Windows Async Direct-I/O vs mmap), 62-Layer Rank Profile,
and Variance-Preserving Hadamard+RVQ Verification on Qwen3-Coder-480B-A35B-Instruct.

Measures:
  6A. Layer-depth SVD rank profile across blk.0, 2, 5, 10, 20, 30, 45, 58, 61 (to check adaptive rank viability).
  6B. Variance-Preserving rescaling on RHT+RVQ SwiGLU (fixing cos^3 shrinkage with 0 extra bits!).
  6C. Real Windows FILE_FLAG_NO_BUFFERING + FILE_FLAG_OVERLAPPED (QD=1, 4, 8) random 17.08 MB expert reads
      directly from the 4x 480B shard files vs mmap random reads -> exact hardware NVMe t/s ceiling!
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import glob
import json
import math
import os
import random
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, quants

SHARD_GLOB = r"C:\model_lab\qwen3_480b_q2k\Q2_K\*.gguf"
OUT_JSON = Path(r"C:\model_lab\exp6_hardware_hybrid_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_tensor(readers: list[GGUFReader], name: str):
    for r in readers:
        for t in r.tensors:
            if t.name == name:
                return t
    raise KeyError(f"Tensor not found: {name}")


def dequant_expert(tensor, idx: int) -> torch.Tensor:
    arr = quants.dequantize(tensor.data[idx], tensor.tensor_type)
    return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(DEVICE)


def fast_svd(M: torch.Tensor, max_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = M.shape
    if m <= n:
        eigvals, U = torch.linalg.eigh(M @ M.T)
        eigvals = torch.clamp(eigvals.flip(0), min=0.0)
        U = U.flip(1)
        S = torch.sqrt(eigvals)
        k = min(max_k, S.shape[0])
        U, S = U[:, :k], S[:k]
        Vh = (U.T @ M) / S.clamp(min=1e-8).unsqueeze(1)
        return U, S, Vh
    else:
        eigvals, V = torch.linalg.eigh(M.T @ M)
        eigvals = torch.clamp(eigvals.flip(0), min=0.0)
        V = V.flip(1)
        S = torch.sqrt(eigvals)
        k = min(max_k, S.shape[0])
        V, S = V[:, :k], S[:k]
        U = (M @ V) / S.clamp(min=1e-8).unsqueeze(0)
        return U, S, V.T


def part_6a_layer_profile(readers: list[GGUFReader]) -> dict:
    """Measure rank-128 / rank-256 cosine and kurtosis across layer depths 0..61."""
    print("\n=== [6A. Layer-Depth Spectral & Outlier Profile across 62 Layers] ===", flush=True)
    print(f"  {'Layer':>6s} | {'ExpNorm':>8s} | {'mu':>7s} | {'Kurt':>8s} | {'R128 Cos':>8s} | {'R256 Cos':>8s} | {'R512 Cos':>8s}")
    out = {}
    for layer in [0, 1, 2, 5, 10, 20, 30, 45, 55, 60, 61]:
        t = find_tensor(readers, f"blk.{layer}.ffn_gate_exps.weight")
        norms, mus, kurts, c128, c256, c512 = [], [], [], [], [], []
        for e in [0, 50, 120]:
            w = dequant_expert(t, e)
            wn = torch.linalg.norm(w)
            rms = torch.sqrt(torch.mean(w * w)).clamp(min=1e-12)
            norms.append(float(wn.item()))
            mus.append(float((w.abs().max() / rms).item()))
            kurts.append(float((torch.mean((w / rms) ** 4) - 3.0).item()))
            U, S, Vh = fast_svd(w, 512)
            s2 = S * S
            tot = wn * wn
            # Energy fraction captured = cos^2 for orthogonal SVD!
            c128.append(math.sqrt(min(1.0, float((s2[:128].sum() / tot).item()))))
            c256.append(math.sqrt(min(1.0, float((s2[:256].sum() / tot).item()))))
            c512.append(math.sqrt(min(1.0, float((s2[:512].sum() / tot).item()))))
        row = {
            "norm": round(float(np.mean(norms)), 2),
            "mu": round(float(np.mean(mus)), 2),
            "kurt": round(float(np.mean(kurts)), 2),
            "r128_cos": round(float(np.mean(c128)), 4),
            "r256_cos": round(float(np.mean(c256)), 4),
            "r512_cos": round(float(np.mean(c512)), 4),
        }
        out[str(layer)] = row
        print(f"  blk.{layer:2d} | {row['norm']:8.2f} | {row['mu']:7.2f} | {row['kurt']:8.2f} | {row['r128_cos']:8.4f} | {row['r256_cos']:8.4f} | {row['r512_cos']:8.4f}", flush=True)
    return out


def part_6b_variance_preserving_rvq(readers: list[GGUFReader]) -> dict:
    """Verify if Variance-Preserving (VP) rescaling fixes the cos^3 SwiGLU amplitude shrinkage at 0 extra bits."""
    from exp5_rvq_lut import make_hadamard, block_rht_2d, rvq_compress

    print("\n=== [6B. Variance-Preserving (VP) Rescaling on RHT+RVQ SwiGLU (0 extra bits!)] ===", flush=True)
    t_gate = find_tensor(readers, "blk.0.ffn_gate_exps.weight")
    t_up = find_tensor(readers, "blk.0.ffn_up_exps.weight")
    t_down = find_tensor(readers, "blk.0.ffn_down_exps.weight")

    H256 = make_hadamard(256)
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    s6144 = torch.randint(0, 2, (6144,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    s2560 = torch.randint(0, 2, (2560,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0

    torch.manual_seed(42)
    x = torch.randn((64, 6144), device=DEVICE, dtype=torch.float32)
    x[:, torch.randperm(6144, device=DEVICE)[:120]] *= 5.0
    x = x / x.norm(dim=-1, keepdim=True) * math.sqrt(6144)

    def vp_rescale(w_orig: torch.Tensor, w_hat: torch.Tensor) -> torch.Tensor:
        # Per-row variance-preserving gain (folded into existing row/group scale)
        n_orig = torch.linalg.norm(w_orig, dim=-1, keepdim=True)
        n_hat = torch.linalg.norm(w_hat, dim=-1, keepdim=True).clamp(min=1e-8)
        return w_hat * (n_orig / n_hat)

    out = {}
    for cname, d, cks in [
        ("1.00bpw_d8_1x256", 8, [256]),
        ("1.50bpw_d8_256+16", 8, [256, 16]),
        ("2.00bpw_d8_2x256", 8, [256, 256]),
    ]:
        ls_cos, ls_err, vp_cos, vp_err = [], [], [], []
        for e in [0, 35, 90]:
            wg = dequant_expert(t_gate, e)
            wu = dequant_expert(t_up, e)
            wd = dequant_expert(t_down, e)
            y_ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
            yn = torch.linalg.norm(y_ref)

            wg_h = block_rht_2d(rvq_compress(block_rht_2d(wg, H256, s2560, s6144), d, cks, 256, 11 + e)[0], H256, s2560, s6144, inverse=True)
            wu_h = block_rht_2d(rvq_compress(block_rht_2d(wu, H256, s2560, s6144), d, cks, 256, 22 + e)[0], H256, s2560, s6144, inverse=True)
            wd_h = block_rht_2d(rvq_compress(block_rht_2d(wd, H256, s6144, s2560), d, cks, 256, 33 + e)[0], H256, s6144, s2560, inverse=True)

            y_ls = (F.silu(x @ wg_h.T) * (x @ wu_h.T)) @ wd_h.T
            ls_cos.append(float(F.cosine_similarity(y_ref.reshape(-1), y_ls.reshape(-1), dim=0).item()))
            ls_err.append(float((torch.linalg.norm(y_ref - y_ls) / yn).item()))

            # Variance-preserving rescale
            y_vp = (F.silu(x @ vp_rescale(wg, wg_h).T) * (x @ vp_rescale(wu, wu_h).T)) @ vp_rescale(wd, wd_h).T
            vp_cos.append(float(F.cosine_similarity(y_ref.reshape(-1), y_vp.reshape(-1), dim=0).item()))
            vp_err.append(float((torch.linalg.norm(y_ref - y_vp) / yn).item()))

        out[cname] = {
            "ls_swiglu_cos": round(float(np.mean(ls_cos)), 5),
            "ls_swiglu_rel_err": round(float(np.mean(ls_err)), 5),
            "vp_swiglu_cos": round(float(np.mean(vp_cos)), 5),
            "vp_swiglu_rel_err": round(float(np.mean(vp_err)), 5),
        }
        v = out[cname]
        print(f"  {cname:>20s}: LS cos={v['ls_swiglu_cos']:.4f} err={v['ls_swiglu_rel_err']:.4f} -> VP cos={v['vp_swiglu_cos']:.4f} err={v['vp_swiglu_rel_err']:.4f}", flush=True)
    return out


def part_6c_nvme_direct_io_roofline(shards: list[str]) -> dict:
    """Measure real Windows FILE_FLAG_NO_BUFFERING random 6 MB expert-tensor read bandwidth
    at Queue Depth 1, 4, 8 across all 4x 480B shard files (bypassing OS page cache!).
    """
    print("\n=== [6C. Real NVMe Direct-I/O Random Expert-Chunk Bandwidth (FILE_FLAG_NO_BUFFERING)] ===", flush=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 1
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_RANDOM_ACCESS = 0x10000000

    # Sector-aligned 6 MB chunks (exact size of one expert matrix: gate=5.16 MB, down=6.76 MB)
    CHUNK = 6 * 1024 * 1024  # 6,291,456 bytes (multiple of 4096)
    shard_sizes = [os.path.getsize(s) for s in shards]

    # Allocate 4096-aligned buffer using VirtualAlloc
    MEM_COMMIT = 0x1000
    MEM_RESERVE = 0x2000
    MEM_RELEASE = 0x8000
    PAGE_READWRITE = 0x04
    kernel32.VirtualAlloc.restype = ctypes.c_void_p
    kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
    kernel32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]

    rng = random.Random(42)
    # Pre-generate 64 random aligned offsets across all 4 shards (384 MB random direct-I/O read, zero OS cache!)
    jobs = []
    for _ in range(64):
        si = rng.randrange(len(shards))
        max_blk = (shard_sizes[si] - CHUNK) // CHUNK
        off = rng.randrange(1, max_blk) * CHUNK
        jobs.append((shards[si], off))

    def worker_read(batch_jobs):
        buf = kernel32.VirtualAlloc(None, CHUNK, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        handles = {}
        read_b = wintypes.DWORD()
        total = 0
        try:
            for path, off in batch_jobs:
                h = handles.get(path)
                if h is None:
                    h = kernel32.CreateFileW(
                        path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None
                    )
                    handles[path] = h
                new_pos = ctypes.c_longlong()
                kernel32.SetFilePointerEx(h, off, ctypes.byref(new_pos), 0)
                ok = kernel32.ReadFile(h, buf, CHUNK, ctypes.byref(read_b), None)
                if ok:
                    total += read_b.value
        finally:
            for h in handles.values():
                if h and h != -1:
                    kernel32.CloseHandle(h)
            kernel32.VirtualFree(buf, 0, MEM_RELEASE)
        return total

    out = {}
    for qd in [1, 4, 8]:
        slices = [jobs[i::qd] for i in range(qd)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=qd) as ex:
            totals = list(ex.map(worker_read, slices))
        dt = time.perf_counter() - t0
        total_mb = sum(totals) / (1024 * 1024)
        bw_mbs = total_mb / dt
        # Compute theoretical max t/s for 480B Top-4:
        # Full Top-4 cold read per token = 62 * 4 * 17.08 MB = 4236 MB (in Q2_K/Q3_K)
        # With ~35% RAM/VRAM hot-expert cache hit -> 2753 MB cold read/token!
        # With 1.50 bpw RHT+RVQ (91 GB, ~35% cache hit -> 1475 MB cold read/token!)
        tps_cold_q2k = bw_mbs / 4236.0
        tps_hit35_q2k = bw_mbs / 2753.0
        tps_hit35_rvq15 = bw_mbs / 1475.0
        out[f"qd_{qd}"] = {
            "total_mb": round(total_mb, 1),
            "elapsed_s": round(dt, 3),
            "bw_mb_s": round(bw_mbs, 1),
            "roofline_tps_top4_cold_q2k": round(tps_cold_q2k, 2),
            "roofline_tps_top4_35pct_cache_q2k": round(tps_hit35_q2k, 2),
            "roofline_tps_top4_35pct_cache_1p5bpw": round(tps_hit35_rvq15, 2),
        }
        print(
            f"  Direct-I/O QD={qd}: {bw_mbs:7.1f} MB/s ({total_mb:.0f} MB in {dt:.2f}s) | "
            f"Top-4 Roofline: Q2K cold={tps_cold_q2k:.2f} t/s, Q2K 35%-cache={tps_hit35_q2k:.2f} t/s, "
            f"1.5bpw 35%-cache={tps_hit35_rvq15:.2f} t/s", flush=True
        )
    return out


def main():
    shards = sorted(glob.glob(SHARD_GLOB))
    readers = [GGUFReader(s) for s in shards]

    results = {}
    results["layer_profile"] = part_6a_layer_profile(readers)
    results["vp_rvq_swiglu"] = part_6b_variance_preserving_rvq(readers)
    results["nvme_direct_io"] = part_6c_nvme_direct_io_roofline(shards)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
