"""Experiment 1: Eckart-Young-Mirsky SVD (Shared Skeleton + Rank-r Delta) & Cross-Expert Spectral Analysis.

Tests on Qwen3-Coder-480B-A35B-Instruct (blk.0 gate/up/down + blk.30 gate sanity check):
  1. Inter-expert similarity & 160x160 Cross-Expert Gram spectrum (Eigen-Expert redundancy).
  2. Shared Skeleton (W_mean) variance explained (R^2).
  3. Per-expert SVD on raw W_e vs delta (W_e - W_mean) for r in {16, 32, 64, 128, 256, 512}.
  4. Quantized low-rank factors (FP16, INT8, INT4) + End-to-end SwiGLU FFN functional fidelity.
  5. Exact 62-layer memory projection (GB) & RTX 3060 CUDA low-rank vs dense matmul speed.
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
OUT_JSON = Path(r"C:\model_lab\exp1_svd_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LAYERS = 62
N_EXPERTS = 160


def find_tensor(readers: list[GGUFReader], name: str):
    for r in readers:
        for t in r.tensors:
            if t.name == name:
                return t
    raise KeyError(f"Tensor not found: {name}")


def dequant_expert(tensor, idx: int) -> np.ndarray:
    """Dequantize one expert slice to float32 numpy array."""
    arr = quants.dequantize(tensor.data[idx], tensor.tensor_type)
    return np.asarray(arr, dtype=np.float32)


def quant_per_row_int(t: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-row fake quantization to int8 or int4."""
    qmax = (1 << (bits - 1)) - 1
    scale = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(t / scale), -qmax, qmax)
    return q * scale


def fast_svd(M: torch.Tensor, max_k: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU SVD via symmetric eigh on the smaller dimension (200x faster & always converges)."""
    m, n = M.shape
    if m <= n:
        G = M @ M.T  # (m, m)
        eigvals, U = torch.linalg.eigh(G)
        eigvals = torch.clamp(eigvals.flip(0), min=0.0)
        U = U.flip(1)
        S = torch.sqrt(eigvals)
        if max_k is not None:
            k = min(max_k, S.shape[0])
            U, S = U[:, :k], S[:k]
        Vh = (U.T @ M) / S.clamp(min=1e-8).unsqueeze(1)
        return U, S, Vh
    else:
        G = M.T @ M  # (n, n)
        eigvals, V = torch.linalg.eigh(G)
        eigvals = torch.clamp(eigvals.flip(0), min=0.0)
        V = V.flip(1)
        S = torch.sqrt(eigvals)
        if max_k is not None:
            k = min(max_k, S.shape[0])
            V, S = V[:, :k], S[:k]
        U = (M @ V) / S.clamp(min=1e-8).unsqueeze(0)
        return U, S, V.T


def analyze_tensor_skeleton_and_gram(tensor, label: str, n_svd_sample: int = 16):
    """Compute exact 160-expert mean, 160x160 Gram matrix, and SVD spectra."""
    t0 = time.perf_counter()
    w0 = dequant_expert(tensor, 0)
    rows, cols = w0.shape
    print(f"\n=== [{label}] shape=({N_EXPERTS}, {rows}, {cols}) type={tensor.tensor_type.name} ===", flush=True)

    # Stream all 160 experts in chunks to compute exact W_mean and 160x160 Gram matrix on GPU
    w_sum = torch.zeros((rows, cols), dtype=torch.float64, device=DEVICE)
    norms = np.zeros(N_EXPERTS, dtype=np.float64)

    # Keep all 160 experts flattened in FP16 on CPU (~5.0 GB) ONLY for gate/down/up one at a time,
    # or stream in blocks of 32 for Gram matrix to keep RAM tiny (<2 GB)!
    # Even better: store normalized chunks or compute Gram via 2-pass blocks of 20 (~620 MB RAM).
    # Actually 160 x 2560 x 6144 in fp16 is 5.03 GB and we have 23 GB free RAM, so keeping 160 in CPU fp16
    # makes both mean + Gram + sample SVD super fast (~5 seconds total!).
    all_fp16 = np.empty((N_EXPERTS, rows, cols), dtype=np.float16)
    for e in range(N_EXPERTS):
        w = dequant_expert(tensor, e)
        all_fp16[e] = w.astype(np.float16)
        wt = torch.from_numpy(w).to(DEVICE)
        w_sum += wt.to(torch.float64)
        norms[e] = float(torch.linalg.norm(wt).item())

    w_mean = (w_sum / N_EXPERTS).to(torch.float32)  # on GPU
    mean_norm = float(torch.linalg.norm(w_mean).item())

    # Exact 160x160 Gram matrix in GPU chunks (rows split into slices)
    gram = torch.zeros((N_EXPERTS, N_EXPERTS), dtype=torch.float64, device=DEVICE)
    flat = all_fp16.reshape(N_EXPERTS, -1)
    chunk_cols = 524288  # 160 * 524288 * 2B = 168 MB on GPU
    n_elems = flat.shape[1]
    for c0 in range(0, n_elems, chunk_cols):
        c1 = min(n_elems, c0 + chunk_cols)
        blk = torch.from_numpy(flat[:, c0:c1]).to(DEVICE, dtype=torch.float32)
        gram += (blk @ blk.T).to(torch.float64)
        del blk

    gram_cpu = gram.cpu().numpy()
    diag = np.sqrt(np.maximum(np.diag(gram_cpu), 1e-12))
    cos_mat = gram_cpu / np.outer(diag, diag)
    off_diag = cos_mat[~np.eye(N_EXPERTS, dtype=bool)]

    # Centered Gram matrix (for Cross-Expert Eigen-Experts / PCA across the 160 experts)
    H = np.eye(N_EXPERTS) - np.ones((N_EXPERTS, N_EXPERTS)) / N_EXPERTS
    gram_centered = H @ gram_cpu @ H
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(gram_centered), 0.0))[::-1]
    eig_cum = np.cumsum(eigvals) / max(eigvals.sum(), 1e-12)

    # Energy explained by W_mean alone
    total_energy = float(np.sum(np.diag(gram_cpu)))
    mean_energy = float(N_EXPERTS * (mean_norm ** 2))
    r2_mean = mean_energy / max(total_energy, 1e-12)

    print(
        f"  Loaded & analyzed 160 experts in {time.perf_counter() - t0:.1f}s | "
        f"mean_norm={mean_norm:.4f}, avg_exp_norm={norms.mean():.4f}", flush=True
    )
    print(
        f"  Inter-expert pairwise cosine: mean={off_diag.mean():.5f}, "
        f"std={off_diag.std():.5f}, max={off_diag.max():.5f}, min={off_diag.min():.5f}", flush=True
    )
    print(f"  Shared Skeleton (W_mean) R^2 (variance explained): {r2_mean * 100:.3f}%", flush=True)
    print(
        f"  Cross-Expert PCA (centered) cumulative energy: "
        f"top-16={eig_cum[15]*100:.2f}%, top-32={eig_cum[31]*100:.2f}%, "
        f"top-64={eig_cum[63]*100:.2f}%, top-96={eig_cum[95]*100:.2f}%, top-128={eig_cum[127]*100:.2f}%", flush=True
    )

    # Per-expert SVD on sample of experts (raw W_e vs delta W_e - W_mean)
    ranks = [16, 32, 64, 128, 256, 512]
    sample_ids = np.linspace(0, N_EXPERTS - 1, n_svd_sample, dtype=int).tolist()
    svd_stats = {
        mode: {r: {"rel_err": [], "cos": [], "energy": []} for r in ranks}
        for mode in ("raw_fp16", "delta_fp16", "delta_int8", "delta_int4")
    }

    for e in sample_ids:
        we = torch.from_numpy(all_fp16[e]).to(DEVICE, dtype=torch.float32)
        we_norm = torch.linalg.norm(we)

        # Raw SVD (exact via eigh)
        U_r, S_r, Vh_r = fast_svd(we, max_k=512)
        s2_r = S_r ** 2
        tot_r = we_norm ** 2

        # Delta SVD (exact via eigh)
        dw = we - w_mean
        U_d, S_d, Vh_d = fast_svd(dw, max_k=512)
        s2_d = S_d ** 2
        tot_d = torch.linalg.norm(dw) ** 2

        for r in ranks:
            # Raw FP16
            approx_r = (U_r[:, :r] * S_r[:r]) @ Vh_r[:r, :]
            err_r = float((torch.linalg.norm(we - approx_r) / we_norm).item())
            cos_r = float(F.cosine_similarity(we.reshape(1, -1), approx_r.reshape(1, -1)).item())
            svd_stats["raw_fp16"][r]["rel_err"].append(err_r)
            svd_stats["raw_fp16"][r]["cos"].append(cos_r)
            svd_stats["raw_fp16"][r]["energy"].append(float((s2_r[:r].sum() / tot_r).item()))

            # Delta FP16 (split sqrt(S) evenly across U and V for balanced dynamic range)
            sq = torch.sqrt(S_d[:r])
            A = U_d[:, :r] * sq.unsqueeze(0)          # (rows, r)
            B = sq.unsqueeze(1) * Vh_d[:r, :]         # (r, cols)
            approx_d = w_mean + A @ B
            err_d = float((torch.linalg.norm(we - approx_d) / we_norm).item())
            cos_d = float(F.cosine_similarity(we.reshape(1, -1), approx_d.reshape(1, -1)).item())
            svd_stats["delta_fp16"][r]["rel_err"].append(err_d)
            svd_stats["delta_fp16"][r]["cos"].append(cos_d)
            svd_stats["delta_fp16"][r]["energy"].append(float((s2_d[:r].sum() / tot_d).item()))

            # Delta INT8
            A8 = quant_per_row_int(A, 8)
            B8 = quant_per_row_int(B, 8)
            approx_d8 = w_mean + A8 @ B8
            svd_stats["delta_int8"][r]["rel_err"].append(float((torch.linalg.norm(we - approx_d8) / we_norm).item()))
            svd_stats["delta_int8"][r]["cos"].append(
                float(F.cosine_similarity(we.reshape(1, -1), approx_d8.reshape(1, -1)).item())
            )
            svd_stats["delta_int8"][r]["energy"].append(float((s2_d[:r].sum() / tot_d).item()))

            # Delta INT4
            A4 = quant_per_row_int(A, 4)
            B4 = quant_per_row_int(B, 4)
            approx_d4 = w_mean + A4 @ B4
            svd_stats["delta_int4"][r]["rel_err"].append(float((torch.linalg.norm(we - approx_d4) / we_norm).item()))
            svd_stats["delta_int4"][r]["cos"].append(
                float(F.cosine_similarity(we.reshape(1, -1), approx_d4.reshape(1, -1)).item())
            )
            svd_stats["delta_int4"][r]["energy"].append(float((s2_d[:r].sum() / tot_d).item()))

        del we, dw, U_r, S_r, Vh_r, U_d, S_d, Vh_d

    summary = {}
    print(f"  {'Rank':>5s} | {'Raw RelErr':>10s} {'Raw Cos':>8s} | {'Delta FP16 Err':>14s} {'Cos':>7s} | {'Delta INT8 Cos':>14s} | {'Delta INT4 Cos':>14s} | {'62L FP16/INT8/INT4 GB':>22s}")
    for r in ranks:
        # 62 layers * 3 matrices * [W_mean (Q4 ~ 0.5B/p) + 160 * (6144+2560) * r * bytes_per_val]
        mean_gb = N_LAYERS * 3 * (rows * cols) * 0.5625 / 1e9  # Q4_K shared skeleton (~1.6 GB total!)
        factor_params_all = N_LAYERS * 3 * N_EXPERTS * (rows + cols) * r
        gb_fp16 = mean_gb + factor_params_all * 2.0 / 1e9
        gb_int8 = mean_gb + factor_params_all * 1.0 / 1e9
        gb_int4 = mean_gb + factor_params_all * 0.55 / 1e9

        raw_err = float(np.mean(svd_stats["raw_fp16"][r]["rel_err"]))
        raw_cos = float(np.mean(svd_stats["raw_fp16"][r]["cos"]))
        d16_err = float(np.mean(svd_stats["delta_fp16"][r]["rel_err"]))
        d16_cos = float(np.mean(svd_stats["delta_fp16"][r]["cos"]))
        d8_cos = float(np.mean(svd_stats["delta_int8"][r]["cos"]))
        d4_cos = float(np.mean(svd_stats["delta_int4"][r]["cos"]))

        print(
            f"  {r:5d} | {raw_err:10.4f} {raw_cos:8.4f} | {d16_err:14.4f} {d16_cos:7.4f} | "
            f"{d8_cos:14.4f} | {d4_cos:14.4f} | {gb_fp16:6.1f} / {gb_int8:5.1f} / {gb_int4:5.1f} GB"
        )
        summary[str(r)] = {
            "raw_rel_err": round(raw_err, 5),
            "raw_cos": round(raw_cos, 5),
            "delta_fp16_rel_err": round(d16_err, 5),
            "delta_fp16_cos": round(d16_cos, 5),
            "delta_int8_rel_err": round(float(np.mean(svd_stats["delta_int8"][r]["rel_err"])), 5),
            "delta_int8_cos": round(d8_cos, 5),
            "delta_int4_rel_err": round(float(np.mean(svd_stats["delta_int4"][r]["rel_err"])), 5),
            "delta_int4_cos": round(d4_cos, 5),
            "all62_gb_fp16": round(gb_fp16, 2),
            "all62_gb_int8": round(gb_int8, 2),
            "all62_gb_int4": round(gb_int4, 2),
        }

    del all_fp16
    torch.cuda.empty_cache()

    return {
        "shape": [N_EXPERTS, rows, cols],
        "type": tensor.tensor_type.name,
        "mean_norm": round(mean_norm, 5),
        "avg_expert_norm": round(float(norms.mean()), 5),
        "pairwise_cos_mean": round(float(off_diag.mean()), 5),
        "pairwise_cos_std": round(float(off_diag.std()), 5),
        "pairwise_cos_max": round(float(off_diag.max()), 5),
        "skeleton_r2_pct": round(r2_mean * 100, 4),
        "cross_expert_pca_cum": {
            "top16": round(float(eig_cum[15] * 100), 3),
            "top32": round(float(eig_cum[31] * 100), 3),
            "top64": round(float(eig_cum[63] * 100), 3),
            "top96": round(float(eig_cum[95] * 100), 3),
            "top128": round(float(eig_cum[127] * 100), 3),
        },
        "ranks": summary,
        "w_mean_cpu": w_mean.cpu(),
    }


def benchmark_swiglu_and_speed(readers: list[GGUFReader], means: dict[str, torch.Tensor]):
    """End-to-end SwiGLU FFN output fidelity + CUDA matmul latency benchmark for 4 experts."""
    t_gate = find_tensor(readers, "blk.0.ffn_gate_exps.weight")
    t_up = find_tensor(readers, "blk.0.ffn_up_exps.weight")
    t_down = find_tensor(readers, "blk.0.ffn_down_exps.weight")

    torch.manual_seed(42)
    # Test with realistic batch=64 tokens (normal + mild heavy-tail channels like LLM hidden states)
    x = torch.randn((64, 6144), device=DEVICE, dtype=torch.float32)
    # Simulate 2% outlier channels (magnitude 5x) as seen in transformer hidden states
    outlier_ch = torch.randperm(6144, device=DEVICE)[:120]
    x[:, outlier_ch] *= 5.0
    x = x / x.norm(dim=-1, keepdim=True) * math.sqrt(6144)

    ranks = [32, 64, 128, 256, 512]
    swiglu_res = {str(r): {"cos": [], "rel_err": []} for r in ranks}

    m_g = means["gate"].to(DEVICE)
    m_u = means["up"].to(DEVICE)
    m_d = means["down"].to(DEVICE)

    for e in [0, 10, 50, 100]:
        wg = torch.from_numpy(dequant_expert(t_gate, e)).to(DEVICE)
        wu = torch.from_numpy(dequant_expert(t_up, e)).to(DEVICE)
        wd = torch.from_numpy(dequant_expert(t_down, e)).to(DEVICE)

        y_ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
        y_ref_norm = torch.linalg.norm(y_ref)

        Ug, Sg, Vhg = fast_svd(wg - m_g, max_k=512)
        Uu, Su, Vhu = fast_svd(wu - m_u, max_k=512)
        Ud, Sd, Vhd = fast_svd(wd - m_d, max_k=512)

        for r in ranks:
            wg_hat = m_g + (Ug[:, :r] * Sg[:r]) @ Vhg[:r, :]
            wu_hat = m_u + (Uu[:, :r] * Su[:r]) @ Vhu[:r, :]
            wd_hat = m_d + (Ud[:, :r] * Sd[:r]) @ Vhd[:r, :]
            y_hat = (F.silu(x @ wg_hat.T) * (x @ wu_hat.T)) @ wd_hat.T
            cos = float(F.cosine_similarity(y_ref.reshape(-1), y_hat.reshape(-1), dim=0).item())
            rel = float((torch.linalg.norm(y_ref - y_hat) / y_ref_norm).item())
            swiglu_res[str(r)]["cos"].append(cos)
            swiglu_res[str(r)]["rel_err"].append(rel)

    print("\n=== [blk.0 SwiGLU End-to-End FFN Output Fidelity (4 experts, 64 tokens w/ outliers)] ===")
    swiglu_summary = {}
    for r in ranks:
        c = float(np.mean(swiglu_res[str(r)]["cos"]))
        e_rel = float(np.mean(swiglu_res[str(r)]["rel_err"]))
        print(f"  Rank {r:3d}: SwiGLU output cosine = {c:.4f}, rel L2 error = {e_rel:.4f}")
        swiglu_summary[str(r)] = {"swiglu_cos": round(c, 5), "swiglu_rel_err": round(e_rel, 5)}

    # CUDA MatMul speed: 1 token (decode) dense FP16 vs Shared+Rank-r FP16
    print("\n=== [RTX 3060 CUDA Single-Token Decode Latency: Dense vs Shared+LowRank (4 active experts)] ===")
    x1 = torch.randn((1, 6144), device=DEVICE, dtype=torch.float16)
    w_dense = torch.randn((4, 2560, 6144), device=DEVICE, dtype=torch.float16)
    torch.cuda.synchronize()
    for _ in range(20):
        _ = torch.matmul(w_dense, x1.T)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        _ = torch.matmul(w_dense, x1.T)
    torch.cuda.synchronize()
    dense_ms = (time.perf_counter() - t0) * 1000 / iters
    speed_res = {"dense_4exp_fp16_ms": round(dense_ms, 4)}
    print(f"  Dense FP16 (4 experts, 2560x6144): {dense_ms:.4f} ms")

    w_shared = torch.randn((2560, 6144), device=DEVICE, dtype=torch.float16)
    for r in [64, 128, 256]:
        A = torch.randn((4, 2560, r), device=DEVICE, dtype=torch.float16)
        B = torch.randn((4, r, 6144), device=DEVICE, dtype=torch.float16)
        torch.cuda.synchronize()
        for _ in range(20):
            base = x1 @ w_shared.T
            tmp = torch.matmul(B, x1.T)
            delta = torch.matmul(A, tmp).squeeze(-1)
            _ = base + delta
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            base = x1 @ w_shared.T
            tmp = torch.matmul(B, x1.T)
            delta = torch.matmul(A, tmp).squeeze(-1)
            _ = base + delta
        torch.cuda.synchronize()
        lr_ms = (time.perf_counter() - t0) * 1000 / iters
        speed_res[f"shared_plus_r{r}_4exp_fp16_ms"] = round(lr_ms, 4)
        print(f"  Shared + Rank-{r:3d} FP16 (4 experts): {lr_ms:.4f} ms ({dense_ms / lr_ms:.2f}x)")

    return swiglu_summary, speed_res


def main():
    print(f"Experiment 1 (SVD) on {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}", flush=True)
    shards = sorted(glob.glob(SHARD_GLOB))
    readers = [GGUFReader(s) for s in shards]

    results = {}
    means = {}
    for short, tname in [
        ("gate", "blk.0.ffn_gate_exps.weight"),
        ("up", "blk.0.ffn_up_exps.weight"),
        ("down", "blk.0.ffn_down_exps.weight"),
        ("blk30_gate", "blk.30.ffn_gate_exps.weight"),
    ]:
        t = find_tensor(readers, tname)
        res = analyze_tensor_skeleton_and_gram(t, tname, n_svd_sample=12)
        if short in ("gate", "up", "down"):
            means[short] = res.pop("w_mean_cpu")
        else:
            res.pop("w_mean_cpu")
        results[tname] = res

    swiglu_summary, speed_res = benchmark_swiglu_and_speed(readers, means)
    results["blk0_swiglu"] = swiglu_summary
    results["cuda_speed"] = speed_res

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
