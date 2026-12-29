"""Experiment 2: Walsh-Hadamard Phase Spreading (FWHT) + Ultra-Low-Bit Quantization.

Tests on Qwen3-Coder-480B-A35B-Instruct (blk.0 gate/up/down + blk.30 gate):
  1. Outlier suppression (max/RMS incoherence mu & excess kurtosis) BEFORE vs AFTER
     2-sided Randomized Hadamard Transform (block sizes 64, 256, 512).
  2. Quantization fidelity (RAW vs HADAMARD-ROTATED) at:
     - 2.0-bit Lloyd-Max Gaussian optimal (4 levels) & Uniform 2-bit
     - 1.58-bit Ternary {-1, 0, +1} (BitNet / Lloyd-Max 3-level)
     - 1.0-bit Binary {-1, +1}
  3. End-to-end SwiGLU FFN output cosine similarity & relative error.
  4. Exact 62-layer memory projection (GB) & RTX 3060 CUDA FWHT activation overhead.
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
OUT_JSON = Path(r"C:\model_lab\exp2_hadamard_results.json")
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
    """Normalized orthonormal Sylvester-Walsh-Hadamard matrix H_n (H @ H.T = I)."""
    assert n > 0 and (n & (n - 1)) == 0, "n must be a power of 2"
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


def block_rht_2d(w: torch.Tensor, H_r: torch.Tensor, s_r: torch.Tensor,
                 H_c: torch.Tensor, s_c: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply 2-sided blockwise Randomized Hadamard Transform (or exact inverse).
    Forward:  W' = H_r @ diag(s_r) @ W @ diag(s_c) @ H_c.T
    Inverse:  W  = diag(s_r) @ H_r.T @ W' @ H_c @ diag(s_c)  (since H = H.T and s^2 = 1)
    """
    rows, cols = w.shape
    br = H_r.shape[0]
    bc = H_c.shape[0]
    if not inverse:
        x = w * s_r.unsqueeze(1)
        x = x.view(rows // br, br, cols)
        x = torch.einsum("ij,njk->nik", H_r, x).reshape(rows, cols)
        x = x * s_c.unsqueeze(0)
        x = x.view(rows, cols // bc, bc)
        x = torch.einsum("nmj,kj->nmk", x, H_c).reshape(rows, cols)
        return x
    else:
        x = w.view(rows, cols // bc, bc)
        x = torch.einsum("nmj,jk->nmk", x, H_c).reshape(rows, cols)
        x = x * s_c.unsqueeze(0)
        x = x.view(rows // br, br, cols)
        x = torch.einsum("ji,njk->nik", H_r, x).reshape(rows, cols)
        x = x * s_r.unsqueeze(1)
        return x


def outlier_stats(w: torch.Tensor) -> dict:
    rms = torch.sqrt(torch.mean(w * w)).clamp(min=1e-12)
    max_abs = w.abs().max()
    mu = float((max_abs / rms).item())
    m4 = torch.mean((w / rms) ** 4)
    excess_kurt = float((m4 - 3.0).item())
    p999 = float((torch.quantile(w.abs().reshape(-1)[::4], 0.999) / rms).item())
    return {"mu_max_rms": round(mu, 3), "excess_kurtosis": round(excess_kurt, 3), "p999_rms": round(p999, 3)}


# Optimal Gaussian Lloyd-Max centroids (unit variance)
LM_2BIT = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176], device=DEVICE)
LM_TERNARY = torch.tensor([-1.2240090, 0.0, 1.2240090], device=DEVICE)


def quant_groupwise(w: torch.Tensor, mode: str, group_size: int = 128) -> torch.Tensor:
    """Groupwise scalar quantization along last dimension."""
    orig_shape = w.shape
    g = w.reshape(-1, group_size)

    if mode == "1bit":
        scale = g.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
        q = torch.where(g >= 0, 1.0, -1.0) * scale
    elif mode == "1.58bit_ternary":
        # Exact optimal Gaussian Lloyd-Max 3-level {-a, 0, +a} scaled by group RMS
        sigma = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True)).clamp(min=1e-8)
        xn = g / sigma
        # Threshold halfway between 0 and 1.224 -> 0.612
        q_idx = torch.where(xn > 0.6120045, 1.0, torch.where(xn < -0.6120045, -1.0, 0.0))
        # Optimal scale per group given mask: sum(|g|*mask) / sum(mask)
        mask = q_idx.abs()
        alpha = (g * q_idx).sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        q = q_idx * alpha
    elif mode == "2bit_uniform":
        # Symmetric 4-level uniform {-1.5, -0.5, +0.5, +1.5} * step
        s = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 1.5
        # Better: clip at 2.5*sigma to resist outliers
        sigma = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True)).clamp(min=1e-8)
        clip = torch.minimum(g.abs().amax(dim=-1, keepdim=True), 2.5 * sigma)
        step = (clip / 1.5).clamp(min=1e-8)
        idx = torch.clamp(torch.round(g / step - 0.5) + 0.5, -1.5, 1.5)
        q = idx * step
    elif mode == "2bit_lloydmax":
        sigma = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True)).clamp(min=1e-8)
        xn = g / sigma
        # Boundaries: -0.9815988, 0.0, +0.9815988
        c = LM_2BIT
        q_n = torch.where(
            xn < -0.9815988, c[0],
            torch.where(xn < 0.0, c[1], torch.where(xn < 0.9815988, c[2], c[3]))
        )
        # Least-squares rescale per group
        num = (g * q_n).sum(dim=-1, keepdim=True)
        den = (q_n * q_n).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        q = q_n * (num / den)
    else:
        raise ValueError(mode)

    return q.reshape(orig_shape)


def eval_quant_suite(w: torch.Tensor, block_size: int = 256, group_size: int = 128) -> dict:
    rows, cols = w.shape
    H_r = make_hadamard(block_size)
    H_c = make_hadamard(block_size)
    gen = torch.Generator(device=DEVICE).manual_seed(1234)
    s_r = torch.randint(0, 2, (rows,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    s_c = torch.randint(0, 2, (cols,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0

    w_rot = block_rht_2d(w, H_r, s_r, H_c, s_c, inverse=False)
    # Sanity verify orthogonality
    w_back = block_rht_2d(w_rot, H_r, s_r, H_c, s_c, inverse=True)
    ortho_err = float((torch.linalg.norm(w - w_back) / torch.linalg.norm(w)).item())

    out = {
        "ortho_err": ortho_err,
        "raw_outliers": outlier_stats(w),
        "rht_outliers": outlier_stats(w_rot),
        "modes": {},
    }
    w_norm = torch.linalg.norm(w)

    for mode, base_bpw in [
        ("2bit_lloydmax", 2.0),
        ("2bit_uniform", 2.0),
        ("1.58bit_ternary", 1.585),
        ("1bit", 1.0),
    ]:
        # Raw quantization
        q_raw = quant_groupwise(w, mode, group_size=group_size)
        raw_err = float((torch.linalg.norm(w - q_raw) / w_norm).item())
        raw_cos = float(F.cosine_similarity(w.reshape(1, -1), q_raw.reshape(1, -1)).item())

        # Hadamard-rotated quantization
        q_rot = quant_groupwise(w_rot, mode, group_size=group_size)
        q_rot_inv = block_rht_2d(q_rot, H_r, s_r, H_c, s_c, inverse=True)
        rht_err = float((torch.linalg.norm(w - q_rot_inv) / w_norm).item())
        rht_cos = float(F.cosine_similarity(w.reshape(1, -1), q_rot_inv.reshape(1, -1)).item())

        eff_bpw = base_bpw + (16.0 / group_size)  # fp16 scale per group
        gb_62 = TOTAL_EXPERT_PARAMS * (eff_bpw / 8.0) / 1e9
        out["modes"][mode] = {
            "eff_bpw": round(eff_bpw, 3),
            "all62_gb": round(gb_62, 2),
            "raw_rel_err": round(raw_err, 5),
            "raw_cos": round(raw_cos, 5),
            "rht_rel_err": round(rht_err, 5),
            "rht_cos": round(rht_cos, 5),
            "err_reduction_pct": round((raw_err - rht_err) / max(raw_err, 1e-8) * 100.0, 2),
        }
    return out


def main():
    print(f"Experiment 2 (Walsh-Hadamard FWHT) on {torch.cuda.get_device_name(0)}", flush=True)
    shards = sorted(glob.glob(SHARD_GLOB))
    readers = [GGUFReader(s) for s in shards]

    results = {"tensors": {}, "block_sizes": {}, "swiglu": {}, "cuda_rht_overhead": {}}

    # 1. Compare block sizes (64, 256, 512) on blk.0 gate expert 0
    t_gate = find_tensor(readers, "blk.0.ffn_gate_exps.weight")
    t_up = find_tensor(readers, "blk.0.ffn_up_exps.weight")
    t_down = find_tensor(readers, "blk.0.ffn_down_exps.weight")
    t_b30 = find_tensor(readers, "blk.30.ffn_gate_exps.weight")

    w0 = dequant_expert(t_gate, 0)
    print("\n=== [Block Size Sweep on blk.0.ffn_gate_exps[0]] ===")
    for bs in [64, 256, 512]:
        r = eval_quant_suite(w0, block_size=bs, group_size=128)
        results["block_sizes"][str(bs)] = r
        print(
            f"  H_{bs:3d}: mu {r['raw_outliers']['mu_max_rms']:.2f}->{r['rht_outliers']['mu_max_rms']:.2f} | "
            f"kurt {r['raw_outliers']['excess_kurtosis']:.2f}->{r['rht_outliers']['excess_kurtosis']:.2f} | "
            f"2b-LM cos {r['modes']['2bit_lloydmax']['raw_cos']:.4f}->{r['modes']['2bit_lloydmax']['rht_cos']:.4f} | "
            f"1.58b cos {r['modes']['1.58bit_ternary']['raw_cos']:.4f}->{r['modes']['1.58bit_ternary']['rht_cos']:.4f} | "
            f"1b cos {r['modes']['1bit']['raw_cos']:.4f}->{r['modes']['1bit']['rht_cos']:.4f}"
        )

    # 2. Evaluate across 8 experts for gate, up, down, blk30_gate with H_256
    for name, tensor in [
        ("blk.0.ffn_gate_exps.weight", t_gate),
        ("blk.0.ffn_up_exps.weight", t_up),
        ("blk.0.ffn_down_exps.weight", t_down),
        ("blk.30.ffn_gate_exps.weight", t_b30),
    ]:
        agg = []
        for e in [0, 15, 35, 60, 85, 110, 135, 155]:
            agg.append(eval_quant_suite(dequant_expert(tensor, e), block_size=256, group_size=128))
        # Average metrics
        summary = {
            "raw_mu": round(float(np.mean([a["raw_outliers"]["mu_max_rms"] for a in agg])), 3),
            "rht_mu": round(float(np.mean([a["rht_outliers"]["mu_max_rms"] for a in agg])), 3),
            "raw_kurt": round(float(np.mean([a["raw_outliers"]["excess_kurtosis"] for a in agg])), 3),
            "rht_kurt": round(float(np.mean([a["rht_outliers"]["excess_kurtosis"] for a in agg])), 3),
            "modes": {},
        }
        print(f"\n=== [{name} (avg over 8 experts, H_256, g=128)] ===")
        print(f"  Outliers: mu={summary['raw_mu']}->{summary['rht_mu']} | kurtosis={summary['raw_kurt']}->{summary['rht_kurt']}")
        for m in agg[0]["modes"]:
            summary["modes"][m] = {
                "eff_bpw": agg[0]["modes"][m]["eff_bpw"],
                "all62_gb": agg[0]["modes"][m]["all62_gb"],
                "raw_rel_err": round(float(np.mean([a["modes"][m]["raw_rel_err"] for a in agg])), 5),
                "rht_rel_err": round(float(np.mean([a["modes"][m]["rht_rel_err"] for a in agg])), 5),
                "raw_cos": round(float(np.mean([a["modes"][m]["raw_cos"] for a in agg])), 5),
                "rht_cos": round(float(np.mean([a["modes"][m]["rht_cos"] for a in agg])), 5),
                "err_reduction_pct": round(float(np.mean([a["modes"][m]["err_reduction_pct"] for a in agg])), 2),
            }
            mm = summary["modes"][m]
            print(
                f"  {m:16s} ({mm['eff_bpw']:.2f} bpw, {mm['all62_gb']:6.1f} GB): "
                f"RAW cos={mm['raw_cos']:.4f} err={mm['raw_rel_err']:.4f} -> "
                f"RHT cos={mm['rht_cos']:.4f} err={mm['rht_rel_err']:.4f} ({mm['err_reduction_pct']:+.2f}% err)"
            )
        results["tensors"][name] = summary

    # 3. End-to-end SwiGLU functional fidelity (RAW vs RHT)
    torch.manual_seed(42)
    x = torch.randn((64, 6144), device=DEVICE, dtype=torch.float32)
    outlier_ch = torch.randperm(6144, device=DEVICE)[:120]
    x[:, outlier_ch] *= 5.0
    x = x / x.norm(dim=-1, keepdim=True) * math.sqrt(6144)

    H256 = make_hadamard(256)
    gen = torch.Generator(device=DEVICE).manual_seed(999)
    s6144 = torch.randint(0, 2, (6144,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    s2560 = torch.randint(0, 2, (2560,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0

    print("\n=== [blk.0 End-to-End SwiGLU FFN Output Fidelity (4 experts, 64 outlier tokens)] ===")
    for mode in ["2bit_lloydmax", "2bit_uniform", "1.58bit_ternary", "1bit"]:
        raw_c, rht_c, raw_e, rht_e = [], [], [], []
        for e in [0, 10, 50, 100]:
            wg = dequant_expert(t_gate, e)
            wu = dequant_expert(t_up, e)
            wd = dequant_expert(t_down, e)
            y_ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
            yn = torch.linalg.norm(y_ref)

            # Raw quant
            y_raw = (F.silu(x @ quant_groupwise(wg, mode, 128).T) * (x @ quant_groupwise(wu, mode, 128).T)) @ quant_groupwise(wd, mode, 128).T
            raw_c.append(float(F.cosine_similarity(y_ref.reshape(-1), y_raw.reshape(-1), dim=0).item()))
            raw_e.append(float((torch.linalg.norm(y_ref - y_raw) / yn).item()))

            # RHT quant
            wg_q = block_rht_2d(quant_groupwise(block_rht_2d(wg, H256, s2560, H256, s6144), mode, 128), H256, s2560, H256, s6144, inverse=True)
            wu_q = block_rht_2d(quant_groupwise(block_rht_2d(wu, H256, s2560, H256, s6144), mode, 128), H256, s2560, H256, s6144, inverse=True)
            wd_q = block_rht_2d(quant_groupwise(block_rht_2d(wd, H256, s6144, H256, s2560), mode, 128), H256, s6144, H256, s2560, inverse=True)
            y_rht = (F.silu(x @ wg_q.T) * (x @ wu_q.T)) @ wd_q.T
            rht_c.append(float(F.cosine_similarity(y_ref.reshape(-1), y_rht.reshape(-1), dim=0).item()))
            rht_e.append(float((torch.linalg.norm(y_ref - y_rht) / yn).item()))

        results["swiglu"][mode] = {
            "raw_swiglu_cos": round(float(np.mean(raw_c)), 5),
            "rht_swiglu_cos": round(float(np.mean(rht_c)), 5),
            "raw_swiglu_rel_err": round(float(np.mean(raw_e)), 5),
            "rht_swiglu_rel_err": round(float(np.mean(rht_e)), 5),
        }
        s = results["swiglu"][mode]
        print(f"  {mode:16s}: RAW SwiGLU cos={s['raw_swiglu_cos']:.4f} (err={s['raw_swiglu_rel_err']:.4f}) -> RHT cos={s['rht_swiglu_cos']:.4f} (err={s['rht_swiglu_rel_err']:.4f})")

    # 4. CUDA activation FWHT overhead benchmark
    H256_h = H256.to(torch.float16)
    for bsz in [1, 16, 64]:
        xb = torch.randn((bsz, 24, 256), device=DEVICE, dtype=torch.float16)
        torch.cuda.synchronize()
        for _ in range(20):
            _ = torch.matmul(xb, H256_h)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(500):
            _ = torch.matmul(xb, H256_h)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 500
        results["cuda_rht_overhead"][f"batch_{bsz}_ms"] = round(ms, 5)
    print("\n=== [CUDA Activation H_256 Transform Overhead] ===")
    print(" ", results["cuda_rht_overhead"])

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
