"""Experiment 4: Johnson-Lindenstrauss (JL) & Exact SVD Router Projection + Inter-Layer Speculative Prefetch.

Tests across ALL 62 layers of Qwen3-Coder-480B-A35B-Instruct (ffn_gate_inp.weight: 160 x 6144):
  1. Random Gaussian JL projection at k in {128, 256, 512, 1024, 2048}.
  2. Fast Walsh-Hadamard JL (FJLT / SRHT) at k in {128, 256, 512, 1024}.
  3. Exact Router SVD (since rank(ffn_gate_inp) <= 160!) at k in {32, 64, 96, 128, 160}.
  4. Tested on BOTH real token embeddings (from token_embd.weight) and heavy-tailed hidden states.
  5. Measures recall@4, recall@8, exact Top-4 match, AND Layer L -> Layer L+1 speculative prefetch accuracy
     under residual stream drift (h_{L+1} = h_L + delta_L).
  6. RTX 3060 CUDA & CPU latency comparison.
"""

from __future__ import annotations

import glob
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, quants

SHARD_GLOB = r"C:\model_lab\qwen3_480b_q2k\Q2_K\*.gguf"
OUT_JSON = Path(r"C:\model_lab\exp4_jl_router_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LAYER_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")


def make_hadamard(n: int, device=DEVICE) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


def recall_at_k(ref_logits: torch.Tensor, approx_logits: torch.Tensor, k: int) -> tuple[float, float]:
    """Return (mean recall@k, exact top-k set match rate)."""
    ref_top = torch.topk(ref_logits, k, dim=-1).indices  # (N, k)
    app_top = torch.topk(approx_logits, k, dim=-1).indices  # (N, k)
    # Count overlap via broadcast comparison
    matches = (app_top.unsqueeze(2) == ref_top.unsqueeze(1)).any(dim=2).float()
    rec = float(matches.mean().item())
    exact = float((matches.sum(dim=1) == k).float().mean().item())
    return rec, exact


def main():
    print(f"Experiment 4 (JL & SVD Router Projection) on {torch.cuda.get_device_name(0)}", flush=True)
    shards = sorted(glob.glob(SHARD_GLOB))
    readers = [GGUFReader(s) for s in shards]

    routers = {}
    emb_tensor = None
    for r in readers:
        for t in r.tensors:
            if t.name == "token_embd.weight":
                emb_tensor = t
            m = LAYER_RE.match(t.name)
            if m:
                routers[int(m.group(1))] = torch.from_numpy(np.asarray(t.data, dtype=np.float32)).to(DEVICE)

    n_layers = len(routers)
    print(f"Loaded {n_layers} layer routers, each shape={tuple(routers[0].shape)}", flush=True)

    # Real token embeddings (sample 512 tokens across vocab) for realistic inputs
    tok_ids = np.linspace(100, 100000, 512, dtype=int)
    emb_rows = np.stack([quants.dequantize(emb_tensor.data[i], emb_tensor.tensor_type) for i in tok_ids]).astype(np.float32)
    x_real = torch.from_numpy(emb_rows).to(DEVICE)
    # RMSNorm like Qwen3 before router
    x_real = x_real / torch.sqrt(torch.mean(x_real * x_real, dim=-1, keepdim=True) + 1e-6)

    # Heavy-tailed synthetic hidden states (512 tokens)
    torch.manual_seed(42)
    x_syn = torch.randn((512, 6144), device=DEVICE)
    x_syn[:, torch.randperm(6144, device=DEVICE)[:120]] *= 5.0
    x_syn = x_syn / torch.sqrt(torch.mean(x_syn * x_syn, dim=-1, keepdim=True) + 1e-6)

    results = {"gaussian_jl": {}, "hadamard_fjlt": {}, "exact_svd": {}, "prefetch_drift": {}, "latency": {}}
    eval_layers = sorted(routers.keys())  # all 62 layers!

    # 1. Gaussian JL
    print("\n=== [1. Random Gaussian JL Projection (all 62 layers, 512 tokens)] ===")
    for k in [128, 256, 512, 1024, 2048]:
        gen = torch.Generator(device=DEVICE).manual_seed(100 + k)
        phi = torch.randn((k, 6144), generator=gen, device=DEVICE) / math.sqrt(k)
        xp_r = x_real @ phi.T
        xp_s = x_syn @ phi.T
        r4_r, e4_r, r8_r, r4_s = [], [], [], []
        for l in eval_layers:
            W = routers[l]
            Wp = W @ phi.T
            ref_r, app_r = x_real @ W.T, xp_r @ Wp.T
            ref_s, app_s = x_syn @ W.T, xp_s @ Wp.T
            rec4, ex4 = recall_at_k(ref_r, app_r, 4)
            rec8, _ = recall_at_k(ref_r, app_r, 8)
            rec4s, _ = recall_at_k(ref_s, app_s, 4)
            r4_r.append(rec4); e4_r.append(ex4); r8_r.append(rec8); r4_s.append(rec4s)
        results["gaussian_jl"][str(k)] = {
            "dim_reduction_x": round(6144 / k, 2),
            "real_emb_recall4": round(float(np.mean(r4_r)), 4),
            "real_emb_exact4": round(float(np.mean(e4_r)), 4),
            "real_emb_recall8": round(float(np.mean(r8_r)), 4),
            "heavy_tail_recall4": round(float(np.mean(r4_s)), 4),
        }
        d = results["gaussian_jl"][str(k)]
        print(f"  k={k:4d} ({d['dim_reduction_x']:5.1f}x): real_emb recall@4={d['real_emb_recall4']*100:5.2f}% (exact={d['real_emb_exact4']*100:5.2f}%), recall@8={d['real_emb_recall8']*100:5.2f}% | heavy_tail r@4={d['heavy_tail_recall4']*100:5.2f}%")

    # 2. Fast Walsh-Hadamard JL (FJLT / SRHT)
    print("\n=== [2. Fast Walsh-Hadamard JL (FJLT, block H_256 + random subsample)] ===")
    H256 = make_hadamard(256)
    gen = torch.Generator(device=DEVICE).manual_seed(777)
    signs = torch.randint(0, 2, (6144,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0

    def fjlt_proj(M: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        z = (M * signs.unsqueeze(0)).reshape(M.shape[0], 24, 256)
        z = torch.matmul(z, H256).reshape(M.shape[0], 6144)
        return z[:, idx] * math.sqrt(6144.0 / len(idx))

    for k in [128, 256, 512, 1024]:
        idx = torch.randperm(6144, generator=gen, device=DEVICE)[:k]
        xp_r = fjlt_proj(x_real, idx)
        xp_s = fjlt_proj(x_syn, idx)
        r4_r, r8_r, r4_s = [], [], []
        for l in eval_layers:
            W = routers[l]
            Wp = fjlt_proj(W, idx)
            rec4, _ = recall_at_k(x_real @ W.T, xp_r @ Wp.T, 4)
            rec8, _ = recall_at_k(x_real @ W.T, xp_r @ Wp.T, 8)
            rec4s, _ = recall_at_k(x_syn @ W.T, xp_s @ Wp.T, 4)
            r4_r.append(rec4); r8_r.append(rec8); r4_s.append(rec4s)
        results["hadamard_fjlt"][str(k)] = {
            "dim_reduction_x": round(6144 / k, 2),
            "real_emb_recall4": round(float(np.mean(r4_r)), 4),
            "real_emb_recall8": round(float(np.mean(r8_r)), 4),
            "heavy_tail_recall4": round(float(np.mean(r4_s)), 4),
        }
        d = results["hadamard_fjlt"][str(k)]
        print(f"  k={k:4d} ({d['dim_reduction_x']:5.1f}x): real_emb recall@4={d['real_emb_recall4']*100:5.2f}%, recall@8={d['real_emb_recall8']*100:5.2f}% | heavy_tail r@4={d['heavy_tail_recall4']*100:5.2f}%")

    # 3. Exact Router SVD (since rank(160 x 6144) <= 160!)
    print("\n=== [3. Exact Router SVD (Rank <= 160 mathematical ceiling!)] ===")
    svds = {}
    for l in eval_layers:
        svds[l] = torch.linalg.svd(routers[l], full_matrices=False)  # U(160,160), S(160), Vh(160,6144)

    for k in [32, 64, 96, 128, 160]:
        r4_r, e4_r, r8_r, r4_s = [], [], [], []
        for l in eval_layers:
            U, S, Vh = svds[l]
            W = routers[l]
            Vk = Vh[:k, :]            # (k, 6144)
            Uk = U[:, :k] * S[:k]     # (160, k)
            # Project x -> k, then multiply by Uk
            app_r = (x_real @ Vk.T) @ Uk.T
            app_s = (x_syn @ Vk.T) @ Uk.T
            rec4, ex4 = recall_at_k(x_real @ W.T, app_r, 4)
            rec8, _ = recall_at_k(x_real @ W.T, app_r, 8)
            rec4s, _ = recall_at_k(x_syn @ W.T, app_s, 4)
            r4_r.append(rec4); e4_r.append(ex4); r8_r.append(rec8); r4_s.append(rec4s)
        results["exact_svd"][str(k)] = {
            "dim_reduction_x": round(6144 / k, 2),
            "real_emb_recall4": round(float(np.mean(r4_r)), 4),
            "real_emb_exact4": round(float(np.mean(e4_r)), 4),
            "real_emb_recall8": round(float(np.mean(r8_r)), 4),
            "heavy_tail_recall4": round(float(np.mean(r4_s)), 4),
        }
        d = results["exact_svd"][str(k)]
        print(f"  k={k:4d} ({d['dim_reduction_x']:5.1f}x): real_emb recall@4={d['real_emb_recall4']*100:5.2f}% (exact={d['real_emb_exact4']*100:5.2f}%), recall@8={d['real_emb_recall8']*100:5.2f}% | heavy_tail r@4={d['heavy_tail_recall4']*100:5.2f}%")

    # 4. Speculative Prefetch Robustness: How well does h_L predict Layer L+1 experts
    # when h_{L+1} = h_L + alpha * residual_noise (typical residual update ratio alpha in 0.1..0.5)?
    print("\n=== [4. Speculative Prefetch Sensitivity (Predicting Layer L+1 from h_L under residual drift)] ===")
    for drift in [0.1, 0.2, 0.3, 0.5]:
        r4_4, r4_8, r4_12 = [], [], []
        for l in range(n_layers - 1):
            W_next = routers[l + 1]
            noise = torch.randn_like(x_syn)
            noise = noise / torch.sqrt(torch.mean(noise * noise, dim=-1, keepdim=True) + 1e-6)
            h_next = x_syn + drift * noise
            true_logits = h_next @ W_next.T
            pred_logits = x_syn @ W_next.T  # speculative lookahead using h_L!
            true_top4 = torch.topk(true_logits, 4, dim=-1).indices
            for pref_k, bucket in [(4, r4_4), (8, r4_8), (12, r4_12)]:
                pred_top = torch.topk(pred_logits, pref_k, dim=-1).indices
                hit = (true_top4.unsqueeze(2) == pred_top.unsqueeze(1)).any(dim=2).float().mean().item()
                bucket.append(hit)
        results["prefetch_drift"][f"drift_{drift}"] = {
            "prefetch4_hit_of_top4": round(float(np.mean(r4_4)), 4),
            "prefetch8_hit_of_top4": round(float(np.mean(r4_8)), 4),
            "prefetch12_hit_of_top4": round(float(np.mean(r4_12)), 4),
        }
        p = results["prefetch_drift"][f"drift_{drift}"]
        print(f"  Residual drift={drift:.1f}: Prefetch-4 hit={p['prefetch4_hit_of_top4']*100:5.2f}%, Prefetch-8 hit={p['prefetch8_hit_of_top4']*100:5.2f}%, Prefetch-12 hit={p['prefetch12_hit_of_top4']*100:5.2f}%")

    # 5. Latency: Full 160x6144 vs JL-512 vs SVD-64 (1 token on CUDA & CPU)
    W0 = routers[0]
    x1 = x_syn[:1]
    phi512 = torch.randn((512, 6144), device=DEVICE) / math.sqrt(512)
    W512 = W0 @ phi512.T
    U0, S0, Vh0 = svds[0]
    V64, U64 = Vh0[:64, :], U0[:, :64] * S0[:64]

    def bench_cuda(fn, iters=1000):
        torch.cuda.synchronize()
        for _ in range(50):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return round((time.perf_counter() - t0) * 1e6 / iters, 2)  # microseconds

    results["latency"] = {
        "cuda_full_6144_us": bench_cuda(lambda: x1 @ W0.T),
        "cuda_jl512_preproj_us": bench_cuda(lambda: (x1 @ phi512.T) @ W512.T),
        "cuda_svd64_us": bench_cuda(lambda: (x1 @ V64.T) @ U64.T),
    }
    print("\n=== [CUDA Single-Token Router Latency (microseconds)] ===")
    print(" ", results["latency"])

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
