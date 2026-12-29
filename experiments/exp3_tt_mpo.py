"""Experiment 3: Tensor-Train / Matrix Product Operator (TT-MPO) Decomposition & Zero-Materialization MatMul.

Tests on Qwen3-Coder-480B-A35B-Instruct (blk.0 gate/up/down):
  1. 3-Core MPO: (16, 16, 10) x (16, 16, 24)  [max bond dims 256, 240]
  2. 4-Core MPO: (8, 8, 8, 5) x (8, 8, 8, 12) [max bond dims 64, 64, 60]
  3. Bond dimension sweep r in {16, 32, 64, 96, 128, 160} -> weight rel err, cosine, compression ratio, 62-layer GB.
  4. End-to-end SwiGLU FFN output fidelity.
  5. Zero-Materialization CUDA einsum MatMul latency vs dense FP16 on RTX 3060.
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
OUT_JSON = Path(r"C:\model_lab\exp3_tt_mpo_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LAYERS = 62
N_EXPERTS = 160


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
    """Exact GPU SVD via symmetric eigh on the smaller dimension."""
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


def tt_mpo_decompose(w: torch.Tensor, out_dims: tuple[int, ...], in_dims: tuple[int, ...], max_rank: int) -> list[torch.Tensor]:
    """Exact TT-SVD for Matrix Product Operator W of shape (prod(out_dims), prod(in_dims)).
    Returns cores G_k of shape (r_{k-1}, out_k, in_k, r_k) with r_0 = r_d = 1.
    """
    d = len(out_dims)
    assert math.prod(out_dims) == w.shape[0] and math.prod(in_dims) == w.shape[1]
    # Reshape to (o1..od, i1..id) then permute to (o1, i1, o2, i2, ..., od, id)
    t = w.reshape(*out_dims, *in_dims)
    perm = []
    for k in range(d):
        perm.extend([k, d + k])
    t = t.permute(*perm).contiguous()

    cores = []
    r_prev = 1
    rem = t
    for k in range(d - 1):
        ok, ik = out_dims[k], in_dims[k]
        mat = rem.reshape(r_prev * ok * ik, -1)
        U, S, Vh = fast_svd(mat, max_rank)
        rk = S.shape[0]
        cores.append(U.reshape(r_prev, ok, ik, rk))
        rem = (S.unsqueeze(1) * Vh)
        r_prev = rk
    od, id_ = out_dims[-1], in_dims[-1]
    cores.append(rem.reshape(r_prev, od, id_, 1))
    return cores


def tt_mpo_reconstruct(cores: list[torch.Tensor], out_dims: tuple[int, ...], in_dims: tuple[int, ...]) -> torch.Tensor:
    """Contract MPO cores back to (prod(out_dims), prod(in_dims)) for accuracy evaluation."""
    d = len(cores)
    cur = cores[0].squeeze(0)  # (o0, i0, r1)
    for k in range(1, d):
        # cur: (..., r_k), cores[k]: (r_k, ok, ik, r_{k+1})
        cur = torch.tensordot(cur, cores[k], dims=([-1], [0]))
    cur = cur.squeeze(-1)  # (o0, i0, o1, i1, ..., o_{d-1}, i_{d-1})
    perm = list(range(0, 2 * d, 2)) + list(range(1, 2 * d, 2))
    return cur.permute(*perm).contiguous().reshape(math.prod(out_dims), math.prod(in_dims))


def tt_mpo_matvec_3core(x: torch.Tensor, cores: list[torch.Tensor], out_dims, in_dims) -> torch.Tensor:
    """Zero-Materialization 3-core MPO forward pass: y = x @ W.T without ever forming W!
    x: (B, prod(in_dims)), cores: [(1,o0,i0,r1), (r1,o1,i1,r2), (r2,o2,i2,1)].
    """
    B = x.shape[0]
    g0 = cores[0].squeeze(0)   # (o0, i0, r1)
    g1 = cores[1]              # (r1, o1, i1, r2)
    g2 = cores[2].squeeze(-1)  # (r2, o2, i2)
    xt = x.reshape(B, in_dims[0], in_dims[1], in_dims[2])
    # Step 1: contract i0
    h1 = torch.einsum("babc,oap->bobcp", xt, g0)  # wait: keep exact indices clean:
    # Let's name indices: b=batch, i,j,k=in_dims, u,v,w=out_dims, p=r1, q=r2
    h1 = torch.einsum("bijk,uip->bujkp", xt, g0)
    h2 = torch.einsum("bujkp,pvjq->buvkq", h1, g1)
    y = torch.einsum("buvkq,qwk->buvw", h2, g2)
    return y.reshape(B, math.prod(out_dims))


def tt_mpo_matvec_3core_fast(x: torch.Tensor, g0: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor, out_dims, in_dims) -> torch.Tensor:
    """Clean zero-materialization 3-core MPO contraction (uses optimized bmm/einsum)."""
    B = x.shape[0]
    xt = x.reshape(B, in_dims[0], in_dims[1], in_dims[2])
    h1 = torch.einsum("bijk,uip->bujkp", xt, g0)
    h2 = torch.einsum("bujkp,pvjq->buvkq", h1, g1)
    y = torch.einsum("buvkq,qwk->buvw", h2, g2)
    return y.reshape(B, math.prod(out_dims))


def main():
    print(f"Experiment 3 (Tensor-Train / MPO) on {torch.cuda.get_device_name(0)}", flush=True)
    shards = sorted(glob.glob(SHARD_GLOB))
    readers = [GGUFReader(s) for s in shards]

    t_gate = find_tensor(readers, "blk.0.ffn_gate_exps.weight")
    t_up = find_tensor(readers, "blk.0.ffn_up_exps.weight")
    t_down = find_tensor(readers, "blk.0.ffn_down_exps.weight")

    configs = [
        ("3core_16x16x10_16x16x24", (16, 16, 10), (16, 16, 24), [16, 32, 64, 96, 128, 160, 200]),
        ("4core_8x8x8x5_8x8x8x12", (8, 8, 8, 5), (8, 8, 8, 12), [16, 32, 48, 64]),
    ]

    results = {"gate_sweep": {}, "swiglu": {}, "cuda_matmul_speed": {}}
    sample_experts = [0, 25, 75, 130]

    for cname, odims, idims, ranks in configs:
        print(f"\n=== [TT-MPO Config: {cname}] ===")
        print(f"  {'Bond r':>6s} | {'Params':>10s} | {'Comp':>6s} | {'RelErr':>8s} | {'Cos':>7s} | {'62L FP16/INT8/INT4 GB':>22s}")
        results["gate_sweep"][cname] = {}
        for r in ranks:
            errs, coss = [], []
            n_params = 0
            for e in sample_experts:
                w = dequant_expert(t_gate, e)
                cores = tt_mpo_decompose(w, odims, idims, r)
                n_params = sum(c.numel() for c in cores)
                w_hat = tt_mpo_reconstruct(cores, odims, idims)
                errs.append(float((torch.linalg.norm(w - w_hat) / torch.linalg.norm(w)).item()))
                coss.append(float(F.cosine_similarity(w.reshape(1, -1), w_hat.reshape(1, -1)).item()))
            comp = (2560 * 6144) / n_params
            all62_params = N_LAYERS * N_EXPERTS * 3 * n_params
            gb16 = all62_params * 2.0 / 1e9
            gb8 = all62_params * 1.0 / 1e9
            gb4 = all62_params * 0.55 / 1e9
            m_err, m_cos = float(np.mean(errs)), float(np.mean(coss))
            print(f"  {r:6d} | {n_params:10,d} | {comp:5.1f}x | {m_err:8.4f} | {m_cos:7.4f} | {gb16:6.1f} / {gb8:5.1f} / {gb4:5.1f} GB")
            results["gate_sweep"][cname][str(r)] = {
                "params_per_matrix": n_params,
                "compression_x": round(comp, 2),
                "rel_err": round(m_err, 5),
                "cos": round(m_cos, 5),
                "all62_gb_fp16": round(gb16, 2),
                "all62_gb_int8": round(gb8, 2),
                "all62_gb_int4": round(gb4, 2),
            }

    # SwiGLU test with 3-core MPO
    torch.manual_seed(42)
    x = torch.randn((64, 6144), device=DEVICE, dtype=torch.float32)
    outlier_ch = torch.randperm(6144, device=DEVICE)[:120]
    x[:, outlier_ch] *= 5.0
    x = x / x.norm(dim=-1, keepdim=True) * math.sqrt(6144)

    print("\n=== [blk.0 End-to-End SwiGLU Fidelity with 3-Core TT-MPO (4 experts)] ===")
    od_gu, id_gu = (16, 16, 10), (16, 16, 24)
    od_dn, id_dn = (16, 16, 24), (16, 16, 10)
    for r in [32, 64, 128, 160]:
        coss, errs = [], []
        for e in [0, 10, 50, 100]:
            wg = dequant_expert(t_gate, e)
            wu = dequant_expert(t_up, e)
            wd = dequant_expert(t_down, e)
            y_ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
            yn = torch.linalg.norm(y_ref)

            wg_h = tt_mpo_reconstruct(tt_mpo_decompose(wg, od_gu, id_gu, r), od_gu, id_gu)
            wu_h = tt_mpo_reconstruct(tt_mpo_decompose(wu, od_gu, id_gu, r), od_gu, id_gu)
            wd_h = tt_mpo_reconstruct(tt_mpo_decompose(wd, od_dn, id_dn, r), od_dn, id_dn)
            y_h = (F.silu(x @ wg_h.T) * (x @ wu_h.T)) @ wd_h.T
            coss.append(float(F.cosine_similarity(y_ref.reshape(-1), y_h.reshape(-1), dim=0).item()))
            errs.append(float((torch.linalg.norm(y_ref - y_h) / yn).item()))
        mc, me = float(np.mean(coss)), float(np.mean(errs))
        print(f"  Bond r={r:3d}: SwiGLU cosine = {mc:.4f}, rel L2 error = {me:.4f}")
        results["swiglu"][str(r)] = {"swiglu_cos": round(mc, 5), "swiglu_rel_err": round(me, 5)}

    # Zero-materialization CUDA einsum MatMul latency benchmark (single expert & batch=1, 16)
    print("\n=== [RTX 3060 CUDA Zero-Materialization TT-MPO vs Dense FP16 MatMul Latency] ===")
    w_dense = torch.randn((2560, 6144), device=DEVICE, dtype=torch.float16)
    for bsz in [1, 16]:
        xb = torch.randn((bsz, 6144), device=DEVICE, dtype=torch.float16)
        torch.cuda.synchronize()
        for _ in range(20):
            _ = xb @ w_dense.T
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 300
        for _ in range(iters):
            _ = xb @ w_dense.T
        torch.cuda.synchronize()
        dense_ms = (time.perf_counter() - t0) * 1000 / iters
        results["cuda_matmul_speed"][f"dense_b{bsz}_ms"] = round(dense_ms, 5)
        print(f"  Batch={bsz:2d} Dense FP16: {dense_ms:.4f} ms")
        for r in [32, 64, 128]:
            g0 = torch.randn((16, 16, r), device=DEVICE, dtype=torch.float16)
            g1 = torch.randn((r, 16, 16, r), device=DEVICE, dtype=torch.float16)
            g2 = torch.randn((r, 10, 24), device=DEVICE, dtype=torch.float16)
            torch.cuda.synchronize()
            for _ in range(20):
                _ = tt_mpo_matvec_3core_fast(xb, g0, g1, g2, od_gu, id_gu)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = tt_mpo_matvec_3core_fast(xb, g0, g1, g2, od_gu, id_gu)
            torch.cuda.synchronize()
            mpo_ms = (time.perf_counter() - t0) * 1000 / iters
            results["cuda_matmul_speed"][f"mpo_r{r}_b{bsz}_ms"] = round(mpo_ms, 5)
            print(f"  Batch={bsz:2d} MPO r={r:3d}:   {mpo_ms:.4f} ms ({dense_ms / mpo_ms:.2f}x)")

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
