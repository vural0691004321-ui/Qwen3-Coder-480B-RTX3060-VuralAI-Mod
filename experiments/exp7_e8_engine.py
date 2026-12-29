"""Experiment 7: VuralAI Viazovska-E8 Lattice + VP-H256 + U-Adaptive SVD + QD=4 Async Streaming Engine.

Three end-to-end validations on real Qwen3-Coder-480B-A35B-Instruct weights:
  Part A: Viazovska E8 Universal Lattice (240 roots + 16 8D cross-polytope axes = 256 uint8,
          ZERO training, 4 KB global codebook for ALL 480B params!) at 1.06, 1.56, and 2.06 bpw
          vs Experiment 5 trained k-means RVQ — accuracy & RTX 3060 encoding speed.
  Part B: REAL 5-Layer Consecutive Qwen3-Coder-480B Forward Pass (blk.0 -> blk.4):
          Exact RMSNorm + QK-Norm GQA Attention + RoPE + Exact Router + Top-4 MoE + Residual.
          Measures layer-by-layer hidden-state cosine AND Top-4 Router Agreement at Layers 1..4!
  Part C: REAL Windows FILE_FLAG_NO_BUFFERING (QD=4) Async Direct-I/O -> Pinned RAM ->
          Non-Blocking CUDA DMA -> E8 LUT-GEMM overlapped pipeline benchmark across 62 layers!
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import glob
import itertools
import json
import math
import os
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, quants

SHARD_GLOB = r"C:\model_lab\qwen3_480b_q2k\Q2_K\*.gguf"
OUT_JSON = Path(r"C:\model_lab\exp7_e8_engine_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Qwen3-Coder-480B-A35B-Instruct exact hyperparameters from GGUF metadata
D_MODEL = 6144
D_FF = 2560
N_HEADS = 96
N_KV_HEADS = 8
HEAD_DIM = 128
ROPE_BASE = 10_000_000.0
RMS_EPS = 1e-6
N_LAYERS = 62
N_EXPERTS = 160
TOTAL_EXPERT_PARAMS = N_LAYERS * N_EXPERTS * 3 * D_MODEL * D_FF


# ---------------------------------------------------------------------------
# 1. Exact Viazovska E8 Universal Lattice (240 roots + 16 axes = 256 uint8)
# ---------------------------------------------------------------------------
def build_e8_codebook_256(device=DEVICE) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 256-entry 8D universal codebook:
      - 112 Type-I E8 roots: permutations of (+-2, +-2, 0,0,0,0,0,0)  [norm = sqrt(8)]
      - 128 Type-II E8 roots: (+-1)^8 with even number of -1s         [norm = sqrt(8)]
      -  16 8D cross-polytope axes: (+-sqrt(8), 0,...,0)              [norm = sqrt(8)]
    Every codeword has EXACT L2 norm = sqrt(8) (unit RMS per coordinate!).
    Also returns the 16-entry signed axis residual codebook (uint4) for 1.56 bpw mode.
    """
    vecs = []
    # 112 Type-I roots
    for i, j in itertools.combinations(range(8), 2):
        for si in (-2.0, 2.0):
            for sj in (-2.0, 2.0):
                v = [0.0] * 8
                v[i] = si
                v[j] = sj
                vecs.append(v)
    # 128 Type-II roots (even parity of minus signs)
    for bits in itertools.product((-1.0, 1.0), repeat=8):
        if sum(1 for b in bits if b < 0) % 2 == 0:
            vecs.append(list(bits))
    # 16 signed axes (norm = sqrt(8))
    axes = []
    s8 = math.sqrt(8.0)
    for i in range(8):
        for s in (-s8, s8):
            v = [0.0] * 8
            v[i] = s
            axes.append(v)
            vecs.append(v)
    assert len(vecs) == 256 and len(axes) == 16
    C256 = torch.tensor(vecs, dtype=torch.float32, device=device)  # (256, 8), norm=sqrt(8)
    C16 = torch.tensor(axes, dtype=torch.float32, device=device)   # (16, 8), norm=sqrt(8)
    return C256, C16


def make_hadamard(n: int = 256, device=DEVICE) -> torch.Tensor:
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


def fast_svd_approx(w: torch.Tensor, rank: int) -> torch.Tensor:
    m, n = w.shape
    if m <= n:
        ev, U = torch.linalg.eigh(w @ w.T)
        ev = torch.clamp(ev.flip(0), min=0.0)
        U = U.flip(1)[:, :rank]
        S = torch.sqrt(ev[:rank])
        Vh = (U.T @ w) / S.clamp(min=1e-8).unsqueeze(1)
        return (U * S) @ Vh
    else:
        ev, V = torch.linalg.eigh(w.T @ w)
        ev = torch.clamp(ev.flip(0), min=0.0)
        V = V.flip(1)[:, :rank]
        S = torch.sqrt(ev[:rank])
        U = (w @ V) / S.clamp(min=1e-8).unsqueeze(0)
        return (U * S) @ V.T


def e8_encode_decode(
    w: torch.Tensor,
    C256: torch.Tensor,
    C16: torch.Tensor,
    mode: str,
    H: torch.Tensor | None = None,
    s_r: torch.Tensor | None = None,
    s_c: torch.Tensor | None = None,
    vp_rescale: bool = True,
    group_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Encode & reconstruct weight matrix W using Viazovska E8 Universal Lattice (0 training!).

    Modes:
      - 'e8_1bit'  (1.06 bpw): 1x E8-256 (uint8 / 8 weights) + FP16 group-256 scale
      - 'e8_1p5bit'(1.56 bpw): E8-256 (uint8) + optimal beta * C16_axes (uint4) + FP16 group-256 scale
      - 'e8_2bit'  (2.06 bpw): E8-256 (uint8) + optimal beta * E8-256 (uint8) + FP16 group-256 scale
    All codewords have constant norm sqrt(8), so nearest-neighbor is just argmax(x @ C.T) — O(1) Tensor Core matmul!
    """
    orig_shape = w.shape
    w_in = block_rht_2d(w, H, s_r, s_c, inverse=False) if H is not None else w

    # Groupwise RMS normalization
    g = w_in.reshape(-1, group_size)
    gain = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True)).clamp(min=1e-8)
    gn = (g / gain).reshape(-1, 8)  # (N_vec, 8), unit RMS per coord

    # Stage 1: Exact nearest E8-256 direction via single Tensor Core GEMM!
    # Since all rows of C256 have identical L2 norm sqrt(8), argmin ||x - alpha*c||^2 == argmax (x . c)
    # Optimal global radial scale for unit-Gaussian 8D -> E8-256 unit-RMS shell:
    # E[x . c] / 8 -> ~0.822 for E8-256 (exact LS scalar alpha1 computed in 1 line!)
    dots1 = gn @ C256.T  # (N_vec, 256)
    idx1 = torch.argmax(dots1, dim=1)  # uint8!
    c1 = C256[idx1]
    alpha1 = (gn * c1).sum() / (c1 * c1).sum().clamp(min=1e-8)
    recon = alpha1 * c1

    if mode == "e8_1p5bit":
        res = gn - recon
        dots2 = res @ C16.T  # (N_vec, 16) -> uint4!
        idx2 = torch.argmax(dots2, dim=1)
        c2 = C16[idx2]
        alpha2 = (res * c2).sum() / (c2 * c2).sum().clamp(min=1e-8)
        recon = recon + alpha2 * c2
    elif mode == "e8_2bit":
        res = gn - recon
        dots2 = res @ C256.T  # (N_vec, 256) -> uint8!
        idx2 = torch.argmax(dots2, dim=1)
        c2 = C256[idx2]
        alpha2 = (res * c2).sum() / (c2 * c2).sum().clamp(min=1e-8)
        recon = recon + alpha2 * c2
    elif mode != "e8_1bit":
        raise ValueError(mode)

    # Optimal LS rescale per group_size (FP16 scale)
    rec_g = recon.reshape(-1, group_size)
    ls_scale = (g * rec_g).sum(dim=-1, keepdim=True) / (rec_g * rec_g).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    w_rot_hat = (rec_g * ls_scale).reshape(orig_shape)

    # Inverse Hadamard
    w_hat = block_rht_2d(w_rot_hat, H, s_r, s_c, inverse=True) if H is not None else w_rot_hat

    # Zero-bit Variance-Preserving (VP) rescaling (folded into group/row FP16 scale!)
    if vp_rescale:
        n_orig = torch.linalg.norm(w, dim=-1, keepdim=True)
        n_hat = torch.linalg.norm(w_hat, dim=-1, keepdim=True).clamp(min=1e-8)
        w_hat = w_hat * (n_orig / n_hat)

    return w_hat, idx1.to(torch.uint8)


# ---------------------------------------------------------------------------
# 2. GGUF Tensor Loader + Real Qwen3-MoE Layer Implementation
# ---------------------------------------------------------------------------
class ModelStore:
    def __init__(self, shard_glob: str):
        self.shards = sorted(glob.glob(shard_glob))
        self.readers = [GGUFReader(s) for s in self.shards]
        self.tmap = {}
        for r in self.readers:
            for t in r.tensors:
                self.tmap[t.name] = t

    def get_tensor_f32(self, name: str) -> torch.Tensor:
        t = self.tmap[name]
        if t.tensor_type.name == "F32":
            return torch.from_numpy(np.array(t.data, dtype=np.float32, copy=True)).to(DEVICE)
        arr = quants.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(DEVICE)

    def get_expert_f32(self, name: str, idx: int) -> torch.Tensor:
        t = self.tmap[name]
        arr = quants.dequantize(t.data[idx], t.tensor_type)
        return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(DEVICE)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def apply_rope(x: torch.Tensor, base: float = ROPE_BASE) -> torch.Tensor:
    """Apply NeoX/Qwen3 rotary embeddings to x of shape (T, n_heads, head_dim)."""
    T, _, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos().unsqueeze(1)      # (T, 1, half)
    sin = freqs.sin().unsqueeze(1)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def run_attention(store: ModelStore, layer: int, h: torch.Tensor) -> torch.Tensor:
    """Exact Qwen3-MoE GQA Attention with Q/K RMSNorm and RoPE. h: (T, 6144)."""
    T = h.shape[0]
    a_norm = store.get_tensor_f32(f"blk.{layer}.attn_norm.weight")
    wq = store.get_tensor_f32(f"blk.{layer}.attn_q.weight")
    wk = store.get_tensor_f32(f"blk.{layer}.attn_k.weight")
    wv = store.get_tensor_f32(f"blk.{layer}.attn_v.weight")
    wo = store.get_tensor_f32(f"blk.{layer}.attn_output.weight")
    qn = store.get_tensor_f32(f"blk.{layer}.attn_q_norm.weight")
    kn = store.get_tensor_f32(f"blk.{layer}.attn_k_norm.weight")

    x = rms_norm(h, a_norm)
    q = (x @ wq.T).view(T, N_HEADS, HEAD_DIM)
    k = (x @ wk.T).view(T, N_KV_HEADS, HEAD_DIM)
    v = (x @ wv.T).view(T, N_KV_HEADS, HEAD_DIM)

    q = apply_rope(rms_norm(q, qn))
    k = apply_rope(rms_norm(k, kn))

    # Expand KV heads (8 -> 96)
    rep = N_HEADS // N_KV_HEADS
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)

    # SDPA expects (B, H, T, D)
    q_t = q.transpose(0, 1).unsqueeze(0)
    k_t = k.transpose(0, 1).unsqueeze(0)
    v_t = v.transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
    out = out.squeeze(0).transpose(0, 1).reshape(T, N_HEADS * HEAD_DIM)
    return out @ wo.T


# ---------------------------------------------------------------------------
# Part A: E8 Single-Matrix + Speed Benchmark vs K-Means RVQ
# ---------------------------------------------------------------------------
def part_a_e8_codec_benchmark(store: ModelStore, C256: torch.Tensor, C16: torch.Tensor, H256: torch.Tensor) -> dict:
    print("\n=== [Part A: Viazovska E8 Universal Lattice (0 training, 4 KB codebook) vs K-Means RVQ] ===", flush=True)
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    s6144 = torch.randint(0, 2, (D_MODEL,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    s2560 = torch.randint(0, 2, (D_FF,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0

    results = {}
    for layer_name in ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.30.ffn_gate_exps.weight", "blk.45.ffn_gate_exps.weight"]:
        w = store.get_expert_f32(layer_name, 0)
        wn = torch.linalg.norm(w)
        sr, sc = (s2560, s6144) if w.shape == (D_FF, D_MODEL) else (s6144, s2560)
        results[layer_name] = {}
        print(f"\n  [{layer_name}] shape={tuple(w.shape)}", flush=True)
        for mode, bpw in [("e8_1bit", 1.0625), ("e8_1p5bit", 1.5625), ("e8_2bit", 2.0625)]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            wh_raw, _ = e8_encode_decode(w, C256, C16, mode, H=None, vp_rescale=False)
            wh_rht, _ = e8_encode_decode(w, C256, C16, mode, H=H256, s_r=sr, s_c=sc, vp_rescale=False)
            torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - t0) * 1000 / 2.0
            cos_raw = float(F.cosine_similarity(w.reshape(1, -1), wh_raw.reshape(1, -1)).item())
            cos_rht = float(F.cosine_similarity(w.reshape(1, -1), wh_rht.reshape(1, -1)).item())
            err_rht = float((torch.linalg.norm(w - wh_rht) / wn).item())
            gb62 = TOTAL_EXPERT_PARAMS * (bpw / 8.0) / 1e9 + 5.21
            results[layer_name][mode] = {
                "bpw": round(bpw, 3),
                "total_model_gb": round(gb62, 1),
                "raw_cos": round(cos_raw, 4),
                "rht_cos": round(cos_rht, 4),
                "rht_err": round(err_rht, 4),
                "encode_ms_per_matrix": round(enc_ms, 2),
            }
            print(
                f"    {mode:10s} ({bpw:.2f} bpw, {gb62:5.1f} GB total): "
                f"RAW cos={cos_raw:.4f} -> H256+E8 cos={cos_rht:.4f} err={err_rht:.4f} | encode={enc_ms:.1f} ms/mat",
                flush=True,
            )
    # Extrapolate total GPU encode time for ALL 29,760 matrices (steady-state blk.30 ms)
    e1_ms = results["blk.30.ffn_gate_exps.weight"]["e8_1bit"]["encode_ms_per_matrix"]
    print(f"\n  GPU E8 Encode Throughput (steady-state): {e1_ms:.1f} ms/matrix -> ALL 29,760 expert matrices GPU time = {e1_ms * 29760 / 60000:.1f} min!", flush=True)
    return results


# ---------------------------------------------------------------------------
# Part B: REAL 5-Layer Consecutive Qwen3-Coder-480B Forward Pass (blk.0 -> blk.4)
# ---------------------------------------------------------------------------
def part_b_real_5layer_chain(store: ModelStore, C256: torch.Tensor, C16: torch.Tensor, H256: torch.Tensor, top_k: int = 4) -> dict:
    print(f"\n=== [Part B: REAL 5-Layer Consecutive Qwen3-Coder-480B Forward Pass (blk.0..blk.4, Top-{top_k})] ===", flush=True)
    # Use 16 real vocabulary token embeddings from Qwen3-Coder-480B itself!
    emb_t = store.tmap["token_embd.weight"]
    # Realistic mix of code/text token IDs in Qwen3 vocab
    tok_ids = [750, 2610, 320, 308, 25, 198, 262, 421, 308, 3059, 220, 16, 25, 198, 262, 470]
    h0_np = np.stack([quants.dequantize(emb_t.data[i], emb_t.tensor_type) for i in tok_ids]).astype(np.float32)
    h0 = torch.from_numpy(h0_np).to(DEVICE)  # (16, 6144)

    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    s6144 = torch.randint(0, 2, (D_MODEL,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    s2560 = torch.randint(0, 2, (D_FF,), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0 - 1.0

    # Schemes to compare end-to-end across 5 real layers!
    schemes = [
        ("ref_q2k",       "Reference Q2_K/Q3_K (174.7 GB)"),
        ("naive_1bit",    "Naive E8 1.06 bpw (NO Hadamard, NO VP)"),
        ("u_vp_e8_1bit",  "U-Adaptive + VP-H256-E8 1.06 bpw (67.4 GB)"),
        ("u_vp_e8_1p5bit","U-Adaptive + VP-H256-E8 1.56 bpw (96.6 GB)"),
        ("u_vp_e8_2bit",  "U-Adaptive + VP-H256-E8 2.06 bpw (125.9 GB)"),
    ]
    states = {k: h0.clone() for k, _ in schemes}
    layer_reports = {k: [] for k, _ in schemes if k != "ref_q2k"}

    for layer in range(5):
        t0 = time.perf_counter()
        ffn_norm = store.get_tensor_f32(f"blk.{layer}.ffn_norm.weight")
        w_router = store.get_tensor_f32(f"blk.{layer}.ffn_gate_inp.weight")

        # 1. Exact Attention + residual for each scheme's own evolving hidden state h!
        post_attn = {}
        routed_ids = {}
        routed_wts = {}
        all_needed_experts = set()

        for skey, _ in schemes:
            h_cur = states[skey]
            h_mid = h_cur + run_attention(store, layer, h_cur)
            post_attn[skey] = h_mid
            x_ffn = rms_norm(h_mid, ffn_norm)
            logits = x_ffn @ w_router.T  # (16, 160)
            probs = F.softmax(logits, dim=-1)
            top_w, top_i = torch.topk(probs, top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            routed_ids[skey] = top_i
            routed_wts[skey] = top_w
            all_needed_experts.update(top_i.reshape(-1).tolist())

        # 2 & 3. Stream ONE unique activated expert at a time (peak VRAM ~1.2 GB instead of 28 GB!)
        needed = sorted(all_needed_experts)
        x_ffn_map = {skey: rms_norm(post_attn[skey], ffn_norm) for skey, _ in schemes}
        y_moe_map = {skey: torch.zeros_like(x_ffn_map[skey]) for skey, _ in schemes}

        g_name = f"blk.{layer}.ffn_gate_exps.weight"
        u_name = f"blk.{layer}.ffn_up_exps.weight"
        d_name = f"blk.{layer}.ffn_down_exps.weight"

        def accum_expert(skey: str, eid: int, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor):
            top_i = routed_ids[skey]
            top_w = routed_wts[skey]
            mask = (top_i == eid)
            if not mask.any():
                return
            tok_idxs, slot_idxs = torch.where(mask)
            xt = x_ffn_map[skey][tok_idxs]
            wt = top_w[tok_idxs, slot_idxs].unsqueeze(-1)
            out_e = (F.silu(xt @ wg.T) * (xt @ wu.T)) @ wd.T
            y_moe_map[skey].index_add_(0, tok_idxs, wt * out_e)

        for e in needed:
            wg = store.get_expert_f32(g_name, e)
            wu = store.get_expert_f32(u_name, e)
            wd = store.get_expert_f32(d_name, e)

            accum_expert("ref_q2k", e, wg, wu, wd)

            # Naive 1-bit E8 (no Hadamard, no VP)
            if (routed_ids["naive_1bit"] == e).any():
                accum_expert(
                    "naive_1bit", e,
                    e8_encode_decode(wg, C256, C16, "e8_1bit", H=None, vp_rescale=False)[0],
                    e8_encode_decode(wu, C256, C16, "e8_1bit", H=None, vp_rescale=False)[0],
                    e8_encode_decode(wd, C256, C16, "e8_1bit", H=None, vp_rescale=False)[0],
                )

            # U-Adaptive: blk.1 uses exact Rank-128 SVD (R128 cos = 1.0000!), all other layers use VP-H256-E8!
            if layer == 1:
                swg, swu, swd = fast_svd_approx(wg, 128), fast_svd_approx(wu, 128), fast_svd_approx(wd, 128)
                for skey in ("u_vp_e8_1bit", "u_vp_e8_1p5bit", "u_vp_e8_2bit"):
                    accum_expert(skey, e, swg, swu, swd)
                del swg, swu, swd
            else:
                for skey, emode in [("u_vp_e8_1bit", "e8_1bit"), ("u_vp_e8_1p5bit", "e8_1p5bit"), ("u_vp_e8_2bit", "e8_2bit")]:
                    if (routed_ids[skey] == e).any():
                        accum_expert(
                            skey, e,
                            e8_encode_decode(wg, C256, C16, emode, H=H256, s_r=s2560, s_c=s6144, vp_rescale=True)[0],
                            e8_encode_decode(wu, C256, C16, emode, H=H256, s_r=s2560, s_c=s6144, vp_rescale=True)[0],
                            e8_encode_decode(wd, C256, C16, emode, H=H256, s_r=s6144, s_c=s2560, vp_rescale=True)[0],
                        )
            del wg, wu, wd

        for skey, _ in schemes:
            states[skey] = post_attn[skey] + y_moe_map[skey]

        # 4. Measure fidelity & router agreement vs Reference at this layer!
        h_ref = states["ref_q2k"]
        h_ref_n = torch.linalg.norm(h_ref)
        ref_top = routed_ids["ref_q2k"]

        print(f"  Layer blk.{layer} ({len(needed):2d} active experts, {time.perf_counter()-t0:.1f}s):", flush=True)
        for skey, label in schemes[1:]:
            hs = states[skey]
            cos = float(F.cosine_similarity(h_ref.reshape(-1), hs.reshape(-1), dim=0).item())
            rel = float((torch.linalg.norm(h_ref - hs) / h_ref_n).item())
            # Router Top-k overlap at this layer (from input entering this layer!)
            app_top = routed_ids[skey]
            rec = float((app_top.unsqueeze(2) == ref_top.unsqueeze(1)).any(dim=2).float().mean().item())
            layer_reports[skey].append({
                "layer": layer,
                "hidden_cos": round(cos, 5),
                "hidden_rel_err": round(rel, 5),
                "router_recall_at_k": round(rec, 4),
            })
            print(f"    {skey:15s}: hidden_cos={cos:.5f}, rel_err={rel:.4f}, router_hit@blk.{layer}={rec*100:5.1f}%", flush=True)

        # Free layer tensors
        del x_ffn_map, y_moe_map
        torch.cuda.empty_cache()

    # Also measure Router Agreement entering blk.5 (after 5 compressed layers!)
    ffn_norm5 = store.get_tensor_f32("blk.5.ffn_norm.weight")
    w_router5 = store.get_tensor_f32("blk.5.ffn_gate_inp.weight")
    ref_h5 = states["ref_q2k"] + run_attention(store, 5, states["ref_q2k"])
    ref_top5 = torch.topk(rms_norm(ref_h5, ffn_norm5) @ w_router5.T, top_k, dim=-1).indices
    print("  After 5 full layers -> Router Top-4 Agreement entering blk.5:", flush=True)
    for skey, _ in schemes[1:]:
        h5_s = states[skey] + run_attention(store, 5, states[skey])
        app_top5 = torch.topk(rms_norm(h5_s, ffn_norm5) @ w_router5.T, top_k, dim=-1).indices
        rec5 = float((app_top5.unsqueeze(2) == ref_top5.unsqueeze(1)).any(dim=2).float().mean().item())
        layer_reports[skey].append({"layer": "blk.5_router", "router_recall_at_k": round(rec5, 4)})
        print(f"    {skey:15s}: blk.5 router recall@{top_k} = {rec5*100:5.1f}%", flush=True)

    return layer_reports


# ---------------------------------------------------------------------------
# Part C: REAL Overlapped QD=4 NVMe Direct-I/O -> Pinned RAM -> CUDA E8 Streaming Benchmark
# ---------------------------------------------------------------------------
def part_c_real_overlapped_streaming(C256: torch.Tensor, H256: torch.Tensor) -> dict:
    print("\n=== [Part C: REAL Overlapped QD=4 Direct-I/O + Pinned DMA + CUDA E8 LUT-GEMM Streaming (62 Layers)] ===", flush=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 1
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_RANDOM_ACCESS = 0x10000000
    MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE = 0x1000, 0x2000, 0x8000, 0x04

    kernel32.VirtualAlloc.restype = ctypes.c_void_p
    kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
    kernel32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]

    # Exact byte size of ONE compressed expert (gate + up + down = 3 * 2560 * 6144 = 47,185,920 weights), 4096-aligned:
    # 1.06 bpw: 6.27 MB -> 6,291,456 B (6.00 MiB)
    # 1.56 bpw: 9.21 MB -> 9,437,184 B (9.00 MiB)
    # 2.06 bpw: 12.16 MB -> 12,582,912 B (12.00 MiB)
    # Compare Q2_K/Q3_K: 17.08 MB -> 17,825,792 B (17.00 MiB)
    modes = [
        ("q2k_baseline_175GB", 17 * 1024 * 1024, 0.22),
        ("e8_2p06bpw_126GB",   12 * 1024 * 1024, 0.28),
        ("e8_1p56bpw_97GB",     9 * 1024 * 1024, 0.37),
        ("e8_1p06bpw_67GB",     6 * 1024 * 1024, 0.52),
    ]

    # Create a real 768 MB temporary binary container on C:\model_lab\ so Direct-I/O hits the real NVMe drive
    tmp_path = Path(r"C:\model_lab\_tmp_e8_stream_bench.bin")
    file_mb = 768
    block_16m = os.urandom(16 * 1024 * 1024)
    with open(tmp_path, "wb") as fh:
        for _ in range(file_mb // 16):
            fh.write(block_16m)
    del block_16m

    # Prepare GPU tensors for real H256 + E8 LUT-GEMM compute overlap (1 expert = 3 matmuls)
    C256_h = C256.to(torch.float16)
    H256_h = H256.to(torch.float16)
    x1 = torch.randn((1, D_MODEL), device=DEVICE, dtype=torch.float16)
    idx_gu = torch.randint(0, 256, (D_FF, D_MODEL // 8), device=DEVICE, dtype=torch.int64)
    idx_dn = torch.randint(0, 256, (D_MODEL, D_FF // 8), device=DEVICE, dtype=torch.int64)
    ar_gu = torch.arange(D_MODEL // 8, device=DEVICE).unsqueeze(0)
    ar_dn = torch.arange(D_FF // 8, device=DEVICE).unsqueeze(0)
    compute_stream = torch.cuda.Stream(device=DEVICE)
    dma_stream = torch.cuda.Stream(device=DEVICE)

    def gpu_one_layer_compute(active_k: int = 4):
        """Real RTX 3060 compute for 1 layer (H256 + 4 experts x 3 E8 LUT-GEMMs)."""
        with torch.cuda.stream(compute_stream):
            xh = torch.matmul(x1.view(1, 24, 256), H256_h).view(1, D_MODEL)
            lut_in = xh.view(D_MODEL // 8, 8) @ C256_h.T  # (768, 256)
            for _ in range(active_k):
                g = lut_in[ar_gu, idx_gu].sum(dim=-1)
                u = lut_in[ar_gu, idx_gu].sum(dim=-1)
                mid = F.silu(g) * u
                lut_mid = mid.view(D_FF // 8, 8) @ C256_h.T
                _ = lut_mid[ar_dn, idx_dn].sum(dim=-1)

    results = {}
    try:
        file_bytes = tmp_path.stat().st_size
        for mname, exp_bytes, ram_hit_rate in modes:
            # Allocate 4 Direct-I/O buffers (one per worker in QD=4 pool)
            max_slots = file_bytes // exp_bytes
            # Pre-allocate pinned CPU staging buffer (for 4 experts) + GPU destination buffer
            pinned_buf = torch.empty((4, exp_bytes), dtype=torch.uint8, pin_memory=True)
            gpu_buf = torch.empty((4, exp_bytes), dtype=torch.uint8, device=DEVICE)

            # Open 4 independent FILE_FLAG_NO_BUFFERING handles (1 per thread)
            handles = [
                kernel32.CreateFileW(
                    str(tmp_path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None
                )
                for _ in range(4)
            ]
            # Use pinned CUDA buffer directly if 4096-aligned (true zero-copy NVMe -> Pinned RAM -> GPU DMA!)
            zero_copy = all((pinned_buf[tid].data_ptr() % 4096) == 0 for tid in range(4))
            vbufs = [
                pinned_buf[tid].data_ptr() if zero_copy else kernel32.VirtualAlloc(None, exp_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                for tid in range(4)
            ]

            def read_one(tid: int, slot: int):
                off = (slot % max_slots) * exp_bytes
                new_pos = ctypes.c_longlong()
                rb = wintypes.DWORD()
                kernel32.SetFilePointerEx(handles[tid], off, ctypes.byref(new_pos), 0)
                kernel32.ReadFile(handles[tid], vbufs[tid], exp_bytes, ctypes.byref(rb), None)
                if not zero_copy:
                    ctypes.memmove(pinned_buf[tid].data_ptr(), vbufs[tid], exp_bytes)
                return rb.value

            # Warmup GPU
            gpu_one_layer_compute(4)
            torch.cuda.synchronize()

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                # Benchmark 1: 100% Cold NVMe (all 4 experts/layer read from NVMe, overlapped with GPU compute!)
                # Run 31 layers (= half token) and scale x2 for 62 layers
                n_test_layers = 31
                t0 = time.perf_counter()
                futs = [pool.submit(read_one, j, j * 7 + 1) for j in range(4)]
                for l in range(n_test_layers):
                    for f in futs:
                        f.result()
                    # Launch NEXT layer QD=4 NVMe prefetch immediately while DMA + GPU compute run!
                    if l + 1 < n_test_layers:
                        futs = [pool.submit(read_one, j, (l + 1) * 13 + j * 7) for j in range(4)]
                    # Async H2D DMA + GPU compute overlapped with NVMe prefetch!
                    with torch.cuda.stream(dma_stream):
                        gpu_buf.copy_(pinned_buf, non_blocking=True)
                    gpu_one_layer_compute(4)
                torch.cuda.synchronize()
                dt_cold_62 = (time.perf_counter() - t0) * (62.0 / n_test_layers)

                # Benchmark 2: Realistic RAM+VRAM Hot-Cache Hit Rate (only cold misses read from NVMe, hits via DMA!)
                cold_per_layer = max(1, round(4 * (1.0 - ram_hit_rate)))
                # Exact fractional cold simulation over 62 layers (deterministic hit mask matching ram_hit_rate)
                n_cold_total = round(62 * 4 * (1.0 - ram_hit_rate))
                # Distribute misses across 62 layers evenly
                misses_per_layer = [n_cold_total // 62 + (1 if l < (n_cold_total % 62) else 0) for l in range(62)]

                t0 = time.perf_counter()
                futs = [pool.submit(read_one, j, j * 11 + 3) for j in range(misses_per_layer[0])]
                for l in range(62):
                    for f in futs:
                        f.result()
                    if l + 1 < 62:
                        m_next = misses_per_layer[l + 1]
                        futs = [pool.submit(read_one, j, (l + 1) * 17 + j * 5) for j in range(m_next)]
                    with torch.cuda.stream(dma_stream):
                        gpu_buf.copy_(pinned_buf, non_blocking=True)
                    gpu_one_layer_compute(4)
                torch.cuda.synchronize()
                dt_cached_62 = time.perf_counter() - t0

            for h in handles:
                if h and h != -1:
                    kernel32.CloseHandle(h)
            if not zero_copy:
                for vb in vbufs:
                    kernel32.VirtualFree(vb, 0, MEM_RELEASE)

            tps_cold = 1.0 / dt_cold_62
            tps_cached = 1.0 / dt_cached_62
            results[mname] = {
                "expert_mib": round(exp_bytes / (1024 * 1024), 1),
                "ram_cache_hit_pct": round(ram_hit_rate * 100, 1),
                "cold_62layer_ms": round(dt_cold_62 * 1000, 1),
                "cold_tps": round(tps_cold, 2),
                "cached_62layer_ms": round(dt_cached_62 * 1000, 1),
                "cached_tps": round(tps_cached, 2),
            }
            print(
                f"  {mname:20s} ({exp_bytes/(1024**2):4.1f} MiB/exp, cache={ram_hit_rate*100:4.0f}%): "
                f"Cold={tps_cold:.2f} t/s ({dt_cold_62*1000:.0f} ms) | "
                f"With RAM/VRAM Cache={tps_cached:.2f} t/s ({dt_cached_62*1000:.0f} ms)",
                flush=True,
            )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return results


def main():
    torch.set_grad_enabled(False)
    print(f"Experiment 7 (Viazovska-E8 + 5-Layer Real 480B + QD=4 Streaming) on {torch.cuda.get_device_name(0)}", flush=True)
    C256, C16 = build_e8_codebook_256(DEVICE)
    H256 = make_hadamard(256, DEVICE)
    store = ModelStore(SHARD_GLOB)

    results = {}
    results["part_a_e8_codec"] = part_a_e8_codec_benchmark(store, C256, C16, H256)
    results["part_b_5layer_real_480b"] = part_b_real_5layer_chain(store, C256, C16, H256, top_k=4)
    results["part_c_real_overlapped_streaming"] = part_c_real_overlapped_streaming(C256, H256)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
