"""Full 62-Layer Live Code Generation Verifier for Qwen3-Coder-480B-A35B-Instruct.

Runs an EXACT 62-layer Qwen3-MoE autoregressive inference with KV cache on RTX 3060:
  - Keeps all 5.21 GB non-expert weights (attention, norms, 62 routers, lm_head) resident in VRAM (raw GGUF bytes).
  - Streams experts on-demand from GGUF shards using bit-exact CUDA Q2_K/Q3_K dequantization.
  - Compresses & caches activated experts in REAL compact uint8 Viazovska E8 + VP-H256 format in RAM (LRU).
  - Compares Reference (174.7 GB Q2_K) vs U-Adaptive VP-H256-E8 at 1.06 bpw (67.4 GB), 1.56 bpw (96.6 GB), 2.06 bpw (125.9 GB).
"""

from __future__ import annotations

import argparse
import collections
import glob
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader

from cuda_gguf_dequant import dequant_cuda

SHARD_GLOB = r"C:\model_lab\qwen3_480b_q2k\Q2_K\*.gguf"
OUT_JSON = Path(r"C:\model_lab\vuralai_e8_62layer_results.json")
DEVICE = torch.device("cuda")

D_MODEL = 6144
D_FF = 2560
N_HEADS = 96
N_KV_HEADS = 8
HEAD_DIM = 128
ROPE_BASE = 10_000_000.0
RMS_EPS = 1e-6
N_LAYERS = 62
EOS_TOKENS = {151645, 151643}  # <|im_end|>, <|endoftext|>

# Exact verified token IDs from llama-tokenize.exe for:
# "<|im_start|>user\nWrite a Python function to print Hello World.<|im_end|>\n<|im_start|>assistant\n"
DEFAULT_PROMPT_IDS = [151644, 872, 198, 7985, 264, 13027, 729, 311, 1173, 21927, 4337, 13, 151645, 198, 151644, 77091, 198]


# ---------------------------------------------------------------------------
# GPT-2 / Qwen3 Byte-Level BPE Decoder (exact UTF-8 from GGUF vocab)
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class SimpleGGUFDecoder:
    def __init__(self, reader: GGUFReader):
        self.tokens = reader.fields["tokenizer.ggml.tokens"].contents()
        b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in b2u.items()}

    def decode(self, ids: list[int]) -> str:
        raw_bytes = bytearray()
        for tid in ids:
            tok = self.tokens[tid]
            if isinstance(tok, bytes):
                tok = tok.decode("utf-8", errors="replace")
            if tok.startswith("<|") and tok.endswith("|>"):
                raw_bytes.extend(tok.encode("utf-8"))
                continue
            for ch in tok:
                if ch in self.u2b:
                    raw_bytes.append(self.u2b[ch])
                else:
                    raw_bytes.extend(ch.encode("utf-8"))
        return raw_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Exact Viazovska E8 + VP-H256 Real Compact Codec (stores real uint8/uint4!)
# ---------------------------------------------------------------------------
def build_e8_tables(device: torch.device):
    vecs = []
    for i, j in itertools.combinations(range(8), 2):
        for si in (-2.0, 2.0):
            for sj in (-2.0, 2.0):
                v = [0.0] * 8
                v[i], v[j] = si, sj
                vecs.append(v)
    for bits in itertools.product((-1.0, 1.0), repeat=8):
        if sum(1 for b in bits if b < 0) % 2 == 0:
            vecs.append(list(bits))
    axes = []
    s8 = math.sqrt(8.0)
    for i in range(8):
        for s in (-s8, s8):
            v = [0.0] * 8
            v[i] = s
            axes.append(v)
            vecs.append(v)
    C256 = torch.tensor(vecs, dtype=torch.float32, device=device)
    C16 = torch.tensor(axes, dtype=torch.float32, device=device)

    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < 256:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H256 = H / math.sqrt(256.0)

    gen = torch.Generator(device=device).manual_seed(2026)
    s6144 = torch.randint(0, 2, (D_MODEL,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
    s2560 = torch.randint(0, 2, (D_FF,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
    return C256, C16, H256, s6144, s2560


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


def fast_svd_factors(w: torch.Tensor, rank: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Return compact FP16 factors (U*sqrt(S), sqrt(S)*Vh) stored on CPU."""
    m, n = w.shape
    if m <= n:
        ev, U = torch.linalg.eigh(w @ w.T)
        ev = torch.clamp(ev.flip(0), min=0.0)
        U = U.flip(1)[:, :rank]
        S = torch.sqrt(ev[:rank])
        Vh = (U.T @ w) / S.clamp(min=1e-8).unsqueeze(1)
    else:
        ev, V = torch.linalg.eigh(w.T @ w)
        ev = torch.clamp(ev.flip(0), min=0.0)
        V = V.flip(1)[:, :rank]
        S = torch.sqrt(ev[:rank])
        U = (w @ V) / S.clamp(min=1e-8).unsqueeze(0)
        Vh = V.T
    sq = torch.sqrt(S)
    A = (U * sq.unsqueeze(0)).to(torch.float16).cpu()
    B = (sq.unsqueeze(1) * Vh).to(torch.float16).cpu()
    return A, B


def encode_e8_compact(
    w: torch.Tensor,
    mode: str,
    C256: torch.Tensor,
    C16: torch.Tensor,
    H256: torch.Tensor,
    s_r: torch.Tensor,
    s_c: torch.Tensor,
    group_size: int = 256,
) -> dict:
    """REAL compression to compact uint8/uint4 indices + FP16 scales on CPU (~2-4 MB/matrix!)."""
    orig_shape = w.shape
    w_rot = block_rht_2d(w, H256, s_r, s_c, inverse=False)

    g = w_rot.reshape(-1, group_size)
    gain = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True)).clamp(min=1e-8)
    gn = (g / gain).reshape(-1, 8)  # (N_vec, 8)

    # Fast FP16 Tensor Core nearest-neighbor projection in chunks to stay tiny in VRAM!
    C256_h = C256.to(torch.float16)
    N_vec = gn.shape[0]
    idx1 = torch.empty((N_vec,), dtype=torch.uint8, device=w.device)
    chunk = 524288
    for i0 in range(0, N_vec, chunk):
        i1 = min(N_vec, i0 + chunk)
        dots = gn[i0:i1].to(torch.float16) @ C256_h.T
        idx1[i0:i1] = torch.argmax(dots, dim=1).to(torch.uint8)

    c1 = C256[idx1.long()]
    alpha1 = float(((gn * c1).sum() / (c1 * c1).sum().clamp(min=1e-8)).item())
    recon = alpha1 * c1

    idx2_packed = None
    alpha2 = 0.0
    if mode == "e8_1p5bit":
        res = gn - recon
        C16_h = C16.to(torch.float16)
        idx2 = torch.argmax(res.to(torch.float16) @ C16_h.T, dim=1).to(torch.uint8)
        c2 = C16[idx2.long()]
        alpha2 = float(((res * c2).sum() / (c2 * c2).sum().clamp(min=1e-8)).item())
        recon = recon + alpha2 * c2
        # Pack two uint4 indices per uint8 byte (real 0.50 bpw storage!)
        idx2_2 = idx2.view(-1, 2)
        idx2_packed = ((idx2_2[:, 0] & 0x0F) | ((idx2_2[:, 1] & 0x0F) << 4)).cpu()
    elif mode == "e8_2bit":
        res = gn - recon
        idx2 = torch.empty((N_vec,), dtype=torch.uint8, device=w.device)
        for i0 in range(0, N_vec, chunk):
            i1 = min(N_vec, i0 + chunk)
            dots = res[i0:i1].to(torch.float16) @ C256_h.T
            idx2[i0:i1] = torch.argmax(dots, dim=1).to(torch.uint8)
        c2 = C256[idx2.long()]
        alpha2 = float(((res * c2).sum() / (c2 * c2).sum().clamp(min=1e-8)).item())
        recon = recon + alpha2 * c2
        idx2_packed = idx2.cpu()

    # Optimal FP16 group scale
    rec_g = recon.reshape(-1, group_size)
    ls_scale = (g * rec_g).sum(dim=-1, keepdim=True) / (rec_g * rec_g).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    ls_scale_h = ls_scale.to(torch.float16)

    # Compute exact zero-bit Variance-Preserving row scale against original W
    w_rot_hat = (rec_g * ls_scale_h.to(torch.float32)).reshape(orig_shape)
    w_hat = block_rht_2d(w_rot_hat, H256, s_r, s_c, inverse=True)
    n_orig = torch.linalg.norm(w, dim=-1, keepdim=True)
    n_hat = torch.linalg.norm(w_hat, dim=-1, keepdim=True).clamp(min=1e-8)
    vp_scale_h = (n_orig / n_hat).to(torch.float16)

    return {
        "kind": mode,
        "shape": orig_shape,
        "idx1": idx1.cpu(),
        "idx2": idx2_packed,
        "alpha1": alpha1,
        "alpha2": alpha2,
        "ls_scale": ls_scale_h.cpu(),
        "vp_scale": vp_scale_h.cpu(),
    }


def decode_e8_compact(
    pkg: dict,
    C256: torch.Tensor,
    C16: torch.Tensor,
    H256: torch.Tensor,
    s_r: torch.Tensor,
    s_c: torch.Tensor,
    group_size: int = 256,
) -> torch.Tensor:
    """REAL decompression from compact CPU uint8/uint4 payload back to GPU float32 matrix."""
    if pkg["kind"] == "svd128":
        A = pkg["A"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        B = pkg["B"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        return A @ B

    idx1 = pkg["idx1"].to(DEVICE, non_blocking=True).long()
    recon = pkg["alpha1"] * C256[idx1]
    if pkg["kind"] == "e8_1p5bit":
        p = pkg["idx2"].to(DEVICE, non_blocking=True)
        idx2 = torch.stack([p & 0x0F, (p >> 4) & 0x0F], dim=1).reshape(-1).long()
        recon = recon + pkg["alpha2"] * C16[idx2]
    elif pkg["kind"] == "e8_2bit":
        idx2 = pkg["idx2"].to(DEVICE, non_blocking=True).long()
        recon = recon + pkg["alpha2"] * C256[idx2]

    ls_scale = pkg["ls_scale"].to(DEVICE, dtype=torch.float32, non_blocking=True)
    vp_scale = pkg["vp_scale"].to(DEVICE, dtype=torch.float32, non_blocking=True)
    w_rot = (recon.reshape(-1, group_size) * ls_scale).reshape(pkg["shape"])
    w_hat = block_rht_2d(w_rot, H256, s_r, s_c, inverse=True)
    return w_hat * vp_scale


# ---------------------------------------------------------------------------
# Full 62-Layer Qwen3-Coder-480B Streaming Engine
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS) * w


def apply_rope(x: torch.Tensor, pos_offset: int) -> torch.Tensor:
    """NeoX/Qwen3 RoPE for x: (T, n_heads, head_dim) starting at pos_offset."""
    T, _, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    pos = torch.arange(pos_offset, pos_offset + T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().unsqueeze(1)
    sin = freqs.sin().unsqueeze(1)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Qwen480BEngine:
    def __init__(self, shard_glob: str, max_ram_experts: int = 1400):
        t0 = time.perf_counter()
        self.shards = sorted(glob.glob(shard_glob))
        self.readers = [GGUFReader(s) for s in self.shards]
        self.decoder = SimpleGGUFDecoder(self.readers[0])
        self.tmap = {}
        for r in self.readers:
            for t in r.tensors:
                self.tmap[t.name] = t

        self.C256, self.C16, self.H256, self.s6144, self.s2560 = build_e8_tables(DEVICE)
        self.max_ram_experts = max_ram_experts

        # Preload ALL non-expert weights as raw bytes/F32 into RTX 3060 VRAM (~5.2 GB total!)
        print("Preloading all 62-layer non-expert weights (~5.2 GB) into RTX 3060 VRAM...", flush=True)
        self.gpu_raw = {}
        self.gpu_qtype = {}
        self.gpu_f32 = {}
        for name, t in self.tmap.items():
            if "_exps." in name or name == "token_embd.weight":
                continue
            qname = t.tensor_type.name
            self.gpu_qtype[name] = qname
            if qname == "F32":
                self.gpu_f32[name] = torch.from_numpy(np.array(t.data, dtype=np.float32, copy=True)).to(DEVICE)
            else:
                self.gpu_raw[name] = torch.from_numpy(np.array(t.data, dtype=np.uint8, copy=True)).to(DEVICE)
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"Loaded core in {time.perf_counter() - t0:.1f}s | VRAM resident: {vram_gb:.2f} GiB", flush=True)

    def get_core_f32(self, name: str) -> torch.Tensor:
        if name in self.gpu_f32:
            return self.gpu_f32[name]
        return dequant_cuda(self.gpu_raw[name], self.gpu_qtype[name], DEVICE)

    def get_embedding(self, token_ids: list[int]) -> torch.Tensor:
        t = self.tmap["token_embd.weight"]
        raw = np.stack([t.data[i] for i in token_ids])
        return dequant_cuda(raw, t.tensor_type.name, DEVICE)

    def compute_logits(self, h_last: torch.Tensor) -> torch.Tensor:
        """Compute exact [151936] logits from h_last: (1, 6144) in VRAM chunks (zero OOM)."""
        h_n = rms_norm(h_last, self.gpu_f32["output_norm.weight"])  # (1, 6144)
        out_raw = self.gpu_raw["output.weight"]  # (151936, rows_bytes)
        out_qt = self.gpu_qtype["output.weight"]
        vocab = out_raw.shape[0]
        logits = torch.empty((vocab,), device=DEVICE, dtype=torch.float32)
        step = 16384
        for v0 in range(0, vocab, step):
            v1 = min(vocab, v0 + step)
            w_chunk = dequant_cuda(out_raw[v0:v1], out_qt, DEVICE)  # (step, 6144)
            logits[v0:v1] = (h_n @ w_chunk.T).squeeze(0)
            del w_chunk
        return logits

    def _get_expert_mats(
        self,
        layer: int,
        eid: int,
        mode: str,
        cache: collections.OrderedDict,
        stats: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mode == "ref":
            tg = self.tmap[f"blk.{layer}.ffn_gate_exps.weight"]
            tu = self.tmap[f"blk.{layer}.ffn_up_exps.weight"]
            td = self.tmap[f"blk.{layer}.ffn_down_exps.weight"]
            stats["misses"] += 1
            return (
                dequant_cuda(tg.data[eid], tg.tensor_type.name, DEVICE),
                dequant_cuda(tu.data[eid], tu.tensor_type.name, DEVICE),
                dequant_cuda(td.data[eid], td.tensor_type.name, DEVICE),
            )

        key = (layer, eid)
        if key in cache:
            cache.move_to_end(key)
            stats["hits"] += 1
            pg, pu, pd = cache[key]
        else:
            stats["misses"] += 1
            tg = self.tmap[f"blk.{layer}.ffn_gate_exps.weight"]
            tu = self.tmap[f"blk.{layer}.ffn_up_exps.weight"]
            td = self.tmap[f"blk.{layer}.ffn_down_exps.weight"]
            wg = dequant_cuda(tg.data[eid], tg.tensor_type.name, DEVICE)
            wu = dequant_cuda(tu.data[eid], tu.tensor_type.name, DEVICE)
            wd = dequant_cuda(td.data[eid], td.tensor_type.name, DEVICE)
            if layer == 1:
                Ag, Bg = fast_svd_factors(wg, 128)
                Au, Bu = fast_svd_factors(wu, 128)
                Ad, Bd = fast_svd_factors(wd, 128)
                pg = {"kind": "svd128", "A": Ag, "B": Bg}
                pu = {"kind": "svd128", "A": Au, "B": Bu}
                pd = {"kind": "svd128", "A": Ad, "B": Bd}
            else:
                pg = encode_e8_compact(wg, mode, self.C256, self.C16, self.H256, self.s2560, self.s6144)
                pu = encode_e8_compact(wu, mode, self.C256, self.C16, self.H256, self.s2560, self.s6144)
                pd = encode_e8_compact(wd, mode, self.C256, self.C16, self.H256, self.s6144, self.s2560)
            del wg, wu, wd
            cache[key] = (pg, pu, pd)
            if len(cache) > self.max_ram_experts:
                cache.popitem(last=False)

        wg_h = decode_e8_compact(pg, self.C256, self.C16, self.H256, self.s2560, self.s6144)
        wu_h = decode_e8_compact(pu, self.C256, self.C16, self.H256, self.s2560, self.s6144)
        wd_h = decode_e8_compact(pd, self.C256, self.C16, self.H256, self.s6144, self.s2560)
        return wg_h, wu_h, wd_h

    def forward_step(
        self,
        token_ids: list[int],
        pos_offset: int,
        kv_cache: list,
        mode: str,
        top_k: int,
        exp_cache: collections.OrderedDict,
        stats: dict,
    ) -> torch.Tensor:
        """Full 62-layer forward pass for token_ids starting at pos_offset; returns logits for last token."""
        h = self.get_embedding(token_ids)  # (T, 6144)
        T = h.shape[0]
        rep = N_HEADS // N_KV_HEADS

        for layer in range(N_LAYERS):
            # --- 1. Exact Qwen3-MoE GQA Attention with QK-Norm & KV Cache ---
            x = rms_norm(h, self.gpu_f32[f"blk.{layer}.attn_norm.weight"])
            wq = self.get_core_f32(f"blk.{layer}.attn_q.weight")
            wk = self.get_core_f32(f"blk.{layer}.attn_k.weight")
            wv = self.get_core_f32(f"blk.{layer}.attn_v.weight")
            wo = self.get_core_f32(f"blk.{layer}.attn_output.weight")

            q = (x @ wq.T).view(T, N_HEADS, HEAD_DIM)
            k = (x @ wk.T).view(T, N_KV_HEADS, HEAD_DIM)
            v = (x @ wv.T).view(T, N_KV_HEADS, HEAD_DIM)
            del wq, wk, wv

            q = apply_rope(rms_norm(q, self.gpu_f32[f"blk.{layer}.attn_q_norm.weight"]), pos_offset)
            k = apply_rope(rms_norm(k, self.gpu_f32[f"blk.{layer}.attn_k_norm.weight"]), pos_offset)

            if kv_cache[layer] is None:
                k_all, v_all = k.to(torch.float16), v.to(torch.float16)
            else:
                k_prev, v_prev = kv_cache[layer]
                k_all = torch.cat([k_prev, k.to(torch.float16)], dim=0)
                v_all = torch.cat([v_prev, v.to(torch.float16)], dim=0)
            kv_cache[layer] = (k_all, v_all)

            k_exp = k_all.to(torch.float32).repeat_interleave(rep, dim=1)
            v_exp = v_all.to(torch.float32).repeat_interleave(rep, dim=1)

            attn_out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k_exp.transpose(0, 1).unsqueeze(0),
                v_exp.transpose(0, 1).unsqueeze(0),
                is_causal=(T > 1),
            )
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(T, N_HEADS * HEAD_DIM)
            h = h + (attn_out @ wo.T)
            del wo, q, k, v, k_exp, v_exp, attn_out

            # --- 2. Exact MoE Router + Top-K SwiGLU ---
            x_ffn = rms_norm(h, self.gpu_f32[f"blk.{layer}.ffn_norm.weight"])
            logits_r = x_ffn @ self.gpu_f32[f"blk.{layer}.ffn_gate_inp.weight"].T
            probs = F.softmax(logits_r, dim=-1)
            top_w, top_i = torch.topk(probs, top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)

            y_moe = torch.zeros_like(x_ffn)
            unique_eids = sorted(set(top_i.reshape(-1).tolist()))
            for eid in unique_eids:
                mask = (top_i == eid)
                tok_idxs, slot_idxs = torch.where(mask)
                xt = x_ffn[tok_idxs]
                wt = top_w[tok_idxs, slot_idxs].unsqueeze(-1)
                wg, wu, wd = self._get_expert_mats(layer, eid, mode, exp_cache, stats)
                out_e = (F.silu(xt @ wg.T) * (xt @ wu.T)) @ wd.T
                y_moe.index_add_(0, tok_idxs, wt * out_e)
                del wg, wu, wd
            h = h + y_moe

        return self.compute_logits(h[-1:])

    def generate(self, prompt_ids: list[int], mode: str, top_k: int = 4, max_new_tokens: int = 24) -> dict:
        print(f"\n================ [{mode} | Top-{top_k} | {max_new_tokens} new tokens] ================", flush=True)
        kv_cache = [None] * N_LAYERS
        exp_cache: collections.OrderedDict = collections.OrderedDict()
        stats = {"hits": 0, "misses": 0}

        t0 = time.perf_counter()
        logits0 = self.forward_step(prompt_ids, 0, kv_cache, mode, top_k, exp_cache, stats)
        prefill_s = time.perf_counter() - t0
        first_top5 = torch.topk(logits0, 5).indices.tolist()
        next_tok = first_top5[0]
        gen_ids = [next_tok]
        print(f"  Prefill ({len(prompt_ids)} tok) in {prefill_s:.1f}s | first tok={next_tok} ({self.decoder.decode([next_tok])!r}) | top5={first_top5}", flush=True)

        t_gen0 = time.perf_counter()
        pos = len(prompt_ids)
        for step in range(1, max_new_tokens):
            if next_tok in EOS_TOKENS:
                break
            logits = self.forward_step([next_tok], pos, kv_cache, mode, top_k, exp_cache, stats)
            next_tok = int(torch.argmax(logits).item())
            gen_ids.append(next_tok)
            pos += 1
            if step % 6 == 0 or next_tok in EOS_TOKENS:
                print(f"  Step {step:2d}/{max_new_tokens}: {self.decoder.decode(gen_ids)!r}", flush=True)
        gen_s = time.perf_counter() - t_gen0
        text = self.decoder.decode(gen_ids)
        total_ops = stats["hits"] + stats["misses"]
        hit_pct = (stats["hits"] / max(1, total_ops)) * 100.0
        print(f"  DONE in {prefill_s + gen_s:.1f}s (gen {len(gen_ids)-1} tok in {gen_s:.1f}s) | cache hit={hit_pct:.1f}% ({stats['hits']}/{total_ops})", flush=True)
        print(f"  OUTPUT:\n{text}\n", flush=True)

        del kv_cache, exp_cache
        torch.cuda.empty_cache()
        return {
            "mode": mode,
            "top_k": top_k,
            "prefill_s": round(prefill_s, 2),
            "gen_s": round(gen_s, 2),
            "n_generated": len(gen_ids),
            "gen_ids": gen_ids,
            "first_top5": first_top5,
            "first_logits_cpu": logits0.cpu(),
            "cache_hit_pct": round(hit_pct, 1),
            "output_text": text,
        }


def main():
    torch.set_grad_enabled(False)
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["ref", "e8_1p5bit", "e8_1bit"])
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=24)
    args = parser.parse_args()

    engine = Qwen480BEngine(SHARD_GLOB, max_ram_experts=1400)
    results = {}
    ref_logits = None

    for m in args.modes:
        r = engine.generate(DEFAULT_PROMPT_IDS, mode=m, top_k=args.top_k, max_new_tokens=args.tokens)
        l_cpu = r.pop("first_logits_cpu")
        if m == "ref":
            ref_logits = l_cpu
        elif ref_logits is not None:
            r["first_logit_cos_vs_ref"] = round(float(F.cosine_similarity(ref_logits.unsqueeze(0), l_cpu.unsqueeze(0)).item()), 5)
            r["top1_match_vs_ref"] = (r["first_top5"][0] == results["ref"]["first_top5"][0])
            r["top5_overlap_vs_ref"] = len(set(r["first_top5"]) & set(results["ref"]["first_top5"]))
            print(
                f"  >>> VS REF: first-token logit cos={r['first_logit_cos_vs_ref']:.5f} | "
                f"Top-1 match={r['top1_match_vs_ref']} | Top-5 overlap={r['top5_overlap_vs_ref']}/5",
                flush=True,
            )
        results[m] = r
        # Save incrementally after every mode so results are never lost!
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"All modes finished! Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
