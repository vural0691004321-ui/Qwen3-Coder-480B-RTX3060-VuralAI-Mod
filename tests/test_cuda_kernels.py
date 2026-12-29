"""Unit & numerical parity tests for VuralAI embedded NVRTC SM_86 fused CUDA kernels.
Runs without requiring the 67.69 GB 480B model weights!
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.fixture(scope="module")
def kernels():
    from vuralai_cuda_kernels import get_cuda_kernels
    return get_cuda_kernels()


@pytest.fixture(scope="module")
def tables():
    from vuralai_ve8_codec import VE8Tables
    return VE8Tables(torch.device("cuda"))


def test_int8_gemv_parity(kernels):
    dev = torch.device("cuda")
    torch.manual_seed(11)
    rows, cols = 2048, 6144
    w = torch.randint(-127, 127, (rows, cols), dtype=torch.int8, device=dev)
    sc = (torch.rand((rows,), device=dev) * 0.05).to(torch.bfloat16)
    for M in [1, 3, 5]:
        x = torch.randn((M, cols), device=dev, dtype=torch.float32)
        y_ref = (x @ w.float().T) * sc.float().unsqueeze(0)
        y_fus = kernels.int8_gemv(w, sc, x)
        rel = (torch.linalg.norm(y_fus - y_ref) / torch.linalg.norm(y_ref)).item()
        assert rel < 1e-5, f"INT8 GEMV M={M} mismatch: {rel}"


def test_int4_g64_gemv_parity(kernels):
    dev = torch.device("cuda")
    torch.manual_seed(22)
    rows, cols = 2048, 6144
    w_f32 = torch.randn((rows, cols), device=dev, dtype=torch.float32) * 0.03
    wg = w_f32.view(rows, cols // 64, 64)
    sc = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.5
    q = torch.clamp(torch.round(wg / sc + 7.5), 0, 15).to(torch.uint8).view(rows, cols // 2, 2)
    w_u4 = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    sc_f16 = sc.squeeze(-1).to(torch.float16).contiguous()
    w_deq = ((q.view(rows, cols // 64, 64).float() - 7.5) * sc_f16.float().unsqueeze(-1)).view(rows, cols)

    for M in [1, 5, 19]:  # Includes M > 8 sliced path!
        x = torch.randn((M, cols), device=dev, dtype=torch.float32)
        y_ref = x @ w_deq.T
        y_i4 = kernels.int4_g64_gemv(w_u4, sc_f16, x)
        rel = (torch.linalg.norm(y_i4 - y_ref) / torch.linalg.norm(y_ref)).item()
        assert rel < 1e-5, f"INT4-g64 GEMV M={M} mismatch: {rel}"


def test_fused_gqa_decode_t1_parity(kernels):
    dev = torch.device("cuda")
    torch.manual_seed(33)
    n_heads, n_kv, head_dim = 96, 8, 128
    eps = 1e-6
    pos = 47
    kv_k = torch.randn((128, n_kv, head_dim), device=dev, dtype=torch.bfloat16)
    kv_v = torch.randn((128, n_kv, head_dim), device=dev, dtype=torch.bfloat16)
    kv_k_prev = kv_k[:pos].clone()
    kv_v_prev = kv_v[:pos].clone()

    q_in = torch.randn((1, n_heads * head_dim), device=dev, dtype=torch.float32)
    k_in = torch.randn((1, n_kv * head_dim), device=dev, dtype=torch.float32)
    v_in = torch.randn((1, n_kv * head_dim), device=dev, dtype=torch.float32)
    qn_w = torch.rand((head_dim,), device=dev, dtype=torch.float32) + 0.5
    kn_w = torch.rand((head_dim,), device=dev, dtype=torch.float32) + 0.5

    inv_freq = 1.0 / (1e7 ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(128, device=dev, dtype=torch.float32), inv_freq)
    rc, rs = freqs.cos().contiguous(), freqs.sin().contiguous()

    def apply_rope(x, c, s):
        return torch.cat([x[..., :64] * c - x[..., 64:] * s, x[..., 64:] * c + x[..., :64] * s], dim=-1)

    q_r = apply_rope(F.rms_norm(q_in.view(1, n_heads, head_dim), (head_dim,), qn_w, eps), rc[pos].view(1, 1, 64), rs[pos].view(1, 1, 64))
    k_r = apply_rope(F.rms_norm(k_in.view(1, n_kv, head_dim), (head_dim,), kn_w, eps), rc[pos].view(1, 1, 64), rs[pos].view(1, 1, 64))
    ka = torch.cat([kv_k_prev, k_r.to(torch.bfloat16)], dim=0)
    va = torch.cat([kv_v_prev, v_in.view(1, n_kv, head_dim).to(torch.bfloat16)], dim=0)
    out_ref = F.scaled_dot_product_attention(
        q_r.to(torch.bfloat16).transpose(0, 1).unsqueeze(0),
        ka.repeat_interleave(12, dim=1).transpose(0, 1).unsqueeze(0),
        va.repeat_interleave(12, dim=1).transpose(0, 1).unsqueeze(0),
        is_causal=False,
    ).squeeze(0).transpose(0, 1).reshape(1, n_heads * head_dim).float()

    out_fus = torch.empty((1, n_heads * head_dim), device=dev, dtype=torch.float32)
    kernels.fused_gqa_decode_t1(q_in, k_in, v_in, qn_w, kn_w, rc[pos], rs[pos], kv_k, kv_v, out_fus, pos, n_heads, n_kv, eps)

    assert torch.equal(kv_k[pos], ka[pos]), "Static KV write mismatch!"
    rel_out = (torch.linalg.norm(out_fus - out_ref) / torch.linalg.norm(out_ref)).item()
    assert rel_out < 5e-3, f"Fused GQA decode mismatch vs BF16 SDPA: {rel_out}"


def test_fused_router_dual_t1_parity(kernels):
    dev = torch.device("cuda")
    torch.manual_seed(44)
    h = torch.randn((1, 6144), device=dev)
    wnL = torch.rand((6144,), device=dev) + 0.5
    wnN = torch.rand((6144,), device=dev) + 0.5
    wrL = torch.randn((160, 6144), device=dev) * 0.02
    wrN = torch.randn((160, 6144), device=dev) * 0.02
    xL, xN = torch.empty_like(h), torch.empty_like(h)
    lgL, lgN = torch.empty((160,), device=dev), torch.empty((160,), device=dev)
    tw, ids = torch.empty((4,), device=dev), torch.empty((12,), dtype=torch.int32, device=dev)

    kernels.fused_router_dual_t1(h, wnL, wrL, wnN, wrN, xL, xN, lgL, lgN, tw, ids, 1e-6)

    xL_ref = F.rms_norm(h, (6144,), wnL, 1e-6)
    probs = F.softmax(xL_ref @ wrL.T, dim=-1)
    tw_ref, ti_ref = torch.topk(probs, 4, dim=-1)
    tw_ref = tw_ref / tw_ref.sum(dim=-1, keepdim=True)
    xN_ref = F.rms_norm(h, (6144,), wnN, 1e-6)
    ni_ref = torch.topk(xN_ref @ wrN.T, 8, dim=-1).indices

    assert (xL - xL_ref).abs().max().item() < 1e-5
    assert (tw - tw_ref[0]).abs().max().item() < 1e-5
    assert ids[:4].tolist() == ti_ref[0].tolist()
    assert ids[4:].tolist() == ni_ref[0].tolist()


def test_batch4_e8_decode_parity(kernels, tables):
    from vuralai_ve8_codec import (
        D_MODEL, E8_EXPERT_SLOT_BYTES,
        input_to_hadamard_lut, parse_e8_slot_gpu,
        run_e8_expert_lut_swiglu, run_e8_fused_decode4_inplace,
    )

    dev = torch.device("cuda")
    torch.manual_seed(55)
    slots = []
    for _ in range(4):
        slot = torch.randint(0, 256, (E8_EXPERT_SLOT_BYTES,), dtype=torch.uint8, device=dev)
        (_, gl, gv), (_, ul, uv), (_, dl, dv) = parse_e8_slot_gpu(slot)
        gl.fill_(0.02); ul.fill_(0.02); dl.fill_(0.02)
        gv.fill_(1.0); uv.fill_(1.0); dv.fill_(1.0)
        slots.append(slot)

    x = torch.randn((1, D_MODEL), device=dev, dtype=torch.float32)
    wts = torch.tensor([0.45, 0.25, 0.20, 0.10], device=dev, dtype=torch.float32)
    h = torch.zeros_like(x)
    run_e8_fused_decode4_inplace(x, slots, wts, h, tables, kernels)

    lut = input_to_hadamard_lut(x, tables)
    ref = sum(wts[i] * run_e8_expert_lut_swiglu(lut, slots[i], tables) for i in range(4))
    rel = (torch.linalg.norm(h - ref) / torch.linalg.norm(ref)).item()
    assert rel < 1e-5, f"BATCH-4 E8 decode mismatch: {rel}"
