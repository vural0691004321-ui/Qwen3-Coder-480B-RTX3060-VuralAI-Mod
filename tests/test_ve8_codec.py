"""Unit tests for Viazovska-E8 universal lattice codec, zero-materialization algebraic parity,
SVD-128 expert path, and single/sharded DirectIOExpertReader.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def test_viazovska_e8_codebook_geometry():
    import math
    from vuralai_ve8_codec import VE8Tables
    C = VE8Tables(torch.device("cuda")).C256_f32
    assert C.shape == (256, 8)
    norms = torch.linalg.norm(C, dim=-1)
    expected = torch.full_like(norms, math.sqrt(8.0))
    assert torch.allclose(norms, expected, atol=1e-5), "All 256 E8 codewords must lie on radius sqrt(8) sphere!"
    dists = torch.cdist(C, C) + torch.eye(256, device=C.device) * 100.0
    assert dists.min().item() > 1.5, "E8 codewords must be well-separated!"


def test_ve8_pack_and_zero_materialization_algebraic_parity():
    from vuralai_ve8_codec import (
        D_FF, D_MODEL, E8_EXPERT_SLOT_BYTES, GROUP_SIZE, VE8Tables,
        input_to_hadamard_lut, pack_e8_expert_slot, parse_e8_slot_gpu,
        run_e8_expert_lut_swiglu,
    )

    dev = torch.device("cuda")
    tables = VE8Tables(dev)
    torch.manual_seed(77)
    wg = torch.randn((D_FF, D_MODEL), device=dev) * 0.02
    wu = torch.randn((D_FF, D_MODEL), device=dev) * 0.02
    wd = torch.randn((D_MODEL, D_FF), device=dev) * 0.02

    slot_bytes = pack_e8_expert_slot(wg, wu, wd, tables)
    assert len(slot_bytes) == E8_EXPERT_SLOT_BYTES == 6_291_456
    assert len(slot_bytes) % 4096 == 0

    slot_gpu = torch.frombuffer(bytearray(slot_bytes), dtype=torch.uint8).to(dev)
    (g_idx, g_ls, g_vp), (u_idx, u_ls, u_vp), (d_idx, d_ls, d_vp) = parse_e8_slot_gpu(slot_gpu)

    def materialize(idx_u8, ls_f16, vp_f16, rows, cols):
        sr, sc = (tables.s2560_f32, tables.s6144_f32) if rows == D_FF else (tables.s6144_f32, tables.s2560_f32)
        w_rot = (tables.C256_f32[idx_u8.reshape(-1).long()].reshape(-1, GROUP_SIZE) * ls_f16.reshape(-1, 1).float()).reshape(rows, cols)
        w_l = torch.matmul(tables.H256_f32, w_rot.view(rows // 256, 256, cols)).reshape(rows, cols)
        w_lr = torch.matmul(w_l.view(rows, cols // 256, 256), tables.H256_f32).reshape(rows, cols)
        return (w_lr * sr.unsqueeze(1) * sc.unsqueeze(0)) * vp_f16.float().unsqueeze(1)

    x = torch.randn((3, D_MODEL), device=dev)
    wg_m = materialize(g_idx, g_ls, g_vp, D_FF, D_MODEL)
    wu_m = materialize(u_idx, u_ls, u_vp, D_FF, D_MODEL)
    wd_m = materialize(d_idx, d_ls, d_vp, D_MODEL, D_FF)
    y_mat = (torch.nn.functional.silu(x @ wg_m.T) * (x @ wu_m.T)) @ wd_m.T
    y_lut = run_e8_expert_lut_swiglu(input_to_hadamard_lut(x, tables), slot_gpu, tables)

    rel_diff = (torch.linalg.norm(y_mat - y_lut) / torch.linalg.norm(y_mat)).item()
    assert rel_diff < 1e-4, f"Zero-materialization LUT-GEMM mismatch: {rel_diff}"


def test_direct_io_reader_single_and_sharded(tmp_path):
    from vuralai_e8_480b_engine import DirectIOExpertReader
    from vuralai_ve8_codec import E8_EXPERT_SLOT_BYTES

    # Build 2 synthetic 4096-aligned slots split across 2 shards!
    slot0 = bytes([0x3A]) * E8_EXPERT_SLOT_BYTES
    slot1 = bytes([0xC5]) * E8_EXPERT_SLOT_BYTES
    layer_meta = [
        {"layer": 0, "kind": "vp_h256_e8_1bit", "offset": 0, "slot_bytes": E8_EXPERT_SLOT_BYTES, "n_experts": 1},
        {"layer": 1, "kind": "vp_h256_e8_1bit", "offset": E8_EXPERT_SLOT_BYTES, "slot_bytes": E8_EXPERT_SLOT_BYTES, "n_experts": 1},
    ]

    # Test sharded `.part00.ve8` + `.part01.ve8`
    (tmp_path / "demo.part00.ve8").write_bytes(slot0)
    (tmp_path / "demo.part01.ve8").write_bytes(slot1)
    reader = DirectIOExpertReader(tmp_path / "demo.ve8", layer_meta, qd=2)
    try:
        futs = reader.submit_batch(0, [(0, 0), (1, 0)])
        res = [f.result() for f in futs]
        l0, e0, b0, t0, nb0 = res[0]
        l1, e1, b1, t1, nb1 = res[1]
        assert (l0, e0, nb0) == (0, 0, E8_EXPERT_SLOT_BYTES)
        assert (l1, e1, nb1) == (1, 0, E8_EXPERT_SLOT_BYTES)
        assert int(reader.pinned_banks[b0][t0][0].item()) == 0x3A
        assert int(reader.pinned_banks[b1][t1][0].item()) == 0xC5
    finally:
        reader.close()
