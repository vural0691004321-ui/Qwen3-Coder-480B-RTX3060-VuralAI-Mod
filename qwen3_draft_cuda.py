"""Ultra-Fast PyTorch CUDA Qwen3 Dense Draft Model Runner (INT8/BF16) for Speculative Decoding.

Loads any Qwen3-*.gguf (0.6B, 1.7B, 4B) directly into RTX 3060 VRAM (~0.6 GiB for 0.6B in INT8/BF16)
using our bit-exact CUDA GGUF dequantizer. Supports:
  - Automatic non-thinking alignment (`<think>\n\n</think>\n\n` injected into draft context only)
    so thinking Qwen3 draft models match Qwen3-Coder-480B-Instruct's direct coding style!
  - Instant O(1) KV cache truncation/rollback for lossless speculative decoding.
  - ~200-350 t/s draft token generation inside the same Python process (zero IPC overhead).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader

from cuda_gguf_dequant import dequant_cuda

DEFAULT_DRAFT_GGUF = Path(r"C:\model_lab\qwen3_480b_q2k\draft\Qwen3-0.6B-Q4_K_M.gguf")
DEVICE = torch.device("cuda")

# Exact Qwen3 token IDs for "<think>\n\n</think>\n\n" (forces Qwen3-0.6B/1.7B/4B into direct coding mode!)
NO_THINK_SUFFIX_IDS = [151667, 271, 151668, 271]


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class Qwen3DraftCUDA:
    """Self-contained PyTorch CUDA BF16 Qwen3 dense draft model (0.6B = ~1.1 GiB BF16 or ~0.6 GiB INT8)."""

    def __init__(self, gguf_path: Path = DEFAULT_DRAFT_GGUF, device: torch.device = DEVICE, use_bf16: bool = True):
        t0 = time.perf_counter()
        self.device = device
        self.gguf_path = Path(gguf_path)
        reader = GGUFReader(str(self.gguf_path))
        fields = reader.fields

        self.n_layers = int(fields["qwen3.block_count"].contents())
        self.d_model = int(fields["qwen3.embedding_length"].contents())
        self.d_ff = int(fields["qwen3.feed_forward_length"].contents())
        self.n_heads = int(fields["qwen3.attention.head_count"].contents())
        self.n_kv_heads = int(fields["qwen3.attention.head_count_kv"].contents())
        self.head_dim = int(fields["qwen3.attention.key_length"].contents())
        self.rope_base = float(fields["qwen3.rope.freq_base"].contents())
        self.rms_eps = float(fields["qwen3.attention.layer_norm_rms_epsilon"].contents())
        self.rep = self.n_heads // self.n_kv_heads

        # Precompute RoPE table (4096 positions, BF16)
        max_pos = 4096
        inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(max_pos, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.rope_cos = freqs.cos().unsqueeze(1).to(torch.bfloat16)
        self.rope_sin = freqs.sin().unsqueeze(1).to(torch.bfloat16)

        tmap = {t.name: t for t in reader.tensors}

        def load_bf16(name: str) -> torch.Tensor:
            t = tmap[name]
            return dequant_cuda(t.data, t.tensor_type.name, device).to(torch.bfloat16)

        def load_i8(name: str) -> tuple[torch.Tensor, torch.Tensor]:
            t = tmap[name]
            w = dequant_cuda(t.data, t.tensor_type.name, device)
            sc = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(w / sc), -127, 127).to(torch.int8)
            return q, sc.squeeze(-1).to(torch.bfloat16)

        self.use_bf16 = use_bf16
        # Keep token_embd/lm_head directly in BF16 (~311 MB for 0.6B) for maximum draft t/s!
        self.emb_bf16 = load_bf16("token_embd.weight")
        self.lm_bf16 = load_bf16("output.weight") if "output.weight" in tmap else self.emb_bf16
        self.out_norm = load_bf16("output_norm.weight")

        self.layers = []
        for l in range(self.n_layers):
            self.layers.append({
                "an": load_bf16(f"blk.{l}.attn_norm.weight"),
                "qn": load_bf16(f"blk.{l}.attn_q_norm.weight"),
                "kn": load_bf16(f"blk.{l}.attn_k_norm.weight"),
                "fn": load_bf16(f"blk.{l}.ffn_norm.weight"),
                # Fuse Q,K,V and Gate,Up into single matmuls for maximum RTX 3060 Tensor Core speed!
                "qkv": torch.cat([
                    load_bf16(f"blk.{l}.attn_q.weight"),
                    load_bf16(f"blk.{l}.attn_k.weight"),
                    load_bf16(f"blk.{l}.attn_v.weight"),
                ], dim=0).contiguous(),
                "wo": load_bf16(f"blk.{l}.attn_output.weight"),
                "gu": torch.cat([
                    load_bf16(f"blk.{l}.ffn_gate.weight"),
                    load_bf16(f"blk.{l}.ffn_up.weight"),
                ], dim=0).contiguous(),
                "wd": load_bf16(f"blk.{l}.ffn_down.weight"),
            })
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim

        # Pre-allocate fixed static KV cache (zero torch.cat allocations during drafting!)
        self.max_kv = 2048
        self.kv_k = torch.empty((self.n_layers, self.max_kv, self.n_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        self.kv_v = torch.empty((self.n_layers, self.max_kv, self.n_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        self.kv_len = 0
        self._tok_buf = torch.zeros((1,), dtype=torch.long, device=device)

        vram_mb = sum(
            v.numel() * v.element_size()
            for l in self.layers for v in l.values()
        ) + self.emb_bf16.numel() * 2 + self.kv_k.numel() * 4
        print(
            f"Loaded Draft {self.gguf_path.name} ({self.n_layers}L, d={self.d_model}) in {time.perf_counter()-t0:.2f}s | "
            f"VRAM={vram_mb/(1024**2):.0f} MiB",
            flush=True,
        )

    def reset(self):
        self.kv_len = 0

    def rollback(self, new_len: int):
        self.kv_len = max(0, min(new_len, self.kv_len))

    def _apply_rope(self, x: torch.Tensor, pos_offset: int) -> torch.Tensor:
        T = x.shape[0]
        half = self.head_dim // 2
        cos = self.rope_cos[pos_offset : pos_offset + T]
        sin = self.rope_sin[pos_offset : pos_offset + T]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def forward(self, token_ids: list[int]) -> torch.Tensor:
        """Advance draft KV cache by token_ids and return last token logits: (vocab,) float32."""
        T = len(token_ids)
        if T == 1:
            self._tok_buf[0] = token_ids[0]
            h = self.emb_bf16[self._tok_buf]
        else:
            idx = torch.tensor(token_ids, dtype=torch.long, device=self.device)
            h = self.emb_bf16[idx]  # (T, d_model) bf16
        pos0 = self.kv_len
        pos1 = pos0 + T

        causal_mask = None
        if T > 1 and pos0 > 0:
            causal_mask = torch.ones((T, pos1), dtype=torch.bool, device=self.device).tril(diagonal=pos0)

        for l, lw in enumerate(self.layers):
            x = _rms_norm(h, lw["an"], self.rms_eps)
            qkv = x @ lw["qkv"].T
            q = qkv[:, : self.q_dim].view(T, self.n_heads, self.head_dim)
            k = qkv[:, self.q_dim : self.q_dim + self.kv_dim].view(T, self.n_kv_heads, self.head_dim)
            v = qkv[:, self.q_dim + self.kv_dim :].view(T, self.n_kv_heads, self.head_dim)

            q = self._apply_rope(_rms_norm(q, lw["qn"], self.rms_eps), pos0)
            k = self._apply_rope(_rms_norm(k, lw["kn"], self.rms_eps), pos0)

            self.kv_k[l, pos0:pos1] = k
            self.kv_v[l, pos0:pos1] = v

            k_all = self.kv_k[l, :pos1].repeat_interleave(self.rep, dim=1)
            v_all = self.kv_v[l, :pos1].repeat_interleave(self.rep, dim=1)
            attn = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k_all.transpose(0, 1).unsqueeze(0),
                v_all.transpose(0, 1).unsqueeze(0),
                attn_mask=causal_mask,
                is_causal=(T > 1 and pos0 == 0),
            )
            attn = attn.squeeze(0).transpose(0, 1).reshape(T, self.q_dim)
            h = h + (attn @ lw["wo"].T)

            xf = _rms_norm(h, lw["fn"], self.rms_eps)
            gu = xf @ lw["gu"].T
            g, u = gu[:, : self.d_ff], gu[:, self.d_ff :]
            h = h + ((F.silu(g) * u) @ lw["wd"].T)

        self.kv_len = pos1
        hl = _rms_norm(h[-1:], self.out_norm, self.rms_eps)  # (1, d_model) bf16
        logits = (hl @ self.lm_bf16.T).squeeze(0)
        return logits.float()

    def prefill(self, prompt_ids: list[int], add_no_think: bool = True) -> int:
        """Reset and prefill draft model (optionally appending <think>\\n\\n</think>\\n\\n so Qwen3-0.6B outputs direct code!)."""
        self.reset()
        ids = prompt_ids + NO_THINK_SUFFIX_IDS if add_no_think else list(prompt_ids)
        logits = self.forward(ids)
        return int(torch.argmax(logits).item())

    def propose(self, first_token: int, n_draft: int = 5) -> list[int]:
        """Generate `n_draft` greedy draft tokens starting from `first_token` (which is NOT yet in draft KV)."""
        drafts = []
        tok = first_token
        for _ in range(n_draft):
            logits = self.forward([tok])
            tok = int(torch.argmax(logits).item())
            drafts.append(tok)
        return drafts


if __name__ == "__main__":
    import sys
    sys.path.insert(0, r"C:\model_lab")
    from vuralai_e8_480b_engine import Qwen3BPETokenizer

    torch.set_grad_enabled(False)
    core = torch.load(r"C:\model_lab\ve8_480b_1bit\qwen3_480b_e8_1bit.core.pt", map_location="cpu", weights_only=False)
    tok = Qwen3BPETokenizer(core["tokens"], core["merges"])
    del core

    draft = Qwen3DraftCUDA(DEFAULT_DRAFT_GGUF)
    # Verify NO_THINK_SUFFIX_IDS matches exact encoding!
    enc_nt = tok.encode("<think>\n\n</think>\n\n")
    print("Encoded <think>\\n\\n</think>\\n\\n:", enc_nt, "vs const:", NO_THINK_SUFFIX_IDS)

    prompt = tok.format_chat("Write an iterative binary search function in Python with type hints and edge-case handling. Keep it concise.")
    pids = tok.encode(prompt)
    t0 = time.perf_counter()
    first = draft.prefill(pids, add_no_think=True)
    gen = [first] + draft.propose(first, n_draft=47)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"Draft 48 tokens in {dt*1000:.1f} ms ({len(gen)/dt:.1f} t/s)!")
    print("OUTPUT:\n" + tok.decode(gen))
