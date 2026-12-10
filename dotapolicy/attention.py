"""Banded causal multi-head attention kernels for the temporal core.

Every kernel computes `softmax(q k / sqrt(D)) v` over the same keys: a query at step `i` sees
present steps `j` with `i - band < j <= i`, and always itself.

Modes:
  einsum      Exact masked einsum (CPU / TPU / GPU fallback, any presence pattern).
  cudnn       cuDNN fused attention with padding-causal local window (prefix presence only).
  cudnn_mask  cuDNN fused attention with explicit boolean `[B, 1, T, T]` mask.
  pallas      TPU Pallas SplashAttention with native LocalMask/CausalMask + SegmentIds.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

Array = Any

MODES = ("einsum", "cudnn", "cudnn_mask", "pallas")
CUDNN_IMPL = "cudnn"
PALLAS_INTERPRET = False


def present_prefix(M: Array) -> int:
    """Count crops whose present steps do not form a contiguous prefix."""
    pr = np.asarray(M).any(2)
    return int((pr != (np.arange(pr.shape[1])[None] < pr.sum(1)[:, None])).any(1).sum())


def select(flag: str, backend: str, M: Array, log_fn: Callable[[str], None] | None = None) -> str:
    """Resolve `--attn` flag to a concrete kernel mode."""
    log = log_fn or (lambda msg: print(msg, flush=True))
    if flag == "einsum":
        mode = "einsum"
    elif flag == "pallas":
        bad = present_prefix(M)
        mode = "pallas" if bad == 0 else "einsum"
        log(f"core attention: {mode} ({bad} of {len(M)} crops with a present step after an absent one)")
    elif flag == "auto" and backend != "gpu":
        mode = "einsum"
    else:
        bad = present_prefix(M)
        mode = "cudnn" if bad == 0 else "cudnn_mask"
        log(f"core attention: {mode} ({bad} of {len(M)} crops with a present step after an absent one)")
    log(f"core attention: --attn {flag}, backend {backend} -> {mode}")
    return mode


def _attend_pallas(q: Array, k: Array, v: Array, n: Array, band: int) -> Array:
    """TPU Pallas SplashAttention with native local/causal mask and prefix SegmentIds."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas.ops.tpu import splash_attention as sa

    _, T, H, D = q.shape
    bf = jnp.bfloat16
    T_pad = ((T + 127) // 128) * 128
    D_pad = ((D + 127) // 128) * 128

    q_ = (q.astype(jnp.float32) * (1.0 / math.sqrt(D))).astype(bf)
    k_ = k.astype(bf)
    v_ = v.astype(bf)
    if T_pad != T or D_pad != D:
        pad = ((0, 0), (0, T_pad - T), (0, 0), (0, D_pad - D))
        q_ = jnp.pad(q_, pad)
        k_ = jnp.pad(k_, pad)
        v_ = jnp.pad(v_, pad)
    q_ = q_.transpose(0, 2, 1, 3)  # [B, H, T_pad, D_pad]
    k_ = k_.transpose(0, 2, 1, 3)
    v_ = v_.transpose(0, 2, 1, 3)

    mask_1 = (
        sa.CausalMask(shape=(T_pad, T_pad))
        if band >= T_pad
        else sa.LocalMask(shape=(T_pad, T_pad), window_size=(band - 1, 0), offset=0)
    )
    mask = sa.MultiHeadMask([mask_1 for _ in range(H)])
    bs = sa.BlockSizes(
        block_q=128, block_kv=128, block_kv_compute=128,
        block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128,
        block_q_dq=128, block_kv_dq=128,
    )
    kernel = sa.make_splash_mha_single_device(mask, block_sizes=bs, interpret=PALLAS_INTERPRET)
    seg = (jnp.arange(T_pad, dtype=jnp.int32)[None, :] >= n[:, None]).astype(jnp.int32)
    out = jax.vmap(lambda qi, ki, vi, si: kernel(qi, ki, vi, segment_ids=sa.SegmentIds(si, si)))(q_, k_, v_, seg)
    return out.transpose(0, 2, 1, 3)[:, :T, :, :D]


def attend(q: Array, k: Array, v: Array, ok: Array, n: Array, mode: str, band: int) -> Array:
    """Masked multi-head attention over steps `[B, T, H, D]`."""
    import jax
    import jax.numpy as jnp

    D = q.shape[-1]
    if mode == "einsum":
        att = jnp.einsum("bihd,bjhd->bhij", q, k, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(D))
        att = jax.nn.softmax(jnp.where(ok, att, -1e9), -1).astype(q.dtype)
        return jnp.einsum("bhij,bjhd->bihd", att, v, preferred_element_type=jnp.float32).astype(q.dtype)
    if mode == "pallas":
        return _attend_pallas(q, k, v, n, band)
    bf = jnp.bfloat16
    if mode == "cudnn":
        T = q.shape[1]
        kw = dict(
            is_causal=True,
            query_seq_lengths=n,
            key_value_seq_lengths=n,
            local_window_size=(band - 1, 0) if band < T else None,
        )
    elif mode == "cudnn_mask":
        kw = dict(mask=ok)
    else:
        raise ValueError(f"attention mode {mode!r}, not one of {MODES}")
    return jax.nn.dot_product_attention(
        q.astype(bf), k.astype(bf), v.astype(bf),
        scale=1.0 / math.sqrt(D),
        implementation=CUDNN_IMPL,
        **kw,
    )
