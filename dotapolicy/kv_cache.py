"""Device-resident ring-buffer KV cache for single-step TPU/GPU rollout inference.

Matches `TemporalCore.__call__` exactly:
  - Fixed ring buffer of length `band` in HBM (`[L, B, band, H, D]` in bfloat16).
  - Per-slot position counter `pos [B]` for exact RoPE angles.
  - Per-slot `valid [B, band]` boolean mask tracking which ring slots hold valid present steps.
  - Vectorized `reset_cache(cache, reset_mask)` for zero-host-roundtrip episode resets.
"""
from __future__ import annotations

from typing import Any, NamedTuple

Array = Any


class KVCache(NamedTuple):
    """Fixed-shape ring-buffer KV cache (JAX PyTree via NamedTuple).

    Attributes:
        k: `[L, B, band, H, D]` bfloat16 cached keys (post-RoPE).
        v: `[L, B, band, H, D]` bfloat16 cached values.
        valid: `[B, band]` bool, whether each ring slot holds a valid present step.
        pos: `[B]` int32, next step index (0 at episode start; RoPE position for the incoming step).
    """

    k: Array
    v: Array
    valid: Array
    pos: Array


def init_cache(layers: int, batch_size: int, band: int, heads: int, head_dim: int) -> KVCache:
    """Allocate an empty zero-initialized KV cache on the active JAX device."""
    import jax.numpy as jnp

    return KVCache(
        k=jnp.zeros((layers, batch_size, band, heads, head_dim), dtype=jnp.bfloat16),
        v=jnp.zeros((layers, batch_size, band, heads, head_dim), dtype=jnp.bfloat16),
        valid=jnp.zeros((batch_size, band), dtype=jnp.bool_),
        pos=jnp.zeros((batch_size,), dtype=jnp.int32),
    )


def reset_cache(cache: KVCache, reset_mask: Array) -> KVCache:
    """Reset selected batch slots (`reset_mask: [B]` bool) in-place on device.

    Only `valid` and `pos` need to be zeroed (invalid slots are masked to `-1e9` in attention,
    so stale `k`/`v` entries are never read).
    """
    import jax.numpy as jnp

    rm = reset_mask.astype(jnp.bool_)
    return KVCache(
        k=cache.k,
        v=cache.v,
        valid=jnp.where(rm[:, None], False, cache.valid),
        pos=jnp.where(rm, jnp.int32(0), cache.pos),
    )
