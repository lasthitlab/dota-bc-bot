"""Shared Dota 2 mid-lane policy network (Flax NNX) for BC training, RL training, and TPU inference.

Decoupled from `dotabc.data.features` global state via explicit `FeatureTables`, and equipped with:
  - `forward(...) -> PolicyOutputs`: sequence forward `[B, T, ...]` for BC / RL learner.
  - `step(..., cache) -> (PolicyOutputs, KVCache)`: single-step `[B, ...]` forward with HBM ring-buffer KV cache.
  - `cast_target_logits(core, ent, abt, M, cast_slot)`: conditional cast-target heads shared by rollout and training.
  - `__call__(...)`: backwards-compatible tuple interface for existing `dotabc` callers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable, NamedTuple

from flax import nnx

from dotapolicy import attention as kernel
from dotapolicy.consts import NCELL, NDIR, NF, NG, NTYPE, RADII
from dotapolicy.kv_cache import KVCache, init_cache
from dotapolicy.tables import FeatureTables, can_issue, their_seen

Array = Any   # numpy.ndarray or jax.Array
Params = dict[str, Any]

LABEL_MASKED = -2          # label marked unusable (no type / cell / target loss)
TATTN_ROPE = 10000.0       # temporal core rotary base
TATTN_HEAD_DIM = 64        # default temporal attention head_dim when tattn_heads == 0
POOL_HEADS = 4             # heads of each token-stack block's context pool
ATTN_FLAGS = ("auto", "cudnn", "pallas", "einsum")
LAYOUT_FLAGS = ("auto", "compact", "dense")

# Optional hook registered by `dotabc.models.policy` so legacy callers omitting `tables=`
# still pick up `dotabc.data.features` module globals. Standalone `dotapolicy` never sets this.
_DEFAULT_TABLES_FN: Callable[[], FeatureTables] | None = None


def set_default_tables_provider(fn: Callable[[], FeatureTables] | None) -> None:
    """Register a fallback `FeatureTables` provider (used by legacy `dotabc` bridge)."""
    global _DEFAULT_TABLES_FN
    _DEFAULT_TABLES_FN = fn


def _resolve_tables(tables: FeatureTables | None) -> FeatureTables:
    if tables is not None:
        return tables
    if _DEFAULT_TABLES_FN is not None:
        return _DEFAULT_TABLES_FN()
    return FeatureTables()


class PolicyOutputs(NamedTuple):
    """Structured policy head logits and representations (JAX PyTree via NamedTuple).

    Supports both sequence `[B, T, ...]` (from `forward()`) and single-step `[B, ...]` (from `step()`).
    """

    type_logits: Array       # [..., NTYPE]
    cell_logits: Array       # [..., NCELL]
    target_logits: Array     # [..., MAXU + rune_targets]
    gate_logit: Array        # [...]
    cast_slot_logits: Array  # [..., NSLOT]
    core: Array              # [..., W]
    ent: Array               # [..., MAXU, W]
    abt: Array               # [..., NSLOT, W]


def resolve_tattn_heads(width: int, tattn_heads: int = 0) -> int:
    """Resolve temporal attention head count: explicit `tattn_heads > 0` or fixed `head_dim = 64`."""
    if tattn_heads > 0:
        return int(tattn_heads)
    if width < TATTN_HEAD_DIM or width % TATTN_HEAD_DIM != 0:
        return max(1, width // min(width, TATTN_HEAD_DIM))
    return width // TATTN_HEAD_DIM


def resolve_layout(flag: str, backend: str) -> str:
    """Resolve token/modifier execution layout: 'dense' on TPU, 'compact' on GPU/CPU."""
    if flag == "auto":
        return "dense" if backend == "tpu" else "compact"
    if flag not in ("compact", "dense"):
        raise ValueError(f"layout {flag!r}, not one of {LAYOUT_FLAGS}")
    return flag


@dataclass
class ModelArgs:
    """Network architecture hyperparameters."""

    width: int = 64
    layers: int = 2
    latents: int = 4
    tattn: int = 6
    tattn_heads: int = 0
    band: int = 256
    attn: str = "auto"
    layout: str = "auto"
    enc_type: str = "fast10"
    core_moe: str = "none"
    core_width: int = 0


# ---------------------------------------------------------------------------
# Low-level layers & custom-VJP gathers
# ---------------------------------------------------------------------------

def layer_norm(x: Array, gain: Array) -> Array:
    """LayerNorm without bias (eps 1e-5)."""
    import jax.numpy as jnp
    return gain * (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-05)


def rms_norm(x: Array, gain: Array) -> Array:
    """RMSNorm without bias (eps 1e-5), computed in float32."""
    import jax
    import jax.numpy as jnp
    xf = x.astype(jnp.float32)
    return (
        gain.astype(jnp.float32) * xf * jax.lax.rsqrt(jnp.mean(jnp.square(xf), -1, keepdims=True) + 1e-05)
    ).astype(jnp.result_type(x, gain))


class Linear(nnx.Module):
    """Affine layer y = x @ w + b with explicit weight/bias Param names for AdamW weight-decay parity."""

    def __init__(self, in_features: int, out_features: int, key: Array, scale: float | None = None):
        import jax
        import jax.numpy as jnp
        s = scale if scale is not None else 1.0 / math.sqrt(in_features)
        self.w = nnx.Param(jax.random.normal(key, (in_features, out_features)) * s)
        self.b = nnx.Param(jnp.zeros(out_features))

    def __call__(self, x: Array, dtype: Any = None) -> Array:
        import jax.numpy as jnp
        if dtype is not None:
            w = self.w[...].astype(dtype)
            b = self.b[...].astype(dtype)
            return jnp.dot(x.astype(dtype), w, preferred_element_type=jnp.float32).astype(dtype) + b
        return x @ self.w[...] + self.b[...]


class NoBiasBF16Linear(nnx.Module):
    """Bias-free linear layer for the temporal core, stored as float32 and multiplied in bfloat16."""

    def __init__(self, in_features: int, out_features: int, key: Array, shape: tuple[int, ...] | None = None):
        import jax
        sh = shape or (in_features, out_features)
        if math.prod(sh) == in_features * out_features:
            w = jax.random.normal(key, (in_features, out_features)) / math.sqrt(in_features)
            self.w = nnx.Param(w.reshape(sh))
        else:
            self.w = nnx.Param(jax.random.normal(key, sh) / math.sqrt(in_features))

    def matmul(self, x: Array, out_dtype: Any) -> Array:
        import jax.numpy as jnp
        wf = self.w[...].reshape(self.w[...].shape[0], -1)
        return jnp.dot(x.astype(jnp.bfloat16), wf.astype(jnp.bfloat16), preferred_element_type=out_dtype)


_EMB_TAKE: list[Callable] = []
_MASKED_TAKE: list[Callable] = []


def _emb_take_impl() -> Callable:
    import jax
    import jax.numpy as jnp

    @jax.custom_vjp
    def emb_take(E, I):
        return E[I]

    def fwd(E, I):
        return E[I], (E, I)

    def bwd(res, g):
        E, I = res
        n = E.shape[0]
        gE = jnp.zeros(E.shape, jnp.float32)
        for k in range(I.shape[-1]):
            gE = gE + jnp.einsum(
                "nr,nw->rw",
                jax.nn.one_hot(I[..., k].reshape(-1), n, dtype=g.dtype),
                g[..., k, :].reshape(-1, g.shape[-1]),
                preferred_element_type=jnp.float32,
            )
        return gE.astype(E.dtype), None

    emb_take.defvjp(fwd, bwd)
    return emb_take


def _masked_take_impl() -> Callable:
    import jax
    import jax.numpy as jnp

    @jax.custom_vjp
    def masked_take(v, idx, mask):
        return jnp.where(mask[:, None], v[idx], 0)

    def fwd(v, idx, mask):
        return jnp.where(mask[:, None], v[idx], 0), (idx, mask, jnp.empty(v.shape[:1], jnp.int8))

    def bwd(res, g):
        idx, mask, stub = res
        n = stub.shape[0]
        gv = jnp.zeros((n, g.shape[-1]), jnp.float32).at[jnp.where(mask, idx, n)].add(
            g.astype(jnp.float32), mode="drop"
        )
        return gv.astype(g.dtype), None, None

    masked_take.defvjp(fwd, bwd)
    return masked_take


def emb_take(E: Array, I: Array) -> Array:
    """E[I] whose backward is one-hot matmuls (no scatter-add on hot rows)."""
    if not _EMB_TAKE:
        _EMB_TAKE.append(_emb_take_impl())
    return _EMB_TAKE[0](E, I)


def masked_take(v: Array, idx: Array, mask: Array) -> Array:
    """where(mask, v[idx], 0) whose backward drops masked rows and scatters in float32."""
    if not _MASKED_TAKE:
        _MASKED_TAKE.append(_masked_take_impl())
    return _MASKED_TAKE[0](v, idx, mask)


class Cap(int):
    """The compact token capacity of a batch: a jit static argument, hashed with its two companion counts."""

    pairs: int
    units: int

    def __new__(cls, v: int, pairs: int = 0, units: int = 0) -> "Cap":
        o = int.__new__(cls, v)
        o.pairs = int(pairs)
        o.units = int(units)
        return o

    def __hash__(self) -> int:
        return hash((int(self), self.pairs, self.units))

    def __eq__(self, o: object) -> bool:
        return int(self) == int(o) and self.pairs == getattr(o, "pairs", 0) and self.units == getattr(o, "units", 0)

    def __ne__(self, o: object) -> bool:
        return not self == o


class Fast10LatentBlock(nnx.Module):
    """Heavy 4*W latent FFN + cross-latent mixing over M spatial latents (zero per-unit MLP)."""

    def __init__(self, width: int, latents: int, ks):
        import jax
        import jax.numpy as jnp
        self.mix_ln = nnx.Param(jnp.ones(width))
        self.mix_w = nnx.Param(jax.random.normal(next(ks), (latents, latents)) * (0.25 / math.sqrt(latents)))
        self.ff_ln = nnx.Param(jnp.ones(width))
        self.ff1 = Linear(width, 4 * width, next(ks))
        self.ff2 = Linear(4 * width, width, next(ks), scale=0.5 / math.sqrt(4 * width))
        self.out_ln = nnx.Param(jnp.ones(width))

    def __call__(self, lat: Array, dtype: Any = None) -> Array:
        import jax
        import jax.numpy as jnp
        dt = dtype or jnp.float32
        M = self.mix_w[...].shape[0]
        xn = rms_norm(lat, self.mix_ln[...]).astype(dt)
        mw = self.mix_w[...].astype(dt)
        mixed = jnp.stack([sum(xn[:, :, i, :] * mw[i, j] for i in range(M)) for j in range(M)], axis=2)
        lat_f = lat.astype(jnp.float32) + mixed.astype(jnp.float32)
        fn = rms_norm(lat_f, self.ff_ln[...]).astype(dt)
        ff = self.ff2(jax.nn.silu(self.ff1(fn, dtype=dt)), dtype=dt)
        lat_f = lat_f + ff.astype(jnp.float32)
        return rms_norm(lat_f, self.out_ln[...]).astype(dt)


class Fast10HopBlock(nnx.Module):
    """One interleaved O(N) spatial hop: VPU-sum M-latent pool -> heavy 4W latent MLP -> context-gated per-unit bottleneck FFN."""

    def __init__(self, width: int, latents: int, ks):
        self.latents = latents
        dp = max(width // 2, 64)
        self.w_pool = Linear(width, latents, next(ks))
        self.lat_blk = Fast10LatentBlock(width, latents, ks)
        self.u_ff1 = Linear(width, dp, next(ks))
        self.u_cin = Linear(width, dp, next(ks))
        self.u_ff2 = Linear(dp, width, next(ks), scale=0.5 / math.sqrt(dp))
        self.u_gc = Linear(width, width, next(ks))

    def __call__(self, hu: Array, lat_prev: Array, M_mask: Array, dtype: Any = None) -> tuple[Array, Array]:
        import jax
        import jax.numpy as jnp
        dt = dtype or jnp.float32
        M = self.latents
        plog = self.w_pool(hu, dtype=dt).astype(jnp.float32)
        plog = jnp.where(M_mask[..., None], plog, -1e9)
        pw = jax.nn.softmax(plog, axis=2).astype(dt) * M_mask[..., None].astype(dt)
        pooled_lat = jnp.stack([jnp.sum(hu * pw[:, :, :, m:m + 1], axis=2) for m in range(M)], axis=2)
        lat = (pooled_lat.astype(jnp.float32) + lat_prev.astype(jnp.float32)).astype(dt)
        lat = self.lat_blk(lat, dtype=dt)
        cs = lat.mean(axis=2)
        u_hid = jax.nn.silu(self.u_ff1(hu, dtype=dt) + self.u_cin(cs, dtype=dt)[:, :, None, :])
        u_out = self.u_ff2(u_hid, dtype=dt)
        gate = jax.nn.sigmoid(self.u_gc(cs, dtype=dt))[:, :, None, :]
        hu_next = (hu + gate * u_out) * M_mask[..., None].astype(dt)
        return hu_next, lat


class Fast10SpatialEncoder(nnx.Module):
    """O(N) interleaved multi-hop spatial encoder: [VPU-sum pool -> 4W latent MLP -> gated unit FFN] x L."""

    def __init__(self, width: int, latents: int, layers: int, ks):
        self.latents = latents
        self.hops = nnx.List([Fast10HopBlock(width, latents, ks) for _ in range(layers)])

    def __call__(self, hg: Array, hu: Array, M_mask: Array, dtype: Any = None) -> tuple[Array, Array]:
        import jax.numpy as jnp
        dt = dtype or jnp.float32
        B, T, _, W = hu.shape
        M = self.latents
        lat = jnp.broadcast_to(hg[:, :, None, :].astype(dt), (B, T, M, W))
        ent = hu
        for hop in self.hops:
            ent, lat = hop(ent, lat, M_mask, dtype=dt)
        max_ent = jnp.where(M_mask.any(2)[..., None], jnp.where(M_mask[..., None], ent, -1e9).max(2), 0.0).astype(dt)
        pooled = jnp.concatenate([hg.astype(dt), max_ent, lat.reshape(B, T, M * W)], axis=-1)
        return pooled, ent


_SWIGLU_MULT = {"swiglu4x": 4, "swiglu6x": 6, "swiglu8x": 8}


class TemporalBlock(nnx.Module):
    """Pre-norm causal self-attention block with RoPE, RMSNorm, and no-bias bf16 linears."""

    def __init__(self, width: int, heads: int, k2, core_moe: str = "none", n_heroes: int = 1, k_res=None):
        import jax.numpy as jnp
        head_dim = width // heads
        self.core_moe = core_moe
        self.ln1 = nnx.Param(jnp.ones(width))
        self.qkv = NoBiasBF16Linear(width, 3 * width, next(k2), shape=(width, 3, heads, head_dim))
        self.o = NoBiasBF16Linear(width, width, next(k2))
        self.ln2 = nnx.Param(jnp.ones(width))
        if core_moe in _SWIGLU_MULT:
            ff_d = _SWIGLU_MULT[core_moe] * width
            self.ff1 = NoBiasBF16Linear(width, ff_d, next(k2))
            self.ff2 = NoBiasBF16Linear(ff_d, width, next(k2))
            kr = k_res if k_res is not None else k2
            self.ff_gate = NoBiasBF16Linear(width, ff_d, next(kr))
        else:
            self.ff1 = NoBiasBF16Linear(width, 2 * width, next(k2))
            self.ff2 = NoBiasBF16Linear(2 * width, width, next(k2))
            self.ff_gate = None
        if core_moe == "hero_r16_both":
            kr = k_res if k_res is not None else k2
            E_res, r_res = max(2, n_heroes), 16
            self.res_a = NoBiasBF16Linear(width, r_res, next(kr), shape=(E_res, width, r_res))
            self.res_b = NoBiasBF16Linear(r_res, width, next(kr), shape=(E_res, r_res, width))
            self.res_b.w = nnx.Param(jnp.zeros((E_res, r_res, width), dtype=jnp.float32))
            self.res_a2 = NoBiasBF16Linear(width, r_res, next(kr), shape=(E_res, width, r_res))
            self.res_b2 = NoBiasBF16Linear(r_res, width, next(kr), shape=(E_res, r_res, width))
            self.res_b2.w = nnx.Param(jnp.zeros((E_res, r_res, width), dtype=jnp.float32))
        else:
            self.res_a = self.res_b = self.res_a2 = self.res_b2 = None

    def __call__(self, y: Array, rope: Callable[[Array], Array], ok: Array, n_valid: Array, attn: str, band: int) -> Array:
        import jax
        import jax.numpy as jnp
        B, T, W = y.shape
        H = self.qkv.w[...].shape[2]
        D = W // H
        bf = jnp.bfloat16

        qkv = self.qkv.matmul(rms_norm(y, self.ln1[...]), bf)
        q, k, v = (z.reshape(B, T, H, D) for z in jnp.split(qkv, 3, -1))
        q, k = rope(q), rope(k)
        attn_out = kernel.attend(q, k, v, ok, n_valid, attn, band).reshape(B, T, W)
        y = y + self.o.matmul(attn_out, bf).astype(jnp.float32)

        ff_h = jax.nn.relu(self.ff1.matmul(rms_norm(y, self.ln2[...]).astype(bf), bf))
        y = y + self.ff2.matmul(ff_h, bf).astype(jnp.float32)
        return y


class TemporalCore(nnx.Module):
    """Stack of causal banded TemporalBlocks + final RMSNorm.

    Supports both:
      - `__call__(s, M, band, attn)`: sequence forward `[B, T, W]`
      - `step(s_step, step_valid, cache)`: single-step `[B, W]` with HBM ring-buffer `KVCache`
    """

    def __init__(self, width: int, layers: int, heads: int, k2, core_moe: str = "none", n_heroes: int = 1, k_res=None):
        import jax.numpy as jnp
        assert width % heads == 0 and (width // heads) % 2 == 0, ("the core's head width must be even", width, heads)
        self.core_moe = core_moe
        self.blocks = nnx.List([TemporalBlock(width, heads, k2, core_moe=core_moe, n_heroes=n_heroes, k_res=k_res)
                                for _ in range(layers)])
        self.tln = nnx.Param(jnp.ones(width))

    @property
    def num_layers(self) -> int:
        return len(self.blocks)

    @property
    def num_heads(self) -> int:
        return int(self.blocks[0].qkv.w[...].shape[2])

    @property
    def width(self) -> int:
        return int(self.tln[...].shape[0])

    @property
    def head_dim(self) -> int:
        return self.width // self.num_heads

    def init_cache(self, batch_size: int, band: int) -> KVCache:
        """Allocate an empty HBM ring-buffer KV cache for `batch_size` concurrent slots."""
        return init_cache(self.num_layers, batch_size, band, self.num_heads, self.head_dim)

    def _stacked_params(self) -> tuple[Array, ...]:
        import jax.numpy as jnp
        base = (
            jnp.stack([b.ln1[...] for b in self.blocks]),
            jnp.stack([b.qkv.w[...] for b in self.blocks]),
            jnp.stack([b.o.w[...] for b in self.blocks]),
            jnp.stack([b.ln2[...] for b in self.blocks]),
            jnp.stack([b.ff1.w[...] for b in self.blocks]),
            jnp.stack([b.ff2.w[...] for b in self.blocks]),
        )
        if self.core_moe in _SWIGLU_MULT:
            return base + (jnp.stack([b.ff_gate.w[...] for b in self.blocks]),)
        if self.core_moe == "hero_r16_both":
            return base + (
                jnp.stack([b.res_a.w[...] for b in self.blocks]),
                jnp.stack([b.res_b.w[...] for b in self.blocks]),
                jnp.stack([b.res_a2.w[...] for b in self.blocks]),
                jnp.stack([b.res_b2.w[...] for b in self.blocks]),
            )
        return base

    def __call__(self, s: Array, M: Array, band: int, attn: str = "einsum",
                 expert_id: Array | None = None, expert_id2: Array | None = None) -> Array:
        import jax
        import jax.numpy as jnp
        B, T, W = s.shape
        H = self.num_heads
        D = W // H
        freqs = TATTN_ROPE ** (-jnp.arange(D // 2, dtype=jnp.float32) * 2 / D)
        angles = jnp.arange(T, dtype=jnp.float32)[:, None] * freqs[None]
        cos_a, sin_a = jnp.cos(angles)[None, :, None], jnp.sin(angles)[None, :, None]

        def rope(z: Array) -> Array:
            zf = z.astype(jnp.float32)
            a, b = zf[..., :D // 2], zf[..., D // 2:]
            return jnp.concatenate([a * cos_a - b * sin_a, b * cos_a + a * sin_a], -1).astype(z.dtype)

        ii, jj = jnp.arange(T)[:, None], jnp.arange(T)[None, :]
        dl = ii - jj
        ok = (dl >= 0)[None, None] & (M.any(2)[:, None, None, :] | (dl == 0)[None, None]) & (dl < band)[None, None]
        n_valid = jnp.maximum(M.any(2).sum(1), 1).astype(jnp.int32)

        if self.core_moe in _SWIGLU_MULT:
            def _block_step(y: Array, bp: tuple[Array, ...]) -> tuple[Array, None]:
                ln1, qkv_w, o_w, ln2, ff1_w, ff2_w, fg_w = bp
                bf = jnp.bfloat16
                qkv = jnp.dot(rms_norm(y, ln1).astype(bf), qkv_w.reshape(W, -1).astype(bf), preferred_element_type=bf)
                q, k, v = (z.reshape(B, T, H, D) for z in jnp.split(qkv, 3, -1))
                q, k = rope(q), rope(k)
                attn_out = kernel.attend(q, k, v, ok, n_valid, attn, band).reshape(B, T, W)
                y = y + jnp.dot(attn_out.astype(bf), o_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)

                y2 = rms_norm(y, ln2).astype(bf)
                ff_h = jax.nn.silu(jnp.dot(y2, fg_w.astype(bf), preferred_element_type=bf)) * jnp.dot(y2, ff1_w.astype(bf), preferred_element_type=bf)
                y = y + jnp.dot(ff_h.astype(bf), ff2_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)
                return y, None
        elif self.core_moe == "hero_r16_both":
            assert expert_id is not None and expert_id2 is not None
            eid, eid2 = expert_id, expert_id2

            def _block_step(y: Array, bp: tuple[Array, ...]) -> tuple[Array, None]:
                ln1, qkv_w, o_w, ln2, ff1_w, ff2_w, ra_w, rb_w, ra2_w, rb2_w = bp
                bf = jnp.bfloat16
                qkv = jnp.dot(rms_norm(y, ln1).astype(bf), qkv_w.reshape(W, -1).astype(bf), preferred_element_type=bf)
                q, k, v = (z.reshape(B, T, H, D) for z in jnp.split(qkv, 3, -1))
                q, k = rope(q), rope(k)
                attn_out = kernel.attend(q, k, v, ok, n_valid, attn, band).reshape(B, T, W)
                y = y + jnp.dot(attn_out.astype(bf), o_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)

                y2 = rms_norm(y, ln2).astype(bf)
                ff_h = jax.nn.relu(jnp.dot(y2, ff1_w.astype(bf), preferred_element_type=bf))
                out = jnp.dot(ff_h, ff2_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)
                rh = jax.nn.relu(jnp.einsum("btw,bwr->btr", y2, ra_w[eid].astype(bf), preferred_element_type=bf))
                out = out + jnp.einsum("btr,brw->btw", rh, rb_w[eid].astype(bf), preferred_element_type=bf).astype(jnp.float32)
                rh2 = jax.nn.relu(jnp.einsum("btw,bwr->btr", y2, ra2_w[eid2].astype(bf), preferred_element_type=bf))
                out = out + jnp.einsum("btr,brw->btw", rh2, rb2_w[eid2].astype(bf), preferred_element_type=bf).astype(jnp.float32)
                y = y + out
                return y, None
        else:
            def _block_step(y: Array, bp: tuple[Array, ...]) -> tuple[Array, None]:
                ln1, qkv_w, o_w, ln2, ff1_w, ff2_w = bp
                bf = jnp.bfloat16
                qkv = jnp.dot(rms_norm(y, ln1).astype(bf), qkv_w.reshape(W, -1).astype(bf), preferred_element_type=bf)
                q, k, v = (z.reshape(B, T, H, D) for z in jnp.split(qkv, 3, -1))
                q, k = rope(q), rope(k)
                attn_out = kernel.attend(q, k, v, ok, n_valid, attn, band).reshape(B, T, W)
                y = y + jnp.dot(attn_out.astype(bf), o_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)

                ff_h = jax.nn.relu(jnp.dot(rms_norm(y, ln2).astype(bf), ff1_w.astype(bf), preferred_element_type=bf))
                y = y + jnp.dot(ff_h.astype(bf), ff2_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)
                return y, None

        y, _ = jax.lax.scan(_block_step, s, self._stacked_params())
        return rms_norm(y, self.tln[...])

    def step(self, s_step: Array, step_valid: Array, cache: KVCache,
             expert_id: Array | None = None, expert_id2: Array | None = None) -> tuple[Array, KVCache]:
        """Single-step causal banded forward `[B, W]` updating an HBM ring-buffer `KVCache`.

        Numerically equivalent to running `__call__` on the full prefix up to `cache.pos`.
        """
        import jax
        import jax.numpy as jnp

        B, W = s_step.shape
        H = self.num_heads
        D = W // H
        band = cache.k.shape[2]
        bf = jnp.bfloat16

        freqs = TATTN_ROPE ** (-jnp.arange(D // 2, dtype=jnp.float32) * 2 / D)
        angles = cache.pos[:, None].astype(jnp.float32) * freqs[None, :]  # [B, D//2]
        cos_a, sin_a = jnp.cos(angles)[:, None, :], jnp.sin(angles)[:, None, :]

        def rope_step(z: Array) -> Array:
            zf = z.astype(jnp.float32)
            a, b = zf[..., :D // 2], zf[..., D // 2:]
            return jnp.concatenate([a * cos_a - b * sin_a, b * cos_a + a * sin_a], -1).astype(z.dtype)

        slot = jnp.remainder(cache.pos, band)  # [B]
        batch_idx = jnp.arange(B, dtype=jnp.int32)
        slot_mask = jnp.arange(band, dtype=jnp.int32)[None, :] == slot[:, None]  # [B, band]
        # Current step always attends to itself (matching `(dl == 0)` in `__call__`);
        # past ring slots are attended iff they were written with `step_valid == True`.
        attend_mask = cache.valid | slot_mask  # [B, band]

        if self.core_moe in _SWIGLU_MULT:
            def _layer_step(y: Array, xs: tuple[Array, ...]) -> tuple[Array, tuple[Array, Array]]:
                ln1, qkv_w, o_w, ln2, ff1_w, ff2_w, fg_w, k_buf, v_buf = xs
                qkv = jnp.dot(rms_norm(y, ln1).astype(bf), qkv_w.reshape(W, -1).astype(bf), preferred_element_type=bf)
                q, k, v = (z.reshape(B, H, D) for z in jnp.split(qkv, 3, -1))
                q, k = rope_step(q), rope_step(k)

                k_buf = k_buf.at[batch_idx, slot].set(k)
                v_buf = v_buf.at[batch_idx, slot].set(v)

                att = jnp.einsum("bhd,bshd->bhs", q, k_buf, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(D))
                att = jax.nn.softmax(jnp.where(attend_mask[:, None, :], att, -1e9), -1).astype(q.dtype)
                attn_out = jnp.einsum("bhs,bshd->bhd", att, v_buf, preferred_element_type=jnp.float32).astype(q.dtype).reshape(B, W)
                y = y + jnp.dot(attn_out.astype(bf), o_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)

                y2 = rms_norm(y, ln2).astype(bf)
                ff_h = jax.nn.silu(jnp.dot(y2, fg_w.astype(bf), preferred_element_type=bf)) * jnp.dot(y2, ff1_w.astype(bf), preferred_element_type=bf)
                y = y + jnp.dot(ff_h.astype(bf), ff2_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)
                return y, (k_buf, v_buf)
        elif self.core_moe == "hero_r16_both":
            assert expert_id is not None and expert_id2 is not None
            eid, eid2 = expert_id, expert_id2

            def _layer_step(y: Array, xs: tuple[Array, ...]) -> tuple[Array, tuple[Array, Array]]:
                ln1, qkv_w, o_w, ln2, ff1_w, ff2_w, ra_w, rb_w, ra2_w, rb2_w, k_buf, v_buf = xs
                qkv = jnp.dot(rms_norm(y, ln1).astype(bf), qkv_w.reshape(W, -1).astype(bf), preferred_element_type=bf)
                q, k, v = (z.reshape(B, H, D) for z in jnp.split(qkv, 3, -1))
                q, k = rope_step(q), rope_step(k)

                k_buf = k_buf.at[batch_idx, slot].set(k)
                v_buf = v_buf.at[batch_idx, slot].set(v)

                att = jnp.einsum("bhd,bshd->bhs", q, k_buf, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(D))
                att = jax.nn.softmax(jnp.where(attend_mask[:, None, :], att, -1e9), -1).astype(q.dtype)
                attn_out = jnp.einsum("bhs,bshd->bhd", att, v_buf, preferred_element_type=jnp.float32).astype(q.dtype).reshape(B, W)
                y = y + jnp.dot(attn_out.astype(bf), o_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)

                y2 = rms_norm(y, ln2).astype(bf)
                ff_h = jax.nn.relu(jnp.dot(y2, ff1_w.astype(bf), preferred_element_type=bf))
                out = jnp.dot(ff_h, ff2_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)
                rh = jax.nn.relu(jnp.einsum("bw,bwr->br", y2, ra_w[eid].astype(bf), preferred_element_type=bf))
                out = out + jnp.einsum("br,brw->bw", rh, rb_w[eid].astype(bf), preferred_element_type=bf).astype(jnp.float32)
                rh2 = jax.nn.relu(jnp.einsum("bw,bwr->br", y2, ra2_w[eid2].astype(bf), preferred_element_type=bf))
                out = out + jnp.einsum("br,brw->bw", rh2, rb2_w[eid2].astype(bf), preferred_element_type=bf).astype(jnp.float32)
                y = y + out
                return y, (k_buf, v_buf)
        else:
            def _layer_step(y: Array, xs: tuple[Array, ...]) -> tuple[Array, tuple[Array, Array]]:
                ln1, qkv_w, o_w, ln2, ff1_w, ff2_w, k_buf, v_buf = xs
                qkv = jnp.dot(rms_norm(y, ln1).astype(bf), qkv_w.reshape(W, -1).astype(bf), preferred_element_type=bf)
                q, k, v = (z.reshape(B, H, D) for z in jnp.split(qkv, 3, -1))
                q, k = rope_step(q), rope_step(k)

                k_buf = k_buf.at[batch_idx, slot].set(k)
                v_buf = v_buf.at[batch_idx, slot].set(v)

                att = jnp.einsum("bhd,bshd->bhs", q, k_buf, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(D))
                att = jax.nn.softmax(jnp.where(attend_mask[:, None, :], att, -1e9), -1).astype(q.dtype)
                attn_out = jnp.einsum("bhs,bshd->bhd", att, v_buf, preferred_element_type=jnp.float32).astype(q.dtype).reshape(B, W)
                y = y + jnp.dot(attn_out.astype(bf), o_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)

                ff_h = jax.nn.relu(jnp.dot(rms_norm(y, ln2).astype(bf), ff1_w.astype(bf), preferred_element_type=bf))
                y = y + jnp.dot(ff_h.astype(bf), ff2_w.astype(bf), preferred_element_type=bf).astype(jnp.float32)
                return y, (k_buf, v_buf)

        y, (new_k, new_v) = jax.lax.scan(_layer_step, s_step, self._stacked_params() + (cache.k, cache.v))
        new_valid = jnp.where(slot_mask, step_valid.astype(jnp.bool_)[:, None], cache.valid)
        new_cache = KVCache(k=new_k, v=new_v, valid=new_valid, pos=cache.pos + jnp.int32(1))
        return rms_norm(y, self.tln[...]), new_cache


class ModifierEncoder(nnx.Module):
    """The bag of a unit's modifiers (embedding + feature projection), summed onto its token."""

    def __init__(self, nmod: int, width: int, ks):
        import jax
        self.emb = nnx.Param(jax.random.normal(next(ks), (nmod + 1, width)) * 0.1)
        self.m1 = Linear(3, width, next(ks))

    def call_bag_fast(
        self,
        abmod: tuple,
        M: Array,
        zu: Array,
        dtype: Any = None,
        tables: FeatureTables | None = None,
    ) -> Array:
        """The ReLU bag on unpacked (MI, MR, MS) inputs (GPU / CPU); the linear bag runs inline on bit-packed inputs or TPU."""
        import jax
        import jax.numpy as jnp
        tb = _resolve_tables(tables)
        dt = dtype or jnp.float32
        keep_ = tb.keep_array
        emb_rows = (self.emb[...][jnp.asarray(keep_)] if keep_ is not None else self.emb[...]).astype(dt)
        MI_ = abmod[0].astype(jnp.int32)
        MR_, MS_ = abmod[1], abmod[2]
        on = (MI_ > 0) & M[..., None]
        sub_ = tb.sub_array(self.emb[...].shape[0])
        m_idx_all = jnp.asarray(sub_)[MI_] if sub_ is not None else MI_
        ki_all = jnp.asarray(tb.kind)[MI_] if (tb.kinds and tb.kind is not None) else None
        on_f_all = on.astype(dt)[..., None]
        mf_sum = (tb.mod_features(MR_, MS_, jnp, ki_all).astype(dt) * on_f_all).sum(-2)
        m_safe = jnp.where(on, m_idx_all, 0)
        e_all = emb_take(emb_rows, m_safe.reshape(-1, MI_.shape[-1])).reshape(MI_.shape + (emb_rows.shape[-1],))
        acc = (e_all.astype(dt) * on_f_all).sum(-2)
        sm = jax.nn.relu(acc + self.m1(mf_sum, dtype=dt)) * M[..., None].astype(dt)
        return (zu.astype(jnp.float32) + sm.astype(jnp.float32)).astype(zu.dtype)


class ItemHead(nnx.Module):
    """Inventory item-use pointer head."""

    def __init__(self, item_dim: int, width: int, ks, item_ctx_dim: int = 3):
        E = 32
        self.phi1 = Linear(item_dim, E, next(ks))
        self.phi2 = Linear(E, E, next(ks))
        self.q1 = Linear(width + item_ctx_dim, E, next(ks))
        self.q2 = Linear(E, E, next(ks), scale=0.01)
        self.none = Linear(E, 1, next(ks), scale=0.01)


def _pointer_logits(query: Array, key_lin: Linear, keys: Array) -> Array:
    """Pointer logit `e . (Wk q) + q . bk` supporting arbitrary leading dims `[..., W]` / `[..., N, W]`."""
    import jax.numpy as jnp
    qk = (query @ key_lin.w[...].T).astype(keys.dtype)
    return (keys * qk[..., None, :]).sum(-1, dtype=jnp.float32) + (query * key_lin.b[...]).sum(-1)[..., None]


class MidLanePolicy(nnx.Module):
    """Full Dota 2 mid-lane policy network (Flax NNX), shared by BC and RL."""

    def __init__(
        self,
        args: ModelArgs,
        key: Array,
        items: int = 0,
        abmod: tuple[int, int] | tuple[()] = (),
        rune_targets: int = 2,
        tables: FeatureTables | None = None,
    ):
        import jax
        import jax.numpy as jnp

        tb = _resolve_tables(tables)
        self.args = args
        self._explicit_tables = tables
        W = args.width
        CW = args.core_width or W
        if args.enc_type != "fast10":
            raise ValueError(f"unsupported enc_type {args.enc_type!r}: the entity encoder is fast10")
        ks = iter([*jax.random.split(key, 40), *jax.random.split(jax.random.fold_in(key, 1), 24)])

        # Input token & global encoders
        self.tok1 = Linear(NF, W, next(ks))
        self.glob = Linear(NG, W, next(ks))
        k_enc = iter(jax.random.split(jax.random.fold_in(key, 9), 64))
        m_lat = max(args.latents, 4)
        self.fast10 = Fast10SpatialEncoder(W, m_lat, max(args.layers, 1), k_enc)
        self.pool = Linear((m_lat + 2) * W, CW, next(ks))

        # Action heads
        self.type_head = Linear(CW, NTYPE, next(ks), scale=0.01)
        self.cell_head = Linear(CW, NCELL, next(ks), scale=0.01)
        self.tgt_q = Linear(CW, W, next(ks), scale=0.01)
        self.tgt_k = Linear(W, W, next(ks))
        self.chg_head = Linear(CW, 1, next(ks), scale=0.01)

        # Optional ability / modifier / KV encoders + cast heads
        self.has_abmod = bool(abmod)
        if abmod:
            nab, nmod = abmod
            if tb.has_kv:
                self.hkv = Linear(tb.k_hkv, W, next(ks), scale=0.1)
                self.hemb = nnx.Param(jnp.zeros((tb.n_heroes_rows, W)))
                self.ukv = Linear(tb.k_ukv, W, next(ks), scale=0.1)
            else:
                self.hkv = self.hemb = self.ukv = None
            self.ab1 = Linear(tb.ka_dyn, W, next(ks))
            self.ab1_kv = Linear(tb.k_abkv, W, next(ks), scale=0.1) if tb.k_abkv > 0 else None
            self.abemb = nnx.Param(jnp.zeros((nab, W)))
            self.qs = Linear(CW, W, next(ks), scale=0.01)
            self.ks_ = Linear(W, W, next(ks))
            self.cs = Linear(W, CW, next(ks), scale=0.01)
            self.qu = Linear(CW, W, next(ks), scale=0.01)
            self.ku = Linear(W, W, next(ks))
            self.ccell = Linear(CW, NCELL, next(ks), scale=0.01)
            km = jax.random.split(jax.random.fold_in(key, 6))
            self.abmax_o = Linear(W, W, km[0])
            self.abmax_t = Linear(W, W, km[1])
            self.mod = (
                ModifierEncoder(nmod, W, ks)
                if nmod
                else None
            )
        else:
            self.hkv = self.hemb = self.ukv = None
            self.ab1 = self.ab1_kv = self.abemb = None
            self.qs = self.ks_ = self.cs = self.qu = self.ku = self.ccell = None
            self.abmax_o = self.abmax_t = self.mod = None

        # Optional inventory encoder & item-use head
        if items:
            self.inv1 = Linear(items, W, next(ks))
            self.inv2 = Linear(W, W, next(ks))
            self.ih = ItemHead(items, CW, ks, item_ctx_dim=tb.item_ctx_dim)
        else:
            self.inv1 = self.inv2 = self.ih = None

        # Causal temporal core
        k2 = iter(jax.random.split(jax.random.fold_in(key, 2), max(64, 4 * args.tattn)))
        k_res = (iter(jax.random.split(jax.random.fold_in(key, 22), max(4, 4 * args.tattn)))
                 if (args.core_moe == "hero_r16_both" or args.core_moe in _SWIGLU_MULT) else None)
        n_heroes = tb.n_heroes_rows if tb.has_kv else 1
        tattn_heads = resolve_tattn_heads(CW, args.tattn_heads)
        self.temporal = (TemporalCore(CW, args.tattn, tattn_heads, k2, core_moe=args.core_moe,
                                      n_heroes=n_heroes, k_res=k_res)
                         if args.tattn else None)

        # Rune-spot target keys
        self.remb = (
            nnx.Param(jax.random.normal(jax.random.fold_in(key, 5), (rune_targets, W)))
            if rune_targets
            else None
        )

    def init_cache(self, batch_size: int) -> KVCache:
        """Allocate an HBM ring-buffer KV cache for `batch_size` concurrent rollout slots."""
        if self.temporal is None:
            raise ValueError("MidLanePolicy has no temporal core (args.tattn == 0)")
        return self.temporal.init_cache(batch_size, self.args.band)

    def _encode_spatial(
        self,
        X: Array,
        G: Array,
        M: Array,
        dtype: Any,
        compact: int,
        inv: tuple[Array, Array] | None,
        abmod: tuple,
        layout: str | None,
        tables: FeatureTables | None,
    ) -> tuple[Array, Array, Array]:
        """Run the spatial encoder on `[B, T, ...]` inputs -> `(s [B, T, W], ent [B, T, U, W], abt [B, T, NSLOT, W])`."""
        import jax
        import jax.numpy as jnp

        tb = _resolve_tables(tables if tables is not None else self._explicit_tables)
        W = self.tok1.w[...].shape[1]
        X0 = X
        X = X.astype(dtype or jnp.float32)
        if dtype is not None:
            G = G.astype(dtype)

        B, T, U, _ = X.shape
        NA_ = abmod[3].shape[2]

        # Global token (+ optional inventory sum)
        gp_ = self.glob(G.reshape(B * T, -1), dtype=dtype)
        if inv is not None and self.inv1 is not None and self.inv2 is not None:
            Fi, occ = inv
            gi = (
                self.inv2(jax.nn.relu(self.inv1(Fi.astype(dtype or jnp.float32), dtype=dtype)), dtype=dtype)
                * occ[..., None]
            ).sum(2)
            gp_ = (gp_.astype(jnp.float32) + gi.astype(jnp.float32).reshape(gp_.shape)).astype(gp_.dtype)

        ab_dt = dtype or jnp.float32
        a_dyn = abmod[3].astype(ab_dt)
        ai_4 = abmod[4].astype(jnp.int32)
        am_4 = abmod[5]
        ks_ep = abmod[7][:, -1].astype(jnp.int32)
        za = self.ab1(a_dyn, dtype=dtype)
        abemb = self.abemb[...].astype(ab_dt)
        if self.ab1_kv is not None and tb.abkv_s is not None:
            kv_raw = tb.kv_cols(a_dyn, ai_4, jnp, ks_ep[:, None, None]).astype(ab_dt)
            za = za + self.ab1_kv(kv_raw, dtype=dtype)
        ai_safe = jnp.where(am_4, jnp.maximum(ai_4, 0), 0)
        if jax.default_backend() == "tpu":
            oh_a = jax.nn.one_hot(ai_safe, abemb.shape[0], dtype=ab_dt)
            ab_e = jnp.einsum("...r,rw->...w", oh_a, abemb, preferred_element_type=jnp.float32).astype(ab_dt)
        else:
            ab_e = emb_take(abemb, ai_safe.reshape(-1, 1))[:, 0].reshape(B, T, NA_, W).astype(ab_dt)
        ha = jax.nn.relu(za + ab_e).reshape(B * T, 2, NA_ // 2, W) * am_4.reshape(B * T, 2, NA_ // 2, 1).astype(ab_dt)
        abt = ha[:, 0].reshape(B, T, NA_ // 2, W)
        pm_ = ha.max(2)
        vo_, vt_ = self.abmax_o(pm_[:, 0], dtype=dtype), self.abmax_t(pm_[:, 1], dtype=dtype)

        if self.mod is not None and (abmod[0].dtype == jnp.uint32 or jax.default_backend() == "tpu"):
            keep_ = tb.keep_array
            emb_rows = (self.mod.emb[...][jnp.asarray(keep_)] if keep_ is not None else self.mod.emb[...]).astype(ab_dt)
            if abmod[0].dtype == jnp.uint32:
                bits = abmod[0]
                mf_sum = abmod[1].astype(ab_dt)
            else:
                MI_ = abmod[0].astype(jnp.int32)
                MR_, MS_ = abmod[1], abmod[2]
                on = (MI_ > 0) & M[..., None]
                sub_ = tb.sub_array(self.mod.emb[...].shape[0])
                m_idx_all = jnp.asarray(sub_)[MI_] if sub_ is not None else MI_
                ki_all = jnp.asarray(tb.kind)[MI_] if (tb.kinds and tb.kind is not None) else None
                mf_sum = (tb.mod_features(MR_, MS_, jnp, ki_all).astype(ab_dt) * on.astype(ab_dt)[..., None]).sum(-2)
                n_words = (emb_rows.shape[0] + 31) // 32
                m_u = m_idx_all.astype(jnp.uint32)
                w_idx = m_u >> jnp.uint32(5)
                b_msk = jnp.uint32(1) << (m_u & jnp.uint32(31))
                bits = jnp.stack(
                    [jnp.bitwise_or.reduce(jnp.where((w_idx == wi) & on, b_msk, jnp.uint32(0)), axis=-1) for wi in range(n_words)],
                    axis=-1,
                )
            n_bits = bits.shape[-1] * 32
            shifts = jnp.arange(32, dtype=jnp.uint32)
            mb = ((bits[..., None] >> shifts) & jnp.uint32(1)).reshape(*bits.shape[:-1], n_bits).astype(ab_dt)
            emb_pad = jnp.pad(emb_rows, ((0, max(0, n_bits - emb_rows.shape[0])), (0, 0)))[:n_bits]
            u_cat = jnp.concatenate([X, mf_sum, mb], axis=-1)
            w_cat = jnp.concatenate([
                self.tok1.w[...].astype(ab_dt),
                self.mod.m1.w[...].astype(ab_dt),
                emb_pad,
            ], axis=0)
            b_cat = self.tok1.b[...].astype(ab_dt) + self.mod.m1.b[...].astype(ab_dt)
            zu = jnp.dot(u_cat, w_cat, preferred_element_type=jnp.float32).astype(ab_dt) + b_cat
        else:
            zu = self.tok1(X, dtype=dtype)
            if self.mod is not None:
                zu = self.mod.call_bag_fast(abmod, M, zu, dtype=dtype, tables=tb)

        our_vec = vo_.reshape(B, T, 1, W).astype(ab_dt)
        thr_vec = vt_.reshape(B, T, 1, W).astype(ab_dt)
        if self.hkv is not None and self.hemb is not None and self.ukv is not None:
            hi = abmod[7].astype(jnp.int32)
            htab = self.hemb[...][None].astype(ab_dt) + self.hkv(jnp.asarray(tb.hkv_s), dtype=dtype)
            h_our = htab[ks_ep, hi[:, 0]][:, None, None, :] * (hi[:, 0] > 0)[:, None, None, None].astype(ab_dt)
            h_thr = htab[ks_ep, hi[:, 1]][:, None, None, :] * (hi[:, 1] > 0)[:, None, None, None].astype(ab_dt)
            our_vec = our_vec + h_our
            thr_vec = thr_vec + h_thr
            utab = self.ukv(jnp.asarray(tb.ukv_s), dtype=dtype)
            ut = tb.unit_type(X, jnp, ks_ep[:, None, None])
            oh_u = jax.nn.one_hot(ut, utab.shape[1], dtype=ab_dt)
            uz_ = jnp.einsum("btur,brw->btuw", oh_u, utab[ks_ep], preferred_element_type=jnp.float32).astype(ab_dt) * (ut > 0)[..., None].astype(ab_dt)
            zu = zu + uz_
        m_our = (X0[..., 0] > 0.5)[..., None]
        m_thr = their_seen(X0)[..., None]
        hero_bcast = jnp.where(m_our, our_vec, jnp.where(m_thr, thr_vec, jnp.zeros((), ab_dt)))
        hu = jax.nn.relu(zu + hero_bcast) * M[..., None].astype(ab_dt)
        hg = jax.nn.relu(gp_).reshape(B, T, W).astype(ab_dt)
        pooled, ent = self.fast10(hg, hu, M, dtype=dtype)

        s = jax.nn.relu(self.pool(pooled, dtype=dtype)).astype(jnp.float32)
        return s, ent, abt

    def decode_heads(self, core: Array, ent: Array, abt: Array, M: Array, abmod: tuple) -> PolicyOutputs:
        """Compute primary action head logits from `(core, ent, abt)` for either `[B, T, ...]` or `[B, ...]`."""
        import jax.numpy as jnp

        scale = 1.0 / math.sqrt(self.args.width)
        qv_ = self.tgt_q(core)
        tgt = jnp.where(M, _pointer_logits(qv_, self.tgt_k, ent) * scale, -1e9)
        if self.remb is not None:
            lead = core.shape[:-1]
            re_ = jnp.broadcast_to(self.remb[...].astype(jnp.float32), lead + tuple(self.remb[...].shape))
            tgt = jnp.concatenate([tgt, _pointer_logits(qv_, self.tgt_k, re_) * scale], -1)

        zs = jnp.where(
            can_issue(abmod[3], abmod[5]),
            _pointer_logits(self.qs(core), self.ks_, abt) * scale,
            -1e9,
        )
        return PolicyOutputs(
            type_logits=self.type_head(core),
            cell_logits=self.cell_head(core),
            target_logits=tgt,
            gate_logit=self.chg_head(core)[..., 0],
            cast_slot_logits=zs,
            core=core,
            ent=ent.astype(jnp.float32),
            abt=abt.astype(jnp.float32),
        )

    def cast_target_logits(
        self,
        core: Array,
        ent: Array,
        abt: Array,
        M: Array,
        cast_slot: Array,
    ) -> tuple[Array, Array]:
        """Compute `(cast_unit_logits [..., U], cast_cell_logits [..., NCELL])` conditioned on `cast_slot [...]`."""
        import jax.numpy as jnp

        n_slot = abt.shape[-2]
        slot_ = jnp.clip(cast_slot, 0, n_slot - 1).astype(jnp.int32)
        chosen = jnp.take_along_axis(abt, slot_[..., None, None], axis=-2)[..., 0, :].astype(jnp.float32)
        cond = core + self.cs(chosen)
        qu_ = self.qu(cond)
        scale = 1.0 / math.sqrt(self.args.width)
        unit_logits = jnp.where(M, _pointer_logits(qu_, self.ku, ent) * scale, -1e9)
        cell_logits = self.ccell(cond)
        return unit_logits, cell_logits

    def _hero_expert_ids(self, abmod: tuple | None) -> tuple[Array | None, Array | None]:
        if self.args.core_moe != "hero_r16_both" or abmod is None:
            return None, None
        import jax.numpy as jnp
        hi_m = abmod[7].astype(jnp.int32)
        return hi_m[:, 0], hi_m[:, 1]

    def forward(
        self,
        X: Array,
        G: Array,
        M: Array,
        attn: str = "einsum",
        dtype: Any = None,
        compact: int = 0,
        inv: tuple[Array, Array] | None = None,
        abmod: tuple | None = None,
        layout: str | None = None,
        tables: FeatureTables | None = None,
    ) -> PolicyOutputs:
        """Structured sequence forward `[B, T, ...]` -> `PolicyOutputs` (clean entry point for RL/BC)."""
        s, ent, abt = self._encode_spatial(X, G, M, dtype, compact, inv, abmod, layout, tables)
        eid, eid2 = self._hero_expert_ids(abmod)
        core = (self.temporal(s, M, self.args.band, attn, expert_id=eid, expert_id2=eid2)
                if self.temporal is not None else s)
        return self.decode_heads(core, ent, abt, M, abmod)

    def step(
        self,
        X: Array,
        G: Array,
        M: Array,
        cache: KVCache,
        dtype: Any = None,
        inv: tuple[Array, Array] | None = None,
        abmod: tuple | None = None,
        tables: FeatureTables | None = None,
    ) -> tuple[PolicyOutputs, KVCache]:
        """Single-step rollout forward `[B, ...]` using dense layout and HBM ring-buffer `KVCache`.

        Inputs have no time axis `T`:
          - `X`: `[B, U, NF]`, `G`: `[B, NG]`, `M`: `[B, U]`
          - `inv`: `(Fi [B, 9, F_inv], occ [B, 9])` or `None`
          - `abmod`: `(MI [B, U, K], MR [B, U, K], MS [B, U, K], A [B, NA, KA], AI [B, NA], AM [B, NA], ..., HI [B, 3])`
        """

        X_seq = X[:, None]
        G_seq = G[:, None]
        M_seq = M[:, None]
        inv_seq = (inv[0][:, None], inv[1][:, None]) if inv is not None else None
        # Add T=1 axis to per-step entries of abmod (indices 0..5); keep episode-level metadata (index 7: hi) as [B, ...]
        abmod_seq = tuple(
            (arr[:, None] if (i < 6 and arr is not None) else arr)
            for i, arr in enumerate(abmod)
        )
        s_seq, ent_seq, abt_seq = self._encode_spatial(
            X_seq, G_seq, M_seq, dtype=dtype, compact=0, inv=inv_seq, abmod=abmod_seq, layout="dense", tables=tables
        )
        s_step = s_seq[:, 0]
        ent_step = ent_seq[:, 0]
        abt_step = abt_seq[:, 0]
        step_valid = M.any(-1)

        if self.temporal is not None:
            eid, eid2 = self._hero_expert_ids(abmod)
            core_step, new_cache = self.temporal.step(s_step, step_valid, cache, expert_id=eid, expert_id2=eid2)
        else:
            core_step, new_cache = s_step, cache

        out = self.decode_heads(core_step, ent_step, abt_step, M, abmod)
        return out, new_cache

    def __call__(
        self,
        X: Array,
        G: Array,
        M: Array,
        attn: str = "einsum",
        dtype: Any = None,
        compact: int = 0,
        with_core: bool = False,
        with_ent: bool = False,
        inv: tuple[Array, Array] | None = None,
        abmod: tuple | None = None,
        cast_slot: Array | None = None,
        layout: str | None = None,
        tables: FeatureTables | None = None,
    ) -> tuple:
        """Legacy tuple-returning forward for 100% backwards compatibility with `dotabc`."""
        po = self.forward(
            X, G, M, attn=attn, dtype=dtype, compact=compact, inv=inv, abmod=abmod, layout=layout, tables=tables
        )
        unit_logits, cell_logits = self.cast_target_logits(po.core, po.ent, po.abt, M, cast_slot)
        out: tuple = (
            po.type_logits,
            po.cell_logits,
            po.target_logits,
            po.gate_logit,
            (po.cast_slot_logits, unit_logits, cell_logits),
        )
        if with_core:
            out += (po.core,)
        if with_ent:
            out += (po.ent,)
        return out


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def cast_label_ok(A: Array, AM: Array, Ys: Array, xp: ModuleType) -> Array:
    """Which cast labels the policy can express: none (Ys < 0) or an issuable slot."""
    k = can_issue(A, AM)
    NS = k.shape[-1]
    return (Ys < 0) | xp.take_along_axis(k, xp.clip(Ys, 0, NS - 1)[..., None].astype(xp.int32), -1)[..., 0]


def cast_none_mask(A: Array, AM: Array) -> Array:
    """Steps with no ability slot available (CAST logit masked)."""
    return ~can_issue(A, AM).any(-1)


def type_weights(Yg: Array, V: Array, CW: Array) -> Array:
    """Type loss weight per step: order-step weight, 0 on invalid and masked labels."""
    return V * CW * (Yg != LABEL_MASKED)


def cell_loss_terms(lc: Array, Yc: Array) -> Array:
    """Move-cell cross-entropy per step."""
    import jax
    import jax.numpy as jnp
    lp = jax.nn.log_softmax(lc, -1)
    return -jnp.take_along_axis(lp, jnp.maximum(Yc, 0)[..., None], -1)[..., 0]


def cell_dir_logp(lc: Array, yc: Array) -> Array:
    """log p(label direction) with radius marginalised out."""
    import jax
    import jax.numpy as jnp
    lp = jax.nn.log_softmax(lc.astype(jnp.float32), -1).reshape(*lc.shape[:-1], NDIR, len(RADII))
    d = jnp.maximum(yc, 0) // len(RADII)
    return jax.scipy.special.logsumexp(jnp.take_along_axis(lp, d[..., None, None], -2)[..., 0, :], -1)
