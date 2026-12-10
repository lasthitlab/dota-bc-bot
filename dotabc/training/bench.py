"""Zero-data synthetic microbenchmarks for Colab GPU / TPU / CPU iteration.

Measures the key pipeline components independently without needing any real dataset files:
  1. data        Synthetic Track-Delta stream gather (CPU), H2D transfer, and on-device JIT expand().
  2. forward     MidLanePolicy forward pass (compile time, ms/step, crops/s, game-steps/s).
  3. train       Full forward + 6-head loss + value_and_grad + AdamW update (single step & lax.scan chunk).

Usage:
    python scripts/bench.py --config configs/w64.json --batch 64 --iters 20
    python scripts/bench.py --config configs/w384.json --batch 64 --parts forward,train --json bench.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from dotabc.consts import ABILITIES, MAXU, NCELL, NF, NG, NSPOT_G, NTYPE
from dotabc.data import features as inputs, streams
from dotabc.labels.convert import encode_table
from dotabc.models import attention as kernel, policy as model
from dotabc.models.policy import Cap, MidLanePolicy, ModelArgs
from dotabc.training.train import MOD_SUBSET, TrainArgs, adam_step, lr_at, make_loss

ROOT = Path(__file__).resolve().parents[2]


def _setup_tables(kv_sets: str, mod_vocab: Path) -> None:
    inputs.set_subset(mod_vocab)
    inputs.set_kv_sets([tuple(s.split("=", 1)) for s in kv_sets.split(",")])


def _sync(x: Any) -> Any:
    import jax
    return jax.block_until_ready(x)


def _time_fn(fn, warmup: int, iters: int) -> tuple[float, float, float]:
    """Return (compile_plus_first_s, median_ms, mean_ms)."""
    t0 = time.perf_counter()
    _sync(fn())
    first_s = time.perf_counter() - t0
    for _ in range(max(0, warmup - 1)):
        _sync(fn())
    times = []
    for _ in range(iters):
        ta = time.perf_counter()
        _sync(fn())
        times.append((time.perf_counter() - ta) * 1000.0)
    return first_s, float(np.median(times)), float(np.mean(times))


# ---------------------------------------------------------------------------
# 1. Synthetic Track Store & data-loading benchmark
# ---------------------------------------------------------------------------

def _make_synthetic_store(n_blocks: int, T_blk: int = 301, units_per_step: int = 12, mods_per_unit: int = 2, seed: int = 0) -> dict:
    """Synthesize an in-memory Track-Delta stream store with realistic mid-lane density."""
    rng = np.random.default_rng(seed)
    E = n_blocks
    # Build u table: E blocks x T_blk steps x units_per_step rows
    n_u = E * T_blk * units_per_step
    u_ep = np.repeat(np.arange(E, dtype=np.int64), T_blk * units_per_step)
    u_step = np.tile(np.repeat(np.arange(T_blk, dtype=np.int64), units_per_step), E)
    ents = np.concatenate(([-1, -2], np.arange(1, units_per_step - 1, dtype=np.int64)))
    u_ent = np.tile(ents, E * T_blk)
    u_cols = streams.TABLES["u"][1]
    u_vals = np.zeros((n_u, len(u_cols)), np.int16)
    # Realistic slow-changing positions & HP
    u_vals[:, u_cols.index("kind")] = np.tile(np.array([0, 1] + [2] * (units_per_step - 2), np.int16), E * T_blk)
    u_vals[:, u_cols.index("side")] = np.tile(np.array([0, 1] + [0, 1] * ((units_per_step - 2) // 2), np.int16)[:units_per_step], E * T_blk)
    u_vals[:, u_cols.index("seen")] = 1
    u_vals[:, u_cols.index("hp")] = 255
    u_vals[:, u_cols.index("x")] = rng.integers(-800, 800, size=n_u, dtype=np.int16)
    u_vals[:, u_cols.index("y")] = rng.integers(-800, 800, size=n_u, dtype=np.int16)
    u_vals[:, u_cols.index("wx")] = u_vals[:, u_cols.index("x")]
    u_vals[:, u_cols.index("wy")] = u_vals[:, u_cols.index("y")]
    Su, cu = encode_table(u_ep, u_step, [u_ent], u_vals, E, "units")

    # m table: sparse modifiers on first 2 units
    n_m = E * T_blk * 2 * mods_per_unit
    m_ep = np.repeat(np.arange(E, dtype=np.int64), T_blk * 2 * mods_per_unit)
    m_step = np.tile(np.repeat(np.arange(T_blk, dtype=np.int64), 2 * mods_per_unit), E)
    m_ut = np.tile(np.repeat(np.arange(2, dtype=np.int64), mods_per_unit), E * T_blk)
    m_mod = np.tile(np.arange(1, mods_per_unit + 1, dtype=np.int16), E * T_blk * 2)
    m_vals = np.stack([np.full(n_m, 50, np.int16), np.ones(n_m, np.int16)], 1)
    Sm, cm = encode_table(m_ep, m_step, [m_ut, m_mod], m_vals, E, "mods", 2)

    # a table: 6 ability slots for our hero
    n_a = E * T_blk * 6
    a_ep = np.repeat(np.arange(E, dtype=np.int64), T_blk * 6)
    a_step = np.tile(np.repeat(np.arange(T_blk, dtype=np.int64), 6), E)
    a_who = np.zeros(n_a, np.int64)
    a_slot = np.tile(np.arange(6, dtype=np.int64), E * T_blk)
    a_vals = np.zeros((n_a, len(streams.ACOLS)), np.int16)
    a_vals[:, 0] = np.tile(np.arange(1, 7, dtype=np.int16), E * T_blk)
    a_vals[:, 1] = 1
    a_vals[:, 5] = 1
    Sa, ca = encode_table(a_ep, a_step, [a_who, a_slot], a_vals, E, "abil", len(streams.ACOLS))

    # g and h tables: 1 row per (block, step)
    n_g = E * T_blk
    g_ep = np.repeat(np.arange(E, dtype=np.int64), T_blk)
    g_step = np.tile(np.arange(T_blk, dtype=np.int64), E)
    g_vals = np.zeros((n_g, len(streams.TABLES["g"][1])), np.int16)
    Sg, cg = encode_table(g_ep, g_step, [], g_vals, E, "ground", len(streams.TABLES["g"][1]))
    h_vals = np.zeros((n_g, len(streams.TABLES["h"][1])), np.int16)
    Sh, ch = encode_table(g_ep, g_step, [], h_vals, E, "hist", len(streams.TABLES["h"][1]))

    # Append empty block
    z = np.zeros((1, 5), np.int64)
    S = {
        "tables": {
            "u": (Su, np.vstack([cu, z])),
            "m": (Sm, np.vstack([cm, z])),
            "a": (Sa, np.vstack([ca, z])),
            "g": (Sg, np.vstack([cg, z])),
            "h": (Sh, np.vstack([ch, z])),
        },
        "meta": {"hi": np.zeros((E + 1, 3), np.int32)},
        "T": T_blk,
        "E": E + 1,
        "pmax": int(-(-units_per_step // 8) * 8),
    }
    return S


def bench_data(batch: int, T: int, warmup: int, iters: int) -> dict[str, Any]:
    import jax
    n_blocks = max(batch * 2, 64)
    S = _make_synthetic_store(n_blocks, T_blk=T + 1)
    ids = np.arange(batch, dtype=np.int64)
    cap = streams.caps(S, batch)
    tabs = streams.tables_dev()
    hi = np.zeros((batch, 3), np.int32)
    hi[:, 0], hi[:, 1], hi[:, 2] = 1, 2, 0
    rad = np.ones(batch, np.int8)

    # 1. Host gather
    t0 = time.perf_counter()
    P = streams.gather(S, ids, cap)
    gather_first = time.perf_counter() - t0
    g_times = []
    for _ in range(iters):
        ta = time.perf_counter()
        P = streams.gather(S, ids, cap)
        g_times.append((time.perf_counter() - ta) * 1000.0)
    gather_ms = float(np.median(g_times))

    # Pack into flat tuple for device_put
    flat_host = tuple(P[f"{k}.{s_}"] for k in streams.TABLES for s_ in streams.STREAMS) + tuple(
        P["cnt"][k] for k in streams.TABLES
    )
    nbytes = sum(x.nbytes for x in flat_host)

    # 2. Host -> Device transfer
    _, h2d_ms, _ = _time_fn(lambda: tuple(jax.device_put(x) for x in flat_host), warmup, iters)

    # 3. On-device JIT streams.expand
    import jax.numpy as jnp
    ncap = {k: int(cap[k][2]) for k in streams.TABLES}
    pmax = S["pmax"]
    P_arrs = {
        **P,
        "div": streams.div_tables(),
        "blk": {
            "c": np.arange(batch, dtype=np.int32),
            "base": np.zeros(batch, dtype=np.int32),
            "mf": np.zeros(batch, dtype=np.int32),
            "first": np.arange(batch, dtype=np.int32),
            "s0": np.full(batch, -1, dtype=np.int32),
        },
        "meta": {"hi": hi, "rad": rad},
    }
    P_dev = jax.tree_util.tree_map(lambda v: jax.device_put(v) if isinstance(v, np.ndarray) else v, P_arrs)
    expand_fn = lambda Pd: streams.expand(
        {**Pd, "blk": {**Pd["blk"], "T": T}, "ncap": ncap, "pmax": pmax, "spec": streams.TABLES},
        batch, T, tabs, jnp, decode={"world": False},
    )
    expand_jit = jax.jit(expand_fn)
    exp_compile, exp_ms, _ = _time_fn(lambda: expand_jit(P_dev), warmup, iters)

    out = {
        "batch": batch,
        "T": T,
        "packed_mb": round(nbytes / (1 << 20), 2),
        "gather_ms": round(gather_ms, 2),
        "gather_crops_s": round(batch / (gather_ms / 1000.0), 1),
        "h2d_ms": round(h2d_ms, 2),
        "h2d_mb_s": round((nbytes / (1 << 20)) / max(h2d_ms / 1000.0, 1e-6), 1),
        "expand_compile_s": round(exp_compile, 2),
        "expand_ms": round(exp_ms, 2),
        "expand_crops_s": round(batch / (exp_ms / 1000.0), 1),
    }

    # 4. On accelerators (TPU/GPU), also benchmark Host-CPU expand + expanded H2D transfer
    if jax.default_backend() != "cpu":
        cpu_dev = jax.devices("cpu")[0]
        P_cpu = jax.tree_util.tree_map(lambda v: jax.device_put(v, cpu_dev) if isinstance(v, np.ndarray) else v, P_arrs)
        expand_cpu = jax.jit(expand_fn, backend="cpu")
        cpu_compile, cpu_ms, _ = _time_fn(lambda: expand_cpu(P_cpu), warmup, max(3, iters // 2))
        exp_host = jax.tree_util.tree_map(np.asarray, expand_cpu(P_cpu))
        exp_mb = sum(x.nbytes for x in jax.tree_util.tree_leaves(exp_host)) / (1 << 20)
        _, exp_h2d_ms, _ = _time_fn(lambda: jax.tree_util.tree_map(jax.device_put, exp_host), warmup, iters)
        out.update({
            "cpu_expand_compile_s": round(cpu_compile, 2),
            "cpu_expand_ms": round(cpu_ms, 2),
            "expanded_mb": round(exp_mb, 2),
            "expanded_h2d_ms": round(exp_h2d_ms, 2),
            "expanded_h2d_mb_s": round(exp_mb / max(exp_h2d_ms / 1000.0, 1e-6), 1),
        })
    return out


# ---------------------------------------------------------------------------
# 2. Synthetic model forward & train_step benchmarks
# ---------------------------------------------------------------------------

def _resolve_in_dtype(flag: str):
    import jax.numpy as jnp
    return jnp.float16 if flag == "f16" else jnp.bfloat16


def _make_synthetic_batch(
    batch: int, T: int, units_active: int = 12, mods_active: int = 2, seed: int = 0, in_dtype=None,
):
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    f16 = in_dtype if in_dtype is not None else _resolve_in_dtype("auto")

    X = jnp.asarray(rng.normal(0, 0.3, (batch, T, MAXU, NF)), f16)
    G = jnp.asarray(rng.normal(0, 0.3, (batch, T, NG)), jnp.float32)
    M_np = np.zeros((batch, T, MAXU), bool)
    M_np[:, :, :units_active] = True
    M = jnp.asarray(M_np)

    # Labels
    Yt = jnp.asarray(rng.integers(0, NTYPE, (batch, T)), jnp.int8)
    Yg = jnp.asarray(rng.integers(-1, units_active, (batch, T)), jnp.int16)
    Yc = jnp.asarray(rng.integers(-1, NCELL, (batch, T)), jnp.int16)
    V = jnp.ones((batch, T), bool)
    CW = (Yt != 0).astype(jnp.float32)

    # Items (II, ID, IY, IM)
    S_SLOTS = inputs.S_SLOTS
    II = jnp.asarray(rng.integers(0, 10, (batch, T, S_SLOTS)), jnp.int16)
    ID = jnp.asarray(rng.uniform(0, 1, (batch, T, S_SLOTS, inputs.ND)), jnp.float32)
    IY = jnp.full((batch, T), -1, jnp.int8)
    IM = jnp.full((batch, T), 400.0, jnp.float32)
    IT = (II, ID, IY, IM)

    # Abilities & modifiers (MI, MR, MS, A, AI, AM, Ys, Yu, Yq, HI)
    KMOD = inputs.KMOD
    MI_np = np.zeros((batch, T, MAXU, KMOD), np.int16)
    MI_np[:, :, :units_active, :mods_active] = rng.integers(1, 50, (batch, T, units_active, mods_active), np.int16)
    MI = jnp.asarray(MI_np)
    MR = jnp.ones((batch, T, MAXU, KMOD), f16)
    MS = jnp.ones((batch, T, MAXU, KMOD), f16)

    NA = streams.NA
    A = jnp.zeros((batch, T, NA, inputs.ka()), f16)
    AI = jnp.ones((batch, T, NA), jnp.int16)
    AM_np = np.zeros((batch, T, NA), bool)
    AM_np[:, :, :4] = True
    AM_np[:, :, 6:10] = True
    AM = jnp.asarray(AM_np)
    Ys = jnp.full((batch, T), -1, jnp.int8)
    Yu = jnp.full((batch, T), -1, jnp.int16)
    Yq = jnp.full((batch, T), -1, jnp.int16)
    HI = jnp.zeros((batch, 3), jnp.int32).at[:, 0].set(1).at[:, 1].set(2)
    ABM = (MI, MR, MS, A, AI, AM, Ys, Yu, Yq, HI)

    tok_cap = int(-(-(batch * T * (units_active + 1)) // 8192) * 8192)
    pair_cap = int(-(-(batch * T * units_active * mods_active) // 8192) * 8192)
    unit_cap = int(-(-(batch * T * units_active) // 8192) * 8192)
    cap = Cap(tok_cap, pair_cap, unit_cap)
    return (X, G, M, Yt, Yg, Yc, V, CW, IT, ABM, cap)


def bench_model(
    ma: ModelArgs,
    batch: int,
    T: int,
    stream_chunk: int,
    attn_flag: str,
    warmup: int,
    iters: int,
    run_forward: bool,
    run_train: bool,
    in_dtype_flag: str = "auto",
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from flax import nnx

    in_dtype = _resolve_in_dtype(in_dtype_flag)
    X, G, M, Yt, Yg, Yc, V, CW, IT, ABM, cap = _make_synthetic_batch(batch, T, in_dtype=in_dtype)
    backend = jax.default_backend()
    attn_mode = kernel.select(attn_flag, backend, np.asarray(M))
    cdt = jnp.bfloat16

    policy = MidLanePolicy(
        ma, jax.random.PRNGKey(0),
        items=inputs.ITEM_TABS[0].shape[2] + inputs.ND,
        abmod=(len(ABILITIES) + 1, len(inputs.vocab())),
        rune_targets=NSPOT_G,
    )
    graphdef, state = nnx.split(policy, nnx.Param)
    n_params = int(sum(np.size(v) for v in jax.tree_util.tree_leaves(state)))
    res: dict[str, Any] = {
        "params": n_params,
        "attn_mode": attn_mode,
        "in_dtype": str(in_dtype),
        "cap": [int(cap), cap.pairs, cap.units],
    }

    if run_forward:
        @jax.jit
        def fwd_step(st):
            net = nnx.merge(graphdef, st)
            return net(
                X, G, M, attn=attn_mode, dtype=cdt, compact=cap, with_core=True,
                inv=inputs.item_feats(G, IT[0], IT[1], ABM[9][:, 2:3])[:2],
                abmod=(*ABM[:7], ABM[9]), cast_slot=ABM[6],
            )[0]

        c_s, med_ms, mean_ms = _time_fn(lambda: fwd_step(state), warmup, iters)
        res["forward"] = {
            "compile_s": round(c_s, 2),
            "median_ms": round(med_ms, 2),
            "mean_ms": round(mean_ms, 2),
            "crops_s": round(batch / (med_ms / 1000.0), 1),
            "game_steps_s": round(batch * T / (med_ms / 1000.0), 0),
        }

    if run_train:
        a = TrainArgs(model=ma, batch=batch, stream_chunk=stream_chunk, steps=20000).resolved()
        nmask = jnp.asarray([-1e9 if k == 0 else 0.0 for k in range(NTYPE)], jnp.float32)

        class _DummyData:
            attn = attn_mode

        loss_fn = make_loss(a, _DummyData(), graphdef, nmask, len(IT), cdt)
        sched = lambda t: lr_at(t, a.lr, a.warmup, a.steps)
        decay = jax.tree_util.tree_map_with_path(
            lambda path, _: any(getattr(e, "key", getattr(e, "name", None)) == "w" for e in path[-2:]),
            state,
        )
        opt_st = (jax.tree_util.tree_map(jnp.zeros_like, state), jax.tree_util.tree_map(jnp.zeros_like, state), 0)
        rest = (*IT, *ABM)

        @jax.jit
        def train_one(p_st, o_st):
            (loss, _), gr = jax.value_and_grad(loss_fn, has_aux=True)(p_st, X, G, M, Yt, Yg, Yc, V, CW, *rest, cap=cap)
            p_st, o_st = adam_step(p_st, o_st, gr, sched, 0.9, 0.999, a.adamw, decay)
            return p_st, o_st, loss

        cur = [state, opt_st]

        def _call_one():
            cur[0], cur[1], l = train_one(cur[0], cur[1])
            return l

        c_s, med_ms, mean_ms = _time_fn(_call_one, warmup, iters)
        res["train_step"] = {
            "compile_s": round(c_s, 2),
            "median_ms": round(med_ms, 2),
            "mean_ms": round(mean_ms, 2),
            "crops_s": round(batch / (med_ms / 1000.0), 1),
            "game_steps_s": round(batch * T / (med_ms / 1000.0), 0),
            "est_20k_min": round(20000 * (med_ms / 1000.0) / 60.0, 1),
        }

    return res


# ---------------------------------------------------------------------------
# 3. End-to-end overlapped Host-CPU prefetch + device train_step benchmark
# ---------------------------------------------------------------------------

def bench_pipeline(
    ma: ModelArgs,
    batch: int,
    T: int,
    stream_chunk: int,
    attn_flag: str,
    warmup: int,
    iters: int,
    in_dtype_flag: str = "auto",
    prefetch_workers: int = 2,
) -> dict[str, Any]:
    """Measure end-to-end throughput with Host-CPU expand + async H2D overlapped with device train_step."""
    import jax
    import jax.numpy as jnp
    from flax import nnx

    in_dtype = _resolve_in_dtype(in_dtype_flag)
    X0, G0, M0, Yt, Yg, Yc, V, CW, IT, ABM, cap = _make_synthetic_batch(batch, T, in_dtype=in_dtype)
    backend = jax.default_backend()
    attn_mode = kernel.select(attn_flag, backend, np.asarray(M0))
    cdt = jnp.bfloat16

    # Synthetic store for real host gather + CPU expand
    n_blocks = max(batch * 2, 64)
    S = _make_synthetic_store(n_blocks, T_blk=T + 1)
    ids = np.arange(batch, dtype=np.int64)
    cap_s = streams.caps(S, batch)
    tabs = streams.tables_dev()
    ncap = {k: int(cap_s[k][2]) for k in streams.TABLES}
    pmax = S["pmax"]
    div_tab = streams.div_tables()
    hi_np = np.zeros((batch, 3), np.int32)
    hi_np[:, 0], hi_np[:, 1], hi_np[:, 2] = 1, 2, 0
    rad_np = np.ones(batch, np.int8)
    blk_np = {
        "c": np.arange(batch, dtype=np.int32),
        "base": np.zeros(batch, dtype=np.int32),
        "mf": np.zeros(batch, dtype=np.int32),
        "first": np.arange(batch, dtype=np.int32),
        "s0": np.full(batch, -1, dtype=np.int32),
    }

    cpu_dev = jax.devices("cpu")[0]
    expand_cpu = jax.jit(
        lambda Pd: streams.expand(
            {**Pd, "blk": {**Pd["blk"], "T": T}, "ncap": ncap, "pmax": pmax, "spec": streams.TABLES},
            batch, T, tabs, jnp, decode={"world": False},
        ),
        backend="cpu",
    )

    def _produce_cpu():
        P = streams.gather(S, ids, cap_s)
        P_arrs = {**P, "div": div_tab, "blk": blk_np, "meta": {"hi": hi_np, "rad": rad_np}}
        P_cpu = jax.tree_util.tree_map(lambda v: jax.device_put(v, cpu_dev) if isinstance(v, np.ndarray) else v, P_arrs)
        ex = expand_cpu(P_cpu)
        return jax.block_until_ready((
            ex[0].astype(in_dtype),
            ex[1],
            ex[2],
            ex[4],
            ex[5].astype(in_dtype),
            ex[6].astype(in_dtype),
            ex[7].astype(in_dtype),
            ex[8].astype(jnp.int16),
            ex[9],
            ex[10],
        ))

    # Warm up CPU expand JIT before starting threads
    t0 = time.perf_counter()
    first_host = _produce_cpu()
    cpu_compile_s = time.perf_counter() - t0
    first_prod = jax.device_put(first_host)
    jax.block_until_ready(first_prod)

    policy = MidLanePolicy(
        ma, jax.random.PRNGKey(0),
        items=inputs.ITEM_TABS[0].shape[2] + inputs.ND,
        abmod=(len(ABILITIES) + 1, len(inputs.vocab())),
        rune_targets=NSPOT_G,
    )
    graphdef, state = nnx.split(policy, nnx.Param)
    a = TrainArgs(model=ma, batch=batch, stream_chunk=stream_chunk, steps=20000).resolved()
    nmask = jnp.asarray([-1e9 if k == 0 else 0.0 for k in range(NTYPE)], jnp.float32)

    class _DummyData:
        attn = attn_mode

    loss_fn = make_loss(a, _DummyData(), graphdef, nmask, len(IT), cdt)
    sched = lambda t: lr_at(t, a.lr, a.warmup, a.steps)
    decay = jax.tree_util.tree_map_with_path(
        lambda path, _: any(getattr(e, "key", getattr(e, "name", None)) == "w" for e in path[-2:]),
        state,
    )
    opt_st = (jax.tree_util.tree_map(jnp.zeros_like, state), jax.tree_util.tree_map(jnp.zeros_like, state), 0)
    Ys, Yu, Yq = ABM[6], ABM[7], ABM[8]

    @jax.jit
    def train_one(p_st, o_st, dyn):
        X_e, G_e, M_e, MI_e, MR_e, MS_e, A_e, AI_e, AM_e, HI_e = dyn
        rest = (*IT, MI_e, MR_e, MS_e, A_e, AI_e, AM_e, Ys, Yu, Yq, HI_e)
        (loss, _), gr = jax.value_and_grad(loss_fn, has_aux=True)(p_st, X_e, G_e, M_e, Yt, Yg, Yc, V, CW, *rest, cap=cap)
        p_st, o_st = adam_step(p_st, o_st, gr, sched, 0.9, 0.999, a.adamw, decay)
        return p_st, o_st, loss

    # Compile & warm up train_one
    t0 = time.perf_counter()
    state, opt_st, loss = train_one(state, opt_st, first_prod)
    jax.block_until_ready(loss)
    train_compile_s = time.perf_counter() - t0
    for _ in range(max(0, warmup - 1)):
        state, opt_st, loss = train_one(state, opt_st, first_prod)
        jax.block_until_ready(loss)

    # Ordered CPU-only prefetch pool; main thread handles device_put (zero PJRT cross-thread contention)
    import collections
    n_w = max(1, int(prefetch_workers))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as pool:
        pending = collections.deque(pool.submit(_produce_cpu) for _ in range(n_w))
        # One steady-state overlap warmup step
        host0 = pending.popleft().result()
        pending.append(pool.submit(_produce_cpu))
        state, opt_st, loss = train_one(state, opt_st, jax.device_put(host0))
        jax.block_until_ready(loss)

        step_ms, stall_ms = [], []
        for i in range(iters):
            t_start = time.perf_counter()
            host_b = pending.popleft().result()
            if i + n_w < iters:
                pending.append(pool.submit(_produce_cpu))
            dyn = jax.device_put(host_b)
            t_got = time.perf_counter()
            state, opt_st, loss = train_one(state, opt_st, dyn)
            jax.block_until_ready(loss)
            t_end = time.perf_counter()
            stall_ms.append((t_got - t_start) * 1000.0)
            step_ms.append((t_end - t_start) * 1000.0)
        for f in pending:
            f.result()

    med_ms = float(np.median(step_ms))
    med_stall = float(np.median(stall_ms))
    return {
        "batch": batch,
        "T": T,
        "prefetch_workers": prefetch_workers,
        "in_dtype": str(in_dtype),
        "cpu_compile_s": round(cpu_compile_s, 2),
        "train_compile_s": round(train_compile_s, 2),
        "e2e_median_ms": round(med_ms, 2),
        "stall_median_ms": round(med_stall, 2),
        "crops_s": round(batch / (med_ms / 1000.0), 1),
        "game_steps_s": round(batch * T / (med_ms / 1000.0), 0),
        "est_20k_min": round(20000 * (med_ms / 1000.0) / 60.0, 1),
    }


def _parse_sweep(spec: str) -> list[tuple[int, int]]:
    pairs = []
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        b_s, t_s = item.split("x", 1)
        pairs.append((int(b_s), int(t_s)))
    return pairs


def main(argv: list[str] | None = None) -> dict[str, Any]:
    import jax
    import flax

    ap = argparse.ArgumentParser(prog="dotabc.training.bench", description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "w64.json")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--T", type=int, default=256, help="steps per crop (256 or 512 for TPU 128-tile alignment)")
    ap.add_argument("--stream-chunk", type=int, default=4)
    ap.add_argument("--attn", default="auto", choices=model.ATTN_FLAGS)
    ap.add_argument("--layout", default="auto", choices=model.LAYOUT_FLAGS, help="token/modifier layout (auto: dense on TPU, compact on GPU/CPU)")
    ap.add_argument("--in-dtype", default="bf16", choices=("bf16", "f16"), help="input tensor dtype (default: bf16)")
    ap.add_argument("--parts", default="data,forward,train", help="comma-separated: data,forward,train,pipeline")
    ap.add_argument("--prefetch-workers", type=int, default=1, help="Host-CPU prefetch threads for pipeline benchmark (1 avoids JAX CPU/TPU multi-thread lock)")
    ap.add_argument("--sweep", default=None, help="comma-separated BxT shapes to sweep train_step throughput, e.g. 32x256,64x256,128x256,32x512,64x512")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--kv-sets", default="A=6987,B=6997")
    ap.add_argument("--mod-vocab", type=Path, default=MOD_SUBSET)
    ap.add_argument("--json", type=Path, default=None, help="write benchmark JSON summary")
    args = ap.parse_args(argv)

    cfg = json.loads(args.config.read_text()) if args.config else {}
    ma = ModelArgs(
        width=args.width or cfg.get("width", 64),
        layers=cfg.get("layers", 2),
        latents=cfg.get("latents", 2),
        tattn=cfg.get("tattn", 6),
        tattn_heads=cfg.get("tattn_heads", 0),
        band=cfg.get("band", 256),
        attn=args.attn,
        layout=args.layout,
    )
    _setup_tables(args.kv_sets, args.mod_vocab)
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}

    info = {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "jax": jax.__version__,
        "flax": flax.__version__,
        "config": str(args.config.name) if args.config else "default",
        "width": ma.width,
        "batch": args.batch,
        "T": args.T,
        "in_dtype": args.in_dtype,
    }
    print(f"=== dotabc bench | {info['backend']} ({len(info['devices'])}x {info['devices'][0]}) | "
          f"W={ma.width} B={args.batch} T={args.T} | jax={info['jax']} flax={info['flax']} ===", flush=True)

    out: dict[str, Any] = {"env": info}

    if args.sweep:
        sweep_res = []
        print(f"\n--- sweep W={ma.width} ({args.sweep}) ---", flush=True)
        for b, t in _parse_sweep(args.sweep):
            try:
                m = bench_model(
                    ma, b, t, args.stream_chunk, args.attn, args.warmup, args.iters,
                    run_forward=("forward" in parts), run_train=True, in_dtype_flag=args.in_dtype,
                )
                tr = m["train_step"]
                row = {
                    "batch": b, "T": t, "tokens_per_step": b * t,
                    "train_ms": tr["median_ms"], "game_steps_s": tr["game_steps_s"],
                    "crops_s": tr["crops_s"], "compile_s": tr["compile_s"],
                    "est_20k_min": tr["est_20k_min"], "status": "ok",
                }
                if "forward" in m:
                    row["fwd_ms"] = m["forward"]["median_ms"]
                sweep_res.append(row)
                print(f"  B={b:3d} T={t:3d} ({b*t:6d} steps/b) | train={tr['median_ms']:7.2f} ms | "
                      f"{int(tr['game_steps_s']):>9,d} game-steps/s | 20k={tr['est_20k_min']:5.1f} min | compile={tr['compile_s']:5.1f}s", flush=True)
            except Exception as e:
                sweep_res.append({"batch": b, "T": t, "status": f"err: {type(e).__name__}: {str(e)[:120]}"})
                print(f"  B={b:3d} T={t:3d} | FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)
        out["sweep"] = sweep_res
        ok = [r for r in sweep_res if r["status"] == "ok"]
        if ok:
            best = max(ok, key=lambda r: r["game_steps_s"])
            print(f"[best]    B={best['batch']} T={best['T']} -> {int(best['game_steps_s']):,} game-steps/s "
                  f"({best['train_ms']} ms/step)", flush=True)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(out, indent=2) + "\n")
        return out

    if "data" in parts:
        out["data"] = bench_data(args.batch, args.T, args.warmup, args.iters)
        d = out["data"]
        msg = (f"[data]    packed={d['packed_mb']} MB | gather={d['gather_ms']} ms ({d['gather_crops_s']} crops/s) | "
               f"h2d={d['h2d_ms']} ms ({d['h2d_mb_s']} MB/s) | dev_expand={d['expand_ms']} ms ({d['expand_crops_s']} crops/s, compile {d['expand_compile_s']}s)")
        if "cpu_expand_ms" in d:
            msg += f" | cpu_expand={d['cpu_expand_ms']} ms + exp_h2d={d['expanded_h2d_ms']} ms ({d['expanded_mb']} MB)"
        print(msg, flush=True)

    if "forward" in parts or "train" in parts:
        m = bench_model(
            ma, args.batch, args.T, args.stream_chunk, args.attn, args.warmup, args.iters,
            run_forward="forward" in parts, run_train="train" in parts, in_dtype_flag=args.in_dtype,
        )
        out["model"] = m
        print(f"[model]   params={m['params']:,} | attn={m['attn_mode']} | in_dtype={m['in_dtype']} | cap={m['cap']}", flush=True)
        if "forward" in m:
            f = m["forward"]
            print(f"[forward] {f['median_ms']} ms/step ({f['crops_s']} crops/s, {int(f['game_steps_s']):,} game-steps/s, compile {f['compile_s']}s)", flush=True)
        if "train_step" in m:
            t = m["train_step"]
            print(f"[train]   {t['median_ms']} ms/step ({t['crops_s']} crops/s, {int(t['game_steps_s']):,} game-steps/s, "
                  f"compile {t['compile_s']}s, est 20k steps={t['est_20k_min']} min)", flush=True)

    if "pipeline" in parts:
        p = bench_pipeline(
            ma, args.batch, args.T, args.stream_chunk, args.attn, args.warmup, args.iters,
            in_dtype_flag=args.in_dtype, prefetch_workers=args.prefetch_workers,
        )
        out["pipeline"] = p
        print(f"[pipe]    workers={p['prefetch_workers']} | e2e={p['e2e_median_ms']} ms/step (stall={p['stall_median_ms']} ms) | "
              f"{int(p['game_steps_s']):,} game-steps/s | est 20k={p['est_20k_min']} min", flush=True)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    main()
