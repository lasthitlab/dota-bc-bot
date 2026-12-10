"""Decoding the stored streams and expanding them into the model's arrays (on the device, under jit).

Each table (u units, m modifiers, a abilities, g globals, h history) is stored as tracks: a track is one entity's (or
the episode's) column values over a run of steps, written as a base row plus events (docs/spec.md "Streams"):

  tk [tracks, keys] the track's keys; tn [tracks] its run count; base [tracks, C] its first row; mode [tracks, C] how a
  column changes (0 constant, 1 set by events, 2 deltas by events, 3 int8 deltas each step); rs / rl [runs] run start
  step / length; ev [events, 3] (row in the episode's table | high bits, column << 1 | kind, value); d8 [n] int8 deltas.

On the host, gather copies a set of episodes' (blocks') slices of every stream into buffers of fixed capacity (caps).
On the device, decode_table turns one table's streams back into rows [N, C] (and their episode, step, track); expand
builds the model's arrays from the decoded tables: X [n, T, MAXU, NF] unit tokens, G [n, T, NG] globals, M [n, T, MAXU]
presence, ENT entity ids, MI / MR / MS modifiers, A / AI / AM ability rows, and HI the episodes' hero ids (+ KV set).
rune_codes is a light decode of the u table alone (which steps have our hero, their hero and the rune spots).
"""
from __future__ import annotations

import math
import mmap
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dotabc.consts import (ATTACK_ACTS, LAGE_CAP, MAXU, NDIR, NF, NG, NGROUND, NSPOT, NTYPE, RADII, RUNE_ENT, BEH,
                           WAVE_PERIOD, POWER_PERIOD, BOUNTY_PERIOD)
from dotabc.data import features as inputs

Array = Any  # a numpy or jax array

THEM_R = 1600  # their hero is a token (slot 1) within this distance of ours
UCOLS = ("kind", "side", "x", "y", "z", "hp", "health", "seen", "fx", "fy", "act", "lage", "inc", "sp", "sx", "sy",
         "dmg", "spa", "apt", "proj", "rng", "rngb", "armor", "hlvl", "bdp")
MCOLS = ("rem", "st")
ACOLS = ("ab", "lvl", "ph", "cd", "mc", "ok", "ch", "hd", "ac", "au", "tg")
GCOLS = tuple((f"g{i}" for i in range(NGROUND))) + ("mana",)
HCOLS = ("la_t", "cell", "age", "tgt")
# the whole-game unit columns after UCOLS: world frame, fog memory, vitals, rune spot record
WHOLE_UCOLS = ("wx", "wy", "wfx", "wfy", "wsx", "wsy", "fog", "vh", "vmh", "vm", "vmm", "vhr", "vmr", "rst", "rty",
               "rsn")
# table -> (key columns, value columns) of the stored conversion; a packed set carries it in P["spec"]
TABLES = {"u": (("ent",), UCOLS + WHOLE_UCOLS), "m": (("ut", "mod"), MCOLS), "a": (("who", "slot"), ACOLS),
          "g": ((), GCOLS + tuple(f"w{i}" for i in range(32)) + ("tod", "alive")),
          "h": ((), HCOLS + tuple("w" + c for c in HCOLS))}
STREAMS = ("tk", "tn", "rs", "rl", "base", "mode", "ev", "d8")
CNT = ("tracks", "runs", "rows", "events", "d8")  # the columns of a table's per-episode counts [E, 5]
NSLOT, NA = (6, 12)
DEN = (255, 10, 100, 1000)  # the divisors of div_tables' rows


def div_tables() -> np.ndarray:
    """Every int16 value divided by each divisor of DEN, as lookup tables (expand's `q` reads them on the device).

    Returns:
        [len(DEN), 65536] f32: row i at v + 32768 is v / DEN[i].
    """
    v = np.arange(-32768, 32768)
    return np.stack([(v / d).astype(np.float32) for d in DEN])


def caps(S: dict, n: int) -> dict[str, tuple[int, ...]]:
    """Worst-case stream capacities of any n episodes: per table and count, the sum of the n largest counts + 1.

    Args:
        S: the stored streams {"tables": {table: (streams, counts [E, len(CNT)] int)}, ...}.
        n: the number of episodes (blocks) gathered together.

    Returns:
        {table: (tracks, runs, rows, events, d8)} capacities, in CNT order.
    """
    out = {}
    for k, (_, c) in S["tables"].items():
        out[k] = tuple((int(np.sort(c[:, j])[::-1][:n].sum()) + 1 for j in range(len(CNT))))
    return out


_POOLS: dict = {}  # gather's copy thread pools, one per requested size


_MMAP_TRACKFD = sys.version_info >= (3, 13)
_FD_LIMIT_RAISED = False
def _ensure_fd_limit() -> None:
    global _FD_LIMIT_RAISED
    if _FD_LIMIT_RAISED or _MMAP_TRACKFD:
        return
    _FD_LIMIT_RAISED = True
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(hard, 65536) if hard != resource.RLIM_INFINITY else 65536
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass


def open_mmap_array(path: str | Path, dtype: Any, shape: Sequence[int]) -> np.ndarray:
    """Read-only zero-copy mmap array (0 open fds on Python 3.13+ via trackfd=False)."""
    _ensure_fd_limit()
    fd = os.open(str(path), os.O_RDONLY)
    try:
        kw = {"trackfd": False} if _MMAP_TRACKFD else {}
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ, **kw)
    finally:
        os.close(fd)
    return np.frombuffer(mm, dtype=dtype).reshape(tuple(shape))


class ChunkedArray:
    """Zero-copy logical concatenation of per-pack arrays/mmaps along axis 0."""

    def __init__(self, parts: list[np.ndarray], dtype: Any, tail_shape: Sequence[int]) -> None:
        self.parts = [p for p in parts if len(p)]
        self.dtype = np.dtype(dtype)
        self.itemsize = self.dtype.itemsize
        lengths = np.array([len(p) for p in self.parts], dtype=np.int64)
        self.offsets = np.cumsum(lengths) - lengths if len(lengths) else np.zeros(0, np.int64)
        self.ends = np.cumsum(lengths) if len(lengths) else np.zeros(0, np.int64)
        self.shape = (int(lengths.sum()), *tail_shape)
        self._ptrs = np.fromiter(
            (p.ctypes.data if p.flags.c_contiguous else 0 for p in self.parts),
            dtype=np.uint64,
            count=len(self.parts),
        )

    @classmethod
    def from_ptrs(cls, ptrs: np.ndarray, rows: np.ndarray, dtype: Any, tail_shape: Sequence[int], keep: Any) -> "ChunkedArray":
        """A ChunkedArray over raw parts (C pointers, row counts; rows > 0) inside buffers that ``keep`` holds alive.

        Consumed by the C++ ``gather_runs_f`` path (no numpy part objects are allocated).
        """
        self = cls.__new__(cls)
        rows = np.asarray(rows, np.int64)
        self.parts = [None] * len(rows)
        self.keep = keep
        self.dtype = np.dtype(dtype)
        self.itemsize = self.dtype.itemsize
        self.ends = np.cumsum(rows)
        self.offsets = self.ends - rows
        self.shape = (int(rows.sum()), *tail_shape)
        self._ptrs = np.ascontiguousarray(ptrs, np.uint64)
        return self

    def set_part(self, idx: int, arr: np.ndarray) -> None:
        """Replace part `idx` and update its cached C-contiguous data pointer in O(1)."""
        self.parts[idx] = arr
        self._ptrs[idx] = arr.ctypes.data if arr.flags.c_contiguous else 0

    def copy_into(self, dst: np.ndarray, d0: int, lo: int, n: int) -> None:
        """Copy self[lo : lo + n] into dst[d0 : d0 + n], splitting cleanly across chunk boundaries."""
        idx = int(np.searchsorted(self.ends, lo, side="right"))
        rem, cur_lo, cur_d = n, lo, d0
        while rem > 0:
            p = self.parts[idx]
            local = cur_lo - int(self.offsets[idx])
            take = min(rem, len(p) - local)
            dst[cur_d:cur_d + take] = p[local:local + take]
            cur_lo += take
            cur_d += take
            rem -= take
            idx += 1


_GATHER_FALLBACK_WARNED = False


def gather(S: dict, ids: Any, cap: dict[str, tuple[int, ...]] | None = None, threads: int = 8) -> dict:
    """Copy episodes ids' slices of every table's streams into buffers of fixed capacity (zero padded).

    Args:
        S: the stored streams {"tables": {table: (streams {name: [rows, ...]}, counts [E, len(CNT)] int)},
            "meta": {name: [E, ...]}}. The counts' start offsets are cached in S["_start"].
        ids: [n] int episode (block) indices, in packing order.
        cap: per table the capacity of each count (caps); None: exactly the totals (no padding).
        threads: the copy thread pool's size.

    Returns:
        {"cnt": {table: [n, len(CNT)] int32 counts}, "meta": {name: [n, ...]}, "{table}.{stream}": [capacity, ...] the
        concatenated slices in the stream's dtype (tk tn base mode by tracks, rs rl by runs, ev by events, d8 by d8
        count)}.

    Raises:
        ValueError: a table's total count is over its capacity.
    """
    from concurrent.futures import ThreadPoolExecutor
    if threads not in _POOLS:
        _POOLS[threads] = ThreadPoolExecutor(threads)
    pool = _POOLS[threads]
    ids = np.asarray(ids, np.int64)
    P = {"cnt": {}, "meta": {k: v[ids] for k, v in S["meta"].items()}}
    per = {"tk": 0, "tn": 0, "base": 0, "mode": 0, "rs": 1, "rl": 1, "ev": 3, "d8": 4}  # stream -> its count column
    brk = np.flatnonzero(np.diff(ids) != 1) + 1  # ids come in runs of consecutive blocks: one slice copy per run
    r0, r1 = np.r_[0, brk], np.r_[brk, len(ids)]
    jobs = []
    for k, (st, c) in S["tables"].items():
        cc = c[ids]
        P["cnt"][k] = cc.astype(np.int32)
        if "start" not in S.setdefault("_start", {}).get(k, {}):
            S["_start"][k] = {"start": np.cumsum(c, 0) - c}
        start = S["_start"][k]["start"]
        rr = {}
        for j in sorted(set(per.values())):
            m = cc[:, j]
            tot = int(m.sum())
            cp = cap[k][j] if cap else tot
            if tot > cp:
                raise ValueError(f"traj: {tot} {k} rows of count {CNT[j]} over the capacity {cp}")
            off = np.cumsum(m) - m
            n_ = (off[r1 - 1] + m[r1 - 1] - off[r0]) if len(ids) else np.zeros(0, np.int64)
            keep = n_ > 0
            rr[j] = (start[ids[r0], j][keep] if len(ids) else n_, off[r0][keep] if len(ids) else n_, n_[keep], tot, cp)
        for s_, j in per.items():
            a = st[s_]
            a = a.view(np.ndarray) if isinstance(a, np.memmap) else a
            lo, d0, n_, tot, cp = rr[j]
            o = np.empty((cp, *a.shape[1:]), a.dtype)
            P[f"{k}.{s_}"] = o
            jobs.append((a, lo, d0, n_, o, tot, cp))

    from dotabc.data import expand_cpu as _ecpu
    _glib = _ecpu.get_lib()

    def run(t: tuple) -> None:
        """Copy one stream's runs into its output and zero the tail (GIL-free C++ fast path)."""
        a, lo, d0, n_, o, tot, cp = t
        n_runs = len(lo)
        if n_runs == 0:   # nothing to read (a structure probe): the source may be a pack's placeholder
            o[:] = 0
            return
        if _glib is not None and o.flags.c_contiguous:
            row_bytes = o.itemsize * int(np.prod(o.shape[1:])) if o.ndim > 1 else o.itemsize
            lo_a = np.ascontiguousarray(lo, dtype=np.int64)
            d0_a = np.ascontiguousarray(d0, dtype=np.int64)
            n_a = np.ascontiguousarray(n_, dtype=np.int64)
            if isinstance(a, ChunkedArray):
                rc = _glib.gather_runs_f(
                    a._ptrs.ctypes.data, a.offsets.ctypes.data, a.ends.ctypes.data, len(a.parts), row_bytes,
                    o.ctypes.data, lo_a.ctypes.data, d0_a.ctypes.data, n_a.ctypes.data, n_runs, tot, cp,
                )
                if rc == 0:
                    return
            elif a.flags.c_contiguous:
                ptrs = np.array([a.ctypes.data], dtype=np.uint64)
                offs = np.array([0], dtype=np.int64)
                ends = np.array([len(a)], dtype=np.int64)
                rc = _glib.gather_runs_f(
                    ptrs.ctypes.data, offs.ctypes.data, ends.ctypes.data, 1, row_bytes,
                    o.ctypes.data, lo_a.ctypes.data, d0_a.ctypes.data, n_a.ctypes.data, n_runs, tot, cp,
                )
                if rc == 0:
                    return
        global _GATHER_FALLBACK_WARNED
        if _glib is not None and not _GATHER_FALLBACK_WARNED:
            _GATHER_FALLBACK_WARNED = True
            import warnings
            warnings.warn(
                "[dotabc.data.streams] gather_runs_f fell back to Python copy_into "
                "(non-contiguous or unmounted placeholder part hit).",
                RuntimeWarning,
                stacklevel=2,
            )
        if isinstance(a, ChunkedArray):
            for l_, d_, k_ in zip(lo.tolist(), d0.tolist(), n_.tolist()):
                a.copy_into(o, d_, l_, k_)
        else:
            for l_, d_, k_ in zip(lo.tolist(), d0.tolist(), n_.tolist()):
                o[d_:d_ + k_] = a[l_:l_ + k_]
        o[tot:] = 0
    jobs.sort(key=lambda t: -t[5] * t[0].itemsize * int(np.prod(t[0].shape[1:])))
    list(pool.map(run, jobs))
    return P


def decode_table(P: dict, k: str, n: int, jnp: Any, use: list[str] | None = None) -> dict[str, Array]:
    """Decode table k's track streams back into rows (docs/spec.md section 4), under jit.

    Args:
        P: gather's output plus "ncap" {table: row capacity Nc}, optionally "spec" (the tables' layout, as TABLES;
            default TABLES) and "blk" (each block's crop placement: {"c" [n] its crop, "base" [n] its first game step,
            "mf" [n] its first step that is a token, "s0" [crops] each crop's first game step, "T" the crop length}).
        k: the table ("u", "m", "a", "g", "h").
        n: the number of episodes (blocks) in P.
        jnp: jax.numpy.
        use: the value columns to decode, in this order; None: all of the table's columns.

    Returns:
        {"ep" [Nc] int32 episode (n where invalid), "track" [Nc] track index, "step" [Nc] episode-local step, "valid"
        [Nc] bool a real row, each key column and each decoded value column [Nc] int32}. With "blk": "ep" is the crop
        (the number of crops where outside), "step" the crop-local step, "blk" the block, "valid" a token row inside
        the crop and "vall" any row inside the crop (the leading step too).
    """
    import jax
    i32 = jnp.int32
    keys, cols = P.get("spec", TABLES)[k]
    C = len(cols)
    sel = list(range(C)) if use is None else [cols.index(c) for c in use]
    Cs = len(sel)
    cmap = np.full(C + 1, Cs, np.int32)  # stored column -> decoded column (Cs: not decoded, the scatters drop it)
    cmap[sel] = np.arange(Cs)
    cnt = P["cnt"][k]
    tk, tn, rs, rl, base, mode, ev, d8 = (P[f"{k}.{s}"] for s in STREAMS)
    Tc, Rc, Ec, Dc = (tn.shape[0], rs.shape[0], ev.shape[0], d8.shape[0])
    Nc = P["ncap"][k]
    ep_t = jnp.repeat(jnp.arange(n, dtype=i32), cnt[:, 0], total_repeat_length=Tc)
    tr_r = jnp.repeat(jnp.arange(Tc, dtype=i32), tn.astype(i32), total_repeat_length=Rc)
    rl_ = rl.astype(i32)
    rend = jnp.cumsum(rl_)
    rrow = rend - rl_
    Nreal = rend[-1]
    ar = jnp.arange(Nc, dtype=i32)
    # starts(at, size)[i]: the index of the last segment that starts at or before i
    starts = lambda at, size: jnp.cumsum(jnp.zeros(size + 1, i32).at[at].add(1, mode="drop")[:size]) - 1
    run = jnp.clip(starts(rrow, Nc), 0, Rc - 1)
    valid = ar < Nreal
    step = rs.astype(i32)[run] + ar - rrow[run]
    tid = tr_r[run]
    tfirst = jnp.cumsum(tn.astype(i32)) - tn.astype(i32)
    tstart = rrow[jnp.clip(tfirst, 0, Rc - 1)]
    tlen = jax.ops.segment_sum(rl_, tr_r, num_segments=Tc)
    isstart = valid & (ar == tstart[tid])
    epr = ep_t[tid]
    rb = jnp.cumsum(cnt[:, 2]) - cnt[:, 2]
    ep_e = jnp.repeat(jnp.arange(n, dtype=i32), cnt[:, 3], total_repeat_length=Ec)
    eok = jnp.arange(Ec, dtype=i32) < cnt[:, 3].sum()
    erow = jnp.where(eok, rb[ep_e] + (ev[:, 0].astype(i32) & 65535), Nc)
    ecol = jnp.asarray(cmap)[ev[:, 1].astype(i32) >> 1]
    ekind = ev[:, 1].astype(i32) & 1
    evl = ev[:, 2].astype(i32)
    r0 = jnp.where(ekind == 0, erow, Nc)
    r1 = jnp.where(ekind == 1, erow, Nc)
    md = mode.astype(i32)
    c8 = jnp.where(md == 3, (tlen - 1)[:, None], 0).reshape(-1)
    off = jnp.cumsum(c8)
    j = jnp.arange(Dc, dtype=i32)
    own = jnp.clip(starts(off - c8, Dc), 0, Tc * C - 1)
    dok = j < off[-1]
    row8 = jnp.where(dok, tstart[own // C] + 1 + j - (off[own] - c8[own]), Nc)
    col8 = jnp.asarray(cmap)[own % C]
    mr = md[tid][:, np.asarray(sel)] if use is not None else md[tid]
    ar2 = ar[:, None]
    bs = base.astype(i32)[tid] if use is None else base.astype(i32)[tid][:, np.asarray(sel)]
    S = jnp.broadcast_to(isstart[:, None], (Nc, Cs)).at[r0, ecol].set(True, mode="drop")
    sval = jnp.where(isstart[:, None], bs, 0).at[r0, ecol].set(evl, mode="drop")
    dfl = jnp.broadcast_to(isstart[:, None], (Nc, Cs)).at[r1, ecol].set(True, mode="drop")
    dv = jnp.zeros((Nc, Cs), i32).at[r1, ecol].set(evl, mode="drop")
    ffill = lambda f: jax.lax.cummax(jnp.where(f, ar2, 0), axis=0)  # the latest row at or before each row where f
    D = jnp.where(mr == 2, jnp.take_along_axis(dv, ffill(dfl), 0), 0).at[row8, col8].set(d8.astype(i32), mode="drop")
    si = ffill(S)
    cs = jnp.cumsum(D, 0)
    vals = (jnp.take_along_axis(sval, si, 0) + cs - jnp.take_along_axis(cs, si, 0)).T
    out = {"ep": jnp.where(valid, epr, n), "track": tid, "step": step, "valid": valid}
    for i, kname in enumerate(keys):
        out[kname] = tk[:, i].astype(i32)[tid]
    for i, c in enumerate(cols if use is None else use):
        out[c] = vals[i]
    if "blk" in P:
        b = P["blk"]
        nc, T = (b["s0"].shape[0], b["T"])
        e = jnp.clip(epr, 0, n - 1)
        c = b["c"][e]
        cs = step + b["base"][e] - b["s0"][jnp.clip(c, 0, nc - 1)]
        inr = valid & (c < nc) & (cs >= 0) & (cs < T)
        out.update(ep=jnp.where(inr, c, nc), step=cs, blk=e, valid=inr & (step >= b["mf"][e]), vall=inr)
    return jax.lax.optimization_barrier(out)


def tables_dev() -> dict[str, np.ndarray]:
    """The static lookup tables expand reads (the caller puts them on the device; call inputs.set_kv_sets first).

    Returns:
        {"bits": [KV sets, len(ABILITIES) + 1, len(BEH_BITS)] f32 an ability id's behavior columns per KV set (row 0:
        no ability), "t2": [KV sets] f32 the tier-2 tower damage split per KV set,
        "keep": [modifier vocab + 1] bool the modifier ids kept (inputs.KEEP; never id 0),
        "cell": [NCELL, 3] f32 a move cell's (cos, sin, radius / 1200)}.
    """
    if inputs.KVS is None:
        raise ValueError("call inputs.set_kv_sets before loading: the behaviour bits and tower tiers are per KV set")
    bits = np.stack([inputs.AB_BEH_S & BEH[b] > 0 for b in inputs.BEH_BITS], -1).astype(np.float32)
    nv = len(inputs.vocab()) + 1
    keep = np.ones(nv, bool) if inputs.KEEP is None else np.isin(np.arange(nv), np.fromiter(inputs.KEEP, np.int64))
    keep[0] = False
    c = np.arange(NDIR * len(RADII))
    dd = c // len(RADII) * 2 * math.pi / NDIR
    cell = np.stack([np.cos(dd), np.sin(dd), RADII[c % len(RADII)] / 1200], 1).astype(np.float32)
    return {"bits": bits, "t2": inputs.TOWER_T2_S.astype(np.float32), "keep": keep, "cell": cell}


def to_rows(C: Array) -> Array:
    """Turn features [F, N] into rows [N, F] by a real transpose.

    Both sides get a fixed physical layout: XLA would otherwise compute the features row-major or gather columns.

    Args:
        C: [F, N] the features, one per row.

    Returns:
        [N, F] the same values.
    """
    import jax
    from jax.experimental.layout import Layout, with_layout_constraint as lc
    B = jax.lax.optimization_barrier
    if jax.default_backend() != "gpu":
        return B(B(C).T)
    return B(lc(B(lc(C, Layout(major_to_minor=(0, 1)))).T, Layout(major_to_minor=(0, 1))))


def gather_rows(V: Array, idx: Array) -> Array:
    """Gather rows of a 16-bit array as 32-bit words (column pairs); out-of-range indices give zero rows.

    Args:
        V: [N, F] a 16-bit dtype (f16), F even.
        idx: [M] int row indices (out of [0, N): a zero row).

    Returns:
        [M, F] in V's dtype: V[idx].
    """
    import jax
    jnp = jax.numpy
    N, F = V.shape
    assert F % 2 == 0, F
    W = jax.lax.bitcast_convert_type(V.reshape(N, -1, 2), jnp.uint32)
    W = W.at[idx].get(mode="fill", fill_value=0)
    return jax.lax.bitcast_convert_type(W, V.dtype).reshape(idx.shape[0], -1)[:, :F]


def expand(P: dict, n: int, T: int, tabs: dict[str, Array], jnp: Any, *, decode: dict) -> tuple[Array, ...]:
    """Build the model's input arrays of n crops of T steps from their blocks' streams (docs/spec.md section 9).

    A step's unit rows become tokens in slot order: our hero (slot 0), their hero when within THEM_R (slot 1), then the
    other units by distance to our hero (ties by row order); the rune-spot rows go into the globals instead.

    Args:
        P: gather's output for the crops' blocks plus "ncap" {table: row capacity}, "pmax" (most unit rows in a step),
            "spec" (the tables' layout), "div" (div_tables), "blk" (the blocks' crop placement as in decode_table, plus
            "first" [n] each crop's first block) and "meta" {"hi", "rad"} per crop.
        n: the number of crops.
        T: steps per crop.
        tabs: tables_dev's tables (numpy or device arrays).
        jnp: jax.numpy.
        decode: {"world": world-frame positions}.

    Returns:
        (X [n, T, MAXU, NF] f16, G [n, T, NG] f32, M [n, T, MAXU] bool, ENT [n, T, MAXU] int16 (-32768 empty),
        MI / MR / MS [n, T, MAXU, KMOD] int16, A [n, T, NA, KA] f16, AI [n, T, NA] int32, AM [n, T, NA] bool,
        HI = P["meta"]["hi"]).
    """
    import jax
    i32, f32 = (jnp.int32, jnp.float32)
    G_ = n * T
    BIG = jnp.iinfo(i32).max
    nb = P["cnt"]["u"].shape[0]
    wf = bool(decode["world"])
    fr = ("x", "y", "fx", "fy", "sx", "sy")
    nu = set(fr) if wf else {"w" + c for c in fr}
    R = decode_table(P, "u", nb, jnp, [c for c in P["spec"]["u"][1] if c not in nu])
    N = R["valid"].shape[0]
    ar = jnp.arange(N, dtype=i32)
    if wf:   # the world frame's columns in the lane frame's places
        R = {**R, **{c: R["w" + c] for c in fr}}
    g = jnp.where(R["valid"], R["ep"] * T + R["step"], G_)
    kind = R["kind"]
    smin = lambda v: jax.ops.segment_min(v, g, num_segments=G_ + 1)[:G_]
    hero = smin(jnp.where(R["valid"] & (kind == 0), ar, BIG))
    valid = hero < BIG
    hr = jnp.where(valid, hero, 0)
    gc = jnp.minimum(g, G_ - 1)
    x, y, z = (R["x"], R["y"], R["z"])
    hx, hy, hz = (x[hr][gc], y[hr][gc], z[hr][gc])
    dx, dy = (x - hx, y - hy)
    d2 = dx * dx + dy * dy
    them = smin(jnp.where(R["valid"] & (kind == 1), ar, BIG))
    tr = jnp.where(them < BIG, them, 0)
    them_ok = (them < BIG) & (d2[tr] <= THEM_R * THEM_R if THEM_R > 0 else True)
    # slot priority: 0 our hero, 1 their hero (near), 2 rune spot, 3 other units, 9 not a token
    pri = jnp.where(kind >= 2, jnp.where(kind == 6, 2, 3), 9)
    pri = jnp.where(them_ok[gc] & (ar == them[gc]), 1, pri)
    pri = jnp.where(valid[gc] & (ar == hero[gc]), 0, pri)
    pri = jnp.where(R["valid"], pri, 9)
    Tu = P["u.tn"].shape[0]
    Pm = P["pmax"]
    st_ = jnp.clip(R["step"], 0, T - 1)
    ftr = jnp.cumsum(P["cnt"]["u"][:, 0]) - P["cnt"]["u"][:, 0]
    tkey = jnp.where(R["valid"], R["track"] * T + st_, Tu * T)
    rowmap = jnp.full(Tu * T + 1, -1, i32).at[tkey].set(ar)[:Tu * T]
    rowall = rowmap if "blk" not in P else jnp.full(Tu * T + 1, -1, i32).at[
        jnp.where(R["vall"], R["track"] * T + st_, Tu * T)].set(ar)[:Tu * T]
    pcs = jnp.cumsum((rowmap >= 0).astype(i32).reshape(Tu, T), 0)
    f0 = ftr[jnp.clip(R["ep"], 0, n - 1)] if "blk" not in P else ftr[P["blk"]["first"][jnp.clip(R["ep"], 0, n - 1)]]
    pos = pcs[R["track"], st_] - 1 - jnp.where(f0 > 0, pcs[jnp.maximum(f0 - 1, 0), st_], 0)
    lt_ = lambda a: (a[:, :, None], a[:, None, :])
    ns = NSPOT
    Pc = Pm - ns
    c3 = pri == 3
    bpos = jnp.where(R["valid"] & c3, g * Pc + pos - ns, G_ * Pc)
    bk = lambda v: jnp.full(G_ * Pc + 1, BIG, i32).at[bpos].set(v)[:G_ * Pc].reshape(G_, Pc)
    (a2, b2), (a3, b3) = (lt_(bk(d2)), lt_(bk(ar)))
    # an other unit's rank: the number of the step's other units nearer to our hero (ties by row)
    rc = ((a2 < b2) | (a2 == b2) & (a3 < b3)).sum(1, dtype=i32).reshape(-1)[jnp.minimum(bpos, G_ * Pc - 1)]
    nlow = (1 + them_ok.astype(i32))[gc]
    rank = jnp.where(pri == 0, 0, jnp.where(pri == 1, 1, jnp.where(pri == 2, MAXU, nlow + rc)))
    keep = (g < G_) & valid[gc] & (pri < 9) & (rank < MAXU)
    vg = valid.reshape(n, T)
    tt = jnp.arange(T, dtype=i32)
    last = jax.lax.cummax(jnp.where(vg, tt, -1), axis=1)
    pt = jnp.concatenate([jnp.full((n, 1), -1, i32), last[:, :-1]], 1).reshape(-1)[gc]
    j = rowall[jnp.clip(R["track"] * T + pt, 0, Tu * T - 1)]
    hit = R["valid"] & valid[gc] & (pt >= 0) & (j >= 0)
    pr = jnp.where(hit, j, 0)
    hw = "w" if wf else ""
    H = decode_table(P, "h", nb, jnp, [hw + c for c in HCOLS])
    hg = jnp.where(H["valid"], H["ep"] * T + H["step"], G_)
    put = lambda v, fill: jnp.full(G_ + 1, fill, i32).at[hg].set(v)[:G_]
    la_t, hcell, hage, htgt = (put(H[hw + "la_t"], 0), put(H[hw + "cell"], 0), put(H[hw + "age"], 0),
                               put(H[hw + "tgt"], -1))
    la = la_t > 0
    t_ = la_t - 1
    la_tgt = jnp.where(la & (t_ == 2), htgt, -1)
    gcs = (GCOLS if not wf else tuple((f"w{i}" for i in range(NGROUND))) + GCOLS[NGROUND:]) + ("tod", "alive")
    Gd = decode_table(P, "g", nb, jnp, gcs)
    gg = jnp.where(Gd["valid"], Gd["ep"] * T + Gd["step"], G_)
    gm = jnp.zeros((G_ + 1, len(gcs)), i32).at[gg].set(jnp.stack([Gd[c] for c in gcs], 1))[:G_]
    gpres = jnp.zeros(G_ + 1, bool).at[gg].set(True)[:G_] & valid
    seen = R["seen"]
    sk = (seen > 0) | (rank == 0)
    act_att = (R["act"] == ATTACK_ACTS[0]) | (R["act"] == ATTACK_ACTS[1]) | (R["act"] == ATTACK_ACTS[2])
    sp = sk & (R["sp"] > 0)
    F = lambda a: a.astype(f32)
    z0 = jnp.zeros(N, f32)
    kcol = jnp.where(kind == 5, 14, kind)
    ks_ep = P["meta"]["hi"][:, 2]  # the crops' KV set indices
    t2_row = jnp.asarray(tabs["t2"])[ks_ep[jnp.clip(R["ep"], 0, n - 1)]]
    dist = jnp.sqrt(F(d2)) / 1000
    seen = jnp.where(rank == 0, 0, seen)
    fog = R["fog"] > 0
    hit = hit & ~fog & ~fog[pr]
    lq = la_tgt[gc]
    cols = [F(kcol == k) for k in range(5)] + [
        F(R["side"]), F(dx) / 1000, F(dy) / 1000, dist, F(z - hz) / 100, F(R["hp"]) / 255, F(R["health"]) / 1000,
        F(seen), F(sk & act_att), F(kcol == 14),
        jnp.where(sk, jnp.minimum(F(R["lage"]) / 30, LAGE_CAP) / LAGE_CAP, 0.0),
        jnp.where(sk, F(R["inc"]) / 3, 0.0),
        jnp.where(sp, F(R["sx"]) / 1000, 0.0), jnp.where(sp, F(R["sy"]) / 1000, 0.0),
        jnp.where(hit, F(x - x[pr]) / 100, 0.0), jnp.where(hit, F(y - y[pr]) / 100, 0.0),
        jnp.where(hit, F(R["hp"] - R["hp"][pr]) / 255, 0.0), F(hit),
        F(R["fx"]) / 100, F(R["fy"]) / 100, F((lq >= 0) & (R["ent"] == lq)),
        F(R["dmg"]) / 100, F(R["spa"]) / 2000, F(R["apt"]) / 1000, F(R["proj"]) / 1000,
        F(R["rng"] + R["rngb"]) / 1000, F(R["armor"]) / 100,
        jnp.where((kind <= 1) & (sk | fog), F(R["hlvl"]) / 30, 0.0),
        jnp.where((kind == 5) & (F(R["dmg"]) > t2_row), F(R["bdp"]), 0.0)]
    wz = jnp.where(wf, 1.0, 0.0)
    cols += [F(fog), jnp.minimum(F(R["fog"]) / 600, 1.0), wz * F(R["x"]) / 4096, wz * F(R["y"]) / 4096, wz * F(z) / 256]
    cols += [F(R[c]) / 1000 for c in ("vh", "vmh", "vm", "vmm", "vhr", "vmr")]
    assert len(cols) == NF, len(cols)
    Xr = to_rows(jnp.stack(cols + [z0] * (NF % 2), 0).astype(jnp.bfloat16))
    upos = jnp.where(keep, g * MAXU + rank, G_ * MAXU)
    inv = jnp.full(G_ * MAXU, N, i32).at[upos].set(ar, mode="drop")
    pad = lambda v, fill: jnp.concatenate([v, jnp.full((1,) + v.shape[1:], fill, v.dtype)])
    X = gather_rows(Xr, inv)[:, :NF].reshape(n, T, MAXU, NF)
    M = (inv < N).reshape(n, T, MAXU)
    ENT = pad(R["ent"].astype(jnp.int16), -32768)[inv].reshape(n, T, MAXU)
    st = jnp.tile(tt, n)
    hp_h, hz_g = (R["hp"][hr], z[hr])
    dt = P["div"]
    q = lambda a, k: dt[DEN.index(k)][jnp.clip(a, -32768, 32767) + 32768]
    cellt = jnp.asarray(tabs["cell"])
    mv = la & (t_ == 1)
    gcols = [q(hp_h, 255)] + [F(la & (t_ == k)) for k in range(NTYPE)]
    gcols += [jnp.where(mv, cellt[hcell, i], 0.0) for i in range(3)] + [jnp.where(la, q(hage, 10), 0.0)]
    gcols += [jnp.where(gpres, q(gm[:, i] - hz_g, 100), 0.0) for i in range(NGROUND)]
    gcols += [jnp.where(gpres, q(gm[:, NGROUND], 1000), 0.0)]
    tg = F(st + jnp.repeat(P["blk"]["s0"], T)) / 10
    tod = F(gm[:, -2]) / 10000
    day = (tod >= 0.25) & (tod < 0.75)
    nx = jnp.where(day, 0.75, jnp.where(tod < 0.25, 0.25, 1.25))
    wp, pp, bp = float(WAVE_PERIOD), float(POWER_PERIOD), float(BOUNTY_PERIOD)
    tm = [tg / 600, jnp.mod(tg, wp) / wp, F(day), (nx - tod) * 2, (pp - jnp.mod(tg, pp)) / pp,
          (bp - jnp.mod(tg, bp)) / bp]
    rad = jnp.repeat(P["meta"]["rad"].astype(f32), T) * (1.0 if wf else 0.0)
    gcols += [rad] + [jnp.where(gpres, v, 0.0) for v in tm] + [
        jnp.where(gpres, F(gm[:, -1]), 0.0)]
    for k in range(NSPOT):
        rr = smin(jnp.where(R["valid"] & (kind == 6) & (R["ent"] == RUNE_ENT + k), ar, BIG))
        ok = rr < BIG
        rc_ = jnp.where(ok, rr, 0)
        rs, ty = (R["rst"][rc_], R["rty"][rc_])
        gcols += [F(ok & (rs == 1)), F(ok & (rs == 2)),
                  jnp.where(ok, jnp.minimum(F(R["rsn"][rc_]) / 600, 1.0), 0.0)] + [F(ok & (ty == j)) for j in range(10)]
    assert len(gcols) == NG, len(gcols)
    Gs = jnp.where(valid[:, None], jnp.stack(gcols, 1), 0.0).reshape(n, T, len(gcols))
    Mo = decode_table(P, "m", nb, jnp)
    Tm = P["m.tn"].shape[0]
    mst = jnp.clip(Mo["step"], 0, T - 1)
    mep = jnp.clip(Mo.get("blk", Mo["ep"]), 0, nb - 1)
    utc = Mo["ut"] + ftr[mep]
    ur = jnp.where(Mo["valid"] & (Mo["ut"] >= 0), rowmap[jnp.clip(utc * T + mst, 0, Tu * T - 1)], -1)
    okm = (ur >= 0) & jnp.asarray(tabs["keep"])[jnp.clip(Mo["mod"], 0, tabs["keep"].shape[0] - 1)]
    mkey = jnp.where(okm, Mo["track"] * T + mst, Tm * T)
    mcs = jnp.cumsum(jnp.zeros(Tm * T + 1, i32).at[mkey].set(1)[:Tm * T].reshape(Tm, T), 0)
    t_ut = P["m.tk"][:, 0].astype(i32)
    t_ep = jnp.repeat(jnp.arange(nb, dtype=i32), P["cnt"]["m"][:, 0], total_repeat_length=Tm)
    newg = jnp.concatenate([jnp.ones(1, bool), (t_ut[1:] != t_ut[:-1]) | (t_ep[1:] != t_ep[:-1])])
    gfirst = jax.lax.cummax(jnp.where(newg, jnp.arange(Tm, dtype=i32), 0))[Mo["track"]]
    kk = mcs[Mo["track"], mst] - 1 - jnp.where(gfirst > 0, mcs[jnp.maximum(gfirst - 1, 0), mst], 0)
    urc = jnp.maximum(ur, 0)
    mpos = jnp.where(okm & keep[urc] & (kk < inputs.KMOD), upos[urc] * inputs.KMOD + kk, G_ * MAXU * inputs.KMOD)
    z16 = jnp.zeros(G_ * MAXU * inputs.KMOD, jnp.int16)
    sh = (n, T, MAXU, inputs.KMOD)
    MI = z16.at[mpos].set(Mo["mod"].astype(jnp.int16), mode="drop").reshape(sh)
    MR = z16.at[mpos].set(Mo["rem"].astype(jnp.int16), mode="drop").reshape(sh)
    MS = z16.at[mpos].set(Mo["st"].astype(jnp.int16), mode="drop").reshape(sh)
    Ab = decode_table(P, "a", nb, jnp)
    who, sl = (Ab["who"], Ab["slot"])
    th = who == 1
    ids = jnp.clip(Ab["ab"], 0, tabs["bits"].shape[1] - 1)
    lvl = F(Ab["lvl"])
    cd = F(Ab["cd"])
    af = [jnp.ones_like(lvl), F(who)] + [F(sl == s) for s in range(NSLOT)] + [
        jnp.where(th, 0.0, lvl / 4), jnp.where(th, 0.0, F(lvl > 0)), F(Ab["ph"]), F(cd >= 0), jnp.maximum(cd, 0) / 100,
        jnp.where(th, 0.0, F(Ab["mc"]) / 200), jnp.where(th, 0.0, F(Ab["ok"])), jnp.where(th, 0.0, F(Ab["ch"]) / 5),
        F(Ab["hd"]), F(Ab["ac"]), F(Ab["au"])]
    bits = jnp.asarray(tabs["bits"])[ks_ep[jnp.clip(Ab["ep"], 0, n - 1)], ids]
    Ac = jnp.concatenate([jnp.stack(af, 0), bits.T], 0).astype(jnp.bfloat16)
    FA = Ac.shape[0]
    Ar = to_rows(jnp.concatenate([Ac, jnp.zeros((FA % 2, Ac.shape[1]), jnp.bfloat16)], 0))
    apos = jnp.where(Ab["valid"] & (Ab["step"] < T), (Ab["ep"] * T + Ab["step"]) * NA + who * NSLOT + sl, G_ * NA)
    Na = Ar.shape[0]
    inva = jnp.full(G_ * NA, Na, i32).at[apos].set(jnp.arange(Na, dtype=i32), mode="drop")
    A = gather_rows(Ar, inva)[:, :FA].reshape(n, T, NA, FA)
    AI = pad(ids.astype(i32), 0)[inva].reshape(n, T, NA)
    AM = (inva < Na).reshape(n, T, NA)
    return (X, Gs, M, ENT, MI, MR, MS, A, AI, AM, P["meta"]["hi"])


def rune_codes(P: dict, n: int, T: int, jnp: Any, world: bool) -> Array:
    """Per step, which of our hero, their hero (as a token) and the rune spots have a unit row (the u table alone).

    Args:
        P: gather's output (u table) plus "ncap" and "spec" (no "blk": the steps are the blocks' own).
        n: the number of blocks.
        T: steps per block.
        jnp: jax.numpy.
        world: their hero's distance in the world frame (wx, wy) instead of the lane frame (x, y).

    Returns:
        [n, T] int8: bit 0 our hero present, bit 1 their hero within THEM_R, bit 2 + k rune spot k's row present.
    """
    import jax
    i32 = jnp.int32
    G_ = n * T
    BIG = jnp.iinfo(i32).max
    cx, cy = ("wx", "wy") if world else ("x", "y")
    R = decode_table(P, "u", n, jnp, ["kind", cx, cy])
    N = R["valid"].shape[0]
    ar = jnp.arange(N, dtype=i32)
    kind = R["kind"]
    g = jnp.where(R["valid"], R["ep"] * T + R["step"], G_)
    smin = lambda v: jax.ops.segment_min(v, g, num_segments=G_ + 1)[:G_]
    hero = smin(jnp.where(R["valid"] & (kind == 0), ar, BIG))
    them = smin(jnp.where(R["valid"] & (kind == 1), ar, BIG))
    hr, tr = (jnp.where(hero < BIG, hero, 0), jnp.where(them < BIG, them, 0))
    dx, dy = (R[cx][tr] - R[cx][hr], R[cy][tr] - R[cy][hr])
    ok = (them < BIG) & (dx * dx + dy * dy <= THEM_R * THEM_R if THEM_R > 0 else True)
    code = (hero < BIG).astype(i32) | ok.astype(i32) << 1
    for k in range(NSPOT):
        code = code | (smin(jnp.where(R["valid"] & (kind == 6) & (R["ent"] == RUNE_ENT + k), ar, BIG))
                       < BIG).astype(i32) << 2 + k
    return code.astype(jnp.int8).reshape(n, T)
