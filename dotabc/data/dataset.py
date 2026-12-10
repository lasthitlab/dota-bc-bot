"""The whole-game loader: a merged conversion directory -> crops for training (docs/spec.md).

A conversion holds whole games (one episode = one game seen from one side, `pov`), stored as blocks of BLOCK steps
(0.1 s each). Training reads crops: a game's steps are cut on the grid d + LOSS j (d = the game's `grid`, written in
episodes.json; offset() for data without it), each crop has LOSS steps that carry the loss and the `hist` steps before
them as context. The crop's arrays are decoded and expanded on the device (dotabc.streams) from the blocks that cover
it.

    ws = WholeStream(DIR, world=False, hist=0)          # lane frame, isolated 300-step crops
    M, Yt, Yg, Yc, V, cp = ws.small()                   # host labels [crops, L] (+ ws.cast_small: the cast labels)
    arrays = ws.expand_dev(jax.device_put(ws.packed(ids)))   # X G M ENT MI MR MS A AI AM HI for the crops `ids`
    tr, va, te = stored_split(ws.E, val_fold=1)         # the stored split (episodes.json split / fold)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from dotabc.data import features as inputs
from dotabc.data import streams
from dotabc.data.store import StoreView, open_store, resolve_stores
from dotabc import vocab
from dotabc.common import print0
from dotabc.consts import MAXU, NDIR, NSPOT, hero_key
from dotabc.data.streams import CNT, TABLES
from dotabc.types import ActionLabels, CastLabels

Array = Any  # a numpy or jax array

BLOCK = 300        # a stored block's steps
LOSS = 256         # a crop's loss steps (128-tile aligned for TPU & GPU Tensor Cores)
STORED_LAYOUT = 2  # the conversion's stored layout version (meta.json input "layout_version")
# small_{lane,world}.npz: per game [G, Tg]: M (unit slots of the conversion's layout), Yt Yg Yc V cp Ys Yu Yq, then the
# per-step token counts NATS NMPS NATHS
SMALL = ("M", "Yt", "Yg", "Yc", "V", "cp", "Ys", "Yu", "Yq", "NATS", "NMPS", "NATHS")
SMALL_BIN_KEYS = ("Yt", "Yg", "Yc", "V", "Ys", "Yu", "Yq", "u_cnt", "NMPS")
FILL = {"Yg": -1, "Yc": -1, "Ys": -1, "Yu": -1, "Yq": -1}
# meta.json input fields this loader's decoding assumes (the converter's constants)
EP_META = ("match", "build", "kvs")


def offset(e: dict[str, Any]) -> int:
    """A game's stored block grid offset for data without the episodes.json `grid` field (dotaparse cuts on BLOCK).

    Args:
        e: the game's episodes.json record (uses `match` and `pov`).

    Returns:
        md5("{match}:{pov}") mod BLOCK, in [0, BLOCK).
    """
    return int(hashlib.md5(f"{e['match']}:{e['pov']}".encode()).hexdigest(), 16) % BLOCK


def grid(e: dict[str, Any]) -> int:
    """A game's crop grid offset d in [0, LOSS).

    Args:
        e: the game's episodes.json record.

    Returns:
        Its `grid` field if present (the de-identified test fixture keeps its games' cut so), else offset(e).
    """
    return int(e["grid"]) if "grid" in e else offset(e)


def crops(G: Sequence[dict[str, Any]], hist: int) -> np.ndarray:
    """The crops of the games: each game's loss windows [d + LOSS j, d + LOSS (j + 1)) cut to the game.

    Args:
        G: the episodes.json records (uses `steps` and the grid fields).
        hist: context steps before each loss window; < 0 gives one crop per whole game.

    Returns:
        [crops, 4] int64: (game, crop start, loss from, loss to); the crop start is max(0, loss from - hist).
    """
    if hist < 0:
        return np.asarray([(g, 0, 0, e["steps"]) for g, e in enumerate(G)], np.int64).reshape(-1, 4)
    out = []
    for g, e in enumerate(G):
        d = grid(e)
        for lo in range(d - LOSS, e["steps"], LOSS):
            a, b = max(lo, 0), min(lo + LOSS, e["steps"])
            if b > a:
                out.append((g, max(0, a - hist), a, b))
    return np.asarray(out, np.int64).reshape(-1, 4)


def starts_of(e: dict[str, Any]) -> np.ndarray:
    """A game's blocks' first steps.

    Args:
        e: the game's episodes.json record.

    Returns:
        [blocks] int64, sorted: 0, then grid(e) + BLOCK k below the game's steps.
    """
    return np.unique(np.r_[0, np.arange(grid(e), e["steps"], BLOCK)])


def check_input(inp: dict[str, Any], where: str) -> None:
    """Refuse a conversion this loader cannot read: another vocabulary or another stored layout.

    Args:
        inp: meta.json `input`.
        where: the conversion's name for the error message.

    Raises:
        ValueError: the layout version is not STORED_LAYOUT (the vocabulary check raises its own error).
    """
    vocab.check(inp.get("vocab"), where)
    if inp.get("layout_version") != STORED_LAYOUT:
        raise ValueError(f"{where}: stored layout {inp.get('layout_version')}, this loader reads {STORED_LAYOUT}")


def read_ep_meta(d: str | Path) -> dict[str, np.ndarray] | None:
    """meta.json `ep_meta` as columns, in episodes.json order.

    Args:
        d: the conversion directory.

    Returns:
        {match: str [G] (opaque), build: int64 [G], kvs: str [G]}, or None when meta.json has no ep_meta.

    Raises:
        ValueError: the stored columns are not EP_META.
    """
    m = open_store(d).read_json("meta.json").get("ep_meta")
    if m is None:
        return None
    if "cols" in m:
        if list(m["cols"]) != list(EP_META):
            raise ValueError(f"{d}: ep_meta columns {m['cols']}, not {list(EP_META)}")
        R = m["rows"]
        return {"match": np.array([str(r[0]) for r in R]), "build": np.array([r[1] for r in R], np.int64),
                "kvs": np.array([str(r[2]) for r in R])}
    return {"match": np.array([str(x) for x in m["match"]]), "build": np.array(m["build"], np.int64),
            "kvs": np.array([str(x) for x in m["kvs"]])}


def stored_split(E: Sequence[dict[str, Any]], val_fold: int,
                 val_max: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stored train / val / test split of the crops, from the episodes.json `split` and `fold` fields.

    test = split "test"; val = split "train" with fold val_fold (at most val_max crops, whole matches in sorted match
    order); train = the other "train" crops. Val-fold crops beyond the cap are in neither val nor train. Matches never
    straddle two parts (asserted).

    Args:
        E: the per-crop records (WholeStream.E).
        val_fold: the validation fold.
        val_max: the most validation crops, None for no cap.

    Returns:
        (train, val, test) bool [crops] masks.
    """
    sp = np.array([str(e["split"]) for e in E]); fo = np.array([int(e["fold"]) for e in E])
    te = sp == "test"; trs = sp == "train"
    va = trs & (fo == val_fold)
    if val_max is not None and va.sum() > val_max:
        keep, n = set(), 0
        cnt = {}
        for e, v in zip(E, va):
            if v:
                cnt[str(e["match"])] = cnt.get(str(e["match"]), 0) + 1
        for m in sorted(cnt):
            if n >= val_max:
                break
            keep.add(m); n += cnt[m]
        va = va & np.array([str(e["match"]) in keep for e in E])
    tr = trs & ~(trs & (fo == val_fold))
    ms = lambda k: {str(e["match"]) for e, x in zip(E, k) if x}
    assert not ms(tr) & ms(va) and not ms(tr) & ms(te) and not ms(va) & ms(te), "a match in two of train / val / test"
    return tr, va, te


def rune_codes(ws: WholeStream, world: bool, Tg: int, chunk: int = 256) -> np.ndarray:
    """Which unit slots of the conversion's layout are heroes and rune spots, per game step (the input of model_small).

    One device decode of every block's unit table, chunk blocks at a time.

    Args:
        ws: the stream (during its construction: S, G, B, blk, empty and Tb set).
        world: the frame (world axes or the lane frame).
        Tg: the small arrays' step axis.
        chunk: blocks per decode.

    Returns:
        [G, Tg] int8: bit 0 our hero present, bit 1 their hero a token, bit 2 + k rune spot k's row present.
    """
    import jax, jax.numpy as jnp
    t0 = time.time()
    S = getattr(ws, "_rc_S", None)
    if S is None:
        u_st, u_cnt = ws.S["tables"]["u"]
        if getattr(ws, "packed_stores", False):   # placeholders: decompress the unit table (small data only)
            st_ = ws._stores
            full = lambda sv, a: sv.open_bin(a[0], a[1].dtype, a[1].shape)
            u_st = {s_: (np.concatenate([full(sv, (f"u.{s_}.bin", p_)) for sv, p_ in zip(st_, v.parts)])
                         if isinstance(v, streams.ChunkedArray) else full(st_[0], (f"u.{s_}.bin", v)))
                    for s_, v in u_st.items()}
        S = ws._rc_S = {"tables": {"u": (u_st, u_cnt)}, "meta": ws.S["meta"]}
    cp = streams.caps(S, chunk)
    nc = {"u": cp["u"][2]}
    td = jax.tree_util.tree_structure(streams.gather(S, np.zeros(1, np.int64)))
    f = jax.jit(lambda leaves: streams.rune_codes({**jax.tree_util.tree_unflatten(td, leaves), "ncap": nc,
                                                "spec": TABLES}, chunk, ws.Tb, jnp, world))
    gb, off, lo, hi = (np.zeros(ws.empty, np.int64) for _ in range(4))
    for g, (f0, nb) in enumerate(ws.blk):
        b0 = ws.B[g]
        gb[f0:f0 + nb] = g
        off[f0:f0 + nb] = np.where(b0 > 0, b0 - 1, 0)
        lo[f0:f0 + nb] = b0
        hi[f0:f0 + nb] = np.r_[b0[1:], ws.G[g]["steps"]]
    cpu = jax.devices("cpu")[0] if jax.default_backend() == "tpu" else None
    out = np.zeros((len(ws.G), Tg), np.int8)
    for i in range(0, ws.empty, chunk):
        ids = np.arange(i, min(i + chunk, ws.empty))
        pid = np.r_[ids, np.full(chunk - len(ids), ws.empty)]
        leaves = tuple(jax.tree_util.tree_leaves(streams.gather(S, pid, cp)))
        if cpu is not None:
            leaves = tuple(jax.device_put(x, cpu) for x in leaves)
        c = np.asarray(f(leaves))[:len(ids)]
        t = off[ids][:, None] + np.arange(ws.Tb)
        ok = (t >= lo[ids][:, None]) & (t < np.minimum(hi[ids], Tg)[:, None])
        out[np.broadcast_to(gb[ids][:, None], t.shape)[ok], t[ok]] = c[ok]
    print0(f"rune slots of {len(ws.G)} games ({ws.empty} blocks) in {time.time() - t0:.1f} s")
    return out


def model_small(sm: dict[str, np.ndarray], code: np.ndarray, maxu: int = MAXU) -> dict[str, np.ndarray]:
    """The stored small arrays (rune spots as unit slots) in the model's layout.

    M loses the spot slots; an attack label Yg on a spot becomes maxu + spot (the target head's rune targets), one on
    a later slot is shifted down; a cast-unit label Yu on a spot becomes -1, one on a later slot is shifted down.

    Args:
        sm: the SMALL arrays [G, Tg(, U0)] of the conversion's layout (M [G, Tg, U0] bool).
        code: rune_codes' [G, Tg] int8.
        maxu: the model's unit slots.

    Returns:
        A copy of sm with Yg, Yu remapped (dtypes kept) and M [G, Tg, maxu] bool.
    """
    pres = np.stack([code >> 2 + k & 1 for k in range(NSPOT)], -1).astype(np.int64)
    nlow = 1 + (code >> 1 & 1).astype(np.int64)
    npres = pres.sum(-1)
    osl = np.where(pres > 0, nlow[..., None] + np.cumsum(pres, -1) - pres, -1)
    M = sm["M"]
    G, T, U0 = M.shape

    def remap(y: np.ndarray, rune: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Slot labels y shifted past the removed spot slots; a label on spot k -> rune(k)."""
        out = y.astype(np.int64)
        below = ((osl >= 0) & (osl < out[..., None])).sum(-1)
        hit = (osl == out[..., None]) & (out[..., None] >= 0)
        k = hit.argmax(-1)
        out = np.where(out >= 0, out - below, out)
        return np.where(hit.any(-1), rune(k), out).astype(y.dtype)
    out = dict(sm)
    at = sm["Yt"] == 2
    out["Yg"] = np.where(at, remap(sm["Yg"], lambda k: maxu + k), sm["Yg"]).astype(sm["Yg"].dtype)
    out["Yu"] = remap(sm["Yu"], lambda k: np.full_like(k, -1))
    j = np.arange(maxu)
    Mn = np.zeros((G, T, maxu), bool)
    for a in range(0, G, 512):
        b = slice(a, a + 512)
        idx = np.where(j < nlow[b, :, None], j, j + npres[b, :, None])
        Mn[b] = np.where(idx < U0, np.take_along_axis(M[b], np.minimum(idx, U0 - 1), -1), False)
    out["M"] = Mn
    return out


class LazySmall:
    """Zero-copy on-the-fly crop slicer over per-pack mmap'd model_small binary arrays.

    Eliminates eager loading/copying of ~47 GB of dense [G, Tg] / [crops, L] label arrays at startup,
    keeping startup RAM < 200 MB and startup time ~2 s regardless of dataset size.
    """

    def __init__(self, arrays: dict[str, Any], C: np.ndarray, L: int, g_offs: np.ndarray, g_tgs: np.ndarray) -> None:
        self.arrays = arrays  # key -> list[np.ndarray] (one per store, shape [G_s, Tg_s])
        self.C = np.asarray(C, np.int64)
        self.L = int(L)
        self.g_offs = np.asarray(g_offs, np.int64)  # [n_stores] starting game index of each store
        self.g_ends = np.array([int(g_offs[i]) + len(arrays["Yt"][i]) for i in range(len(g_offs))], np.int64)
        self.g_tgs = np.asarray(g_tgs, np.int64)
        self._frames: Any = None   # a BlockFrameStore serving batch() / batch_type_valid() (packs)
        self._full: Any = None     # (key, store) -> the whole [G_s, Tg] array, when arrays holds placeholders (packs)

    def _slice_key(self, key: str, gi: np.ndarray, cs: np.ndarray, fill: int) -> np.ndarray:
        n, L = len(gi), self.L
        parts = self.arrays[key]
        dt = parts[0].dtype
        out = np.full((n, L), fill, dtype=dt)
        if n == 0:
            return out
        sids = np.searchsorted(self.g_ends, gi, side="right")
        ar = np.arange(L, dtype=np.int64)
        for sid in np.unique(sids).tolist():
            m = np.flatnonzero(sids == sid)
            arr = parts[sid]
            Tg = arr.shape[1]
            lg = gi[m] - int(self.g_offs[sid])
            t = cs[m, None] + ar[None, :]
            ok = t < Tg
            val = arr[lg[:, None], np.minimum(t, Tg - 1)]
            out[m] = np.where(ok, val, np.asarray(fill, dt))
        return out

    def batch_type_valid(self, ids: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return only (Yt, V) for crop indices ids (avoids touching the other 6 label arrays at startup)."""
        if self._frames is not None:
            ls, r = self._frames.small(ids)
            return ls.batch_type_valid(r)
        idx = np.asarray(ids, np.int64)
        C = self.C[idx]
        gi, cs, lo, hi = C[:, 0], C[:, 1], C[:, 2], C[:, 3]
        t = cs[:, None] + np.arange(self.L, dtype=np.int64)[None, :]
        loss = (t >= lo[:, None]) & (t < hi[:, None])
        Yt = self._slice_key("Yt", gi, cs, 0)
        V = self._slice_key("V", gi, cs, 0).astype(bool) & loss
        return Yt, V

    def batch(self, ids: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (Yt, Yg, Yc, V, CW, Ys, Yu, Yq) for crop indices ids, bit-for-bit identical to eager small()."""
        if self._frames is not None:
            ls, r = self._frames.small(ids)
            return ls.batch(r)
        from dotabc.consts import NTYPE
        idx = np.asarray(ids, np.int64)
        C = self.C[idx]
        gi, cs, lo, hi = C[:, 0], C[:, 1], C[:, 2], C[:, 3]
        t = cs[:, None] + np.arange(self.L, dtype=np.int64)[None, :]
        loss = (t >= lo[:, None]) & (t < hi[:, None])

        Yt = self._slice_key("Yt", gi, cs, 0)
        Yg = self._slice_key("Yg", gi, cs, -1)
        Yc = self._slice_key("Yc", gi, cs, -1)
        V = self._slice_key("V", gi, cs, 0).astype(bool) & loss
        Ys = self._slice_key("Ys", gi, cs, -1)
        Yu = self._slice_key("Yu", gi, cs, -1)
        Yq = self._slice_key("Yq", gi, cs, -1)

        V &= ~((Yt == 4) & (Ys < 0))
        V &= (Yt >= 0) & (Yt < NTYPE)
        Yg = np.where(Yt == 4, -1, Yg)
        CW = np.where(V & (Yt != 0), 1.0, 0.0).astype(np.float32)
        return Yt, Yg, Yc, V, CW, Ys, Yu, Yq

    def startup_summary(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Fast O(G*Tg) prefix-sum computation of per-crop (TOK, UNI, NMP, has_valid, has_gap) without materializing M."""
        from dotabc.consts import NTYPE
        n_crops, L = len(self.C), self.L
        UNI = np.zeros(n_crops, np.int64)
        NMP = np.zeros(n_crops, np.int64)
        has_valid = np.zeros(n_crops, bool)
        has_gap = False

        gi_all, cs_all, lo_all, hi_all = self.C[:, 0], self.C[:, 1], self.C[:, 2], self.C[:, 3]
        sids = np.searchsorted(self.g_ends, gi_all, side="right")
        for sid in range(len(self.g_offs)):
            m = np.flatnonzero(sids == sid)
            if len(m) == 0:
                continue
            arr = (lambda k: self._full(k, sid)) if self._full is not None else (lambda k: self.arrays[k][sid])
            u_cnt = arr("u_cnt")   # [G_s, Tg] uint8
            nmps = arr("NMPS")     # [G_s, Tg] int16
            V_s = arr("V")         # [G_s, Tg] bool
            Yt_s = arr("Yt")       # [G_s, Tg]
            Ys_s = arr("Ys")       # [G_s, Tg]
            G_s, Tg = u_cnt.shape

            lg = gi_all[m] - int(self.g_offs[sid])
            c0 = np.clip(cs_all[m], 0, Tg)
            c1 = np.clip(cs_all[m] + L, 0, Tg)
            l0 = np.clip(lo_all[m], 0, Tg)
            l1 = np.clip(hi_all[m], 0, Tg)

            # Prefix sums along time axis (size [G_s, Tg+1] for one store only -> ~14 MB!)
            ps_u = np.zeros((G_s, Tg + 1), np.int32)
            np.cumsum(u_cnt, axis=1, out=ps_u[:, 1:])
            UNI[m] = ps_u[lg, c1] - ps_u[lg, c0]

            ps_p = np.zeros((G_s, Tg + 1), np.int32)
            np.cumsum(nmps, axis=1, out=ps_p[:, 1:])
            NMP[m] = ps_p[lg, c1] - ps_p[lg, c0]

            v_eff = V_s.astype(bool) & ~((Yt_s == 4) & (Ys_s < 0)) & (Yt_s >= 0) & (Yt_s < NTYPE)
            ps_v = np.zeros((G_s, Tg + 1), np.int32)
            np.cumsum(v_eff, axis=1, out=ps_v[:, 1:])
            has_valid[m] = (ps_v[lg, l1] - ps_v[lg, l0]) > 0

            if not has_gap:
                # Check if any crop has a present step (u_cnt > 0) after an absent step (u_cnt == 0)
                pres = u_cnt > 0
                if (~pres).any():
                    # Check transition 0 -> 1 inside any crop window
                    trans = (~pres[:, :-1]) & pres[:, 1:]
                    if trans.any():
                        ps_t = np.zeros((G_s, Tg), np.int32)
                        np.cumsum(trans, axis=1, out=ps_t[:, 1:])
                        c1_m = np.maximum(c0, c1 - 1)
                        if ((ps_t[lg, c1_m] - ps_t[lg, c0]) > 0).any():
                            has_gap = True

        TOK = L + UNI
        return TOK, UNI, NMP, has_valid, has_gap


class CropRecords(Sequence):
    """Per-crop records {**game_record, "ep": i, "steps": L, "crop": [gi, cs, lo, hi]} built on access
    from the games list and crop table instead of held as one Python dict per crop."""

    def __init__(self, G: Sequence[dict[str, Any]], C: np.ndarray, L: int) -> None:
        self.G, self.C, self.L = G, C, L

    def __len__(self) -> int:
        return len(self.C)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        gi, cs, lo, hi = (int(x) for x in self.C[i])
        return {**self.G[gi], "ep": int(i) % len(self), "steps": self.L, "crop": [gi, cs, lo, hi]}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(len(self)):
            yield self[i]


def epoch_order(tri: np.ndarray, batch: int, rng: np.random.Generator) -> np.ndarray:
    """An epoch's crop order: the training crops shuffled, cut to whole batches."""
    order = tri.copy()
    rng.shuffle(order)
    return order[:(len(order) // batch) * batch]


def resolve_store_dirs(d: str | Path | Sequence[str | Path], marker: str = "meta.json") -> list[Path]:
    """Expand a store path, comma-separated paths, or a parent directory of pack stores into sorted store dirs."""
    raw = [Path(x) for x in (d.split(",") if isinstance(d, str) else d if isinstance(d, (list, tuple)) else [d])]
    out: list[Path] = []
    for p in raw:
        if (p / marker).exists():
            out.append(p)
        elif p.is_dir():
            kids = [c for c in sorted(p.iterdir()) if c.is_dir() and (c / marker).exists()]
            if kids:
                out.extend(kids)
            else:
                out.append(p)
        else:
            out.append(p)
    return out


class WholeStream:
    """The crops of one or more merged conversion directories (docs/spec.md sections 2-3).

    Call inputs.set_subset / set_kv_sets before constructing: the modifier subset and the KV sets are applied at load
    time. Store directories are memory-mapped (DOTABC_RAM=1: read into RAM); packs (dotabc.data.pack) are served block
    by block from a BlockFrameStore (attached here: `frames`).

    Args:
        d: the conversion directories, comma-joined or a list (concatenated in order; games, blocks and sidecar `ep`
            values renumbered across them).
        world: the frame (world axes, else the lane frame).
        hist: context steps before each loss window (-1: one crop per whole game).

    Attributes:
        S: the stream store {"tables": {table: (streams {name: [n, ...] memmap or array}, counts [E + 1, len(CNT)]
            int64)}, "meta": {"hi": [E + 1, 2] int32}, "T": Tb, "E": E + 1, "pmax": pmax};
            the last block (index E) is the empty block.
        G: the games' episodes.json records (`ep` renumbered across directories), [G].
        E: one record per crop: the game's record plus `ep` (the crop index), `steps` = L and
            `crop` = [game, start, lo, hi].
        C: [crops, 4] int64 (game, crop start, loss from, loss to), see crops().
        B: per game, its blocks' first steps (starts_of), [blocks] int64 each.
        blk: [G, 2] int64 per game (first block index, number of blocks).
        L: a crop's steps (hist + LOSS, or the longest game when hist < 0).
        T: equal to L.
        Tb: a stored block's steps (meta.json T, BLOCK + 1).
        pmax: the most unit rows in one step over the directories (meta.json pmax).
        per: the most blocks one crop spans (batches are padded to per blocks a crop).
        empty: the empty block's index (E, the number of stored blocks).
        hi: [G, 2] int32 (our hero id, their hero id), [G, 3] with the KV set index when KV sets are set.
        kvs: [G] str each game's KV set name (meta.json ep_meta), or None without KV sets.
        rad: [G] int8 1 when the game's pov is radiant.
        item_dirs: the directories when all have items.parquet and item_labels.parquet, else None.
        vec_dirs: [(directory, first game index)] when all have vecs.parquet, else None.
        cast_small: set by small(): (Ys, Yu, Yq [crops, L], ability tokens, (unit, modifier) pairs and their ability
            tokens per crop [crops] int64).
        load_inputs: the load-time input settings recorded with a model (mod_keep, mod_kinds, kv_sets).
        decode: the decode settings {"world"} passed to streams.expand.
        hist: the constructor's hist.
        tabs: streams.tables_dev()'s lookup tables.
        nbytes_all: the stream bytes over the directories (meta.json bytes).
    """

    def __init__(self, d: str | Path | Sequence[str | Path], world: bool = True, hist: int = 300,
                 labels: str | Path | Sequence[str | Path] | None = None, *, load_small: bool = True,
                 dec_threads: int | None = None) -> None:
        ds = resolve_stores(d, "meta.json")
        lds = resolve_stores(labels, "labels_meta.json") if labels is not None else ds
        if len(lds) != len(ds):
            raise ValueError(f"WholeStream: {len(lds)} labels stores for {len(ds)} data stores")
        t0 = time.time()
        from concurrent.futures import ThreadPoolExecutor

        def _tmap(fn, xs):
            if len(xs) <= 1:
                return [fn(x) for x in xs]
            with ThreadPoolExecutor(max_workers=min(12, len(xs))) as ex:
                return list(ex.map(fn, xs))

        ms = _tmap(lambda s: s.read_json("meta.json"), ds)
        for s, m in zip(ds, ms):
            check_input(m["input"], str(s.path))
        lms = _tmap(lambda s: s.read_json("labels_meta.json"), lds) if labels is not None else ms
        self.load_inputs = {"mod_keep": None if inputs.KEEP is None else sorted(int(v) for v in inputs.KEEP),
                            "mod_kinds": list(inputs.KINDS)}
        self.decode = {"world": bool(world)}
        self.hist = hist
        self.nbytes_all = sum(m["bytes"] for m in ms) + (sum(lm["bytes"] for lm in lms) if labels is not None else 0)
        packs = [s.is_pack for s in (*ds, *lds)]
        if any(packs) and not all(packs):
            raise ValueError("WholeStream: mixed packs and store directories")
        self.packed_stores = all(packs)
        self._stores, self._label_stores = ds, lds
        ep_blk = _tmap(lambda s: (s.read_json("episodes.json"), s.load_npy("blocks.npy")), ds)
        G_, blk, ne = [], [], 0
        for (eps_x, blk_x), m in zip(ep_blk, ms):
            G_ += [{**e, "ep": e["ep"] + len(G_)} for e in eps_x]
            blk.append(blk_x + [ne, 0])
            ne += m["E"]
        cat = lambda v: v[0] if len(v) == 1 else np.concatenate(v)
        self.L = max(e["steps"] for e in G_) if hist < 0 else hist + LOSS
        self.T, self.pmax, self.Tb = self.L, max(m["pmax"] for m in ms), ms[0]["T"]
        ram = os.environ.get("DOTABC_RAM", "0") == "1" and not self.packed_stores
        _open = (lambda sv, nm_, dt_, sh_: sv.placeholder(nm_, dt_, sh_)) if self.packed_stores else (
            lambda sv, nm_, dt_, sh_: sv.open_bin(nm_, dt_, sh_, eager=ram))
        st = {k: {} for k in TABLES}
        obs_bin_names: list[str] = []
        lbl_bin_names: list[str] = []
        obs_bindings: list[list[tuple[Any, Any, str, Any, tuple[int, ...], np.ndarray]]] = [[] for _ in range(len(ds))]
        lbl_bindings: list[list[tuple[Any, Any, str, Any, tuple[int, ...], np.ndarray]]] = [[] for _ in range(len(lds))]
        for k in TABLES:
            src_ds = lds if k == "h" else ds
            src_ms = lms if k == "h" else ms
            b_list = lbl_bindings if k == "h" else obs_bindings
            for s_ in streams.STREAMS:
                nm = f"{k}.{s_}"
                bin_nm = f"{nm}.bin"
                (lbl_bin_names if k == "h" else obs_bin_names).append(bin_nm)
                dt0, sh0, _ = src_ms[0]["files"][nm]
                parts = []
                part_meta: list[tuple[int, Any, tuple[int, ...], np.ndarray]] = []
                for sid, (s_view, m) in enumerate(zip(src_ds, src_ms)):
                    dt, sh, n = m["files"][nm]
                    full_sh = (n, *sh)
                    a = _open(s_view, bin_nm, dt, full_sh)
                    parts.append(a)
                    if len(a) > 0:
                        part_meta.append((sid, dt, full_sh, a))
                if ram or len(parts) == 1:
                    st[k][s_] = cat(parts)
                    if not ram and len(parts) == 1 and len(parts[0]) > 0:
                        sid, dt, full_sh, a = part_meta[0]
                        b_list[sid].append((st[k], s_, bin_nm, dt, full_sh, a))
                else:
                    ca = streams.ChunkedArray(parts, dt0, sh0)
                    st[k][s_] = ca
                    for pidx, (sid, dt, full_sh, a) in enumerate(part_meta):
                        b_list[sid].append((ca, pidx, bin_nm, dt, full_sh, a))
        self.S = {"tables": {k: (st[k], np.concatenate([*(s_view.load_npy(f"{k}.cnt.npy") for s_view in (lds if k == "h" else ds)),
                                                        np.zeros((1, len(CNT)), np.int64)]))
                             for k in TABLES},
                  "meta": {"hi": np.zeros((ne + 1, 2), np.int32)},
                  "T": self.Tb, "E": ne + 1, "pmax": self.pmax}
        self.G = G_
        self.blk = cat(blk)
        self.empty = ne
        self.C = crops(self.G, hist)
        self.B = [starts_of(e) for e in self.G]
        self.per = max(k1 - k0 + 1 for _, k0, k1, _, _ in map(self._span, range(len(self.C))))
        self.E = CropRecords(self.G, self.C, self.L)
        self.item_dirs = (ds if all(s_view.exists("items.parquet") and s_view.exists("item_labels.parquet") for s_view in ds)
                          else None)
        has = all(s_view.exists("vecs.parquet") for s_view in ds)
        self.vec_dirs = [(s_view, int(sum(m_["G"] for m_ in ms[:i]))) for i, s_view in enumerate(ds)] if has else None
        print0(f"stream whole: vector-cast rows {sum(s_.parquet_num_rows('vecs.parquet') for s_, _ in self.vec_dirs)}"
               if has else "stream whole: no vecs.parquet")
        hid = lambda name: inputs.HERO_ID.get(hero_key(name), 0)
        self.hi = np.array([(hid(e.get("hero", "")), hid(e.get("them", ""))) for e in self.G], np.int32).reshape(-1, 2)
        self.kvs = None
        if inputs.KVS is not None:
            em = _tmap(read_ep_meta, ds)
            if any(e_ is None for e_ in em):
                raise ValueError("--kv-sets: a conversion without meta.json ep_meta")
            self.kvs = np.concatenate([e_["kvs"] for e_ in em])
            self.hi = np.concatenate([self.hi, inputs.kv_set_index(self.kvs)[:, None]], 1)
            self.load_inputs["kv_sets"] = dict(inputs.KV_MD5S)
            print0("stream whole: KV sets " + ", ".join(f"{k} {int((self.kvs == k).sum())}" for k in inputs.KVS)
                   + " games")
        self.rad = np.array([e["pov"] == "rad" for e in self.G], np.int8)
        self.lazy_small: LazySmall | None = None
        if load_small:
            fr_nm = "world" if world else "lane"
            has_bin_small = all(
                isinstance(lm.get("small"), dict) and fr_nm in lm["small"]
                for lm in lms
            )
            if has_bin_small:
                g_offs = np.cumsum([0, *(int(m["G"]) for m in ms[:-1])])
                g_tgs = np.array([int(m["Tg"]) for m in ms], np.int64)
                sm_arrays: dict[str, list[np.ndarray]] = {k: [] for k in SMALL_BIN_KEYS}
                for sid, (s_view, lm) in enumerate(zip(lds, lms)):
                    spec = lm["small"][fr_nm]
                    for k in SMALL_BIN_KEYS:
                        dt, sh = spec[k]
                        bin_nm = f"sm_{fr_nm}.{k}.bin"
                        a = _open(s_view, bin_nm, dt, tuple(sh))
                        sm_arrays[k].append(a)
                        if not ram:
                            lbl_bindings[sid].append((sm_arrays[k], sid, bin_nm, dt, tuple(sh), a))
                self.lazy_small = LazySmall(sm_arrays, self.C, self.L, g_offs, g_tgs)
                if self.packed_stores:   # startup_summary reads whole arrays: decompressed one store at a time
                    self.lazy_small._full = lambda k, sid, f_=fr_nm: lds[sid].open_bin(
                        f"sm_{f_}.{k}.bin", lms[sid]["small"][f_][k][0], tuple(lms[sid]["small"][f_][k][1]))
                self._game_small = {}
                print0(f"small labels: zero-copy mmap LazySmall ({len(lds)} stores, frame={fr_nm})")
            else:
                Tg = max(int(m["Tg"]) for m in ms)
                n_tot = len(self.G)
                g_offs = np.cumsum([0, *(int(m["G"]) for m in ms[:-1])])
                sm_out: dict[str, np.ndarray] = {}
                for i_s, (s_view, g0) in enumerate(zip(lds, g_offs.tolist())):
                    part = s_view.load_npz(f"small_{fr_nm}.npz", SMALL)
                    gn = part["M"].shape[0]
                    t_p = part["M"].shape[1]
                    for k in SMALL:
                        a = part[k]
                        if k not in sm_out:
                            sm_out[k] = np.zeros((n_tot, Tg, *a.shape[2:]), dtype=a.dtype)
                        sm_out[k][g0:g0 + gn, :t_p] = a
                    del part
                self._game_small = sm_out
                rc_nm = f"rune_codes_{fr_nm}.npy"
                if all(s_view.exists(rc_nm) for s_view in lds):
                    rc = np.zeros((n_tot, Tg), dtype=np.int8)
                    for s_view, g0 in zip(lds, g_offs.tolist()):
                        a = s_view.load_npy(rc_nm)
                        rc[g0:g0 + a.shape[0], :a.shape[1]] = a
                    print0(f"rune slots: loaded cached {rc_nm} ({len(lds)} stores)")
                else:
                    rc = rune_codes(self, world, Tg)
                self._game_small = model_small(self._game_small, rc)
        else:
            self._game_small = {}
        self._stores = ds
        self._label_stores = lds
        self._obs_bin_names = obs_bin_names
        self._lbl_bin_names = lbl_bin_names
        self._obs_bindings = obs_bindings
        self._lbl_bindings = lbl_bindings
        self.g_first = np.cumsum([0, *(int(m["G"]) for m in ms[:-1])]).astype(np.int64)
        self.crop_store = np.repeat(np.arange(len(ds), dtype=np.int32), [int(m["G"]) for m in ms])[self.C[:, 0]]
        self.tabs = streams.tables_dev()
        self._caps, self._fn, self._ncap = {}, {}, {}
        self.frames: Any = None
        print0(f"stream whole: {len(self.G)} games ({len(ds)} {'packs' if self.packed_stores else 'store dirs'}), "
               f"{len(self.E)} crops of {self.L} steps (--hist {hist}, frame {'world' if world else 'lane'}), "
               f"{self.nbytes_all / 2 ** 30:.2f} GiB in {time.time() - t0:.1f} s")
        if self.packed_stores:
            from dotabc.data.framestore import BlockFrameStore
            t_f = time.time()
            BlockFrameStore(self, dec_threads=dec_threads)
            print0(f"stream whole: {self.frames.stats_str()} (in {time.time() - t_f:.1f} s)")

    def attach_frames(self, frames: Any) -> None:
        """Attach a BlockFrameStore: packed() and lazy_small then read per-chunk stages of block frames."""
        self.frames = frames
        if self.lazy_small is not None:
            self.lazy_small._frames = frames

    def prefetch_chunk(self, ids: Sequence[int] | np.ndarray) -> None:
        if self.frames is not None:
            self.frames.prefetch(ids)

    def stage_chunk(self, ids: Sequence[int] | np.ndarray) -> None:
        if self.frames is not None:
            self.frames.stage(ids)

    def close(self) -> None:
        """Release frame-store workers/DDicts and close any open PackStore mmaps."""
        if self.frames is not None:
            self.frames.close()
        for s in {id(x): x for x in (*self._stores, *self._label_stores)}.values():
            if hasattr(s, "close"):
                s.close()

    def crop(self, A: np.ndarray, fill: Any = 0) -> np.ndarray:
        """Per-game arrays cut into the crops.

        Args:
            A: [G, Tg, ...] per game step.
            fill: the value past a game's step axis.

        Returns:
            [crops, L, ...] of A's dtype.
        """
        A = np.asarray(A)
        t = self.C[:, 1:2] + np.arange(self.L)
        ok = t < A.shape[1]
        out = A[self.C[:, :1], np.minimum(t, A.shape[1] - 1)]
        return np.where(ok.reshape(ok.shape + (1,) * (A.ndim - 2)), out, np.asarray(fill, A.dtype))

    def vec_labels(self, K: int) -> np.ndarray | None:
        """Direction labels of vector-targeted casts (direction_labels), per crop step.

        Args:
            K: the direction bins.

        Returns:
            [crops, L] int16 direction bin (-1 none), or None without vecs.parquet.
        """
        if not self.vec_dirs:
            return None
        world = self.decode["world"]
        cols_ = ("ep", "step", "slot") + (("wpx", "wpy", "wvx", "wvy") if world else ("px", "py", "vx", "vy"))
        ts = [(open_store(x).read_parquet("vecs.parquet", columns=list(cols_)), g0) for x, g0 in self.vec_dirs]
        rows = {c: np.concatenate([t[c].to_numpy().astype(np.int64) + (g0 if c == "ep" else 0) for t, g0 in ts])
                for c in cols_}
        Ys = self._game_small["Ys"]
        Y = direction_labels(len(self.G), Ys.shape[1], rows, Ys, K, world)
        print0(f"vec: {len(rows['ep'])} vector casts, {int((Y >= 0).sum())} direction labels (K {K})")
        return self.crop(Y, -1)

    def small(self) -> ActionLabels:
        """The crops' host label arrays; also sets self.cast_small (CastLabels).

        Returns:
            ActionLabels(unit_mask, order_type, attack_tgt, move_cell, valid, act_gate) — also unpackable as
            (M, Yt, Yg, Yc, V, cp). Past the stored step axis: 0, attack_tgt/move_cell -1; valid/act_gate False outside
            the loss window.
        """
        s = self._game_small
        c = {k: self.crop(s[k], FILL.get(k, 0)) for k in SMALL}
        t = self.C[:, 1:2] + np.arange(self.L)
        loss = (t >= self.C[:, 2:3]) & (t < self.C[:, 3:4])
        c["V"] = c["V"] & loss
        c["cp"] = c["cp"] & loss
        nsum = lambda k: c[k].astype(np.int64).sum(1)
        self.cast_small = CastLabels(c["Ys"], c["Yu"], c["Yq"], nsum("NATS"), nsum("NMPS"), nsum("NATHS"))
        return ActionLabels(c["M"], c["Yt"], c["Yg"], c["Yc"], c["V"], c["cp"])

    def _span(self, c: int) -> tuple[int, int, int, np.ndarray, int]:
        """Crop c's blocks: (its game's first block, k0, k1, the starts) and its s0 (the step before its first)."""
        s0 = int(self.C[c, 1]) - 1
        f, _ = self.blk[self.C[c, 0]]
        B = self.B[self.C[c, 0]]
        return f, np.searchsorted(B, max(s0, 0), "right") - 1, np.searchsorted(B, s0 + self.L, "right") - 1, B, s0

    def _blocks(self, ids: Sequence[int] | np.ndarray, *, pad_to: int | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The crops' blocks (padded with the empty block to self.per a crop) and their placement in the crops."""
        ids = np.asarray(ids, np.int64)
        n = len(ids)
        n_pad = max(n, int(pad_to)) if pad_to is not None else n
        bid, bc, bb, mf, first, s0 = [], [], [], [], np.zeros(n_pad, np.int32), np.zeros(n_pad, np.int32)
        for i, c in enumerate(ids):
            f, k0, k1, B, s0[i] = self._span(c)
            first[i] = len(bid)
            for k in range(k0, k1 + 1):
                bid.append(f + k); bc.append(i); bb.append(max(B[k] - 1, 0)); mf.append(int(B[k] > 0))
        pad = self.per * n_pad - len(bid)
        bid += [self.empty] * pad; bc += [n_pad] * pad; bb += [0] * pad; mf += [0] * pad
        return (np.asarray(bid, np.int64), {"c": np.asarray(bc, np.int32), "base": np.asarray(bb, np.int32),
                                            "mf": np.asarray(mf, np.int32), "first": first, "s0": s0})

    def caps(self, n: int) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
        """Stream row capacities for a batch of n blocks (cached per n).

        Args:
            n: blocks in the batch.

        Returns:
            (typical, worst), each {table: one capacity per CNT column}: typical = mean + 8 sd over n blocks
            (rounded up to a multiple of 64 to keep shapes static), capped at the sum of the n largest blocks;
            worst = n x the largest block.
        """
        if n not in self._caps:
            w = streams.caps(self.S, n)
            t = {}
            for k, (_, c) in self.S["tables"].items():
                c = c.astype(np.float64)
                vals = []
                for j in range(len(CNT)):
                    raw = int(np.ceil(n * c[:, j].mean() + 8 * np.sqrt(n) * c[:, j].std())) + 1
                    rnd = ((raw + 63) // 64) * 64
                    vals.append(min(w[k][j], rnd))
                t[k] = tuple(vals)
            self._caps[n] = (t, {k: tuple(int(n * c[:, j].max()) + 1 for j in range(len(CNT)))
                                 for k, (_, c) in self.S["tables"].items()})
        return self._caps[n]

    def packed(self, ids: Sequence[int] | np.ndarray, *, pad_to: int | None = None) -> tuple[np.ndarray, ...]:
        """The host side of a batch of crops: the flat leaves of their blocks' streams (for expand_dev/expand_host).

        Args:
            ids: [n] crop indices.
            pad_to: optional fixed crop count >= len(ids). When set and len(ids) < pad_to, the tail is padded by
                repeating ids[-1] so expand_dev/expand_host compiles a single static shape for all chunks.

        Returns:
            The pytree leaves (jax.tree_util order) of the gathered streams, the crops' meta (os, hi, rad) and the
            block placement.

        Raises:
            ValueError: two batches with the same leaf shapes got different row capacities (expand_dev's jit keys on
                the shapes).
        """
        import jax
        ids = np.asarray(ids, np.int64)
        n_pad = max(len(ids), int(pad_to)) if (pad_to is not None and len(ids) > 0) else len(ids)
        bid, blk = self._blocks(ids, pad_to=n_pad)
        t, w = self.caps(len(bid))
        tot = {k: c[bid].sum(0) for k, (_, c) in self.S["tables"].items()}
        fits = lambda c_: all((tot[k] < np.asarray(c_[k])).all() for k in c_)
        cp = t if fits(t) else w
        P = streams.gather(*self.frames.gather_source(ids, bid), cp) if self.frames is not None else streams.gather(self.S, bid, cp)
        g = self.C[ids, 0]
        if n_pad > len(ids):
            g = np.concatenate([g, np.full(n_pad - len(ids), g[-1], dtype=g.dtype)])
        P["meta"] = {"hi": self.hi[g], "rad": self.rad[g]}
        P["blk"] = blk
        o = tuple(jax.tree_util.tree_leaves(P))
        sh = tuple(x.shape for x in o)
        nc = {k: c[2] for k, c in cp.items()}
        if self._ncap.setdefault(sh, nc) != nc:
            raise ValueError(f"whole: chunks of {len(ids)} crops, the same stream shapes at row capacities "
                             f"{self._ncap[sh]} and {nc}")
        return o

    def _expand_fn(self):
        import jax, jax.numpy as jnp
        if "fn" not in self._fn:
            pm, T, tabs, dec = self.pmax, self.L + 1, self.tabs, self.decode
            P0 = streams.gather(self.S, np.zeros(0, np.int64))   # the tree structure only
            P0["meta"] = {"hi": 0, "rad": 0}
            P0["blk"] = {"c": 0, "base": 0, "mf": 0, "first": 0, "s0": 0}
            td = jax.tree_util.tree_structure(P0)

            def f(div: Array, leaves: tuple[Array, ...]) -> tuple[Array, ...]:
                """The jitted expansion of one batch."""
                P = jax.tree_util.tree_unflatten(td, leaves)
                n = P["meta"]["hi"].shape[0]
                nc = self._ncap[tuple(x.shape for x in leaves)]
                o = streams.expand({**P, "div": div, "ncap": nc, "pmax": pm, "spec": TABLES,
                                    "blk": {**P["blk"], "T": T}},
                                n, T, tabs, jnp, decode=dec)
                return tuple(x[:, 1:] for x in o[:10]) + (o[10],)
            self._fn["fn"] = f
        return self._fn["fn"]

    def expand_dev(self, d_: Sequence[Array]) -> tuple[Array, ...]:
        """packed()'s leaves on the device -> the model input arrays of the crops (streams.expand, jitted once).

        decode is captured at the first call.

        Args:
            d_: packed()'s leaves (device arrays).

        Returns:
            The 11 arrays X, G, M, ENT, MI, MR, MS, A, AI, AM [n, L, ...] (the leading step before each crop cut off)
            and HI [n, 2] hero ids (+ the KV set index: [n, 3]) (docs/spec.md section 9).
        """
        import jax
        if "jit" not in self._fn:
            self._fn["jit"] = jax.jit(self._expand_fn())
            self._fn["div"] = jax.device_put(streams.div_tables())
        return self._fn["jit"](self._fn["div"], tuple(d_))

    def expand_host(self, d_: Sequence[np.ndarray], *, bitpack_mods: bool = False) -> tuple[Array, ...]:
        """packed()'s host leaves -> expanded arrays on host CPU (OpenMP C++ fast path, fallback XLA CPU)."""
        from dotabc.data import expand_cpu
        if expand_cpu.get_lib() is not None:
            if "cpp_td" not in self._fn:
                import jax
                P0 = streams.gather(self.S, np.zeros(0, np.int64))   # the tree structure only
                P0["meta"] = {"hi": 0, "rad": 0}
                P0["blk"] = {"c": 0, "base": 0, "mf": 0, "first": 0, "s0": 0}
                self._fn["cpp_td"] = jax.tree_util.tree_structure(P0)
                self._fn["cpp_div"] = streams.div_tables()
            import jax
            P_dict = jax.tree_util.tree_unflatten(self._fn["cpp_td"], d_)
            return expand_cpu.expand_packed_cpp(
                P_dict, self.L + 1, self.tabs, self._fn["cpp_div"],
                world=bool(self.decode["world"]), bitpack_mods=bitpack_mods,
            )
        import jax
        cpu = jax.devices("cpu")[0]
        if "jit_cpu" not in self._fn:
            self._fn["jit_cpu"] = jax.jit(self._expand_fn())
            self._fn["div_cpu"] = jax.device_put(streams.div_tables(), cpu)
        leaves_cpu = tuple(jax.device_put(x, cpu) for x in d_)
        return self._fn["jit_cpu"](self._fn["div_cpu"], leaves_cpu)


# ------------------------------------------------------------------------------------------- vector-cast directions
#
# vecs.parquet holds each vector cast's start point (px py, the cast click) and second point (vx vy, the vector order
# sent just before it; Void Spirit's Aether Remnant is the only vector cast of the five heroes). The label is the angle
# start -> second point in K bins (bin 0 along +x, counter-clockwise, centred as the cast cell head's directions: K =
# NDIR puts the bins on the cell head's 16 directions). Only the direction: the remnant's length is fixed by the
# ability. The head is dotabc.model.vec_* (not wired into forward or the loss).

VEC_K = NDIR             # 22.5 deg bins
VEC_MIN_LEN = 16.0       # a second point closer than this to the start: no direction (no label)
VEC_LEN = 300.0          # the emitted second point's distance from the start (human drags: 90-394, median ~250)


def dir_bin(dx: Any, dy: Any, K: int = VEC_K) -> np.ndarray:
    """The angle of (dx, dy) in K centred bins (bin 0 along +x, counter-clockwise, as the cell head's directions).

    Args:
        dx: [...] x offsets.
        dy: [...] y offsets.
        K: the number of bins.

    Returns:
        [...] int64 bins; -1 where the vector is shorter than VEC_MIN_LEN.
    """
    dx, dy = np.asarray(dx, np.float64), np.asarray(dy, np.float64)
    b = np.rint(np.arctan2(dy, dx) / (2 * math.pi / K)).astype(np.int64) % K
    return np.where(np.hypot(dx, dy) >= VEC_MIN_LEN, b, -1)


def end_point(x: Any, y: Any, b: Any, K: int = VEC_K, length: float = VEC_LEN) -> tuple[np.ndarray, np.ndarray]:
    """A direction bin's second point of the order from the start (x, y), at the bin's centre angle.

    Args:
        x: [...] start x.
        y: [...] start y.
        b: [...] direction bins.
        K: the number of bins.
        length: the second point's distance from the start.

    Returns:
        ([...] f64 x, [...] f64 y).
    """
    a = np.asarray(b, np.float64) * (2 * math.pi / K)
    return np.asarray(x, np.float64) + length * np.cos(a), np.asarray(y, np.float64) + length * np.sin(a)


def direction_labels(n: int, Tg: int, rows: dict, Ys: Any = None, K: int = VEC_K, world: bool = True) -> np.ndarray:
    """Direction labels of vecs.parquet's rows.

    Args:
        n: the number of games.
        Tg: steps per game.
        rows: vecs.parquet's columns (ep the game, step, slot, and the points: w* world or lane columns).
        Ys: [n, Tg] the games' slot labels: a row counts only at a step whose cast label is its slot (the step's last
            cast; a later click in the step replaced it). None: every row counts.
        K: the number of bins.
        world: read the world-frame points (wpx ..) instead of the lane frame's.

    Returns:
        [n, Tg] int16 direction bins (-1 none).
    """
    out = np.full((n, Tg), -1, np.int16)
    if not len(rows["ep"]):
        return out
    c = (lambda k: np.asarray(rows["w" + k], np.float64)) if world else (lambda k: np.asarray(rows[k], np.float64))
    g, s, sl = (np.asarray(rows[k], np.int64) for k in ("ep", "step", "slot"))
    b = dir_bin(c("vx") - c("px"), c("vy") - c("py"), K)
    ok = (g >= 0) & (g < n) & (s >= 0) & (s < Tg) & (b >= 0)
    if Ys is not None:
        ok[ok] = np.asarray(Ys)[g[ok], s[ok]] == sl[ok]
    out[g[ok], s[ok]] = b[ok]
    return out
