"""Block-level reads of packs (dotabc.data.pack) for training: global shuffle with the packs resident compressed.

The packs are memory-mapped (from a fast local directory: dotabc.data.pack.materialize); each chunk's crops need
~1.9 blocks each, and only those blocks' frames of the members the trainer reads are decompressed, into a short-lived
per-chunk *stage* built ahead in the background: miniature stream tables for streams.gather and the games'
small-label arrays for LazySmall.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Sequence

import numpy as np

from dotabc.data import streams

_ONE = np.zeros(64, np.uint8)
_PER = {"tk": 0, "tn": 0, "base": 0, "mode": 0, "rs": 1, "rl": 1, "ev": 3, "d8": 4}


def _default_threads() -> int:
    env = os.environ.get("DOTABC_FRAME_THREADS")
    if env:
        return max(1, int(env))
    return min(8, max(2, (os.cpu_count() or 8) // 3))


def _layout(stream: Any, sid: int) -> tuple[list[tuple[str, str, np.dtype, tuple[int, ...]]], np.ndarray,
                                             dict[int, np.ndarray], np.ndarray, int]:
    """Pack sid's members the trainer reads [(name, "raw"|"lbl", dtype, tail)], their rows per block [B, M] int64,
    the sm_* members' first step per block {col: [B]}, bytes per row [M] and the pack's first global block."""
    ds, lds = stream._stores, stream._label_stores   # the same stores when labels sit with the raw data
    blk = ds[sid].load_npy("blocks.npy").astype(np.int64)
    G = len(blk)
    g0 = int(stream.g_first[sid])
    gblk = stream.blk[g0:g0 + G].astype(np.int64)
    assert (gblk[:, 1] == blk[:, 1]).all() and (gblk[:, 0] - gblk[0, 0] == blk[:, 0] - blk[0, 0]).all(), sid
    assert len(blk) <= 1 or (np.diff(blk[:, 0]) == blk[:-1, 1]).all(), f"{sid}: blocks not game-major contiguous"
    nb = blk[:, 1]
    game = np.repeat(np.arange(G), nb)
    first = np.r_[0, np.cumsum(nb)[:-1]]
    last = np.r_[first[1:], len(game)] - 1
    lid = blk[game, 0] + np.arange(len(game)) - first[game]
    Ball = np.concatenate([stream.B[g0 + g] for g in range(G)]).astype(np.int64)
    kinds = [("raw", ds[sid], stream._obs_bindings[sid]), ("lbl", lds[sid], stream._lbl_bindings[sid])]
    members, rows, rbs, lo_by_col = [], [], [], {}
    cnt_cache: dict[tuple[str, str], np.ndarray] = {}
    for kind, st, binds in kinds:
        for _, _, bin_nm, dt, sh, _ in binds:
            dt_ = np.dtype(dt)
            tail = tuple(int(x) for x in sh[1:])
            mi = len(members)
            members.append((bin_nm, kind, dt_, tail))
            if bin_nm.startswith("sm_"):
                Tg = int(tail[0])
                lo = np.minimum(Ball, Tg)
                lo[first] = 0
                hi = np.r_[lo[1:], Tg]
                hi[last] = Tg
                r = hi - lo
                lo_by_col[mi] = lo
                rbs.append(dt_.itemsize * int(np.prod(tail[1:], dtype=np.int64)))
            else:
                t_, s_ = bin_nm[:-len(".bin")].split(".")
                if (kind, t_) not in cnt_cache:
                    cnt_cache[(kind, t_)] = st.load_npy(f"{t_}.cnt.npy")
                r = cnt_cache[(kind, t_)][:, _PER[s_]].astype(np.int64)[lid]
                rbs.append(dt_.itemsize * int(np.prod(tail, dtype=np.int64)))
            rows.append(r)
    R = np.stack(rows, 1) if rows else np.zeros((len(game), 0), np.int64)
    return members, R, lo_by_col, np.array(rbs, np.int64), int(gblk[0, 0])


class _Stage:
    __slots__ = ("need", "out", "S", "games", "mini", "small", "g_offs", "g_tgs", "nbytes")


class BlockFrameStore:
    """Serves WholeStream.packed() and LazySmall from per-chunk stages of decompressed block frames.

    Args:
        stream: a WholeStream over packs (attaches itself to it).
        dec_threads: zstd decompression threads (default from DOTABC_FRAME_THREADS or the CPU count).
        keep: stages kept after use (chunks in flight read them), at most.
        keep_bytes: decompressed bytes of the kept stages, at most (the newest two always stay).
    """

    def __init__(self, stream: Any, *, dec_threads: int | None = None, keep: int = 6,
                 keep_bytes: int = 1 << 30) -> None:
        self.stream = stream
        self.n = len(stream._stores)
        self.threads = dec_threads or _default_threads()
        self.keep, self.keep_bytes = keep, keep_bytes
        self._lk = threading.Lock()
        self._ahead = ThreadPoolExecutor(2, thread_name_prefix="dotabc-frames-ahead")
        self._stages: list[tuple[np.ndarray, Future]] = []
        self.stats = {"stages": 0, "blocks": 0, "frames": 0, "bytes": 0, "sec": 0.0, "wait_sec": 0.0}
        fr = "world" if stream.decode["world"] else "lane"

        # Per (block, member) only a uint32 frame offset is kept (~4 B x members a block: 1.7M blocks x 49 members
        # is 0.3 GiB); addresses, dictionaries and blob ends are per (pack, member), decompressed sizes come from the
        # stream's counts (tables) and the blocks' step ranges (sm_*).
        from dotabc.data import expand_cpu
        tabs = stream.S["tables"]
        self._dicts: list[Any] = [None]
        self._bases: list[np.ndarray] = []
        self.compressed_bytes = 0
        members0 = None
        b0s, nbl, offs, lo_l, hi_l, tg = [], [], [], [], [], []
        for sid in range(self.n):
            mem, R, lo_by_col, rb, b0 = _layout(stream, sid)
            if members0 is None:
                members0, self.rb = mem, rb
                M = len(mem)
                self.base = np.zeros((self.n, M), np.uint64)
                self.tot = np.zeros((self.n, M), np.int64)
                self.ddp = np.zeros((self.n, M), np.uint16)
            assert [m[0] for m in mem] == [m[0] for m in members0], f"pack {sid}: other members than pack 0"
            nb_s = len(R)
            los = list(lo_by_col.values())
            assert all((x == los[0]).all() for x in los), f"pack {sid}: sm_* members cut differently"
            lo = los[0] if los else np.zeros(nb_s, np.int64)
            sm_i = list(lo_by_col)
            hi = lo + (R[:, sm_i[0]] if sm_i else 0)
            off_s = np.zeros((nb_s, M), np.uint32)
            stores = {"raw": stream._stores[sid], "lbl": stream._label_stores[sid]}
            for i, (nm, kind, _, _) in enumerate(mem):
                if i in lo_by_col:
                    assert (R[:, i] == hi - lo).all(), (sid, nm)
                else:   # the counts the stages read are the stream's own
                    t_, s_ = nm[:-len(".bin")].split(".")
                    c = tabs[t_][1][b0:b0 + nb_s, _PER[s_]]
                    assert (c == R[:, i]).all(), f"pack {sid} {nm}: the stream's counts differ from the pack's"
                blob, off, raw, dic = stores[kind].frames(nm)
                assert len(raw) == nb_s, f"pack {sid} {nm}: {len(raw)} blocks, {nb_s} in the layout"
                want = R[:, i] * rb[i]
                if not (raw == want).all():
                    j = int(np.flatnonzero(raw != want)[0])
                    raise ValueError(f"pack {stores[kind].path} {nm} block {j}: {raw[j]} bytes, the layout says {want[j]}")
                assert off[-1] < 1 << 32, f"pack {sid} {nm}: a member over 4 GiB"
                arr = np.frombuffer(blob, np.uint8) if len(blob) else _ONE
                self._bases.append(arr)
                self.base[sid, i] = arr.ctypes.data
                self.tot[sid, i] = off[-1]
                off_s[:, i] = off[:-1]
                if dic is not None:
                    self._dicts.append(dic)
                    self.ddp[sid, i] = len(self._dicts) - 1
            b0s.append(b0)
            nbl.append(nb_s)
            offs.append(off_s)
            lo_l.append(lo)
            hi_l.append(hi)
            yt = [j for j, m in enumerate(mem) if m[0] == f"sm_{fr}.Yt.bin"]
            tg.append(mem[yt[0]][3][0] if yt else 0)
            del R, lo_by_col
        assert len(self._dicts) < 1 << 16
        self.members = members0
        self.col = {nm[:-len(".bin")]: i for i, (nm, *_r) in enumerate(members0)}
        self.pack_b0 = np.array(b0s, np.int64)
        self.nbl = np.array(nbl, np.int64)
        assert (self.pack_b0 == np.r_[0, np.cumsum(self.nbl)[:-1]] + self.pack_b0[0]).all(), "packs' blocks not contiguous"
        self.b_base = int(self.pack_b0[0])
        self.pack_g0 = self.pack_b0 - self.b_base
        self.off = np.concatenate(offs)                       # [NB, M] uint32: each frame's offset in its member
        self.lo = np.concatenate(lo_l).astype(np.int32)        # [NB] sm_* blocks' first / end steps
        self.hi = np.concatenate(hi_l).astype(np.int32)
        del offs, lo_l, hi_l
        self.tg_sid = np.array(tg, np.int64)
        self._tcol = [(i, nm[:-len(".bin")].split(".")[0], _PER[nm[:-len(".bin")].split(".")[1]])
                      for i, (nm, *_r) in enumerate(members0) if not nm.startswith("sm_")]
        self._smcol = [i for i, (nm, *_r) in enumerate(members0) if nm.startswith("sm_")]
        self._dh = np.array([0, *(expand_cpu.zstd_ddict(d, by_ref=True) for d in self._dicts[1:])], np.uint64)
        self._pyd: dict[int, Any] = {}
        for s in {id(x): x for x in (*stream._stores, *stream._label_stores)}.values():
            self.compressed_bytes += s.path.stat().st_size

        G_all = len(stream.blk)
        gb = np.repeat(np.arange(G_all, dtype=np.int64), stream.blk[:, 1].astype(np.int64))
        self.bkey = (gb << 32) | np.concatenate([np.asarray(stream.B[g], np.int64) for g in range(G_all)])
        assert (np.diff(self.bkey) > 0).all() and len(self.bkey) == int(stream.blk[:, 1].sum())
        self.g_end = np.cumsum([len(s.load_npy("blocks.npy")) for s in stream._stores])
        tabs = stream.S["tables"]
        self._proto = {k: {s_: (a.dtype, tuple(a.shape[1:])) for s_, a in st.items()} for k, (st, _) in tabs.items()}
        self._sm = {k[len(f"sm_{fr}."):]: i for k, i in self.col.items() if k.startswith(f"sm_{fr}.")}
        stream.attach_frames(self)

    # ------------------------------------------------------------------------------------------------- stages
    def _needed_blocks(self, ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Sorted unique global block ids read by crops ids."""
        ws = self.stream
        C = ws.C[np.asarray(ids, np.int64)]
        g = C[:, 0].astype(np.int64)
        s0 = C[:, 1].astype(np.int64) - 1
        k0 = np.searchsorted(self.bkey, (g << 32) | np.maximum(s0, 0), "right") - 1
        k1 = np.searchsorted(self.bkey, (g << 32) | (s0 + ws.L), "right") - 1
        n = k1 - k0 + 1
        idx = np.repeat(k0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        return np.unique(idx + int(ws.blk[0, 0]))

    def _rows(self, need: np.ndarray, gidx: np.ndarray) -> np.ndarray:
        """[n, M] rows of each member in blocks need (global ids; gidx: from the first pack's first block)."""
        R = np.zeros((len(need), len(self.members)), np.int64)
        tabs = self.stream.S["tables"]
        for i, t_, per in self._tcol:
            R[:, i] = tabs[t_][1][need, per]
        if self._smcol:
            R[:, self._smcol] = (self.hi[gidx] - self.lo[gidx]).astype(np.int64)[:, None]
        return R

    def _frames_of(self, gidx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """[n, M] frame addresses, compressed sizes and dictionary indices of blocks gidx."""
        pk = np.searchsorted(self.pack_g0, gidx, side="right") - 1
        o = self.off[gidx].astype(np.int64)
        nxt = gidx + 1
        last = nxt == self.pack_g0[pk] + self.nbl[pk]
        end = np.where(last[:, None], self.tot[pk], self.off[np.minimum(nxt, len(self.off) - 1)].astype(np.int64))
        return self.base[pk] + o.astype(np.uint64), end - o, self.ddp[pk]

    def _decompress(self, src: np.ndarray, srcsz: np.ndarray, dst: np.ndarray, dstsz: np.ndarray,
                    dd: np.ndarray) -> None:
        from dotabc.data import expand_cpu
        if (len(self._dicts) == 1 or self._dh[1:].all()) and expand_cpu.zstd_frames(
                src, srcsz, dst, dstsz, self.threads, self._dh[dd] if len(self._dicts) > 1 else None):
            return
        import zstandard as zstd
        for s, ss, t, ts, k in zip(src.tolist(), srcsz.tolist(), dst.tolist(), dstsz.tolist(), dd.tolist()):
            if ts > 0:
                if k not in self._pyd:
                    self._pyd[k] = zstd.ZstdDecompressor(
                        dict_data=None if k == 0 else zstd.ZstdCompressionDict(bytes(self._dicts[k])))
                out = self._pyd[k].decompress(ctypes.string_at(s, ss), max_output_size=ts)
                assert len(out) == ts
                ctypes.memmove(t, out, ts)

    def _build_stage(self, need: np.ndarray) -> _Stage:
        t0 = time.perf_counter()
        ws = self.stream
        nb = len(need)
        gidx = need - self.b_base
        R = self._rows(need, gidx)
        Lb = R * self.rb                                          # [nb, M] decompressed bytes
        st = _Stage()
        st.need = need
        sm_cols = np.zeros(Lb.shape[1], bool)
        sm_cols[list(self._sm.values())] = True
        # table members: one buffer; sm_* members: straight into the games' small-label arrays
        Lt = np.where(sm_cols[None, :], 0, Lb)
        out = np.empty(max(1, int(Lt.sum())), np.uint8)
        O = (np.cumsum(Lt.reshape(-1)) - Lt.reshape(-1)).reshape(Lt.shape).astype(np.uint64) + np.uint64(out.ctypes.data)
        st.out = out
        gg = np.searchsorted(ws.blk[:, 0], need, side="right") - 1
        games, ginv = np.unique(gg, return_inverse=True)
        st.games, st.small = games, None
        nbytes = int(Lt.sum())
        if self._sm and nb:
            tg = self.tg_sid[np.searchsorted(self.g_end, games, side="right")]
            order = np.argsort(tg, kind="stable")
            st.mini = np.empty(len(games), np.int64)
            st.mini[order] = np.arange(len(games))
            cut = np.flatnonzero(np.diff(tg[order])) + 1
            groups = np.split(order, cut)
            st.g_offs = np.array([g_[0] for g_ in np.split(np.arange(len(games)), cut)], np.int64)
            st.g_tgs = np.array([tg[g_[0]] for g_ in groups], np.int64)
            grp_of = np.empty(len(games), np.int64)
            row_of = np.empty(len(games), np.int64)
            for gi_, g_ in enumerate(groups):
                grp_of[g_] = gi_
                row_of[g_] = np.arange(len(g_))
            bg, br = grp_of[ginv], row_of[ginv]
            st.small = {}
            for key, i in self._sm.items():
                _, _, dt, tail = self.members[i]
                arrs = [np.empty((len(g_), int(st.g_tgs[gi_]), *tail[1:]), dt) for gi_, g_ in enumerate(groups)]
                st.small[key] = arrs
                a_ptr = np.array([a.ctypes.data for a in arrs], np.uint64)[bg]
                O[:, i] = a_ptr + ((br * st.g_tgs[bg] + self.lo[gidx]) * self.rb[i]).astype(np.uint64)
                nbytes += sum(a.nbytes for a in arrs)
        nz = Lb.reshape(-1) > 0
        src, srcsz, dd = self._frames_of(gidx)
        self._decompress(src.reshape(-1)[nz], srcsz.reshape(-1)[nz], O.reshape(-1)[nz], Lb.reshape(-1)[nz],
                         dd.reshape(-1)[nz])
        one = np.uint64(_ONE.ctypes.data)
        tables = {}
        for k, (_, c) in ws.S["tables"].items():
            sts = {}
            for s_, (dt, tail) in self._proto[k].items():
                i = self.col.get(f"{k}.{s_}")
                keep = R[:, i] > 0 if (i is not None and nb) else np.zeros(0, bool)
                if not keep.any():
                    sts[s_] = np.zeros((0, *tail), dt)
                    continue
                ptr = np.where(Lb[:, i] > 0, O[:, i], one)[keep]
                sts[s_] = streams.ChunkedArray.from_ptrs(ptr, R[keep, i], dt, tail, out)
            tables[k] = (sts, np.concatenate([c[need], np.zeros((1, c.shape[1]), c.dtype)]))
        st.S = {"tables": tables, "meta": {"hi": np.zeros((nb + 1, 2), np.int32)}}
        st.nbytes = nbytes
        with self._lk:
            self.stats["stages"] += 1
            self.stats["blocks"] += nb
            self.stats["frames"] += int(nz.sum())
            self.stats["bytes"] += nbytes
            self.stats["sec"] += time.perf_counter() - t0
        return st

    def _prune(self) -> None:
        size = lambda f: f.result().nbytes if f.done() and f.exception() is None else 0
        while len(self._stages) > 2 and (len(self._stages) > self.keep
                                         or sum(size(f) for _, f in self._stages) > self.keep_bytes):
            del self._stages[0]

    def stage(self, ids: Sequence[int] | np.ndarray) -> _Stage:
        """The stage holding crops ids' blocks (a kept or prefetched one when it covers them)."""
        need = self._needed_blocks(ids)
        t0 = time.perf_counter()
        with self._lk:
            for g_, fut in reversed(self._stages):
                if len(need) <= len(g_) and np.isin(need, g_, assume_unique=True).all():
                    break
            else:
                fut = Future()
                self._stages.append((need, fut))
                self._prune()
                own, fut = fut, None
        if fut is None:
            try:
                own.set_result(self._build_stage(need))
            except BaseException as e:
                own.set_exception(e)
            fut = own
        st = fut.result()
        self.stats["wait_sec"] += time.perf_counter() - t0
        return st

    def prefetch(self, ids: Sequence[int] | np.ndarray) -> None:
        """Build crops ids' stage in the background."""
        need = self._needed_blocks(ids)
        with self._lk:
            if any(len(need) <= len(g_) and np.isin(need, g_, assume_unique=True).all() for g_, _ in self._stages):
                return
            fut = Future()
            self._stages.append((need, fut))
            self._prune()

        def run() -> None:
            try:
                fut.set_result(self._build_stage(need))
            except BaseException as e:
                fut.set_exception(e)
        self._ahead.submit(run)

    def gather_source(self, ids: np.ndarray, bid: np.ndarray) -> tuple[dict, np.ndarray]:
        """(stream store, row ids) for streams.gather of global blocks bid of crops ids."""
        st = self.stage(ids)
        out = np.full(len(bid), len(st.need), np.int64)
        real = bid != self.stream.empty
        pos = np.searchsorted(st.need, bid[real])
        assert (st.need[np.minimum(pos, len(st.need) - 1)] == bid[real]).all(), "a block outside the stage"
        out[real] = pos
        return st.S, out

    def small(self, ids: Sequence[int] | np.ndarray) -> tuple[Any, np.ndarray]:
        """(a LazySmall over the stage's games, row ids) for crops ids."""
        from dotabc.data.dataset import LazySmall
        ids = np.asarray(ids, np.int64)
        st = self.stage(ids)
        C = self.stream.C[ids].copy()
        C[:, 0] = st.mini[np.searchsorted(st.games, C[:, 0])]
        return LazySmall(st.small, C, self.stream.L, st.g_offs, st.g_tgs), np.arange(len(ids))

    def close(self) -> None:
        self._ahead.shutdown(wait=True)
        with self._lk:
            self._stages.clear()
        from dotabc.data import expand_cpu
        for h in self._dh[1:].tolist():
            expand_cpu.zstd_ddict_free(h)
        self._dh[:] = 0

    def stats_str(self) -> str:
        s = self.stats
        return (f"frames: {self.compressed_bytes / 2**30:.2f} GiB of packs mapped; {s['stages']} stages, {s['blocks']} "
                f"blocks, {s['frames']} frames ({s['bytes'] / 2**30:.1f} GiB decompressed, {s['sec']:.1f} s summed, "
                f"{s['wait_sec']:.1f} s waited)")
