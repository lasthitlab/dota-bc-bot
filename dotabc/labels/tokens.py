"""Modifier and ability presence and cast labels from a built directory's mods / abil / casts tables.

Tokens reads mods.parquet (each unit's modifiers per step), abil.parquet (the 12 ability rows per step: our slots 0-5,
theirs 0-5 when seen) and casts.parquet (ability clicks) of one or more datasets, with the same episode numbering as the units
(the datasets in order, each one's episodes after the last's). Its lookups join on the unit slots that the label pass
picked (Sparse.last_ent: each slot's unit ent), so the modifiers and cast targets follow the slot order:

    v = Tokens(dirs, T)
    MI = v.mod_ids(ids, ENT)                  # [B, T, MAXU, KMOD] int16: vocab id (0 none)
    AM = v.abil_present(ids)                  # [B, T, NA] bool
    Ys, Yu, Yq = v.labels(ids, ENT, Yt, AM)   # [B, T] int32: our slot (-1 none), unit token (-1), move cell (-1)

The conversion uses Tokens for the cast labels (Ys, Yu, Yq) and the per-step token counts; dotabc derives the model's
modifier and ability arrays itself from the stored streams, with the modifier subset and the per-build KV values applied
at load time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dotabc.labels.expand import NO_ENT, cells

# KMOD a unit's modifiers kept per step (observed: at most 7, p99 5); NA ability tokens: ours 0..NSLOT-1, theirs after
from dotabc.data.features import KMOD
from dotabc.data.streams import NA, NSLOT


class Tokens:
    """One or more datasets' modifier, ability and cast rows, sorted for per-batch lookups.

    Args:
        dirs: built directories, or dicts of tables ("episodes", "mods", "abil", "casts", "units": traj.subset's), in
            episode-numbering order.
        T: the step axis length of the batches (ability rows at steps >= T are dropped).

    Attributes:
        ak, aslot: [rows] the ability rows' episode * T + step keys (sorted) and token index (who * NSLOT + slot).
    """

    def __init__(self, dirs, T: int):
        import pyarrow.parquet as pq
        self.T = T
        cols = lambda t: {c: t.column(c).to_numpy() for c in t.column_names}
        M_, Ab, C, H = [], [], [], []
        off = 0
        for d in dirs:  # a directory, or a dict of the tables (episodes, mods, abil, casts, units: traj.subset's)
            if isinstance(d, dict):
                eps = d["episodes"]; tb = lambda n, columns=None: {c: np.asarray(v) for c, v in d[n].items() if columns is None or c in columns}
            else:
                d = Path(d); eps = json.loads((d / "episodes.json").read_text())
                tb = lambda n, columns=None, d=d: cols(pq.read_table(d / f"{n}.parquet", columns=columns))
            m = tb("mods", ["ep", "step", "ent", "mod"]); m["ep"] = m["ep"].astype(np.int64) + off; M_.append(m)
            a = tb("abil", ["ep", "step", "who", "slot"]); a["ep"] = a["ep"].astype(np.int64) + off; Ab.append(a)
            c = tb("casts"); c["ep"] = c["ep"].astype(np.int64) + off; C.append(c)
            u = tb("units", ["ep", "step", "kind", "x", "y"])
            k0 = u["kind"] == 0
            H.append({"ep": u["ep"][k0].astype(np.int64) + off, "step": u["step"][k0], "x": u["x"][k0], "y": u["y"][k0]})
            off += len(eps)
        cat = lambda L: {k: np.concatenate([x[k] for x in L]) for k in L[0]}
        m, a, c, h = cat(M_), cat(Ab), cat(C), cat(H)
        mk = (m["ep"] << 32) | (m["step"].astype(np.int64) << 16) | (m["ent"].astype(np.int64) + 32768)
        o = np.argsort(mk, kind="stable")
        self.mk, self.mod = mk[o], m["mod"][o].astype(np.int16)
        ok = a["step"] < T
        who, sl = a["who"][ok].astype(np.int64), a["slot"][ok].astype(np.int64)
        ak = a["ep"][ok] * T + a["step"][ok].astype(np.int64)
        o = np.argsort(ak, kind="stable")
        self.ak, self.aslot = ak[o], (who * NSLOT + sl)[o]
        # each step's last cast click (item casts are filtered out in labels())
        ck = c["ep"] * T + c["step"].astype(np.int64)
        o = np.lexsort((c["dt"], ck)); last = np.r_[ck[o][1:] != ck[o][:-1], True][:len(o)]  # (no casts: empty)
        o = o[last]
        self.ck = ck[o]; self.c = {k: c[k][o] for k in ("ty", "slot", "item", "tgt", "px", "py")}
        hk = h["ep"] * T + h["step"].astype(np.int64)
        o = np.argsort(hk, kind="stable"); first = np.r_[True, hk[o][1:] != hk[o][:-1]][:len(o)]
        self.hk, self.hx, self.hy = hk[o][first], h["x"][o][first].astype(np.float64), h["y"][o][first].astype(np.float64)

    def mod_ids(self, ids, ENT):
        """Each slot's unit's modifiers.

        Args:
            ids: [B] episode indices.
            ENT: [B, T, MAXU] int16, each slot's unit ent (NO_ENT empty).

        Returns:
            MI [B, T, MAXU, KMOD] int16: vocab id (0 none), the unit's first KMOD modifiers in the table's order.
        """
        ids = np.asarray(ids, np.int64); B, T, U = ENT.shape
        MI = np.zeros((B, T, U, KMOD), np.int16)
        b, t, u = np.nonzero(ENT != NO_ENT)
        k = (ids[b] << 32) | (t.astype(np.int64) << 16) | (ENT[b, t, u].astype(np.int64) + 32768)
        lo, hi = np.searchsorted(self.mk, k), np.searchsorted(self.mk, k, "right")
        for j in range(KMOD):
            on = lo + j < hi
            MI[b[on], t[on], u[on], j] = self.mod[lo[on] + j]
        return MI

    def abil_present(self, ids):
        """The episodes' ability token presence.

        Args:
            ids: [B] episode indices.

        Returns:
            AM [B, T, NA] bool: the ability row is present.
        """
        ids = np.asarray(ids, np.int64); B, T = len(ids), self.T
        AM = np.zeros((B, T, NA), bool)
        lo, hi = np.searchsorted(self.ak, ids * T), np.searchsorted(self.ak, ids * T + T)
        r = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi)]) if B else np.zeros(0, np.int64)
        b = np.repeat(np.arange(B), hi - lo)
        AM[b, self.ak[r] - ids[b] * T, self.aslot[r]] = True
        return AM

    def labels(self, ids, ENT, Yt, AM):
        """The cast labels.

        A step gets them when it is a cast step (Yt == 4) whose last cast click is an ability (not an item) in one of
        our slots and that slot's token is present.

        Args:
            ids: [B] episode indices.
            ENT: [B, T, MAXU] each slot's unit ent.
            Yt: [B, T] the order-type labels.
            AM: [B, T, NA] bool, abil()'s presence.

        Returns:
            Ys, Yu, Yq [B, T] int32 (-1 none): our ability slot; the unit target's token (0 our hero, 1 theirs when in
            slot 1, else the unit's slot); a point target's move cell from our hero.
        """
        ids = np.asarray(ids, np.int64); B, T = Yt.shape
        Ys = np.full((B, T), -1, np.int32); Yu = np.full((B, T), -1, np.int32); Yq = np.full((B, T), -1, np.int32)
        b, t = np.nonzero(Yt == 4)
        k = ids[b] * T + t; j = np.minimum(np.searchsorted(self.ck, k), max(len(self.ck) - 1, 0))
        hit = (len(self.ck) > 0) & (self.ck[j] == k) if len(self.ck) else np.zeros(len(k), bool)
        b, t, j = b[hit], t[hit], j[hit]
        sl = self.c["slot"][j].astype(np.int64)
        on = (self.c["item"][j] == 0) & (sl >= 0) & (sl < NSLOT)
        on[on] = AM[b[on], t[on], sl[on]]
        b, t, j, sl = b[on], t[on], j[on], sl[on]
        Ys[b, t] = sl
        ty, tg = self.c["ty"][j].astype(np.int64), self.c["tgt"][j].astype(np.int64)
        u = ty == 6
        if u.any():
            E_ = ENT[b[u], t[u]].astype(np.int64)                       # [n, MAXU]
            eq = E_ == tg[u][:, None]
            Yu[b[u], t[u]] = np.where(eq.any(1), eq.argmax(1), -1)       # the heroes' -1 / -2 sit in slots 0 / 1
        q = ty == 5
        if q.any():
            hk = ids[b[q]] * T + t[q]; hj = np.minimum(np.searchsorted(self.hk, hk), len(self.hk) - 1)
            okh = self.hk[hj] == hk
            cell = cells(self.c["px"][j[q]].astype(np.float64) - self.hx[hj], self.c["py"][j[q]].astype(np.float64) - self.hy[hj])
            Yq[b[q][okh], t[q][okh]] = cell[okh]
        return Ys, Yu, Yq


