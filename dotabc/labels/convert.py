"""Built whole-game directories -> a conversion directory (the track streams dotabc reads), whole or in shards.

A conversion (dotabc's docs/spec.md, "Files of a conversion directory") stores each game as blocks of track streams
(dotaparse.whole, dotaparse.traj), the per-game labels and token counts (small_lane.npz / small_world.npz), the
sidecar label tables, episodes.json and meta.json. Three commands write one:

  convert  built directories -> one conversion.
  shard    one or more built-directory tars -> one conversion of their directories (extracted under --tmp), with
           dirs.txt and, from the pack manifests (--manifest), each game's build and KV set in meta.json ep_meta.
  merge    shards, in order -> one conversion, as one convert of all their directories would write it (the npz files'
           zip timestamps aside): the streams concatenated, counts / blocks / fi / episodes renumbered, the small arrays
           padded to the longest game, the sidecars concatenated with their ep renumbered.

Per chunk of a directory's games (_convert_dir), each frame (lane, world) takes one label pass over the sorted units
(light_batch: the slots, the order labels and the standing order, and only the two unit features change_points reads)
and one tokens.Tokens (the cast labels and token counts); encode_table then codes each table as tracks. The conversion
stores every modifier name and no static KV values: dotabc applies the modifier subset and the per-build KV values at
load time.

    python -m dotaparse.convert convert DIR.. --out OUT [--workers N]
    python -m dotaparse.convert shard --out SHARD [--tmp DIR] [--manifest M ..] PREFIX=TAR..
    python -m dotaparse.convert merge --out OUT SHARD..

PREFIX is the tar's place in the conversion's directory tree (meta.json dirs and dirs.txt list the directories under
it). A shard's directories are its tars' non-empty ones (episodes.json over 2 bytes), sorted within a tar, the tars in
the order given.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

from dotabc.labels import expand, traj, whole
from dotatables.vocab import KVS, kv_set  # noqa: F401 (KVS re-exported)
from dotabc.labels.traj import _i16
from dotabc.labels.whole import BLOCK, SMALL, TABLES

# ---------------------------------------------------------------------------------------------------- the label pass and the encoder

def light_batch(sp, eps):
    """The label pass over some episodes: unit slots, order labels and the standing order.

    Each step's units get slots: our hero 0, their hero 1 (within expand.THEM_R), then the rune spots (kind 6, by ent),
    then the other units nearest first, at most sp.maxu. The labels are the step's order (type, attack target slot, move cell; masked steps
    get expand.LABEL_MASKED). The standing order is the last labelled step, with its move cell from this step's hero and
    the steps since it changed.

    Args:
        sp: an expand.Sparse (sp.T the step axis).
        eps: [B] episode indices.

    Returns:
        M [B, T, MAXU] bool slot present; Yt [B, T] int32 order type; Yg [B, T] int32 target slot or cast slot (-1);
        Yc [B, T] int32 move cell (-1); V [B, T] bool valid step; X1, X27 [B, T, MAXU] float32: the slot is their
        hero, the slot is the standing attack's target. Also sets sp.last_ent [B, T, MAXU] int16 (each slot's ent,
        expand.NO_ENT empty) and sp.last_hist (episode, step, valid, type, cell, age, attack target per valid step).

    Raises:
        ValueError: the episodes have no unit rows.
    """
    from dotabc.labels.expand import cells, lookup, NO_ENT
    eps = np.asarray(eps); B, T = len(eps), sp.T; MAXU = sp.maxu
    X1 = np.zeros((B, T, MAXU), np.float32); X27 = np.zeros((B, T, MAXU), np.float32); M = np.zeros((B, T, MAXU), bool)
    Yt = np.zeros((B, T), np.int32); Yg = np.full((B, T), -1, np.int32); Yc = np.full((B, T), -1, np.int32); V = np.zeros((B, T), bool)
    sp.last_ent = np.full((B, T, MAXU), NO_ENT, np.int16)
    lens = sp.uend[eps] - sp.ustart[eps]
    idx = np.concatenate([np.arange(a, z) for a, z in zip(sp.ustart[eps], sp.uend[eps])]) if B else np.zeros(0, int)
    if not len(idx):
        raise ValueError("convert: a chunk without unit rows")  # (last_ent / last_hist would stay unset)
    R = {c: sp.U[c][idx] for c in ("step", "kind", "ent", "x", "y")}
    b = np.repeat(np.arange(B), lens); st = R["step"].astype(np.int64)
    kind = R["kind"].astype(np.int64); ent = R["ent"].astype(np.int64)
    x, y = (R[c].astype(np.float64) for c in ("x", "y"))
    n = len(idx)
    new = np.r_[True, (b[1:] != b[:-1]) | (st[1:] != st[:-1])]
    gid = np.cumsum(new) - 1; ng = int(gid[-1]) + 1
    g_b, g_s = b[new], st[new]
    hero = np.full(ng, -1); k0 = np.flatnonzero(kind == 0)
    u, first = np.unique(gid[k0], return_index=True); hero[u] = k0[first]
    valid = hero >= 0
    them = np.full(ng, -1); k1 = np.flatnonzero(kind == 1)
    u, first = np.unique(gid[k1], return_index=True); them[u] = k1[first]
    hr = np.maximum(hero, 0)
    hx, hy = x[hr][gid], y[hr][gid]
    dist = np.hypot(x - hx, y - hy)
    pri = np.full(n, 9); pri[kind >= 2] = 3; pri[kind == 6] = 2
    if expand.THEM_R > 0: them = np.where((them >= 0) & (dist[np.maximum(them, 0)] <= expand.THEM_R), them, -1)
    pri[them[them >= 0]] = 1; pri[hero[valid]] = 0
    o = np.lexsort((np.where(pri == 3, dist, np.where(pri == 2, ent, 0.0)), pri, gid))
    gstart = np.searchsorted(gid[o], np.arange(ng))
    rank = np.empty(n, np.int64); rank[o] = np.arange(n) - gstart[gid[o]]
    keep = valid[gid] & (pri < 9) & (rank < MAXU)
    vg = np.flatnonzero(valid)
    qr = np.flatnonzero(keep)
    gkey_ = eps[g_b].astype(np.int64) * 65536 + g_s
    li = np.where(valid, lookup(sp.S_key, gkey_), -1)
    has = li >= 0
    pick = lambda c, dt: np.where(has, sp.S[c][np.maximum(li, 0)], 0).astype(dt) if has.any() else np.zeros(len(li), dt)
    lt, ltg, lpx, lpy = pick("type", np.int64), pick("tgt", np.int64), pick("px", np.float64), pick("py", np.float64)
    llm = pick("lm", np.int64) if "lm" in sp.S else None  # (the label mask of dotaparse.clean_labels: LABEL_MASKED)
    ghx, ghy = x[hr], y[hr]
    cell_now = cells(lpx - ghx, lpy - ghy)
    ep_v = g_b[vg]; lab_v = has[vg]; iv = np.arange(len(vg))
    run = np.maximum.accumulate(np.where(lab_v, iv, -1)) if len(vg) else iv
    before = np.r_[-1, run[:-1]] if len(vg) else iv
    okb = (before >= 0) & (ep_v[np.maximum(before, 0)] == ep_v)
    li = np.flatnonzero(lab_v); lg = vg[li]
    prev_l = np.r_[-1, li[:-1]] if len(li) else li
    same_l = (prev_l >= 0) & (ep_v[np.maximum(prev_l, 0)] == ep_v[li]) & (lt[vg[np.maximum(prev_l, 0)]] == lt[lg]) & (
        (lt[lg] != 2) | (ltg[vg[np.maximum(prev_l, 0)]] == ltg[lg]))
    acc_l = np.maximum.accumulate(np.where(~same_l, np.arange(len(li)), 0)) if len(li) else li
    change = np.zeros(ng, np.int64); change[lg] = g_s[lg[acc_l]] if len(li) else 0
    pv = np.full(ng, -1); pv[vg[okb]] = vg[before[okb]]
    pok = pv >= 0; pvv = np.maximum(pv, 0)
    cell_prev_here = cells(lpx[pvv] - ghx, lpy[pvv] - ghy)
    la = valid & pok
    t_ = lt[pvv]
    la_tgt = np.where(la & (t_ == 2), ltg[pvv], -1)
    sp.last_hist = (g_b[valid], g_s[valid], la[valid], t_[valid], cell_prev_here[valid], (g_s - change[pvv])[valid], la_tgt[valid])
    vi = np.flatnonzero(valid)
    V[g_b[vi], g_s[vi]] = True
    q = qr; bq, sq, rq = b[q], st[q], rank[q]
    lq = la_tgt[gid[q]]
    X1[bq, sq, rq] = kind[q] == 1; X27[bq, sq, rq] = (lq >= 0) & (ent[q] == lq); M[bq, sq, rq] = True
    sp.last_ent[bq, sq, rq] = ent[q]
    lab = np.flatnonzero(valid & has)
    Yt[g_b[lab], g_s[lab]] = lt[lab]
    at = lab[lt[lab] == 2]
    if len(at):
        slot_key = gid[q] * 65536 + ent[q] + 32768
        s_ = lookup(slot_key, at * 65536 + ltg[at] + 32768)
        slot = np.where(s_ >= 0, rank[q][np.maximum(s_, 0)], -1)
        hero_slot1 = them[at] >= 0
        slot = np.where((ltg[at] == -2) & hero_slot1, 1, np.where(ltg[at] == -2, -1, slot))
        Yg[g_b[at], g_s[at]] = slot
    mvl = lab[lt[lab] == 1]
    Yc[g_b[mvl], g_s[mvl]] = cell_now[mvl]
    cs = lab[lt[lab] == 4]
    Yg[g_b[cs], g_s[cs]] = ltg[cs]
    if llm is not None:  # (the masked labels: Yg LABEL_MASKED, Yc -1)
        mk = lab[llm[lab] != 0]
        Yg[g_b[mk], g_s[mk]] = expand.LABEL_MASKED; Yc[g_b[mk], g_s[mk]] = -1
    return M, Yt, Yg, Yc, V, X1, X27


def change_points(Yt, Yc, Yg, V, X1, X27):
    """The steps whose label changes the standing order (small_*.npz cp).

    A valid step is a change point when its order type differs from the previous step's, a move goes to another
    direction, or an attack targets a slot that is not already the standing target (for their hero: the previous step
    attacked their hero too).

    Args:
        Yt, Yc, Yg: [B, T] int32 labels (light_batch's).
        V: [B, T] bool, the steps considered.
        X1, X27: [B, T, MAXU] float32, light_batch's their-hero and standing-target features.

    Returns:
        [B, T] bool.
    """
    from dotabc.labels.expand import RADII
    pt = np.concatenate([np.zeros_like(Yt[:, :1]), Yt[:, :-1]], 1); pc = np.concatenate([np.full_like(Yc[:, :1], -1), Yc[:, :-1]], 1)
    at = lambda Xj: np.take_along_axis(Xj, np.maximum(Yg, 0)[..., None], 2)[..., 0]
    hero = at(X1) > 0.5
    prev_hero = np.concatenate([np.zeros_like(hero[:, :1]), hero[:, :-1] & (Yt[:, :-1] == 2)], 1)
    stand = np.where(hero, prev_hero, at(X27) > 0.5)
    return V & ((Yt != pt) | ((Yt == 1) & (Yc // len(RADII) != pc // len(RADII))) | ((Yt == 2) & (Yg >= 0) & ~stand))


def small_game(D, T: int):
    """One frame's per-game arrays and standing-order rows of a chunk of games.

    Args:
        D: the chunk's tables (traj.subset's), in the frame wanted (whole.world for the world frame).
        T: the step axis (the conversion's longest game).

    Returns:
        (small, H): small {name: [n, T]} for the names of whole.SMALL (M is [n, T, MAXU_STORED]; NATS, NMPS, NATHS int16:
        ability tokens, (unit, modifier) pairs, their ability tokens per step); H the standing-order rows
        [ep, step, la_t, cell, age, tgt] (la_t 0 none, else 1 + type).
    """
    from dotabc.labels import tokens
    sp = expand.Sparse(D); sp.T = T; n = len(D["episodes"]); r = np.arange(n)
    M, Yt, Yg, Yc, V, X1, X27 = light_batch(sp, r)
    cp = change_points(Yt, Yc, Yg, np.ones_like(V), X1, X27)
    tk = tokens.Tokens([D], T); AM = tk.abil_present(r)
    Ys, Yu, Yq = tk.labels(r, sp.last_ent, Yt, AM)
    MI = tk.mod_ids(r, sp.last_ent)
    nat = np.bincount(tk.ak, minlength=n * T)[:n * T].reshape(n, T).astype(np.int16)
    nmp = (MI > 0).reshape(n, T, -1).sum(-1).astype(np.int16)
    nath = np.bincount(tk.ak[tk.aslot >= tokens.NSLOT], minlength=n * T)[:n * T].reshape(n, T).astype(np.int16)
    b, st, la, t_, cell, age, tgt = sp.last_hist
    H = [b, st, np.where(la, 1 + t_, 0), np.where(la & (t_ == 1), cell, 0), np.where(la, age, 0), tgt]
    return dict(zip(SMALL, (M, Yt, Yg, Yc, V, cp, Ys, Yu, Yq, nat, nmp, nath))), H


def _order(ep, step, keys):
    """np.lexsort((step, *reversed(keys), ep)), as one stable argsort of a packed int64 key when the columns fit.

    The key fits when the keys are int16, step uint16 and ep below 2^(62 - 16 (len(keys) + 1)); otherwise the lexsort
    runs.
    """
    n = len(ep)
    fits = n == 0 or (ep.min() >= 0 and ep.max() < (1 << (62 - 16 * (len(keys) + 1))) and step.min() >= 0 and step.max() < (1 << 16)
                      and all(k.min() >= -32768 and k.max() < 32768 for k in keys))
    if not fits:
        return np.lexsort((step, *reversed(keys), ep))
    key = ep << 16
    for k in keys:
        key = (key + (k + 32768)) << 16
    return np.argsort(key + step, kind="stable")


def encode_table(ep, step, keys, vals, E: int, what: str = "", C: int = 0):
    """Code one table's rows as track streams (dotabc's docs/spec.md, "The track streams").

    Rows are grouped into tracks by (ep, *keys) (repeated keys at a step become separate occurrences), a track's steps
    into runs of consecutive steps, and each (track, column) takes the cheapest mode: 0 constant, 1 value events,
    2 delta events, 3 int8 deltas (|delta| > 127 escaped as a value event). Values are handled in int32 when
    |v| < 2^30 (no delta overflows), else int64.

    Args:
        ep, step: [n] int, each row's episode and step.
        keys: the track key columns, each [n] int (int16 range).
        vals: the value columns, [n, C] or a view of [C, n] (C given).
        E: the number of episodes.
        what: the table's name, for error messages.
        C: the column count when vals is passed flat.

    Returns:
        (S, counts): S {stream: array} for traj.STREAMS (tk [tracks, keys] int16, tn uint16, rs / rl uint16, base
        [tracks, C] int16, mode [tracks, C] uint8, ev [events, 3] int16, d8 int8); counts [E, 5] int64 per episode in
        traj.CNT order.

    Raises:
        ValueError: a stored value outside int16, or an episode with more than 65535 rows.
    """
    ep = np.asarray(ep, np.int64); step = np.asarray(step, np.int64); keys = [np.asarray(k, np.int64) for k in keys]
    vals = np.asarray(vals); vals = vals.reshape(len(ep), C or -1); n, C = vals.shape
    vmin, vmax = (vals.min(0).astype(np.int64), vals.max(0).astype(np.int64)) if n else (np.zeros(C, np.int64), np.zeros(C, np.int64))
    small = n == 0 or (vmin.min() > -(1 << 30) and vmax.max() < (1 << 30))
    o = _order(ep, step, keys); ep, step, keys = ep[o], step[o], [k[o] for k in keys]
    vT = np.take(vals.T, o, axis=1).astype(np.int32 if small else np.int64, copy=False)  # [C, n] in the sorted order
    K = np.stack([ep, *keys], 1)
    dup = np.r_[False, (K[1:] == K[:-1]).all(1) & (step[1:] == step[:-1])]
    if dup.any():
        run = np.maximum.accumulate(np.where(~dup, np.arange(n), 0)); occ = np.arange(n) - run
        o2 = np.lexsort((step, occ, *reversed(keys), ep)); ep, step, keys, vT, occ = ep[o2], step[o2], [k[o2] for k in keys], vT[:, o2], occ[o2]
        K = np.stack([ep, *keys, occ], 1)
    newt = np.r_[True, (K[1:] != K[:-1]).any(1)] if n else np.zeros(0, bool)
    tid = np.cumsum(newt) - 1; nt = int(newt.sum()); ts = np.flatnonzero(newt); tl = np.diff(np.r_[ts, n])
    newrun = newt | np.r_[True, step[1:] != step[:-1] + 1] if n else newt
    rstart = np.flatnonzero(newrun); rl = np.diff(np.r_[rstart, n])
    d = np.empty_like(vT)
    if n:
        d[:, 0] = 0; np.subtract(vT[:, 1:], vT[:, :-1], out=d[:, 1:]); d[:, ts] = 0
    e0 = d != 0; esc = np.abs(d) > 127  # (d is 0 at a track's first row)
    e1 = np.zeros_like(e0)  # where the delta changes (False at a track's first two rows)
    if n:
        np.not_equal(d[:, 1:], d[:, :-1], out=e1[:, 1:]); e1[:, ts] = False
    w = np.where((vmin >= -128) & (vmax <= 127), 1, 2) if n else np.ones(C, np.int64)
    cnt = lambda m: np.add.reduceat(m.view(np.uint8), ts, axis=1, dtype=np.int32).T if n else np.zeros((0, C), np.int32)
    n0, n1, ne = cnt(e0), cnt(e1), cnt(esc)
    cost = np.stack([np.where(n0 == 0, w, 1 << 40), w + n0 * (2 + w), w + n1 * (2 + w), w + (tl[:, None] - 1) + ne * (2 + w)], 2)
    mode = cost.argmin(2) if nt else np.zeros((0, C), np.int64); mT = np.ascontiguousarray(mode.T.astype(np.int8))[:, tid]
    d_ev = (mT == 2) & e1; ev = ((mT == 1) & e0) | ((mT == 3) & esc) | d_ev
    ec, er = np.nonzero(ev); ro = np.argsort(er * C + ec, kind="stable"); er, ec = er[ro], ec[ro]  # (events in row-major order)
    ek = d_ev[ec, er].astype(np.int64)
    rowstart = np.searchsorted(ep, np.arange(E))
    m3 = mT == 3; m3[:, ts] = False
    c8, r8 = np.nonzero(m3); t8 = tid[r8]
    o8 = np.lexsort((r8, c8, t8)); r8, c8 = r8[o8], c8[o8]
    S = {"tk": np.stack([_i16(k[ts], what) for k in keys], 1) if keys else np.zeros((nt, 0), np.int16),
         "tn": np.bincount(tid[rstart], minlength=nt).astype(np.uint16) if n else np.zeros(0, np.uint16),
         "rs": step[rstart].astype(np.uint16), "rl": rl.astype(np.uint16),
         "base": _i16(np.ascontiguousarray(vT[:, ts].T), what), "mode": mode.astype(np.uint8),
         "ev": np.stack([(er - rowstart[ep[er]]).astype(np.uint16).view(np.int16), (ec * 2 + ek).astype(np.int16),
                         _i16(np.where(ek == 1, d[ec, er], vT[ec, er]), what)], 1) if len(er) else np.zeros((0, 3), np.int16),
         "d8": d[c8, r8].astype(np.int8)}
    if (rl > 65535).any() or (np.bincount(ep, minlength=E) > 65535).any():
        raise ValueError(f"{what}: an episode with more than 65535 rows")
    c = np.stack([np.bincount(ep[ts], minlength=E), np.bincount(ep[rstart], minlength=E), np.bincount(ep, minlength=E),
                  np.bincount(ep[er], minlength=E), np.bincount(ep[r8], minlength=E)], 1) if n else np.zeros((E, 5), np.int64)
    return S, c


def encode_tables(D, T: int, spec=None, hist=None):
    """Code all five tables of a set of episodes (here: one chunk's blocks).

    Args:
        D: the episodes' tables ("episodes", "units", "mods", "abil", "ground"), steps local to each episode.
        T: the episodes' step axis (BLOCK + 1); ability rows at steps >= T are dropped.
        spec: the table layouts (whole.TABLES).
        hist: the standing-order rows [ep, step, *spec["h"] columns].

    Returns:
        {"tables": {table: encode_table's (S, counts)}, "T", "E", "pmax": most unit rows in a step, rounded up to a
        multiple of 8}.

    Raises:
        ValueError: duplicate (episode, step) rows in the globals or the standing order.
    """
    from dotabc.labels.traj import ACOLS, MCOLS
    E = len(D["episodes"])
    U = {c: np.asarray(v) for c, v in D["units"].items()}
    col = lambda T_, c, n: np.asarray(T_[c]) if c in T_ else np.zeros(n, np.int64)
    rows = lambda cols: np.stack(cols, 0).T
    out = {"u": encode_table(U["ep"], U["step"], [U["ent"]], rows([col(U, c, len(U["ep"])) for c in spec["u"][1]]), E, "units")}
    Su, cu = out["u"]
    ukey = np.repeat(np.arange(E), cu[:, 0]).astype(np.int64) * 65536 + Su["tk"][:, 0].astype(np.int64) + 32768
    ufirst = np.cumsum(cu[:, 0]) - cu[:, 0]
    emp = lambda cols: {c: np.zeros(0, np.int64) for c in cols}
    M = D.get("mods") or emp(("ep", "step", "ent", "mod", *MCOLS)); M = {c: np.asarray(v) for c, v in M.items()}
    mk = M["ep"].astype(np.int64) * 65536 + M["ent"].astype(np.int64) + 32768
    j = np.minimum(np.searchsorted(ukey, mk), max(len(ukey) - 1, 0))
    found = (ukey[j] == mk) if len(ukey) else np.zeros(len(mk), bool)
    ut = np.where(found, j - ufirst[M["ep"].astype(np.int64)], -1)
    out["m"] = encode_table(M["ep"], M["step"], [ut, M["mod"]], rows([M[c] for c in MCOLS]), E, "mods", len(MCOLS))
    A = D.get("abil") or emp(("ep", "step", "who", "slot", *ACOLS)); A = {c: np.asarray(v) for c, v in A.items()}; ok = A["step"] < T
    out["a"] = encode_table(A["ep"][ok], A["step"][ok], [A["who"][ok], A["slot"][ok]], rows([A[c][ok] for c in ACOLS]), E, "abil", len(ACOLS))
    Gr = D["ground"]
    gc_ = spec["g"][1]
    out["g"] = encode_table(Gr["ep"], Gr["step"], [], rows([np.asarray(Gr[c]) for c in gc_]), E, "ground", len(gc_))
    H = hist
    out["h"] = encode_table(H[0], H[1], [], rows(H[2:]), E, "hist", len(spec["h"][1]))
    for k in ("g", "h"):
        if (out[k][1][:, 0] > 1).any():
            raise ValueError(f"convert: duplicate (episode, step) rows in {k}")
    per = np.bincount(U["ep"].astype(np.int64) * T + U["step"].astype(np.int64), minlength=E * T)
    return {"tables": out, "T": T, "E": E, "pmax": int(-(-max(int(per.max()), 1) // 8) * 8)}


def _convert_dir(arg):
    """One built directory, in chunks of games: [(S, bi, small_lane, small_world)] per chunk.

    Args:
        arg: (directory, games per chunk), one tuple for the worker pool.
    """
    d, chunk = arg
    D = traj.read_dir(d); R = traj.episode_rows(D); n = len(D["episodes"]); out = []
    Tg = max(e["steps"] for e in D["episodes"])
    for i in range(0, n, chunk):
        S_ = traj.subset(D, R, np.arange(i, min(n, i + chunk)))
        (sl, hl), (sw, hw) = small_game(S_, Tg), small_game(whole.world(S_), Tg)
        H = whole.hist_join(hl, hw)
        Db, bi = whole.blocks({**S_, "hist": H})
        hb = Db.pop("hist")
        S = encode_tables(Db, BLOCK + 1, spec=TABLES, hist=[hb["ep"], hb["step"], *(hb[c] for c in TABLES["h"][1])])
        out.append((S, bi, sl, sw))
    return out


def _write(out, dirs, workers: int, chunk: int = 4):
    """Built directories -> a conversion's streams, counts, small arrays, episodes.json and meta.json (no sidecars).

    Writes {t}.{s}.bin, {t}.cnt.npy [E, 5], small_lane.npz / small_world.npz ([G, Tg] per SMALL name), blocks.npy [G, 2]
    int64, fi.npy [G] int32, episodes.json, meta.json and done.

    Args:
        out: the conversion directory.
        dirs: the built directories, in order.
        workers: processes converting directories in parallel.
        chunk: games per chunk.
    """
    import multiprocessing
    out = Path(out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    G, fi = [], []
    for k, d in enumerate(dirs):
        e_ = json.loads((Path(d) / "episodes.json").read_text()); base = len(G)
        G += [{**e, "ep": e["ep"] + base} for e in e_]; fi.append(np.full(len(e_), k, np.int32))
    Tg = max(e["steps"] for e in G)
    files, dts, rows, cnts, sms, bis, pmax, nblk = {}, {}, {}, {k: [] for k in TABLES}, {"lane": [], "world": []}, [], 8, 0
    def _consume(parts_iter):
        nonlocal nblk, pmax
        for parts in parts_iter:
            for S, bi, sl, sw in parts:
                for k, (st, c) in S["tables"].items():
                    cnts[k].append(c)
                    for s_, v in st.items():
                        nm = f"{k}.{s_}"
                        if nm not in files:
                            files[nm] = open(out / f"{nm}.bin", "wb"); dts[nm] = (v.dtype.name, list(v.shape[1:])); rows[nm] = 0
                        files[nm].write(np.ascontiguousarray(v).data); rows[nm] += len(v)
                pad = lambda a: np.pad(a, ((0, 0), (0, Tg - a.shape[1])) + ((0, 0),) * (a.ndim - 2))
                sms["lane"].append({k: pad(v) for k, v in sl.items()}); sms["world"].append({k: pad(v) for k, v in sw.items()})
                bis.extend((f + nblk, b) for f, b in bi); nblk += S["E"]; pmax = max(pmax, S["pmax"])
            print(f"whole: {len(bis)} of {len(G)} games ({nblk} blocks) in {time.time() - t0:.0f} s", flush=True)

    tasks = [(str(d), chunk) for d in dirs]
    if workers <= 1 or len(tasks) <= 1:
        _consume(_convert_dir(t) for t in tasks)
    else:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            _consume(pool.imap(_convert_dir, tasks))
    assert len(bis) == len(G), (len(bis), len(G))
    for f in files.values():
        f.close()
    for k in TABLES:
        np.save(out / f"{k}.cnt.npy", np.concatenate(cnts[k]))
    for fr, L in sms.items():
        np.savez(out / f"small_{fr}.npz", **{k: np.concatenate([x[k] for x in L]) for k in SMALL})
    np.save(out / "blocks.npy", np.asarray(bis, np.int64)); np.save(out / "fi.npy", np.concatenate(fi))
    (out / "episodes.json").write_text(json.dumps(G))
    nb = sum((out / f"{nm}.bin").stat().st_size for nm in files)
    (out / "meta.json").write_text(json.dumps({"input": whole.whole_meta(traj.input_meta(dirs)), "T": BLOCK + 1, "Tg": Tg,
                                               "E": nblk, "G": len(G), "pmax": pmax, "files": {nm: [*dts[nm], rows[nm]] for nm in files},
                                               "bytes": nb}, indent=1))
    (out / "done").write_text("ok")
    print(f"whole: {len(G)} games, {nblk} blocks in {time.time() - t0:.0f} s, {nb / 2 ** 30:.2f} GiB -> {out}", flush=True)


def convert(out, dirs, workers: int):
    """Built directories -> one conversion directory.

    Args:
        out: the conversion directory.
        dirs: the built whole-game directories, in order.
        workers: processes converting directories in parallel.
    """
    _write(out, dirs, workers)
    traj.finish(out, dirs)


# ---------------------------------------------------------------------------------------------------- shards and the merge

def extract(tars, root) -> tuple[list[Path], list[str]]:
    """Resolve built directories from PREFIX=DIR or PREFIX=TAR specs.

    If the target path is already a directory, reads it directly without copying or untarring. Otherwise extracts the
    tar under root/PREFIX with tarfile's "data" filter.

    Returns:
        (dirs, rels): non-empty built directories (episodes.json > 2 bytes) and their relative names under PREFIX,
        sorted within each spec, specs in the order given.
    """
    root = Path(root); dirs: list[Path] = []; rels: list[str] = []
    for spec in tars:
        pre, tp = spec.split("=", 1)
        src = Path(tp)
        if src.is_dir():
            found = sorted((p.parent for p in src.rglob("episodes.json") if p.stat().st_size > 2), key=str)
            dirs += found
            rels += [str(Path(pre) / d.relative_to(src)) for d in found]
        else:
            dst = root / pre; dst.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tp) as tf:
                tf.extractall(dst, filter="data")
            found = sorted((p.parent for p in dst.rglob("episodes.json") if p.stat().st_size > 2), key=str)
            dirs += found
            rels += [str(d.relative_to(root)) for d in found]
    return dirs, rels


EP_META = ("match", "build", "kvs")  # kvs: the game's KV set (dotaparse.vocab.kv_set)


def episode_meta(out, manifests) -> None:
    """Add ep_meta to a conversion's meta.json: one row [match, build, kvs] per game, in episodes.json order.

    Args:
        out: the conversion directory.
        manifests: pack manifest paths ({"games": [{"id", "build", ...}]}).

    Raises:
        ValueError: a game is in no manifest, or its record has no build.
    """
    out = Path(out); build = {}
    for mp in manifests:
        for g in json.loads(Path(mp).read_text())["games"]:
            build[str(g["id"])] = g.get("build")
    G = json.loads((out / "episodes.json").read_text())
    miss = sorted({str(e["match"]) for e in G if build.get(str(e["match"])) is None})
    if miss:
        raise ValueError(f"ep_meta: {len(miss)} games without a build in {manifests} (first {miss[:3]})")
    m = json.loads((out / "meta.json").read_text())
    m["ep_meta"] = {"cols": list(EP_META), "rows": [[int(e["match"]), int(build[str(e["match"])]), kv_set(build[str(e["match"])])] for e in G]}
    (out / "meta.json").write_text(json.dumps(m, indent=1))


def shard(out, tars, tmp=None, manifests=()):
    """Built-directory tars -> one conversion shard.

    An empty set of directories writes an empty shard (dirs.txt empty and an `empty` marker) that merge skips.

    Args:
        out: the shard directory.
        tars: "PREFIX=TAR" strings (extract's).
        tmp: the parent of the temporary extraction directory (None: the system default).
        manifests: pack manifests giving each game's build (episode_meta); none: no ep_meta.
    """
    t0 = time.time(); out = Path(out)
    with tempfile.TemporaryDirectory(prefix="shard_", dir=tmp) as td:
        root = Path(td) / "conv"
        dirs, rel = extract(tars, root)
        print(f"shard: {len(tars)} specs, {len(dirs)} directories resolved in {time.time() - t0:.1f} s", flush=True)
        if not dirs:  # (empty directories: an empty shard, the merge skips it)
            out.mkdir(parents=True, exist_ok=True); (out / "dirs.txt").write_text(""); (out / "empty").write_text("ok")
            return
        convert(out, [str(d) for d in dirs], 1)
        (out / "dirs.txt").write_text("".join(f"{r}\n" for r in rel))
        m = json.loads((out / "meta.json").read_text())  # (meta's dirs as dirs.txt: relative, not the local paths)
        m["dirs"] = rel; (out / "meta.json").write_text(json.dumps(m, indent=1))
    if manifests:
        episode_meta(out, manifests)
    print(f"shard: done in {time.time() - t0:.1f} s -> {out}", flush=True)


def _npz_header(z, k):
    """An NpzFile member's (dtype, shape), read from its .npy header without loading the array."""
    from numpy.lib import format as fmt
    with z.zip.open(k + ".npy") as f:
        v = fmt.read_magic(f)
        sh, fo, dt = (fmt.read_array_header_1_0 if v == (1, 0) else fmt.read_array_header_2_0)(f)
    assert not fo, (k, "fortran order")
    return dt, sh


def _savez_cat(path, names, shapes, parts):
    """Write the file np.savez(path, **{k: np.concatenate(parts(k)) for k in names}) would, one part in memory at a time.

    The file is a stored zip with zip64 members, each a version 1.0 .npy as format.write_array writes a C-ordered array.

    Args:
        path: the .npz path.
        names: the member names, in order.
        shapes: shapes(k) -> [(dtype, shape)] of k's parts, in advance (the same dtype and trailing shape).
        parts: parts(k) -> an iterable of k's arrays, in order.

    Raises:
        ValueError: k's parts differ in dtype or trailing shape.
    """
    from numpy.lib import format as fmt
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k in names:
            shapes_ = shapes(k); dt, sh = shapes_[0][0], shapes_[0][1][1:]
            if any(d != dt or s_[1:] != sh for d, s_ in shapes_):
                raise ValueError(f"merge: {k}'s parts differ in dtype or shape: {shapes_}")
            with zf.open(k + ".npy", "w", force_zip64=True) as f:
                fmt.write_array_header_1_0(f, {"descr": fmt.dtype_to_descr(dt), "fortran_order": False,  # (the version
                                               "shape": (sum(s_[0] for _, s_ in shapes_), *sh)})  # write_array picks: 1.0)
                n = 0
                for a, (d, s_) in zip(parts(k), shapes_):
                    assert (a.dtype, a.shape) == (d, s_), (k, a.dtype, a.shape, d, s_); f.write(np.ascontiguousarray(a).data); n += 1
                assert n == len(shapes_), (k, n, len(shapes_))


def merge(out, shards):
    """Shards -> one conversion directory, as one convert of all their directories would write it.

    meta.json dirs and dirs.txt are the shards' dirs.txt lines (relative to each extraction root).

    Args:
        out: the output directory (absent or empty).
        shards: shard directories, in order; empty shards are skipped.

    Raises:
        ValueError: a shard is unfinished or converted with other settings or code (another input "producer"
            included), out is not empty, or a label table or ep_meta is on some shards only (or its columns differ).
    """
    import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
    t0 = time.time(); out = Path(out)
    shards = [Path(s) for s in shards if not (Path(s) / "empty").exists()]
    for s in shards:
        if not (s / "done").exists():
            raise ValueError(f"merge: {s} is not a finished shard")
    ms = [json.loads((s / "meta.json").read_text()) for s in shards]
    nomd5 = lambda i: {k: v for k, v in i.items() if k != "episodes_md5"}
    for s, m in zip(shards, ms):
        if m["input"].get("producer") != ms[0]["input"].get("producer"):  # (one producer a merge; it is kept in input)
            raise ValueError(f"merge: {s} written by {m['input'].get('producer')}, {shards[0]} by {ms[0]['input'].get('producer')}")
        if nomd5(m["input"]) != nomd5(ms[0]["input"]) or m["T"] != ms[0]["T"] or list(m["files"]) != list(ms[0]["files"]):
            raise ValueError(f"merge: {s} converted with other settings or code than {shards[0]}")
        for nm, (dt, sh, _) in m["files"].items():
            if [dt, sh] != ms[0]["files"][nm][:2]:
                raise ValueError(f"merge: {s} {nm} {dt} {sh}, not {ms[0]['files'][nm][:2]}")
    out.mkdir(parents=True, exist_ok=True)  # (may already exist, empty)
    if any(out.iterdir()):
        raise ValueError(f"merge: {out} is not empty")
    # the streams: concatenated (each shard's rows after the earlier shards')
    for nm in ms[0]["files"]:
        with open(out / f"{nm}.bin", "wb") as f:
            for s in shards:
                with open(s / f"{nm}.bin", "rb") as g:
                    while (b := g.read(1 << 26)):
                        f.write(b)
    for k in TABLES:
        np.save(out / f"{k}.cnt.npy", np.concatenate([np.load(s / f"{k}.cnt.npy") for s in shards]))
    G, fi, blk, nblk, nd = [], [], [], 0, 0
    for s, m in zip(shards, ms):
        base = len(G)
        G += [{**e, "ep": e["ep"] + base} for e in json.loads((s / "episodes.json").read_text())]
        fi.append(np.load(s / "fi.npy") + nd); nd += len(m["input"]["episodes_md5"])
        b = np.load(s / "blocks.npy"); blk.append(b + np.array([nblk, 0], b.dtype)); nblk += m["E"]
    Tg = max(m["Tg"] for m in ms)
    for fr in ("lane", "world"):
        zs = [np.load(s / f"small_{fr}.npz") for s in shards]
        pad = lambda a: np.pad(a, ((0, 0), (0, Tg - a.shape[1])) + ((0, 0),) * (a.ndim - 2))
        padded = lambda dt_sh: (dt_sh[0], (dt_sh[1][0], Tg, *dt_sh[1][2:]))
        _savez_cat(out / f"small_{fr}.npz", SMALL, lambda k: [padded(_npz_header(z, k)) for z in zs], lambda k: (pad(z[k]) for z in zs))
    np.save(out / "blocks.npy", np.concatenate(blk).astype(np.int64)); np.save(out / "fi.npy", np.concatenate(fi))
    (out / "episodes.json").write_text(json.dumps(G))
    files = {nm: [*ms[0]["files"][nm][:2], sum(m["files"][nm][2] for m in ms)] for nm in ms[0]["files"]}
    nb = sum((out / f"{nm}.bin").stat().st_size for nm in files)
    assert nb == sum(m["bytes"] for m in ms) and len(G) == sum(m["G"] for m in ms)
    inp = {**ms[0]["input"], "episodes_md5": [h for m in ms for h in m["input"]["episodes_md5"]]}
    inp = {k: inp[k] for k in ms[0]["input"]}  # (the key order)
    (out / "meta.json").write_text(json.dumps({"input": inp, "T": ms[0]["T"], "Tg": Tg, "E": nblk, "G": len(G),
                                               "pmax": max(m["pmax"] for m in ms), "files": files, "bytes": nb}, indent=1))
    (out / "done").write_text("ok")
    # traj.finish's part: the sidecar tables concatenated, their ep renumbered (as finish concatenates the directories'
    # tables), then meta's dirs
    from dotabc.labels.traj import SIDECARS
    for nm in SIDECARS:
        has = [(s / f"{nm}.parquet").exists() for s in shards]
        if any(has) and not all(has) and nm in ("kills", "vecs", "attacks"):  # (a label table on some shards: no silent drop)
            raise ValueError(f"merge: {nm}.parquet in {sum(has)} of {len(shards)} shards (first without: {shards[has.index(False)]})")
        if all(has):
            ts, g0 = [], 0
            for s, m in zip(shards, ms):
                t = pq.read_table(s / f"{nm}.parquet"); j = t.column_names.index("ep")
                ts.append(t.set_column(j, "ep", pc.add(t.column(j), pa.scalar(g0, t.schema.field(j).type)))); g0 += m["G"]
            pq.write_table(pa.concat_tables(ts), out / f"{nm}.parquet")
    m = json.loads((out / "meta.json").read_text())  # (dirs: the shards' dirs.txt, relative; never their absolute extraction paths)
    m["dirs"] = [ln for s in shards for ln in (s / "dirs.txt").read_text().splitlines() if ln]
    em = ["ep_meta" in mm for mm in ms]  # (episode_meta's rows: concatenated as episodes.json; all shards or none)
    if any(em) and not all(em):
        raise ValueError(f"merge: ep_meta in {sum(em)} of {len(shards)} shards (first without: {shards[em.index(False)]})")
    if all(em) and ms:
        if any(mm["ep_meta"]["cols"] != ms[0]["ep_meta"]["cols"] or len(mm["ep_meta"]["rows"]) != mm["G"] for mm in ms):
            raise ValueError("merge: ep_meta columns differ between shards, or its rows are not the shard's games")
        m["ep_meta"] = {"cols": ms[0]["ep_meta"]["cols"], "rows": [r for mm in ms for r in mm["ep_meta"]["rows"]]}
    (out / "meta.json").write_text(json.dumps(m, indent=1))
    (out / "dirs.txt").write_text("".join((s / "dirs.txt").read_text() for s in shards))
    print(f"merge: {len(shards)} shards, {len(G)} games, {nblk} blocks, {nb / 2 ** 30:.2f} GiB in {time.time() - t0:.0f} s -> {out}", flush=True)


def main(argv) -> int:
    """The command line (see the module docstring)."""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("shard", "merge", "convert")); ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tmp")
    ap.add_argument("--manifest", action="append", default=[], help="shard: a pack manifest (each game's build: meta.json ep_meta)")
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        merge(a.out, a.data); return 0
    if a.cmd == "shard":
        shard(a.out, a.data, a.tmp, a.manifest)
    else:
        convert(a.out, a.data, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
