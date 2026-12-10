"""Independent BC label cleaning & relabeling on top of a lossless dota-parse Track Store.

Reads a Track Store's observation streams (u, m, a) + lossless orders.parquet + swings.parquet, runs
dotabc.clean_labels + small_game (lane & world frames) + standing-order encoding (h), and writes ONLY the BC label
layer:

  - small_lane.npz, small_world.npz   per-game action/cast labels and token counts [G, Tg]
  - h.{tk,tn,rs,rl,base,mode,ev,d8}.bin + h.cnt.npy   standing-order track stream
  - label_src.parquet, cast_src.parquet                label/cast provenance columns
  - labels_meta.json (when writing to --out) or updates meta.json in place (when --out is omitted)

Observation streams (u, m, a, g) are never modified or re-encoded, so label-cleaning changes take seconds/minutes on
CPU without re-parsing replays.

Usage:
    python -m dotabc.relabel STORE_DIR [--out LABEL_DIR] [--workers N] [--chunk 8]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dotabc.labels import clean as clean_labels, convert, traj, whole
from dotabc.consts import NSPOT, RUNE_ENT
from dotabc.data.dataset import BLOCK, SMALL, SMALL_BIN_KEYS, model_small, resolve_store_dirs, starts_of
from dotabc.data import pack as pack_
from dotabc.data.store import StoreView, open_store, resolve_stores
from dotabc.data.streams import STREAMS, TABLES, THEM_R, open_mmap_array

# Exact value columns needed by derive_steps_casts + small_game + whole.world (m and a only need key columns!)
_NEED_U_COLS = ("kind", "x", "y", "wx", "wy")
_WORLD_DUMMY_U_COLS = ("fx", "fy", "sx", "sy", "wfx", "wfy", "wsx", "wsy", "act", "dmg")
_U_COL_INDICES = tuple(TABLES["u"][1].index(c) for c in _NEED_U_COLS)
_NEED_STREAMS = {
    "u": STREAMS,
    "m": ("tk", "tn", "rs", "rl"),
    "a": ("tk", "tn", "rs", "rl"),
}


# ---------------------------------------------------------------------------
# Fast pure-NumPy block decoder for Track Store observation streams (u, m, a)
# ---------------------------------------------------------------------------

def _decode_block(
    streams: dict[str, np.ndarray],
    cnt: np.ndarray,
    starts: np.ndarray,
    b_idx: int,
    col_indices: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one block -> (step [R], tk [R, K], vals [R, len(col_indices)])."""
    ct, cr, cn, ce, cd = (int(cnt[b_idx, j]) for j in range(5))
    st, sr, sn, se, sd = (int(starts[b_idx, j]) for j in range(5))
    K = streams["tk"].shape[1]
    out_c = len(col_indices) if col_indices is not None else streams["base"].shape[1]
    if cn == 0:
        return np.zeros(0, np.int16), np.zeros((0, K), np.int16), np.zeros((0, out_c), np.int16)
    tk = np.asarray(streams["tk"][st:st + ct], np.int16)
    tn = np.asarray(streams["tn"][st:st + ct], np.int64)
    rs = np.asarray(streams["rs"][sr:sr + cr], np.int64)
    rl = np.asarray(streams["rl"][sr:sr + cr], np.int64)

    run_tid = np.repeat(np.arange(ct, dtype=np.int64), tn)
    row_run = np.repeat(np.arange(cr, dtype=np.int64), rl)
    run_off = np.cumsum(rl) - rl
    step = (rs[row_run] + (np.arange(cn, dtype=np.int64) - run_off[row_run])).astype(np.int16)
    tid = run_tid[row_run]

    if out_c == 0:
        return step, tk[tid], np.empty((cn, 0), np.int16)

    base = np.asarray(streams["base"][st:st + ct], np.int32)
    mode = np.asarray(streams["mode"][st:st + ct], np.uint8)
    ev = np.asarray(streams["ev"][se:se + ce], np.int16)
    d8 = np.asarray(streams["d8"][sd:sd + cd], np.int32)
    C_all = base.shape[1]
    cols_to_decode = tuple(range(C_all)) if col_indices is None else col_indices

    tl = np.bincount(tid, minlength=ct)
    ts = np.cumsum(tl) - tl

    vals = np.empty((cn, len(cols_to_decode)), np.int32)
    if ce:
        er = ev[:, 0].astype(np.uint16).astype(np.int64)
        ec_ek = ev[:, 1].astype(np.int64)
        ec = ec_ek >> 1
        ek = ec_ek & 1
        eval_ = ev[:, 2].astype(np.int32)
    else:
        er = ec = ek = eval_ = np.zeros(0, np.int64)

    m3_mask = mode == 3
    if m3_mask.any():
        m3_len = np.where(m3_mask, np.maximum(tl[:, None] - 1, 0), 0)
        d8_off = np.cumsum(m3_len.ravel()).reshape(ct, C_all) - m3_len
    else:
        d8_off = None

    row_arange = np.arange(cn, dtype=np.int64)
    for out_j, c in enumerate(cols_to_decode):
        mc = mode[:, c]
        col = np.repeat(base[:, c], tl)
        if (mc != 0).any():
            m1_tracks = mc == 1
            if m1_tracks.any() and ce:
                sel = (ec == c) & (ek == 0) & m1_tracks[tid[er]]
                if sel.any():
                    has = np.zeros(cn, bool)
                    has[ts[m1_tracks]] = True
                    has[er[sel]] = True
                    src_val = np.zeros(cn, np.int32)
                    src_val[ts[m1_tracks]] = base[m1_tracks, c]
                    src_val[er[sel]] = eval_[sel]
                    idx_last = np.maximum.accumulate(np.where(has, row_arange, 0))
                    m1_rows = m1_tracks[tid]
                    col[m1_rows] = src_val[idx_last[m1_rows]]
            m2_tracks = mc == 2
            if m2_tracks.any():
                m2_rows = m2_tracks[tid]
                has_d = np.zeros(cn, bool)
                has_d[ts[m2_tracks]] = True
                d_val = np.zeros(cn, np.int32)
                if ce:
                    sel = (ec == c) & (ek == 1) & m2_tracks[tid[er]]
                    if sel.any():
                        has_d[er[sel]] = True
                        d_val[er[sel]] = eval_[sel]
                idx_d = np.maximum.accumulate(np.where(has_d, row_arange, 0))
                deltas = d_val[idx_d]
                deltas[ts[m2_tracks]] = 0
                cs = np.cumsum(deltas)
                col[m2_rows] = (base[tid, c] + (cs - cs[ts[tid]]))[m2_rows]
            m3_tracks = mc == 3
            if m3_tracks.any():
                assert d8_off is not None
                m3_idx = np.flatnonzero(m3_tracks[tid])
                m3_tid = tid[m3_idx]
                rel = m3_idx - ts[m3_tid]
                is_start = rel == 0
                src_d8 = np.where(is_start, 0, d8_off[m3_tid, c] + rel - 1)
                diffs = np.where(is_start, base[m3_tid, c], d8[src_d8])
                cs = np.cumsum(diffs, dtype=np.int32)
                start_pos = np.flatnonzero(is_start)
                if len(start_pos) > 1:
                    prev_cs = np.empty(len(start_pos), np.int32)
                    prev_cs[0] = 0
                    prev_cs[1:] = cs[start_pos[1:] - 1]
                    t_num = np.cumsum(is_start, dtype=np.int64) - 1
                    col[m3_idx] = cs - prev_cs[t_num]
                else:
                    col[m3_idx] = cs
                if ce:
                    sel = (ec == c) & (ek == 0) & m3_tracks[tid[er]]
                    if sel.any():
                        for r_i, v_i in zip(er[sel].tolist(), eval_[sel].tolist()):
                            t_i = int(tid[r_i])
                            s1 = int(ts[t_i] + tl[t_i])
                            col[r_i:s1] += v_i - int(col[r_i])
        vals[:, out_j] = col

    return step, tk[tid], vals.astype(np.int16)


def _open_obs_streams(
    store: StoreView, meta: dict, eager: bool = False
) -> dict[str, tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    out = {}
    for k in ("u", "m", "a"):
        cnt = store.load_npy(f"{k}.cnt.npy").astype(np.int64)
        starts = np.cumsum(cnt, axis=0) - cnt
        st = {}
        for s_ in _NEED_STREAMS[k]:
            nm = f"{k}.{s_}"
            dt, sh, n = meta["files"][nm]
            st[s_] = store.open_bin(f"{nm}.bin", dt, (n, *sh), eager=eager)
        out[k] = (st, cnt, starts)
    return out


def _decode_chunk(
    obs_streams: dict,
    episodes: list[dict],
    blk: np.ndarray,
    ep_start: int,
    ep_end: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Decode only the u/m/a columns required by relabel for episodes [ep_start, ep_end)."""
    name_map = {"u": "units", "m": "mods", "a": "abil"}
    val_spec: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] = {
        "u": (_NEED_U_COLS, _U_COL_INDICES),
        "m": ((), ()),
        "a": ((), ()),
    }
    parts: dict[str, dict[str, list[np.ndarray]]] = {}
    for k, tname in name_map.items():
        key_cols = TABLES[k][0]
        vcols = val_spec[k][0]
        cols = ("ep", "step", "ent", "mod") if k == "m" else ("ep", "step", *key_cols, *vcols)
        parts[tname] = {c: [] for c in cols}

    u_st, u_cnt, u_starts = obs_streams["u"]
    for local_ep, g_idx in enumerate(range(ep_start, ep_end)):
        e = episodes[g_idx]
        b_starts = starts_of(e)
        b_first, b_num = int(blk[g_idx, 0]), int(blk[g_idx, 1])
        for bi in range(b_num):
            b_idx = b_first + bi
            b0 = int(b_starts[bi])
            drop0 = bi > 0
            step_shift = (b0 - 1) if drop0 else 0
            ust0, uct0 = int(u_starts[b_idx, 0]), int(u_cnt[b_idx, 0])
            u_tk_block = np.asarray(u_st["tk"][ust0:ust0 + uct0, 0], np.int16)

            for k, tname in name_map.items():
                st_d, cnt, starts = obs_streams[k]
                vcols, cidx = val_spec[k]
                step, tk, vals = _decode_block(st_d, cnt, starts, b_idx, col_indices=cidx)
                if len(step) == 0:
                    continue
                if drop0:
                    keep = step > 0
                    step, tk = step[keep], tk[keep]
                    if vcols:
                        vals = vals[keep]
                    if len(step) == 0:
                        continue
                g_step = (step.astype(np.int32) + step_shift).astype(np.int16)
                ep_arr = np.full(len(g_step), local_ep, np.int32)
                key_cols = TABLES[k][0]
                parts[tname]["ep"].append(ep_arr)
                parts[tname]["step"].append(g_step)
                if k == "m":
                    ut = tk[:, 0].astype(np.int64)
                    ent = np.where((ut >= 0) & (ut < len(u_tk_block)), u_tk_block[np.clip(ut, 0, max(len(u_tk_block) - 1, 0))], np.int16(-1))
                    parts[tname]["ent"].append(ent.astype(np.int16))
                    parts[tname]["mod"].append(tk[:, 1])
                else:
                    for j, kc in enumerate(key_cols):
                        parts[tname][kc].append(tk[:, j])
                for j, vc in enumerate(vcols):
                    parts[tname][vc].append(vals[:, j])

    res: dict[str, dict[str, np.ndarray]] = {}
    for tname, col_lists in parts.items():
        res[tname] = {}
        for c, lst in col_lists.items():
            dt = np.int32 if c == "ep" else np.int16
            res[tname][c] = np.concatenate(lst) if lst else np.zeros(0, dt)
        # Re-sort by (ep, step) to match read_built row order
        if len(res[tname]["ep"]):
            ep_a = res[tname]["ep"].astype(np.int64)
            st_a = res[tname]["step"].astype(np.int64)
            if tname == "units":
                o = np.lexsort((res[tname]["ent"].astype(np.int64), st_a, ep_a))
            else:
                o = np.lexsort((st_a, ep_a))
            res[tname] = {c: v[o] for c, v in res[tname].items()}
    # Provide zero placeholders matching units row length for unused columns indexed by whole.world / Sparse
    z0 = np.zeros(len(res["units"]["ep"]), np.int16)
    for c in _WORLD_DUMMY_U_COLS:
        res["units"][c] = z0
    return res


# ---------------------------------------------------------------------------
# Parallel chunk worker (fork-shared globals)
# ---------------------------------------------------------------------------

_CTX: dict[str, Any] = {}


def _rune_codes_np(units: dict[str, np.ndarray], n_eps: int, Tg: int, world: bool) -> np.ndarray:
    """Pure-NumPy equivalent of streams.rune_codes: [n_eps, Tg] int8 bitmask."""
    G_ = n_eps * Tg
    if G_ == 0 or len(units["ep"]) == 0:
        return np.zeros((n_eps, Tg), np.int8)
    ep = units["ep"].astype(np.int64)
    st = units["step"].astype(np.int64)
    ok_t = (st >= 0) & (st < Tg)
    if not ok_t.all():
        ep, st = ep[ok_t], st[ok_t]
        kind = units["kind"][ok_t]
        ent = units["ent"][ok_t]
        ux = units["wx" if world else "x"][ok_t].astype(np.int64)
        uy = units["wy" if world else "y"][ok_t].astype(np.int64)
    else:
        kind = units["kind"]
        ent = units["ent"]
        ux = units["wx" if world else "x"].astype(np.int64)
        uy = units["wy" if world else "y"].astype(np.int64)
    g = ep * Tg + st
    BIG = len(g)
    hero = np.full(G_, BIG, np.int64)
    k0 = np.flatnonzero(kind == 0)
    if len(k0):
        np.minimum.at(hero, g[k0], k0)
    them = np.full(G_, BIG, np.int64)
    k1 = np.flatnonzero(kind == 1)
    if len(k1):
        np.minimum.at(them, g[k1], k1)
    hr = np.where(hero < BIG, hero, 0)
    tr = np.where(them < BIG, them, 0)
    dx = ux[tr] - ux[hr]
    dy = uy[tr] - uy[hr]
    them_ok = (them < BIG) & ((dx * dx + dy * dy <= THEM_R * THEM_R) if THEM_R > 0 else True)
    code = (hero < BIG).astype(np.int8) | (them_ok.astype(np.int8) << 1)
    k6 = np.flatnonzero(kind == 6)
    if len(k6):
        g6, e6 = g[k6], ent[k6]
        for k in range(NSPOT):
            m = e6 == (RUNE_ENT + k)
            if m.any():
                code[g6[m]] |= np.int8(1 << (2 + k))
    return code.reshape(n_eps, Tg)


def _relabel_chunk(span: tuple[int, int]):
    i, j = span
    ctx = _CTX
    episodes = ctx["episodes"]
    Tg = ctx["Tg"]
    eps_sub = [{**e, "ep": idx} for idx, e in enumerate(episodes[i:j])]
    dec = _decode_chunk(ctx["obs_streams"], episodes, ctx["blk"], i, j)

    # Slice orders and swings for [i, j)
    o_s0, o_s1 = int(ctx["ord_s0"][i]), int(ctx["ord_s1"][j - 1])
    orders_sub = {c: v[o_s0:o_s1] for c, v in ctx["orders"].items()}
    orders_sub["ep"] = (orders_sub["ep"] - i).astype(np.int32)

    sw_s0, sw_s1 = int(ctx["sw_s0"][i]), int(ctx["sw_s1"][j - 1])
    swings_sub = {c: v[sw_s0:sw_s1] for c, v in ctx["swings"].items()}
    swings_sub["ep"] = (swings_sub["ep"] - i).astype(np.int32)

    steps, casts = clean_labels.derive_steps_casts(eps_sub, dec["units"], orders_sub, swings_sub)
    # ground is not needed by small_game (provide dummy empty dict for whole.world)
    D = {
        "episodes": eps_sub,
        "units": dec["units"],
        "mods": dec["mods"],
        "abil": dec["abil"],
        "steps": steps,
        "casts": casts,
        "ground": {f"{p}{k}": np.zeros(0, np.int16) for p in ("g", "w") for k in range(32)},
    }
    (sl, hl), (sw, hw) = convert.small_game(D, Tg), convert.small_game(whole.world(D), Tg)
    H = whole.hist_join(hl, hw)
    Db, _ = whole.blocks({"episodes": eps_sub, "hist": H})
    hb = Db["hist"]
    E_blk = len(Db["episodes"])
    hcols = TABLES["h"][1]
    h_vals = np.stack([hb[c] for c in hcols], 0).T if len(hb["ep"]) else np.zeros((0, len(hcols)), np.int64)
    Sh, ch = convert.encode_table(hb["ep"], hb["step"], [], h_vals, E_blk, "hist", len(hcols))
    if (ch[:, 0] > 1).any():
        raise ValueError("relabel: duplicate (episode, step) rows in h")

    # Sidecar label_src & cast_src (with global ep) + cached rune_codes for instant WholeStream startup
    lsrc = {c: (np.asarray(steps[c], np.int32) + i if c == "ep" else np.asarray(steps[c])) for c in traj.SRC_COLS["label_src"][1]}
    csrc = {c: (np.asarray(casts[c], np.int32) + i if c == "ep" else np.asarray(casts[c])) for c in traj.SRC_COLS["cast_src"][1]}
    rc_lane = _rune_codes_np(dec["units"], len(eps_sub), Tg, world=False)
    rc_world = _rune_codes_np(dec["units"], len(eps_sub), Tg, world=True)
    return Sh, ch, sl, sw, lsrc, csrc, rc_lane, rc_world


def relabel(
    store_dir: str | Path,
    out_dir: str | Path | None = None,
    workers: int = 1,
    chunk: int = 8,
) -> dict[str, Any]:
    """Compute BC labels (small_*.npz, h stream, rune_codes_*.npy, label_src/cast_src) from a Track Store (pack or dir).

    out_dir: a directory, or a labels pack ``NNNN.labels.tar`` (dotabc.data.pack); default: the store dir in place.
    """
    import tempfile

    t0 = time.time()
    store_path = Path(store_dir)
    store = open_store(store_path)
    out_target = Path(out_dir) if out_dir is not None else store_path
    out_is_tar = out_target.suffix == ".tar"
    if store.is_pack and out_dir is None:
        raise ValueError(f"relabel: cannot modify the pack {store_path} in place; pass --out DIR or FILE.labels.tar")
    in_place = (not store.is_pack) and (not out_is_tar) and (out_target.resolve() == store_path.resolve())
    tmp_ctx = tempfile.TemporaryDirectory(prefix="dotabc_relabel_") if out_is_tar else None
    out = Path(tmp_ctx.name) if tmp_ctx is not None else out_target
    out.mkdir(parents=True, exist_ok=True)

    try:
        meta = store.read_json("meta.json")
        episodes = store.read_json("episodes.json")
        blk = store.load_npy("blocks.npy")
        G = len(episodes)
        Tg = int(meta["Tg"])

        ord_t = store.read_parquet("orders.parquet")
        orders = {c: ord_t.column(c).to_numpy(zero_copy_only=False) for c in ord_t.column_names}
        sw_t = store.read_parquet("swings.parquet")
        swings = {c: sw_t.column(c).to_numpy(zero_copy_only=False) for c in sw_t.column_names}

        o_ep = orders["ep"].astype(np.int64)
        sw_ep = swings["ep"].astype(np.int64)
        ep_arange = np.arange(G, dtype=np.int64)

        _CTX.clear()
        _CTX.update({
            "episodes": episodes,
            "blk": blk,
            "Tg": Tg,
            "obs_streams": _open_obs_streams(store, meta, eager=(G <= 4096)),
            "orders": orders,
            "ord_s0": np.searchsorted(o_ep, ep_arange),
            "ord_s1": np.searchsorted(o_ep, ep_arange, "right"),
            "swings": swings,
            "sw_s0": np.searchsorted(sw_ep, ep_arange),
            "sw_s1": np.searchsorted(sw_ep, ep_arange, "right"),
        })

        spans = [(i, min(G, i + chunk)) for i in range(0, G, chunk)]
        h_files: dict[str, Any] = {}
        h_dts: dict[str, tuple[str, list[int]]] = {}
        h_rows: dict[str, int] = {}
        h_cnts: list[np.ndarray] = []
        sms: dict[str, list[dict[str, np.ndarray]]] = {"lane": [], "world": []}
        lsrcs: list[dict[str, np.ndarray]] = []
        csrcs: list[dict[str, np.ndarray]] = []
        rcs: dict[str, list[np.ndarray]] = {"lane": [], "world": []}

        def _consume(results_iter):
            for Sh, ch, sl, sw, lsrc, csrc, rcl, rcw in results_iter:
                h_cnts.append(ch)
                for s_, v in Sh.items():
                    nm = f"h.{s_}"
                    if nm not in h_files:
                        h_files[nm] = open(out / f"{nm}.bin", "wb")
                        h_dts[nm] = (v.dtype.name, list(v.shape[1:]))
                        h_rows[nm] = 0
                    h_files[nm].write(np.ascontiguousarray(v).data)
                    h_rows[nm] += len(v)
                sms["lane"].append(sl)
                sms["world"].append(sw)
                lsrcs.append(lsrc)
                csrcs.append(csrc)
                rcs["lane"].append(rcl)
                rcs["world"].append(rcw)

        if workers <= 1 or len(spans) <= 1:
            _consume(_relabel_chunk(sp) for sp in spans)
        else:
            with multiprocessing.get_context("fork").Pool(min(workers, len(spans))) as pool:
                _consume(pool.imap(_relabel_chunk, spans))
        _CTX.clear()

        for fh in h_files.values():
            fh.close()
        h_cnt = np.concatenate(h_cnts) if h_cnts else np.zeros((0, 5), np.int64)
        np.save(out / "h.cnt.npy", h_cnt)
        small_meta: dict[str, dict[str, list]] = {}
        for fr, L in sms.items():
            sm_raw = {k: np.concatenate([x[k] for x in L]) for k in SMALL}
            rc_arr = np.concatenate(rcs[fr]) if rcs[fr] else np.zeros((0, Tg), np.int8)
            np.save(out / f"rune_codes_{fr}.npy", rc_arr)
            # Pre-apply model_small and write raw contiguous mmap-able .bin files (zero-copy LazySmall!)
            sm_mod = model_small(sm_raw, rc_arr)
            sm_mod["u_cnt"] = sm_mod["M"].sum(-1).astype(np.uint8)
            fr_spec: dict[str, list] = {}
            for k in SMALL_BIN_KEYS:
                a = np.ascontiguousarray(sm_mod[k])
                a.tofile(out / f"sm_{fr}.{k}.bin")
                fr_spec[k] = [a.dtype.name, list(a.shape)]
            small_meta[fr] = fr_spec
            if not out_is_tar:
                # Keep legacy small_{fr}.npz for in-place/dir compatibility
                np.savez(out / f"small_{fr}.npz", **sm_raw)

        # Write label_src.parquet and cast_src.parquet
        for nm, parts_list in (("label_src", lsrcs), ("cast_src", csrcs)):
            cols_names = traj.SRC_COLS[nm][1]
            tbl = pa.table({c: np.concatenate([p[c] for p in parts_list]) for c in cols_names})
            pq.write_table(tbl, out / f"{nm}.parquet", compression="zstd")

        h_meta_files = {nm: [*h_dts[nm], h_rows[nm]] for nm in h_files}
        h_bytes = sum((out / f"{nm}.bin").stat().st_size for nm in h_files)
        lmeta = {
            "producer": traj.producer(),
            "rules": list(clean_labels.RULES),
            "G": G,
            "E": int(len(h_cnt)),
            "Tg": Tg,
            "files": h_meta_files,
            "small": small_meta,
            "bytes": h_bytes,
            "source": str(store_path.resolve()),
        }
        if in_place:
            meta["files"].update(h_meta_files)
            meta["bytes"] = sum((out / f"{nm}.bin").stat().st_size for nm in meta["files"])
            meta["labels"] = {k: v for k, v in lmeta.items() if k not in ("files", "bytes", "source")}
            (out / "meta.json").write_text(json.dumps(meta, indent=1))
        else:
            (out / "labels_meta.json").write_text(json.dumps(lmeta, indent=1))
            (out / "done").write_text("ok")

        if out_is_tar:
            pack_.pack_store(out, out_target, episodes=episodes)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    elapsed = time.time() - t0
    mode_s = "tar" if out_is_tar else ("in-place" if in_place else "separate")
    print(f"relabel: {G} eps ({len(h_cnt)} blocks) in {elapsed:.2f}s -> {out_target} ({mode_s})", flush=True)
    return lmeta


def _is_relabeled(d: Path) -> bool:
    if d.suffix == ".tar":
        return d.is_file() and d.stat().st_size > 0
    return (d / "small_lane.npz").exists() and (d / "small_world.npz").exists() and (d / "h.cnt.npy").exists()


def relabel_many(
    store_or_root: str | Path,
    out_dir: str | Path | None = None,
    workers: int = 1,
    chunk: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Relabel a single Track Store or every pack store (dirs or .tar files) under a parent directory."""
    stores = resolve_stores(store_or_root, "meta.json")
    if len(stores) == 1 and stores[0].path.resolve() == Path(store_or_root).resolve():
        return [relabel(stores[0].path, out_dir, workers=workers, chunk=chunk)]
    t0 = time.time()
    out_root = Path(out_dir) if out_dir is not None else None
    results: list[dict[str, Any]] = []
    skipped = 0
    for i, s in enumerate(stores, 1):
        if s.is_pack:
            if out_root is None:
                raise ValueError("relabel_many: pack inputs require --out DIR for *.labels.tar outputs")
            dst = out_root / f"{s.name}.labels.tar"
        else:
            dst = (out_root / s.name) if out_root is not None else s.path
        if not force and _is_relabeled(dst):
            skipped += 1
            continue
        results.append(relabel(s.path, dst if (out_root is not None or s.is_pack) else None, workers=workers, chunk=chunk))
        if i % 10 == 0 or i == len(stores):
            print(f"relabel_many: {i}/{len(stores)} packs ({skipped} skipped) in {time.time() - t0:.1f}s", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dotabc.relabel", description=__doc__)
    ap.add_argument("store", type=Path, help="input Track Store directory or parent directory of pack stores")
    ap.add_argument("--out", type=Path, default=None, help="output label directory (default: update store in place)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--chunk", type=int, default=8, help="episodes per worker chunk")
    ap.add_argument("--force", action="store_true", help="re-run even if a pack already has relabeled outputs")
    args = ap.parse_args(argv)
    relabel_many(args.store, args.out, workers=args.workers, chunk=args.chunk, force=args.force)


if __name__ == "__main__":
    main()
