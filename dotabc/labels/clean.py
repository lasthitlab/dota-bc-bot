"""Training-side label cleaning, 0.1 s order deduplication, and modifier instance aggregation.

dota-parse writes lossless per-episode tables (orders.parquet, swings.parquet, mods_inst.parquet). This module turns
them into the per-step training tables (steps, casts, mods) that dotabc.labels.convert encodes into track streams:

  1. windup_repeat filter: drop cast clicks whose ability was already in wind-up (orders.windup == 1);
  2. attack_repeats: drop repeated attack clicks on the same target within 0.5 s;
  3. clean_labels rules (RULES):
       stophold  stop -> hold;
       rep       collapse consecutive identical acting orders to the first;
       amove     attack_move -> move toward the acquired unit's position + inserted attack at swing start;
       implicit  self-acquired swing >= 0.15 s after move/stop/hold -> inserted attack at swing start;
       mask      set lm=1 on move_to and on inserted attacks whose target is unresolved or not in units;
  4. step_rows: 0.1 s step deduplication (last-wins within each step);
  5. mods_from_inst: aggregate mods_inst.parquet into one row per (ep, step, ent, mod) keeping first-seen order and
     latest instance values (rem = -1 for permanent).
"""
from __future__ import annotations

import bisect
from collections import Counter
from typing import Any

import numpy as np

STEP = 0.1
TYPE = {"move": 1, "move_to": 1, "attack_move": 1, "attack": 2, "hold": 3, "cast": 4, "cast_pos": 4, "cast_target": 4, "stop": 5}
CAST_TYPES = (5, 6, 7, 8, 9, 20)
RULES = ("stophold", "rep", "amove", "implicit", "mask")
INTERRUPT = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 21, 28, 29, 39})
IMPLICIT_GAP = 0.15
RK = {"amove_attack": 64, "implicit_attack": 65, "stop_hold": 66, "amove_move": 67}


def _i16(v: float) -> int:
    return max(-32768, min(32767, int(round(v))))


def _world_to_lane_pt(wx: float, wy: float, frame: list[float]) -> tuple[int, int]:
    ox, oy, dx, dy = frame
    rx, ry = wx - ox, wy - oy
    return _i16(rx * dx + ry * dy), _i16(-rx * dy + ry * dx)


def mods_from_inst(mi: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Aggregate mods_inst columns into mods columns (one row per (ep, step, ent, mod), first-seen order, latest values)."""
    n = len(mi["ep"])
    if n == 0:
        return {c: np.zeros(0, np.int32 if c == "ep" else np.int16) for c in ("ep", "step", "ent", "mod", "rem", "st")}
    ep = np.asarray(mi["ep"], np.int64)
    st = np.asarray(mi["step"], np.int64)
    en = np.asarray(mi["ent"], np.int64)
    md = np.asarray(mi["mod"], np.int64)
    rm = np.asarray(mi["rem"], np.int16)
    sk = np.asarray(mi["st"], np.int16)
    # Vectorized fast path when all fields fit in a 61-bit composite key and (ep, step, ent) groups are contiguous
    if (ep.min() >= 0 and ep.max() < 32768 and st.min() >= 0 and st.max() < 16384
            and en.min() >= -32768 and en.max() < 32768 and md.min() >= 0 and md.max() < 65536):
        grp_key = ((ep << 14) | st) << 16 | (en + 32768)
        # Verify (ep, step, ent) is contiguous (true for all built mods_inst tables)
        chg = np.flatnonzero(grp_key[1:] != grp_key[:-1]) + 1
        starts = np.concatenate(([0], chg))
        g_vals = grp_key[starts]
        if len(g_vals) == len(np.unique(g_vals)):
            full_key = (grp_key << 16) | md
            _, first_idx = np.unique(full_key, return_index=True)
            if len(first_idx) == n:
                return {
                    "ep": ep.astype(np.int32),
                    "step": st.astype(np.int16),
                    "ent": en.astype(np.int16),
                    "mod": md.astype(np.int16),
                    "rem": np.where(rm < 0, np.int16(-1), rm),
                    "st": sk,
                }
            _, rev_idx = np.unique(full_key[::-1], return_index=True)
            last_idx = (n - 1) - rev_idx
            order = np.argsort(first_idx)
            fi = first_idx[order]
            li = last_idx[order]
            rm_out = rm[li]
            return {
                "ep": ep[fi].astype(np.int32),
                "step": st[fi].astype(np.int16),
                "ent": en[fi].astype(np.int16),
                "mod": md[fi].astype(np.int16),
                "rem": np.where(rm_out < 0, np.int16(-1), rm_out),
                "st": sk[li],
            }
    ep_a, st_a, en_a, md_a, rm_a, sk_a = (
        mi["ep"].tolist(), mi["step"].tolist(), mi["ent"].tolist(),
        mi["mod"].tolist(), mi["rem"].tolist(), mi["st"].tolist(),
    )
    out_ep, out_st, out_en, out_md, out_rm, out_sk = [], [], [], [], [], []
    i = 0
    while i < n:
        e0, s0, u0 = ep_a[i], st_a[i], en_a[i]
        grp: dict[int, tuple[int, int]] = {}
        while i < n and ep_a[i] == e0 and st_a[i] == s0 and en_a[i] == u0:
            r = rm_a[i]
            grp[md_a[i]] = (-1 if r < 0 else r, sk_a[i])
            i += 1
        for m_id, (r_val, s_val) in grp.items():
            out_ep.append(e0); out_st.append(s0); out_en.append(u0)
            out_md.append(m_id); out_rm.append(r_val); out_sk.append(s_val)
    return {
        "ep": np.asarray(out_ep, np.int32),
        "step": np.asarray(out_st, np.int16),
        "ent": np.asarray(out_en, np.int16),
        "mod": np.asarray(out_md, np.int16),
        "rem": np.asarray(out_rm, np.int16),
        "st": np.asarray(out_sk, np.int16),
    }


def attack_repeats(od: list[dict], pause: float = 0.5) -> list[bool]:
    """Which clicks repeat an attack on the same target within `pause` s of the previous kept attack."""
    drop = [False] * len(od)
    last_key, last_t = None, -1e9
    for i, o in enumerate(od):
        if o["order"] == "attack":
            key = ("h" if o["tgt"] == -2 else o["tgt"])
            if key == last_key and o["t_click"] - last_t <= pause:
                drop[i] = True
            else:
                last_key, last_t = key, o["t_click"]
        else:
            last_key = None
    return drop


def _key(o: dict, rules: frozenset[str]) -> tuple | None:
    ty = o["ty"]
    if o["order"] == "attack":
        return ("attack", "h" if o["tgt"] == -2 else None, None if o["tgt"] == -2 else o["tgt"])
    if ty in (1, 3):
        if o["has_pos"]:
            return (ty, o["wpx"], o["wpy"])
        return None
    if ty in (10, 21):
        return ("hold",) if "stophold" in rules else (ty,)
    return None


def clean_episode(
    od: list[dict],
    swings: list[tuple[float, int, int]],
    unit_pos: dict[tuple[int, int], tuple[int, int, int, int]],
    present: set[tuple[int, int]],
    n_steps: int,
    rules: tuple[str, ...] = RULES,
) -> tuple[list[dict], Counter]:
    """Run windup filter, attack_repeats, and clean_labels RULES on one episode's raw orders."""
    st: Counter = Counter()
    rules_s = frozenset(rules)
    # 1. Drop wind-up repeat casts
    od = [o for o in od if not o["windup"]]
    # 2. Drop 0.5 s attack repeats
    rep = attack_repeats(od)
    od = [o for o, r in zip(od, rep) if not r]
    # 3. clean_labels rules
    od = sorted(od, key=lambda o: o["t_click"])
    if not rules_s:
        return od, st
    out = []
    for o in od:
        o = dict(o)
        o["lm"] = 0
        if "stophold" in rules_s and o["order"] == "stop":
            o["order"] = "hold"
            o["rk"] = RK["stop_hold"]
            st["stophold"] += 1
        out.append(o)
    if "rep" in rules_s:
        kept, prev = [], None
        for o in out:
            if o["ty"] not in INTERRUPT and o["order"] != "attack":
                kept.append(o)
                continue
            k = _key(o, rules_s)
            if prev is not None and k is not None and k == _key(prev, rules_s):
                st["rep"] += 1
                continue
            kept.append(o)
            prev = o
        out = kept

    acts = [o for o in out if o["ty"] in INTERRUPT or o["order"] == "attack"]
    act_t = [o["t_click"] for o in acts]
    S = [sw[0] for sw in swings]
    ins = []

    def inserted(s_i: int, how: str) -> dict | None:
        sw_t, step, X = swings[s_i]
        if step < 0 or step >= n_steps:
            return None
        lm = 0
        if X == -1:
            lm = 1
        elif (step, X) not in present:
            lm = 1
        if lm and "mask" not in rules_s:
            return None
        dt = round(step * STEP, 3)
        return {
            "dt": dt, "step": step, "t_click": sw_t, "ty": 4, "order": "attack",
            "tgt": X, "otgt": 0 if X == -1 else X, "px": 0, "py": 0, "wpx": 0, "wpy": 0, "has_pos": 0,
            "rk": RK[f"{how}_attack"], "tc": 0, "nu": 0, "seq": 0, "lm": lm, "ins": how,
        }

    if "amove" in rules_s:
        for k, o in enumerate(acts):
            if o["ty"] != 3:
                continue
            t_next = act_t[k + 1] if k + 1 < len(acts) else float("inf")
            i = bisect.bisect_left(S, o["t_click"])
            o["order"] = "move"
            o["amove"] = True
            o["rk"] = RK["amove_move"]
            if i >= len(S) or S[i] >= t_next:
                continue
            X = swings[i][2]
            if X == -1:
                continue
            step_click = int(round(o["dt"] / STEP))
            pos = unit_pos.get((step_click, X))
            if pos is not None:
                o["px"], o["py"], o["wpx"], o["wpy"] = pos
                o["has_pos"] = 1
            a = inserted(i, "amove")
            if a is not None:
                ins.append(a)

    if "implicit" in rules_s:
        last_x, last_o, first = None, None, True
        for i, s_t in enumerate(S):
            k = bisect.bisect_right(act_t, s_t) - 1
            if k < 0:
                continue
            o = acts[k]
            if o is not last_o:
                last_o, last_x, first = o, None, True
            if o["ty"] not in (1, 10, 21) or o.get("amove") or s_t - o["t_click"] < IMPLICIT_GAP:
                continue
            X = swings[i][2]
            if not first and (X == -1 or X == last_x):
                continue
            first = False
            a = inserted(i, "implicit")
            if a is not None:
                ins.append(a)
                last_x = X if X != -1 else None

    if "mask" in rules_s:
        for o in out:
            if o["ty"] == 2 and o["order"] == "move_to":
                o["lm"] = 1

    out = sorted(out + ins, key=lambda o: (int(round(o["dt"] / STEP)), o["t_click"]))
    return out, st


def derive_steps_casts(
    episodes: list[dict],
    units: dict[str, np.ndarray],
    orders: dict[str, Any],
    swings: dict[str, np.ndarray],
    rules: tuple[str, ...] = RULES,
) -> tuple[dict[str, list], dict[str, np.ndarray]]:
    """Derive per-step deduplicated steps and casts tables from lossless orders + swings + units."""
    n_ep = len(episodes)
    # Group units by ep for present set and (step, ent) -> (x, y, wx, wy)
    u_ep = units["ep"]
    u_order = np.argsort(u_ep, kind="stable") if len(u_ep) else np.zeros(0, np.int64)
    u_ep_s = u_ep[u_order]
    u_lo = np.searchsorted(u_ep_s, np.arange(n_ep))
    u_hi = np.searchsorted(u_ep_s, np.arange(n_ep), "right")
    u_step = units["step"][u_order]
    u_ent = units["ent"][u_order]
    u_x = units["x"][u_order]; u_y = units["y"][u_order]
    u_wx = units["wx"][u_order]; u_wy = units["wy"][u_order]

    # Group orders by ep (derive lane px/py/cpx/cpy from world wpx/wpy when absent)
    o_by: list[list[dict]] = [[] for _ in range(n_ep)]
    o_cols = list(orders.keys())
    has_lane_pt = "px" in orders
    n_o = len(orders["ep"]) if o_cols else 0
    o_lists = {c: (orders[c].tolist() if hasattr(orders[c], "tolist") else list(orders[c])) for c in o_cols}
    for i in range(n_o):
        e = o_lists["ep"][i]
        row = {c: o_lists[c][i] for c in o_cols}
        if not has_lane_pt:
            if row["has_pos"] or (row["ty"] in CAST_TYPES and (row["wpx"] or row["wpy"])):
                lx, ly = _world_to_lane_pt(row["wpx"], row["wpy"], episodes[e]["frame"])
            else:
                lx, ly = 0, 0
            row["px"], row["py"] = (lx, ly) if row["has_pos"] else (0, 0)
            row["cpx"], row["cpy"] = (lx, ly) if (row["ty"] in CAST_TYPES and (row["wpx"] or row["wpy"])) else (0, 0)
        o_by[e].append(row)

    # Group swings by ep
    sw_by: list[list[tuple[float, int, int]]] = [[] for _ in range(n_ep)]
    if len(swings["ep"]):
        for e, t, stp, tgt in zip(swings["ep"].tolist(), swings["t"].tolist(), swings["step"].tolist(), swings["tgt"].tolist()):
            sw_by[e].append((float(t), int(stp), int(tgt)))

    s_cols = ("ep", "step", "type", "tgt", "px", "py", "n", "wpx", "wpy", "lm", "rk", "tc", "nu", "seq")
    S: dict[str, list] = {c: [] for c in s_cols}
    c_cols = ("ep", "step", "dt", "ty", "slot", "ab", "item", "tgt", "px", "py", "beh", "iid", "wpx", "wpy",
              "tc", "seq", "nu", "temp", "tpx", "tpy")
    C: dict[str, list] = {c: [] for c in c_cols}

    for ep_i, ep_rec in enumerate(episodes):
        n_steps = int(ep_rec["steps"])
        lo, hi = int(u_lo[ep_i]), int(u_hi[ep_i])
        need_steps = {stp for _, stp, _ in sw_by[ep_i]}
        for o in o_by[ep_i]:
            if o["ty"] == 3:
                need_steps.add(int(round(o["dt"] / STEP)))
        if need_steps and hi > lo:
            sub_st = u_step[lo:hi]
            mask = np.isin(sub_st, np.fromiter(need_steps, np.int64, len(need_steps)))
            idx = np.flatnonzero(mask) + lo
            unit_pos = {
                (s, e): (x, y, wx, wy)
                for s, e, x, y, wx, wy in zip(
                    u_step[idx].tolist(), u_ent[idx].tolist(),
                    u_x[idx].tolist(), u_y[idx].tolist(),
                    u_wx[idx].tolist(), u_wy[idx].tolist(),
                )
            }
        else:
            unit_pos = {}

        od, _ = clean_episode(o_by[ep_i], sw_by[ep_i], unit_pos, unit_pos, n_steps, rules)

        # 0.1 s step deduplication (last-wins among labelable orders within each step, exact stepdata.step_rows rule)
        by_step: dict[int, list[dict]] = {}
        for o in od:
            ty_code = TYPE.get(o["order"])
            if ty_code is None:
                continue
            if ty_code == 1 and not o["has_pos"]:
                continue
            s = int(round(o["dt"] / STEP))
            if 0 <= s < n_steps:
                by_step.setdefault(s, []).append(o)
        for s in sorted(by_step):
            grp = by_step[s]
            o = grp[-1]
            ty_code = TYPE[o["order"]]
            tgt = int(o["tgt"]) if ty_code == 2 else -1
            px = int(o["px"]) if ty_code == 1 else 0
            py = int(o["py"]) if ty_code == 1 else 0
            wpx = int(o["wpx"]) if ty_code == 1 else 0
            wpy = int(o["wpy"]) if ty_code == 1 else 0
            S["ep"].append(ep_i); S["step"].append(s); S["type"].append(ty_code); S["tgt"].append(tgt)
            S["px"].append(px); S["py"].append(py); S["n"].append(len(grp))
            S["wpx"].append(wpx); S["wpy"].append(wpy); S["lm"].append(int(o["lm"]))
            S["rk"].append(int(o["rk"])); S["tc"].append(int(o["tc"]))
            S["nu"].append(int(o["nu"])); S["seq"].append(int(o["seq"]))

        # casts table (from kept orders)
        for o in od:
            if o["ty"] not in CAST_TYPES or "ins" in o:
                continue
            s = int(round(o["dt"] / STEP))
            if s >= n_steps:
                continue
            C["ep"].append(ep_i); C["step"].append(s); C["dt"].append(float(o["dt"])); C["ty"].append(int(o["ty"]))
            C["slot"].append(int(o["slot"])); C["ab"].append(int(o["ab"])); C["item"].append(int(o["item"]))
            C["tgt"].append(int(o["ctgt"])); C["px"].append(int(o["cpx"])); C["py"].append(int(o["cpy"]))
            C["beh"].append(int(o["beh"])); C["iid"].append(int(o["iid"]))
            C["wpx"].append(int(o["wpx"])); C["wpy"].append(int(o["wpy"]))
            C["tc"].append(int(o["tc"])); C["seq"].append(int(o["seq"])); C["nu"].append(int(o["nu"]))
            C["temp"].append(int(o["temp"])); C["tpx"].append(float(o["tpx"])); C["tpy"].append(float(o["tpy"]))

    c_dtypes = {
        "ep": np.int32, "dt": np.float32, "tpx": np.float32, "tpy": np.float32,
        "tc": np.uint8, "seq": np.uint8, "nu": np.uint8, "temp": np.uint8,
    }
    C_np = {c: np.asarray(C[c], c_dtypes.get(c, np.int16)) for c in c_cols}
    return S, C_np
