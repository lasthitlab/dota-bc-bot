"""Everything the trained policy is shipped as: the text weight file, its bf16 binary form and the companions.

model.txt (text): a header "bot_net 3 W NF NG MAXU NTYPE NCELL", then one line per tensor "name n v1 .. vn" (a matrix
[in, out] row-major) in tensors()'s order, then the extra tensors (the type prior, the layout meta, the
crop length, the tower tier split, the act gate, the inventory maps); docs/training.md lists them. load() reads it
back into a parameter tree. The temporal core is "tattn" = [blocks, heads, band] (explicit metadata), then per block
tattn{i}.{qkv,o,ff1,ff2}.w (no biases) and tattn{i}.{ln1,ln2}, then tln.

model.bin ("bot_neth"): the text header with bot_neth, then per tensor a line "NAME N h" and N bf16 values (uint16
little-endian; float32 -> bf16 by round-to-nearest-even, a NaN quieted), or for the META tensors "NAME N d" and N
float64 values (kept exact). About 6x smaller than the text file.

model_items.txt: the item head (export_items); model_inputs.txt: the vocab hash, abilities, KV rows and modifiers
(dotabc.data.features.export_names); model_game.json: the export KV set's game values an inference runtime needs and a replay
does not network (game_values). write_model() writes all of them after training.

    python scripts/export.py IN.txt OUT.bin       # (or python -m dotabc.training.export IN.txt OUT.bin)
    python -m dotabc.training.export game BUILD OUT.json   # game_values of a KV set alone (a model exported without one)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dotabc.data import features as inputs
from dotabc.common import print0
from dotabc.consts import BOUNTY_PERIOD, EFFECTS, MAXU, NCELL, NF, NG, NTYPE, POWER_PERIOD, WAVE_PERIOD

VERSION_TATTN = 3   # the file version of a model with the temporal attention core
HOP_LINEAR = ["u_ff1", "u_cin", "u_ff2", "u_gc"]  # a fast10 hop's per-unit layers, after its latent block
TATTN_LINEAR = ["qkv", "o", "ff1", "ff2"]
CAST_LINEAR = (("qs", "qs"), ("ks", "ks_"), ("cs", "cs"), ("qu", "qu"), ("ku", "ku"), ("ccell", "ccell"))


def _lin_pair(prefix: str, mod: Any) -> list[tuple[str, Any]]:
    return [(f"{prefix}.w", mod.w[...]), (f"{prefix}.b", mod.b[...])]


def tensors(policy: Any, band: int, mod_bag: int) -> list[tuple[str, np.ndarray]]:
    """The weight file's tensors in its order, read directly from a fast10 MidLanePolicy (Flax NNX).

    Args:
        policy: the policy (enc_type fast10, the plain ReLU core).
        band: the core's attention band.
        mod_bag: the modifier bag's activation the weights were trained with: 1 relu (ModifierEncoder.call_bag_fast,
            unpacked inputs), 0 linear (bit-packed inputs or TPU).
    """
    assert policy.fast10 is not None, "only the fast10 encoder exports"
    assert policy.args.core_moe == "none" and not policy.args.core_width, "only the plain ReLU core exports"
    enc = policy.fast10
    out: list[tuple[str, Any]] = _lin_pair("tok1", policy.tok1) + _lin_pair("glob", policy.glob)
    out += [("fast10", np.array([len(enc.hops), enc.latents])), ("mod_bag", np.array([mod_bag]))]
    for i, hop in enumerate(enc.hops):
        p, lat = f"fast10.hop{i}", hop.lat_blk
        out += _lin_pair(f"{p}.w_pool", hop.w_pool)
        out += [(f"{p}.lat.mix_ln", lat.mix_ln[...]), (f"{p}.lat.mix_w", lat.mix_w[...]), (f"{p}.lat.ff_ln", lat.ff_ln[...])]
        out += _lin_pair(f"{p}.lat.ff1", lat.ff1) + _lin_pair(f"{p}.lat.ff2", lat.ff2) + [(f"{p}.lat.out_ln", lat.out_ln[...])]
        for name in HOP_LINEAR:
            out += _lin_pair(f"{p}.{name}", getattr(hop, name))
    for name, attr in (("pool", "pool"), ("type", "type_head"), ("cell", "cell_head"), ("q", "tgt_q"), ("k", "tgt_k")):
        out += _lin_pair(name, getattr(policy, attr))
    out += [("remb", policy.remb[...])]
    tblocks = policy.temporal.blocks
    heads = np.shape(tblocks[0].qkv.w[...])[2]
    out += [("tattn", np.array([len(tblocks), heads, band]))]
    for i, blk in enumerate(tblocks):
        for name in TATTN_LINEAR:
            w = getattr(blk, name).w[...]
            out += [(f"tattn{i}.{name}.w", np.reshape(w, (np.shape(w)[0], -1)))]
        out += [(f"tattn{i}.ln1", blk.ln1[...]), (f"tattn{i}.ln2", blk.ln2[...])]
    out += [("tln", policy.temporal.tln[...])]
    out += _lin_pair("ab1", policy.ab1) + (_lin_pair("ab1_kv", policy.ab1_kv) if policy.ab1_kv is not None else [])
    for name, attr in CAST_LINEAR:
        out += _lin_pair(name, getattr(policy, attr))
    out += [("abemb", policy.abemb[...])]
    out += _lin_pair("abmax.o", policy.abmax_o) + _lin_pair("abmax.t", policy.abmax_t)
    out += [("mod.emb", policy.mod.emb[...])] + _lin_pair("mod.m1", policy.mod.m1)
    out += _lin_pair("hkv", policy.hkv) + [("hemb", policy.hemb[...])] + _lin_pair("ukv", policy.ukv)
    return [(n, np.asarray(a, np.float32)) for n, a in out]


def export(policy: Any, width: int, path: Path, extra: dict[str, np.ndarray] | None = None, *, band: int,
           mod_bag: int) -> None:
    """Write the text weight file from a fast10 MidLanePolicy (tensors(), then the extra tensors)."""
    lines = [f"bot_net {VERSION_TATTN} {width} {NF} {NG} {MAXU} {NTYPE} {NCELL}"]
    for name, a in tensors(policy, band, mod_bag) + [(n, np.asarray(v, np.float32)) for n, v in (extra or {}).items()]:
        lines.append(f"{name} {a.size} " + " ".join(f"{v:.9g}" for v in a.reshape(-1)))
    Path(path).write_text("\n".join(lines) + "\n")


def load(path: Path) -> tuple[Any, int, dict[str, np.ndarray]]:
    """Read a text weight file back into a fast10 MidLanePolicy (Flax NNX).

    Returns:
        (policy, width, the file's remaining tensors: the meta (fast10, mod_bag, type_logprior, layout, ...) and the
        tensors written as extras).
    """
    import jax
    import jax.numpy as jnp
    from dotabc.models.policy import MidLanePolicy, ModelArgs

    lines = Path(path).read_text().splitlines()
    head = lines[0].split()
    assert head[0] == "bot_net" and head[1] == str(VERSION_TATTN), head
    W = int(head[2])
    assert [int(v) for v in head[3:]] == [NF, NG, MAXU, NTYPE, NCELL], head
    flat: dict[str, np.ndarray] = {}
    for line in lines[1:]:
        f = line.split()
        if not f:
            continue
        flat[f[0]] = np.array([float(v) for v in f[2:]], np.float32)
        assert len(flat[f[0]]) == int(f[1]), f[:2]
    assert "fast10" in flat, f"{path}: not a fast10 model (the token-stack encoder is no longer supported)"

    hops, M = (int(v) for v in flat["fast10"])
    nl, heads, band = (int(v) for v in flat.pop("tattn"))
    assert "layout" not in flat or int(flat["layout"][3]) == band, (f"{path}: tattn band {band}", flat["layout"])
    nab = flat["abemb"].size // W
    nmod = flat["mod.emb"].size // W - 1
    n_items = flat["inv1.w"].size // W
    n_remb = flat["remb"].size // W

    args = ModelArgs(width=W, layers=hops, latents=M, tattn=nl, tattn_heads=heads, band=band, enc_type="fast10")
    policy = MidLanePolicy(args, jax.random.PRNGKey(0), items=n_items, abmod=(nab, nmod), rune_targets=n_remb)

    def _set_lin(mod: Any, name: str, i: int, o: int) -> None:
        mod.w[...] = jnp.asarray(flat.pop(f"{name}.w").reshape(i, o))
        mod.b[...] = jnp.asarray(flat.pop(f"{name}.b"))

    def _set(param: Any, name: str) -> None:
        param[...] = jnp.asarray(flat.pop(name).reshape(np.shape(param[...])))

    _set_lin(policy.tok1, "tok1", NF, W)
    _set_lin(policy.glob, "glob", NG, W)
    for i, hop in enumerate(policy.fast10.hops):
        p, lat = f"fast10.hop{i}", hop.lat_blk
        _set_lin(hop.w_pool, f"{p}.w_pool", W, M)
        for name in ("mix_ln", "mix_w", "ff_ln", "out_ln"):
            _set(getattr(lat, name), f"{p}.lat.{name}")
        _set_lin(lat.ff1, f"{p}.lat.ff1", W, 4 * W)
        _set_lin(lat.ff2, f"{p}.lat.ff2", 4 * W, W)
        for name in HOP_LINEAR:
            mod = getattr(hop, name)
            _set_lin(mod, f"{p}.{name}", *np.shape(mod.w[...]))
    _set_lin(policy.pool, "pool", (M + 2) * W, W)
    _set_lin(policy.type_head, "type", W, NTYPE)
    _set_lin(policy.cell_head, "cell", W, NCELL)
    _set_lin(policy.tgt_q, "q", W, W)
    _set_lin(policy.tgt_k, "k", W, W)
    _set_lin(policy.chg_head, "chg", W, 1)

    for i, blk in enumerate(policy.temporal.blocks):
        blk.qkv.w[...] = jnp.asarray(flat.pop(f"tattn{i}.qkv.w").reshape(W, 3, heads, W // heads))
        blk.o.w[...] = jnp.asarray(flat.pop(f"tattn{i}.o.w").reshape(W, W))
        blk.ff1.w[...] = jnp.asarray(flat.pop(f"tattn{i}.ff1.w").reshape(W, 2 * W))
        blk.ff2.w[...] = jnp.asarray(flat.pop(f"tattn{i}.ff2.w").reshape(2 * W, W))
        blk.ln1[...] = jnp.asarray(flat.pop(f"tattn{i}.ln1"))
        blk.ln2[...] = jnp.asarray(flat.pop(f"tattn{i}.ln2"))
    policy.temporal.tln[...] = jnp.asarray(flat.pop("tln"))

    _set_lin(policy.ab1, "ab1", flat["ab1.w"].size // W, W)
    if policy.ab1_kv is not None:
        _set_lin(policy.ab1_kv, "ab1_kv", flat["ab1_kv.w"].size // W, W)
    _set(policy.abemb, "abemb")
    _set_lin(policy.ccell, "ccell", W, NCELL)
    for name, attr in CAST_LINEAR[:-1]:
        _set_lin(getattr(policy, attr), name, W, W)
    _set_lin(policy.abmax_o, "abmax.o", W, W)
    _set_lin(policy.abmax_t, "abmax.t", W, W)
    _set(policy.mod.emb, "mod.emb")
    _set_lin(policy.mod.m1, "mod.m1", 3, W)
    _set_lin(policy.hkv, "hkv", flat["hkv.w"].size // W, W)
    _set(policy.hemb, "hemb")
    _set_lin(policy.ukv, "ukv", flat["ukv.w"].size // W, W)
    _set_lin(policy.inv1, "inv1", n_items, W)
    _set_lin(policy.inv2, "inv2", W, W)
    _set(policy.remb, "remb")
    return policy, W, flat


# --------------------------------------------------------------------------------------------------- bf16 binary

META = {"tattn", "trope", "trms", "type_logprior", "layout", "crop", "tower_t2", "fast10", "mod_bag"}


def to_bf16(a: np.ndarray) -> np.ndarray:
    """The bf16 bits of float32(a), rounded to nearest even (a NaN stays a quiet NaN).

    Args:
        a: values (any float array; converted to float64 first).

    Returns:
        uint16 little-endian, a's shape.
    """
    u = np.asarray(a, "<f8").astype("<f4").view("<u4").astype(np.uint64)
    nan = u & 2147483647 > 2139095040
    r = ((u + 32767 + (u >> 16 & 1) & 4294967295) >> 16).astype(np.uint16)
    return np.where(nan, (u >> 16 | 64).astype(np.uint16), r).astype("<u2")


def convert_bf16(src: str | Path, dest: str | Path) -> None:
    """Convert a text weight file to the binary form (written to dest + ".tmp", then renamed).

    Args:
        src: the text weight file.
        dest: the binary file to write.
    """
    tmp = Path(str(dest) + ".tmp")
    with open(src) as fin, open(tmp, "wb") as f:
        head = fin.readline().split()
        assert head[0] == "bot_net", head
        f.write((" ".join(["bot_neth"] + head[1:]) + "\n").encode())
        for line in fin:
            v = line.split()
            a = np.array(v[2:], "<f8")
            assert len(a) == int(v[1]), v[:2]
            if v[0] in META:
                f.write(f"{v[0]} {len(a)} d\n".encode())
                f.write(a.tobytes())
            else:
                f.write(f"{v[0]} {len(a)} h\n".encode())
                f.write(to_bf16(a).tobytes())
    tmp.replace(dest)


# -------------------------------------------------------------------------------------------- the item head file

def export_items(head: Path, out: Path) -> None:
    """Write the item head's weight file `*_items.txt` from its saved parameters (the item rows of the export's KV set,
    inputs.KV: call inputs.set_kv_sets first).

    Args:
        head: an .npz of the head's parameters ("phi1/w" .. "none/b").
        out: the output file.
    """
    t, sem, attr, usable = inputs.load_table(inputs.KV)
    names, A = t["names"], t["attrs"]
    d = np.load(head)
    st = inputs.static_matrix(sem, attr)
    E_, W = d["q2/w"].shape[0], d["q1/w"].shape[0] - inputs.NC
    assert d["phi1/w"].shape[0] == st.shape[1] + inputs.ND, (d["phi1/w"].shape, st.shape)
    cost = attr[:, A.index("mana")] * inputs.MANA_SCALE
    need = (attr[:, A.index("charges")] > 0) | (attr[:, A.index("per_charge")] > 0)
    row = lambda n, a: f"{n} {np.size(a)} " + " ".join(f"{float(v):.9g}" for v in np.ravel(a))
    L = [f"bot_net_items 1 {E_} {st.shape[1]} {W} {inputs.ND} {inputs.NC} {inputs.S_SLOTS}",
         f"names {len(names)} " + " ".join(names),
         f"effects {len(names)} " + " ".join(EFFECTS.get(n, "-") for n in names), row("usable", usable.astype(float)),
         row("mana_cost", cost), row("need_charge", need.astype(float)), row("static", st)]
    L += [row(k.replace("/", "."), d[k]) for k in sorted(d.files)]
    Path(out).write_text("\n".join(L) + "\n")


GAME_VERSION = 1  # model_game.json's format (the workshop's build_model.py checks it)


def game_values(kv: dict) -> dict:
    """The game values of a KV set an inference runtime needs to build the inputs as the replay builder does.

    Args:
        kv: a KV set (inputs.load_kv).

    Returns:
        {"towers": game.json's per tier {hp, dmg, spa, apt, proj, rng, armor} (the builder's tower rows), "tower_t2": the
        tier split (a tower above this base damage is tier 2+), "backdoor": game.json's {radius, activation_time},
        "clock": the periods (s) {wave, power, bounty} (dotabc.consts), "creeps": per lane creep kind (melee, ranged,
        siege) {apt ms, proj, armor x 10} (the builder's: the KV attack point, projectile speed 0 for a melee unit; the
        KV base armor, which the builder reads from the replay's base armor), "heroes": per KV hero key [apt ms, proj]
        (the builder's rule: the KV attack point, the KV projectile speed of a ranged hero, else 0)}.
    """
    g = kv["game"]
    units, heroes = kv["tables"]["units"], kv["tables"]["heroes"]

    def attack(t, row):
        c = t["columns"]
        r = t["rows"][row]
        return (int(round(1000 * r[c.index("attack_point")])), int(r[c.index("projectile_speed")]) if r[c.index("ranged")] else 0)
    creeps = {}
    for k in ("melee", "ranged", "siege"):
        apt, proj = attack(units, k)
        creeps[k] = {"apt": apt, "proj": proj, "armor": int(round(10 * units["rows"][k][units["columns"].index("armor")]))}
    return {"towers": g["towers"], "tower_t2": float(g["tower_t2_min_dmg"]), "backdoor": dict(g["backdoor"]),
            "clock": {"wave": WAVE_PERIOD, "power": POWER_PERIOD, "bounty": BOUNTY_PERIOD}, "creeps": creeps,
            "heroes": {h: list(attack(heroes, h)) for h in sorted(heroes["rows"])}}


def write_game(path: str | Path, kv: dict, name: str = "") -> None:
    """Write game_values(kv) as JSON (model_game.json) with the KV set's md5 and name."""
    Path(path).write_text(json.dumps({"version": GAME_VERSION, "kv_set": name, "kv_md5": inputs.kv_md5(kv), **game_values(kv)},
                                     sort_keys=True) + "\n")


def write_model(out: str | Path, policy: Any, width: int, yt_train: np.ndarray, layout: list, trope: float,
                mod_bag: int) -> None:
    """Write model.txt, model_inputs.txt, model_items.txt, model_game.json and model_items.npz beside out
    (mod_bag: tensors()'s)."""
    from dotabc.data.dataset import LOSS
    out = Path(out)
    prior = np.bincount(yt_train, minlength=NTYPE).astype(np.float64)
    prior = np.maximum(prior / prior.sum(), 0.1)
    extra = {
        "type_logprior": np.log(prior).astype(np.float32),
        "trope": np.array([trope], np.float32),
        "trms": np.ones(1, np.float32),
        "layout": np.array(layout, np.float32),
        "crop": np.array([LOSS], np.float32),
        "tower_t2": np.array([inputs.TOWER_T2], np.float32),
        "chg.w": np.asarray(policy.chg_head.w[...], np.float32),
        "chg.b": np.asarray(policy.chg_head.b[...], np.float32),
        "inv1.w": np.asarray(policy.inv1.w[...], np.float32),
        "inv1.b": np.asarray(policy.inv1.b[...], np.float32),
        "inv2.w": np.asarray(policy.inv2.w[...], np.float32),
        "inv2.b": np.asarray(policy.inv2.b[...], np.float32),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    hz = out.with_name(out.stem + "_items.npz")
    ih_names = ("phi1", "phi2", "q1", "q2", "none")
    np.savez(hz, **{
        f"{k}/{x}": np.asarray(getattr(getattr(policy.ih, k), x)[...], np.float32)
        for k in ih_names for x in ("w", "b")
    })
    export_items(hz, out.with_name(out.stem + "_items.txt"))
    export(policy, width, out, extra, band=int(layout[3]), mod_bag=mod_bag)
    inputs.export_names(out.with_name(out.stem + "_inputs.txt"), policy.mod is not None)
    write_game(out.with_name(out.stem + "_game.json"), inputs.KV, (inputs.KVS or [""])[-1])
    print0("saved", out, *(out.with_name(out.stem + s) for s in ("_items.txt", "_inputs.txt", "_game.json")))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "game":
        write_game(sys.argv[3], inputs.load_kv(sys.argv[2]), sys.argv[2])
    else:
        assert len(sys.argv) == 3, __doc__
        convert_bf16(sys.argv[1], sys.argv[2])
