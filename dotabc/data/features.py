"""Ability, modifier, static-KV and inventory inputs (load-time settings of the model's input side), and the item head.

* Ability rows (A [.., NA, FA]): our 6 slots then theirs; columns 0 present, 1 whose (1 theirs), 2-7 slot one-hot, then
  KA - 8 state columns and the behavior bits BEH_BITS (dotabc.streams.expand builds them). The static KV columns of the
  ability at its level are looked up on the device by the episode's KV set (kv_cols).
* Modifiers (MI / MR / MS [.., MAXU, KMOD]): per unit token up to KMOD modifier ids (vocab/modifiers.json, 1-based),
  their remaining time (s x 10, < 0 permanent) and stack count; the training subset and the modifier kinds come from a
  subset file (set_subset).
* KV sets (set_kv_sets): one static table per game build (tables/builds/<build>: the KV rows, the abilities'
  behaviour bits, the item attributes and the game values); each episode names its set in meta.json ep_meta and reads
  its own set's values.
* Inventory (the second half of this module): 9 item slots per step, their static rows and state, and the item-use
  head's loss (item_loss); ITEM_TABS (item_tables() of every KV set) is set by set_kv_sets.

Module state: the settings below are process-wide and set at load time, before the data and the model are built:

* set_subset sets KEEP (the kept modifier ids; None keeps all), KINDS (the modifier kind names) and KIND (id -> kind,
  1-based into KINDS; 0 none).
* set_kv sets KV (the last loaded KV set), ABKV, HKV, HERO_ID, UKV, AB_BEH and TOWER_T2 (its tables); set_kv_sets
  calls it per set and then sets KVS (the set names, in --kv-sets order), KV_MD5S and the stacked ABKV_S, HKV_S, UKV_S,
  AB_BEH_S and TOWER_T2_S. After set_kv_sets the single-set names hold the last set (the export's).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from dotabc.common import print0
from dotabc.consts import ABILITIES, BEH, BUILDS, G_HP, G_MANA, TABLES, VOCAB as VOCAB_DIR
from dotabc import vocab as vocab_

Array = Any  # a numpy or jax array

KMOD = 8
NSLOT = 6
NA = 2 * NSLOT
BEH_BITS = ("NO_TARGET", "UNIT_TARGET", "POINT", "AOE", "CHANNELLED", "TOGGLE", "AUTOCAST", "PASSIVE")
KA = 2 + NSLOT + 11 + len(BEH_BITS)
VOCAB = VOCAB_DIR / "modifiers.json"
KV_FILES = ("abilities.json", "units.json")  # the files whose "tables" are the KV rows
KEEP: set[int] | None = None                # set_subset: the kept modifier ids (None: all)
KV: dict | None = None                      # set_kv: the last loaded KV set (load_kv)
ABKV = np.zeros((1, 1, 0), np.float32)      # set_kv: [abilities + 1, levels + 1, columns]
HKV = np.zeros((1, 0), np.float32)          # set_kv: [heroes + 1, columns]
HERO_ID: dict[str, int] = {}                # set_kv: hero key -> id (1-based, sorted keys)
UKV = np.zeros((7, 0), np.float32)          # set_kv: [len(UNIT_KEYS) + 1, columns]
UNIT_KEYS = ("tower1", "tower2", "melee", "ranged", "siege", "flagbearer")
AB_BEH = np.zeros(1, np.int64)              # set_kv: [abilities + 1] an ability's BEH bits (cast_points.json; 0 none)
TOWER_T2 = 0.0                              # set_kv: a tower above this damage is tier 2+ (game.json tower_t2_min_dmg)


def _kv_table(t: dict) -> dict[str, np.ndarray]:
    """A KV table's rows {key: [columns] f32} normalised as min(value / scale, KV["clip"])."""
    sc = np.asarray(t["scale"], np.float32)
    return {k: np.minimum(np.asarray(v, np.float32) / sc, KV["clip"]) for k, v in t["rows"].items()}


def load_kv(build: str | int | Path) -> dict:
    """Load a build's static KV set.

    Args:
        build: a build of tables/builds (e.g. 6997), or a directory holding the same files.

    Returns:
        {"clip": the files' common clip, "tables": {abilities, heroes, units, items}, "cast": cast_points.json's
        abilities, "attr": items.json's {attrs, names, attr}, "game": game.json without its source}.

    Raises:
        ValueError: the files' clips differ.
    """
    d = BUILDS / str(build) if (BUILDS / str(build)).is_dir() else Path(build)
    kv = {"clip": None, "tables": {}}
    for f in KV_FILES:
        x = json.loads((d / f).read_text())
        if kv["clip"] not in (None, x["clip"]):
            raise ValueError(f"{d / f}: clip {x['clip']} is not {kv['clip']}")
        kv["clip"] = x["clip"]
        kv["tables"].update(x["tables"])
    it = json.loads((d / "items.json").read_text())
    kv["attr"] = {k: it[k] for k in ("attrs", "names", "attr")}
    kv["cast"] = json.loads((d / "cast_points.json").read_text())["abilities"]
    kv["game"] = {k: v for k, v in json.loads((d / "game.json").read_text()).items() if k != "source"}
    missing = [n for n in ABILITIES if n not in kv["cast"]]
    if missing:
        raise ValueError(f"{d}: vocabulary abilities without a cast_points.json entry: {missing[:5]}")
    return kv


def kv_md5(kv: dict) -> str:
    """md5 of the canonical JSON of a KV set (the parsed content: not the file bytes, paths or layout).

    Args:
        kv: a KV set (load_kv).

    Returns:
        The hex digest.
    """
    return hashlib.md5(json.dumps({k: kv[k] for k in ("tables", "cast", "attr", "game")}, sort_keys=True).encode()).hexdigest()


def set_kv(build: str | int | Path) -> None:
    """Load one static KV set (load_kv) into the module state KV, ABKV, HKV, HERO_ID, UKV, AB_BEH and TOWER_T2.

    ABKV [abilities + 1, levels + 1, columns] (a missing level takes the nearest lower one, else the lowest given;
    level 0 as level 1), HKV [heroes + 1, columns] with HERO_ID (sorted names, 1-based), UKV [unit types + 1, columns]
    (UNIT_KEYS order), AB_BEH [abilities + 1] (behaviour bits by ability id), TOWER_T2 (the tier-2 damage split).

    Args:
        build: a build of tables/builds or a directory of the same files.
    """
    global KV, ABKV, HKV, HERO_ID, UKV, AB_BEH, TOWER_T2
    KV = load_kv(build)
    ab, he, un = (_kv_table(KV["tables"][n]) for n in ("abilities", "heroes", "units"))
    lmax = max(int(k.rsplit(":", 1)[1]) for k in ab)
    na = len(KV["tables"]["abilities"]["columns"])
    ABKV = np.zeros((len(ABILITIES) + 1, lmax + 1, na), np.float32)
    for i, n in enumerate(ABILITIES):
        lv = [l for l in range(1, lmax + 1) if f"{n}:{l}" in ab]
        for l in range(lmax + 1):
            if lv:
                ABKV[i + 1, l] = ab[f"{n}:{max([x for x in lv if x <= max(l, 1)], default=lv[0])}"]
    keys = sorted(he)
    HERO_ID = {k: i + 1 for i, k in enumerate(keys)}
    HKV = np.zeros((len(keys) + 1, len(KV["tables"]["heroes"]["columns"])), np.float32)
    for k, i in HERO_ID.items():
        HKV[i] = he[k]
    UKV = np.zeros((len(UNIT_KEYS) + 1, len(KV["tables"]["units"]["columns"])), np.float32)
    for i, k in enumerate(UNIT_KEYS):
        UKV[i + 1] = un[k]
    AB_BEH = np.array([0] + [beh_bits(KV["cast"][n]["behavior"]) for n in ABILITIES], np.int64)
    TOWER_T2 = float(KV["game"]["tower_t2_min_dmg"])


def beh_bits(behavior: str) -> int:
    """The BEH bits named in a cast_points.json behavior string (DOTA_ABILITY_BEHAVIOR_* flags)."""
    return sum(v for k, v in BEH.items() if f"DOTA_ABILITY_BEHAVIOR_{k}" in behavior)


KVS: list[str] | None = None       # set_kv_sets: the set names (--kv-sets order; the last one is the export's)
KV_MD5S: dict[str, str] = {}       # set_kv_sets: set name -> kv_md5
ABKV_S = HKV_S = UKV_S = None      # set_kv_sets: ABKV / HKV / UKV of every set stacked [sets, ..]
AB_BEH_S = TOWER_T2_S = None       # set_kv_sets: AB_BEH [sets, abilities + 1], TOWER_T2 [sets]


def set_kv_sets(spec: str | list[tuple[str, str]]) -> None:
    """Load the KV sets into the module state (KVS, KV_MD5S, ABKV_S, HKV_S, UKV_S, AB_BEH_S, TOWER_T2_S, the item
    tables ITEM_TABS; set_kv's names: the last set).

    Args:
        spec: "NAME=BUILD,.." (or (name, build) pairs); BUILD is a build of tables/builds (e.g. 6997) or a directory of
            the same files. The last set is the export's.

    Raises:
        ValueError: the sets' heroes or ability table shapes differ.
    """
    global KVS, KV_MD5S, ABKV_S, HKV_S, UKV_S, AB_BEH_S, TOWER_T2_S, ITEM_TABS
    pairs = [tuple(x.split("=", 1)) for x in spec.split(",")] if isinstance(spec, str) else list(spec)
    assert pairs and len({n for n, _ in pairs}) == len(pairs) and all(len(x) == 2 for x in pairs), \
        f"--kv-sets {spec!r}: NAME=BUILD,.."
    ab, he, un, bb, t2, it, ids, md5 = [], [], [], [], [], [], None, {}
    for n, path in pairs:
        set_kv(path)
        if ids is not None and HERO_ID != ids:
            raise ValueError(f"--kv-sets: {path}'s heroes are not the first set's")
        ids = dict(HERO_ID)
        ab.append(ABKV); he.append(HKV); un.append(UKV); bb.append(AB_BEH); t2.append(TOWER_T2); it.append(item_tables(KV))
        md5[n] = kv_md5(KV)
    if len({x.shape for x in ab}) != 1:
        raise ValueError(f"--kv-sets: ability tables of shapes {[x.shape for x in ab]}")
    KVS, KV_MD5S = [n for n, _ in pairs], md5
    ABKV_S, HKV_S, UKV_S = np.stack(ab), np.stack(he), np.stack(un)
    AB_BEH_S, TOWER_T2_S = np.stack(bb), np.array(t2, np.float32)
    ITEM_TABS = tuple(np.stack(x) for x in zip(*it))
    print0(f"kv sets {KVS} (the export's: {KVS[-1]}): md5 {md5}")


def kv_set_index(names: list[str]) -> np.ndarray:
    """The KV set indices (positions in KVS) of episodes' set names.

    Args:
        names: [n] set names.

    Returns:
        [n] int32 indices into KVS.

    Raises:
        ValueError: a name is not one of KVS.
    """
    bad = sorted({str(x) for x in names} - set(KVS or ()))
    if bad:
        raise ValueError(f"KV sets {bad} not given (--kv-sets {KVS})")
    return np.array([KVS.index(str(x)) for x in names], np.int32)


def ka() -> int:
    """The ability encoder's input width: the row's KA columns plus the KV columns."""
    return KA + ABKV.shape[2]


def kv_cols(A: Array, AI: Array, xp: Any, ks: Array) -> Array:
    """The KV columns of ability rows at the row's level (theirs: level 1).

    Args:
        A: [.., KA] ability rows.
        AI: [..] ability ids.
        xp: numpy or jax.numpy.
        ks: [..] int the rows' KV set indices (broadcast against AI).

    Returns:
        [.., ka() - KA] f16 ABKV_S[ks, AI, level].
    """
    o_ = 2 + NSLOT
    lv = xp.where(A[..., 1] > 0.5, 1, xp.rint(A[..., o_].astype(xp.float32) * 4).astype(xp.int32))
    lv = xp.clip(lv, 0, ABKV.shape[1] - 1)
    ai = xp.clip(xp.abs(AI), 0, ABKV.shape[0] - 1)
    return xp.asarray(ABKV_S.astype(np.float16))[ks, ai, lv]


def unit_type(X: Array, xp: Any, ks: Array) -> Array:
    """A unit token's UKV row: 1 tier-1 tower, 2 tier-2+, 3 melee, 4 ranged, 5 siege creep, 0 other.

    Args:
        X: [.., NF] unit tokens.
        xp: numpy or jax.numpy.
        ks: [..] int the tokens' KV set indices (the tier split is the set's TOWER_T2).

    Returns:
        [..] int32 the UKV row index.
    """
    tw = X[..., 14] > 0.5
    return xp.where(tw, xp.where(X[..., 26].astype(xp.float32) * 100 > xp.asarray(TOWER_T2_S)[ks], 2, 1),
                    xp.where(X[..., 2] > 0.5, 3,
                             xp.where(X[..., 3] > 0.5, 4, xp.where(X[..., 4] > 0.5, 5, 0)))).astype(xp.int32)


def vocab() -> list[str]:
    """The modifier vocabulary's names (vocab/modifiers.json; id = index + 1)."""
    return json.loads(VOCAB.read_text())["names"]


KINDS: list[str] = []            # set_subset: the modifier kind names (e.g. timed, permanent, aura)
KIND = np.zeros(1, np.int32)     # set_subset: [vocab + 1] a modifier id's kind (1-based into KINDS; 0 none)
AURA_FIXED = (0.0, 0.0)  # an aura's (remaining, permanent) features: fixed (its remaining time carries no information)
DROP_MODS = {"modifier_tower_aura_bonus", "modifier_path_movespeed", "modifier_invulnerable"}


def set_subset(path: str | Path) -> None:
    """Load the training modifier subset into the module state KEEP, KINDS and KIND.

    KEEP: the subset's ids of vocab/modifiers.json without DROP_MODS; KIND: each id's kind (1-based into KINDS).

    Args:
        path: a subset JSON file {"ids", "names", optional "mod_kinds" and "mod_kind" {name: kind}}.
    """
    global KEEP, KINDS, KIND
    d = json.loads(Path(path).read_text())
    full = vocab()
    assert all(full[i - 1] == n for i, n in zip(d["ids"], d["names"])), "the subset's ids are not the vocab's"
    KEEP = set(int(i) for i in d["ids"] if full[int(i) - 1] not in DROP_MODS)
    print0(f"mod vocab subset {Path(path).name}: {len(KEEP)} of {len(d['ids'])} kept "
           f"(dropped {sorted(set(d['names']) & DROP_MODS)})")
    KINDS = list(d.get("mod_kinds", []))
    KIND = np.zeros(len(full) + 1, np.int32)
    if KINDS:
        mk = d["mod_kind"]
        missing = [n for n in d["names"] if n not in mk]
        assert not missing, f"names without a kind: {missing[:5]}"
        for i, n in zip(d["ids"], d["names"]):
            KIND[i] = KINDS.index(mk[n]) + 1


def mod_features(MR: Array, MS: Array, xp: Any, KI: Array | None = None) -> Array:
    """A modifier's features (docs/spec.md 9.3).

    Args:
        MR: [..] remaining time in 0.1 s (< 0 permanent).
        MS: [..] stack count.
        xp: numpy or jax.numpy.
        KI: [..] the modifiers' kinds (KIND); None: no aura handling.

    Returns:
        [.., 3] f32: remaining s / 10 (MR / 100, at most 6; 0 permanent), permanent flag, log1p(stacks) / 4; auras get
        AURA_FIXED for the first two.
    """
    r = MR.astype(xp.float32)
    rem, perm = xp.where(r >= 0, xp.minimum(r, 600.0) / 100.0, 0.0), (r < 0).astype(xp.float32)
    if KI is not None and "aura" in KINDS:
        a = KI == KINDS.index("aura") + 1
        rem, perm = xp.where(a, AURA_FIXED[0], rem), xp.where(a, AURA_FIXED[1], perm)
    return xp.stack([rem, perm, xp.log1p(xp.maximum(MS.astype(xp.float32), 0.0)) / 4.0], -1)


def export_names(path: str | Path, mods: bool = True) -> None:
    """Write the weight file's companion `*_inputs.txt`.

    It holds the vocab hash, the modifier kinds, the abilities (id, name, behavior bits), the KV rows (the last set)
    and the kept modifiers (id, name, kind).

    Args:
        path: the output file.
        mods: also write the kept modifiers.
    """
    lines = ["inputs 1", f"vocab {vocab_.vocab_hash()}"] + (["kinds " + " ".join(KINDS)] if KINDS else [])
    for i, n in enumerate(ABILITIES):
        b = int(AB_BEH[i + 1])
        lines.append(f"ab {i + 1} {n} {sum(1 << j for j, k in enumerate(BEH_BITS) if b & BEH[k])}")
    if KV is not None:
        fmt = lambda r: " ".join(f"{v:.6g}" for v in r)
        for i in range(1, ABKV.shape[0]):
            lines += [f"abkv {i} {l} {fmt(ABKV[i, l])}" for l in range(ABKV.shape[1])]
        lines += [f"hero {i} {k} {fmt(HKV[i])}" for k, i in HERO_ID.items()]
        lines += [f"unit {i + 1} {k} {fmt(UKV[i + 1])}" for i, k in enumerate(UNIT_KEYS)]
    if mods:
        lines += [f"mod {i + 1} {n}" + (f" {KIND[i + 1]}" if KINDS else "") for i, n in enumerate(vocab())
                  if KEEP is None or i + 1 in KEEP]
    Path(path).write_text("\n".join(lines) + "\n")


def can_issue(A: Array, AM: Array) -> Array:
    """Whether each of our slots can be cast now, from the step's ability rows alone.

    The rule: present, learnt (lvl > 0), castable (the row's ok), not hidden, not PASSIVE. The slot pointer's support,
    the cast labels scored and whether CAST is offered at all use this one rule.

    Args:
        A: [.., NA, KA] ability rows.
        AM: [.., NA] bool rows present (numpy or jax arrays: the rule is plain array operators).

    Returns:
        [.., NSLOT] bool.
    """
    o_ = 2 + NSLOT
    a = A[..., :NSLOT, :]
    return (AM[..., :NSLOT] & (a[..., o_ + 1] > 0.5) & (a[..., o_ + 6] > 0.5) & (a[..., o_ + 8] < 0.5)
            & (a[..., o_ + 11 + BEH_BITS.index("PASSIVE")] < 0.5))


def their_seen(X: Array) -> Array:
    """The unit row their hero's abilities attach to: their hero's row (kind X[1]) seen this step (X[12]).

    Args:
        X: [.., U, NF] unit tokens.

    Returns:
        [.., U] bool.
    """
    return (X[..., 1] > 0.5) & (X[..., 12] > 0.5)


# ------------------------------------------------------------------------------------------------------- inventory
#
# The inventory inputs and the item-use head.
#
# Per step, 9 item slots (0-5 inventory, 6-8 backpack): the slot's item id (vocab/items.json order) and its state
# D [.., ND] (charges / 5 (at most 20), cooldown left / 30 s, usable now, its effect modifier active, in the backpack).
# The static row of an item (its text-embedding PCA `sem`, item_embed.json, and attributes `attr`, the episode's KV
# set's items.json) is looked up by id. A slot is usable when its item is an active item not in EXCLUDE,
# off cooldown, affordable, with charges if it needs them, and in the main inventory. The head scores the usable slots
# and a "none" option from the core state plus (hp, mana, mana fraction).
#
# items.parquet (spans of steps): kind 0 an inventory slot `a` holds `item` with `charges` and `cd10` (cooldown at s0,
# 0.1 s); kind 1 the effect modifier of item `a` is on our hero; kind 2 our max mana (in `charges`).
# item_labels.parquet: (ep, step, slot, item) our hero used this item at this step.


S_SLOTS, MAIN = 9, 6
ND = 5
NC = 3
MANA_SCALE = 200          # attr "mana" = mana cost / MANA_SCALE
EMBED = TABLES / "item_embed.json"
EXCLUDE = {"item_tpscroll", "item_ward_observer", "item_ward_sentry", "item_ward_dispenser", "item_power_treads",
           "item_madstone_bundle", "item_branches", "item_smoke_of_deceit", "item_dust", "item_travel_boots",
           "item_travel_boots_2", "item_bfury", "item_quelling_blade", "item_blink"}


def load_table(kv: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """The items' static rows of a KV set, in vocab/items.json order.

    Args:
        kv: a KV set (load_kv); its "attr" gives the attributes.

    Returns:
        (table {names, attrs, attr}, sem [items, 16] f32, attr [items, 26] f32, usable [items] bool).

    Raises:
        ValueError: item_embed.json's or items.json's names are not vocab/items.json's.
    """
    names = json.loads((VOCAB_DIR / "items.json").read_text())["names"]
    e = json.loads(EMBED.read_text())
    t = kv["attr"]
    if e["names"] != names or t["names"] != names:
        raise ValueError("item_embed.json / items.json rows are not vocab/items.json's names")
    sem, attr = np.array(e["sem"], np.float32), np.array(t["attr"], np.float32)
    usable = (np.array([n not in EXCLUDE and n != "?" for n in t["names"]], bool)
              & (attr[:, t["attrs"].index("active")] > 0))
    return t, sem, attr, usable


def static_matrix(sem: np.ndarray, attr: np.ndarray) -> np.ndarray:
    """An item's static row: [items, 16 + 26] sem then attr."""
    return np.concatenate([sem, attr], -1)


class _EpRows:
    """Per-episode rows (tuples of ints) kept as one CSR int array instead of a dict of lists of tuples.

    Mapping-like where Items reads it: get(e, default) -> the episode's rows as a list of tuples (built per call),
    len() -> the episodes with rows, values() -> the per-episode row lists.
    """

    def __init__(self, parts: list[tuple[np.ndarray, np.ndarray]], n_ep: int) -> None:
        ep = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
        rows = np.concatenate([p[1] for p in parts]) if parts else np.zeros((0, 0), np.int64)
        o = np.argsort(ep, kind="stable")
        self.rows = rows[o]
        self.start = np.searchsorted(ep[o], np.arange(n_ep + 1))
        lo = min(int(self.rows.min()), 0) if self.rows.size else 0
        hi = int(self.rows.max()) if self.rows.size else 0
        if np.iinfo(np.int32).min <= lo and hi <= np.iinfo(np.int32).max:
            self.rows = self.rows.astype(np.int32)

    def get(self, e: int, default: Any = ()) -> Any:
        if not 0 <= e < len(self.start) - 1:
            return default
        a, b = self.start[e], self.start[e + 1]
        return [tuple(r) for r in self.rows[a:b].tolist()] if b > a else default

    def __len__(self) -> int:
        return int((np.diff(self.start) > 0).sum())

    def values(self) -> Iterator[list]:
        return (self.get(e) for e in range(len(self.start) - 1) if self.start[e + 1] > self.start[e])


class Items:
    """items.parquet / item_labels.parquet of conversion directories (episodes numbered across them in order).

    Args:
        dirs: the conversion directories (each with items.parquet, item_labels.parquet and episodes.json).

    Attributes:
        spans: episode -> [(slot, s0, s1, item, charges, cd10)] inventory spans (kind 0).
        eff: episode -> [(item, s0, s1, ...)] effect-modifier spans (kind 1).
        mm: episode -> [(_, s0, s1, _, max mana, _)] max-mana spans (kind 2).
        lab: episode -> [(step, slot, item)] item uses.
    """

    def __init__(self, dirs: Sequence[Any]) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from dotabc.data.store import open_store

        def _read_one(d: Any):
            s = open_store(d)
            it = s.read_parquet("items.parquet").to_pydict()
            lb = s.read_parquet("item_labels.parquet").to_pydict()
            n_ep = len(s.read_json("episodes.json"))
            return it, lb, n_ep

        if len(dirs) > 1:
            with ThreadPoolExecutor(max_workers=min(12, len(dirs))) as ex:
                loaded = list(ex.map(_read_one, dirs))
        else:
            loaded = [_read_one(dirs[0])]

        I_cols = ("a", "s0", "s1", "item", "charges", "cd10")
        parts: dict[int, list] = {0: [], 1: [], 2: []}
        lparts: list = []
        off = 0
        for I, L, n_ep in loaded:
            ep = np.asarray(I["ep"], np.int64) + off
            kind = np.asarray(I["kind"], np.int64)
            cols = np.stack([np.asarray(I[c], np.int64) for c in I_cols], 1) if len(ep) else np.zeros((0, 6), np.int64)
            for k in parts:
                m = kind == k
                parts[k].append((ep[m], cols[m]))
            lep = np.asarray(L["ep"], np.int64) + off
            lcols = (np.stack([np.asarray(L[c], np.int64) for c in ("step", "slot", "item")], 1) if len(lep)
                     else np.zeros((0, 3), np.int64))
            lparts.append((lep, lcols))
            off += n_ep
        self.spans, self.eff, self.mm = (_EpRows(parts[k], off) for k in (0, 1, 2))
        self.lab = _EpRows(lparts, off)

    def static_crop(self, e: int, cs: int, L: int, Tg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """One crop [cs, cs + L) of episode e, matching stream.crop(static_one(e, Tg)) exactly."""
        I = np.zeros((L, S_SLOTS), np.int16)
        D = np.zeros((L, S_SLOTS, ND), np.float16)
        YL = np.full(L, -1, np.int8)
        mm = np.zeros(L, np.float16)
        ce = min(cs + L, Tg)
        valid_len = max(0, ce - cs)
        if valid_len == 0:
            return I, D, YL, mm
        for _, s0, s1, _, c, _ in self.mm.get(e, ()):
            a0, a1 = max(s0, cs), min(s1, ce)
            if a0 < a1:
                mm[a0 - cs:a1 - cs] = c
        cds = np.zeros((valid_len, S_SLOTS), np.float32)
        for a, s0, s1, it, c, cd in self.spans.get(e, ()):
            a0, a1 = max(s0, cs), min(s1, ce)
            if a0 < a1:
                l0, l1 = a0 - cs, a1 - cs
                I[l0:l1, a] = it
                D[l0:l1, a, 0] = min(c, 20) / 5
                cds[l0:l1, a] = np.maximum(0.0, cd / 10 - (np.arange(a0 - s0, a1 - s0) * 0.1))
        D[:valid_len, :, 1] = cds / 30
        D[:valid_len, MAIN:, 4] = 1
        for it, s0, s1, *_ in self.eff.get(e, ()):
            a0, a1 = max(s0, cs), min(s1, ce)
            if a0 < a1:
                l0, l1 = a0 - cs, a1 - cs
                D[l0:l1, :, 3] = np.where(I[l0:l1] == it, 1.0, D[l0:l1, :, 3])
        for s, sl, it in self.lab.get(e, ()):
            if cs <= s < ce and I[s - cs, sl] == it:
                YL[s - cs] = sl
        return I, D, YL, mm

    def static_one(self, e: int, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """One episode's item arrays.

        Args:
            e: the episode.
            T: steps.

        Returns:
            (I [T, S_SLOTS] int16 ids, D [T, S_SLOTS, ND] f16 state (column 2, usable, is filled on the device),
            YL [T] int8 the used slot (-1 none), max mana [T] f16).
        """
        I = np.zeros((T, S_SLOTS), np.int16)
        D = np.zeros((T, S_SLOTS, ND), np.float16)
        YL = np.full(T, -1, np.int8)
        mm = np.zeros(T, np.float16)
        for _, s0, s1, _, c, _ in self.mm.get(e, ()):
            mm[s0:s1] = c
        cds = np.zeros((T, S_SLOTS), np.float32)
        for a, s0, s1, it, c, cd in self.spans.get(e, ()):
            I[s0:s1, a] = it
            D[s0:s1, a, 0] = min(c, 20) / 5
            cds[s0:s1, a] = np.maximum(0.0, cd / 10 - np.arange(s1 - s0) * 0.1)
        D[..., 1] = cds / 30
        D[:, MAIN:, 4] = 1
        for it, s0, s1, *_ in self.eff.get(e, ()):
            D[s0:s1, :, 3] = np.where(I[s0:s1] == it, 1.0, D[s0:s1, :, 3])
        for s, sl, it in self.lab.get(e, ()):
            if s < T and I[s, sl] == it:
                YL[s] = sl
        return I, D, YL, mm


ITEM_TABS = None  # set_kv_sets: item_tables() of every KV set stacked [sets, ..], read by item_feats / item_loss


def item_tables(kv: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A KV set's item tables.

    Args:
        kv: a KV set (load_kv).

    Returns:
        (static rows [items, F] f32, usable [items] bool, mana cost [items] f32, needs charges [items] bool).
    """
    t, sem, attr, usable = load_table(kv)
    A = t["attrs"]
    cost = attr[:, A.index("mana")] * MANA_SCALE
    need = (attr[:, A.index("charges")] > 0) | (attr[:, A.index("per_charge")] > 0)
    return static_matrix(sem, attr).astype(np.float32), usable, cost.astype(np.float32), need


def build_items(dirs: list[str | Path], n: int, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The n games' item arrays.

    Args:
        dirs: the conversion directories (Items).
        n: the number of games.
        T: steps per game (the longest game).

    Returns:
        (I [n, T, S_SLOTS] int16, D [n, T, S_SLOTS, ND] f16, YL [n, T] int8, MM [n, T] f16), as Items.static_one.
    """
    items = Items(dirs)
    I = np.zeros((n, T, S_SLOTS), np.int16)
    D = np.zeros((n, T, S_SLOTS, ND), np.float16)
    YL = np.full((n, T), -1, np.int8)
    MM = np.zeros((n, T), np.float16)
    for e in range(n):
        I[e], D[e], YL[e], MM[e] = items.static_one(e, T)
    return I, D, YL, MM


class LazyItems:
    """On-the-fly per-batch item crop expander (avoids ~100 GB dense item arrays on large datasets)."""

    def __init__(self, dirs: list[str | Path], C: np.ndarray, L: int, Tg: int) -> None:
        self.items = Items(dirs)
        self.C = np.asarray(C, np.int64)
        self.L = int(L)
        self.Tg = int(Tg)

    def __len__(self) -> int:
        return 4

    def _batch_cpp(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """batch() through the C++ items_crops_f (GIL released, ~30x the Python loop); None if unavailable."""
        from dotabc.data import expand_cpu
        lib = expand_cpu.get_lib()
        if lib is None or os.environ.get("DOTABC_ITEMS_PY") == "1":
            return None
        if not hasattr(self, "_cargs"):
            self._cargs = _items_cpp_args(self.items)
        if self._cargs is None:
            return None
        ptrs, _, n_ep = self._cargs
        n, L = len(idx), self.L
        gi = np.ascontiguousarray(self.C[idx, 0], np.int64)
        cs = np.ascontiguousarray(self.C[idx, 1], np.int64)
        I = np.empty((n, L, S_SLOTS), np.int16)
        D = np.empty((n, L, S_SLOTS, ND), np.float16)
        YL = np.empty((n, L), np.int8)
        MM = np.empty((n, L), np.float16)
        lib.items_crops_f(*ptrs, n_ep, gi.ctypes.data, cs.ctypes.data, n, L, self.Tg, S_SLOTS, ND, MAIN,
                          I.ctypes.data, D.ctypes.data, YL.ctypes.data, MM.ctypes.data)
        return I, D, YL, MM

    def batch(self, ids: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = np.asarray(ids, np.int64)
        n = len(idx)
        out = self._batch_cpp(idx)
        if out is not None:
            return out
        I = np.zeros((n, self.L, S_SLOTS), np.int16)
        D = np.zeros((n, self.L, S_SLOTS, ND), np.float16)
        YL = np.full((n, self.L), -1, np.int8)
        MM = np.zeros((n, self.L), np.float16)
        C, L, Tg, items = self.C, self.L, self.Tg, self.items
        for k, ci in enumerate(idx.tolist()):
            gi, cs = int(C[ci, 0]), int(C[ci, 1])
            I[k], D[k], YL[k], MM[k] = items.static_crop(gi, cs, L, Tg)
        return I, D, YL, MM


def _items_cpp_args(items: "Items") -> list | None:
    """The CSR rows / starts of Items as C pointers for items_crops_f (None: not all int32, use Python)."""
    out, keep = [], []
    for er, w in ((items.spans, 6), (items.eff, 6), (items.mm, 6), (items.lab, 3)):
        rows = er.rows if er.rows.size else np.zeros((1, w), np.int32)
        if rows.dtype != np.int32 or rows.shape[1] != w:
            return None
        rows = np.ascontiguousarray(rows)
        st = np.ascontiguousarray(er.start, np.int64)
        keep += [rows, st]
        out += [rows.ctypes.data, st.ctypes.data]
    return [out, keep, len(items.spans.start) - 1]


def item_feats(G: Array, II: Array, ID: Array, ks: Array) -> tuple[Array, Array, Array]:
    """The slots' features with the usable column filled in (reads ITEM_TABS).

    Args:
        G: [.., NG] globals (our mana at G_MANA, / 1000).
        II: [.., S_SLOTS] item ids.
        ID: [.., S_SLOTS, ND] slot state.
        ks: [..] int the steps' KV set indices (the item rows are the set's).

    Returns:
        (features [.., S_SLOTS, F + ND] f32 (static row + state), occupied [.., S_SLOTS] bool, usable [.., S_SLOTS]
        bool).
    """
    import jax.numpy as jnp
    st, us, cost, need = (jnp.asarray(v) for v in ITEM_TABS)
    I = II.astype(jnp.int32)
    k = jnp.broadcast_to(jnp.asarray(ks, jnp.int32)[..., None], I.shape)
    D = ID.astype(jnp.float32)
    mana = G[..., G_MANA].astype(jnp.float32) * 1000
    U = (us[k, I] & (D[..., 1] * 30 <= 0.11) & (mana[..., None] >= cost[k, I] - 0.5) & (~need[k, I] | (D[..., 0] > 0))
         & (jnp.arange(I.shape[-1]) < MAIN))
    D = D.at[..., 2].set(U.astype(jnp.float32))
    return jnp.concatenate([st[k, I], D], -1), I != 0, U


def item_loss(ih: Any, core: Array, G: Array, M: Array, II: Array, ID: Array, IY: Array,
              IM: Array, ks: Array, *, pre_item: tuple[Array, Array, Array] | None = None) -> tuple[Array, Array, Array, Array]:
    """The item-use head's cross-entropy (over the usable slots and "none").

    Args:
        ih: ItemHead (nnx.Module with phi1, phi2, q1, q2, none).
        core: [.., W] the core state.
        G: [.., NG] globals.
        M: [.., MAXU] unit presence (slot 0: our hero).
        II: [.., S_SLOTS] item ids.
        ID: [.., S_SLOTS, ND] slot state.
        IY: [..] the used slot (-1 none).
        IM: [..] max mana.
        ks: [..] int the steps' KV set indices (item_feats).
        pre_item: optional precomputed `(F, occ, U)` from `item_feats(...)` to avoid duplicate gather.

    Returns:
        (the sum of the cross-entropy over the steps with a usable slot, their count, the sum over the steps with a
        use, their count).
    """
    import jax, jax.numpy as jnp
    F, _, U = item_feats(G, II, ID, ks) if pre_item is None else pre_item
    g = G.astype(jnp.float32)
    ctx = jnp.stack([g[..., G_HP], g[..., G_MANA], g[..., G_MANA] * 1000 / jnp.maximum(IM.astype(jnp.float32), 1)], -1)
    phi = ih.phi2(jax.nn.relu(ih.phi1(F)))
    h = jax.nn.relu(ih.q1(jnp.concatenate([core.astype(jnp.float32), ctx], -1)))
    q = ih.q2(h)
    k = jnp.where(U, (q[..., None, :] * phi).sum(-1) / math.sqrt(phi.shape[-1]), -1e9)
    lg = jax.nn.log_softmax(jnp.concatenate([k, ih.none(h)], -1), -1)
    iy = IY.astype(jnp.int32)
    y = jnp.where((iy >= 0) & jnp.take_along_axis(U, jnp.maximum(iy, 0)[..., None], -1)[..., 0], iy, S_SLOTS)
    ch = (M[..., 0] & U.any(-1)).astype(jnp.float32)
    ce = -jnp.take_along_axis(lg, y[..., None], -1)[..., 0]
    use = ch * (y < S_SLOTS)
    return (ce * ch).sum(), ch.sum(), (ce * use).sum(), use.sum()
