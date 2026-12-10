"""Explicit static lookup tables and pure array feature helpers for MidLanePolicy.

Replaces module-level global state (`dotabc.data.features.KV / HKV_S / KEEP / KIND / KINDS`)
with an immutable `FeatureTables` object that can be passed explicitly to `MidLanePolicy`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from dotapolicy.consts import AURA_FIXED, KA, NC, NSLOT, PASSIVE_BIT_INDEX

Array = Any


@dataclass(frozen=True)
class FeatureTables:
    """Immutable static tables & modifier metadata required by `MidLanePolicy`.

    All arrays are optional so lightweight/synthetic models (no KV tables, no modifier subset)
    work out of the box without touching any global state.
    """

    abkv_s: np.ndarray | None = None      # [S, n_ab+1, n_lv+1, k_abkv] float16/float32
    hkv_s: np.ndarray | None = None       # [S, n_heroes+1, k_hkv] float32
    ukv_s: np.ndarray | None = None       # [S, n_units+1, k_ukv] float32
    tower_t2_s: np.ndarray | None = None  # [S] float32
    keep: tuple[int, ...] | None = None   # sorted kept modifier ids (1-based); None = keep all
    kinds: tuple[str, ...] = ()           # modifier kind names (e.g. ("timed", "permanent", "aura"))
    kind: np.ndarray | None = None        # [n_mod+1] int32 (1-based into kinds; 0 = none)
    ka_dyn: int = KA                      # dynamic ability feature width (default 27)
    item_ctx_dim: int = NC                # item head context dim (default 3)

    @property
    def has_kv(self) -> bool:
        return self.hkv_s is not None and self.ukv_s is not None and self.hkv_s.shape[-1] > 0

    @property
    def k_abkv(self) -> int:
        return int(self.abkv_s.shape[-1]) if self.abkv_s is not None else 0

    @property
    def ka_total(self) -> int:
        return self.ka_dyn + self.k_abkv

    @property
    def n_heroes_rows(self) -> int:
        return int(self.hkv_s.shape[1]) if self.hkv_s is not None else 0

    @property
    def k_hkv(self) -> int:
        return int(self.hkv_s.shape[-1]) if self.hkv_s is not None else 0

    @property
    def k_ukv(self) -> int:
        return int(self.ukv_s.shape[-1]) if self.ukv_s is not None else 0

    @property
    def aura_kind_id(self) -> int | None:
        return self.kinds.index("aura") + 1 if "aura" in self.kinds else None

    @property
    def keep_array(self) -> np.ndarray | None:
        if self.keep is None:
            return None
        return np.array([0] + list(self.keep), np.int32)

    def sub_array(self, n_emb_rows: int) -> np.ndarray | None:
        keep_ = self.keep_array
        if keep_ is None:
            return None
        sub = np.zeros(n_emb_rows, np.int32)
        sub[keep_] = np.arange(len(keep_), dtype=np.int32)
        return sub

    def kv_cols(self, A: Array, AI: Array, xp: Any, ks: Array) -> Array:
        """Look up static ability KV columns `[.., k_abkv]` at each ability's level."""
        if self.abkv_s is None:
            raise ValueError("FeatureTables.abkv_s is None")
        o_ = 2 + NSLOT
        lv = xp.where(A[..., 1] > 0.5, 1, xp.rint(A[..., o_].astype(xp.float32) * 4).astype(xp.int32))
        lv = xp.clip(lv, 0, self.abkv_s.shape[2] - 1)
        ai = xp.clip(xp.abs(AI), 0, self.abkv_s.shape[1] - 1)
        return xp.asarray(self.abkv_s.astype(np.float16))[ks, ai, lv]

    def unit_type(self, X: Array, xp: Any, ks: Array) -> Array:
        """Map unit tokens `[.., NF]` to UKV row index (1=T1 tower, 2=T2+, 3=melee, 4=ranged, 5=siege, 0=other)."""
        if self.tower_t2_s is None:
            raise ValueError("FeatureTables.tower_t2_s is None")
        tw = X[..., 14] > 0.5
        return xp.where(
            tw,
            xp.where(X[..., 26].astype(xp.float32) * 100 > xp.asarray(self.tower_t2_s)[ks], 2, 1),
            xp.where(
                X[..., 2] > 0.5,
                3,
                xp.where(X[..., 3] > 0.5, 4, xp.where(X[..., 4] > 0.5, 5, 0)),
            ),
        ).astype(xp.int32)

    def mod_features(self, MR: Array, MS: Array, xp: Any, KI: Array | None = None) -> Array:
        """Compute `[.., 3]` modifier features: (remaining/10 capped at 6, permanent flag, log1p(stacks)/4)."""
        r = MR.astype(xp.float32)
        rem = xp.where(r >= 0, xp.minimum(r, 600.0) / 100.0, 0.0)
        perm = (r < 0).astype(xp.float32)
        aura_id = self.aura_kind_id
        if KI is not None and aura_id is not None:
            a = KI == aura_id
            rem = xp.where(a, AURA_FIXED[0], rem)
            perm = xp.where(a, AURA_FIXED[1], perm)
        return xp.stack([rem, perm, xp.log1p(xp.maximum(MS.astype(xp.float32), 0.0)) / 4.0], -1)


def can_issue(A: Array, AM: Array) -> Array:
    """Whether each of our NSLOT ability slots can be cast now: `[.., NSLOT]` bool."""
    o_ = 2 + NSLOT
    a = A[..., :NSLOT, :]
    return (
        AM[..., :NSLOT]
        & (a[..., o_ + 1] > 0.5)
        & (a[..., o_ + 6] > 0.5)
        & (a[..., o_ + 8] < 0.5)
        & (a[..., o_ + 11 + PASSIVE_BIT_INDEX] < 0.5)
    )


def their_seen(X: Array) -> Array:
    """Whether a unit slot is the enemy hero and currently visible: `[.., U]` bool."""
    return (X[..., 1] > 0.5) & (X[..., 12] > 0.5)
