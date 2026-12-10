"""Read-only views of a Track Store: a plain directory (DirStore) or a pack (dotabc.data.pack.PackStore).

A directory of packs (``NNNN.tar`` raw, ``NNNN.labels.tar`` labels) resolves to its PackStores in name order.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dotabc.data.pack import PackStore, is_pack, open_packs
from dotabc.data.streams import open_mmap_array


class DirStore:
    """Read-only StoreView backed by a plain filesystem directory."""

    is_pack = False

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.name = self.path.name

    def exists(self, name: str) -> bool:
        return (self.path / name).exists()

    def read_bytes(self, name: str) -> bytes:
        return (self.path / name).read_bytes()

    def read_text(self, name: str) -> str:
        return (self.path / name).read_text()

    def read_json(self, name: str) -> Any:
        return json.loads(self.read_text(name))

    def load_npy(self, name: str) -> np.ndarray:
        return np.load(self.path / name)

    def load_npz(self, name: str, keys: Sequence[str]) -> dict[str, np.ndarray]:
        with np.load(self.path / name) as z:
            return {k: np.array(z[k]) for k in keys}

    def read_parquet(self, name: str, columns: list[str] | None = None):
        import pyarrow.parquet as pq
        return pq.read_table(self.path / name, columns=columns)

    def parquet_num_rows(self, name: str) -> int:
        import pyarrow.parquet as pq
        return pq.read_metadata(self.path / name).num_rows

    def open_bin(self, name: str, dtype: Any, shape: Sequence[int], eager: bool = False) -> np.ndarray:
        n_elems = int(np.prod(shape))
        if n_elems == 0:
            return np.zeros(tuple(shape), dtype=dtype)
        p = self.path / name
        if eager:
            return np.fromfile(p, dtype=dtype).reshape(tuple(shape))
        return open_mmap_array(p, dtype, shape)


StoreView = DirStore | PackStore


def open_store(p: str | Path | StoreView) -> StoreView:
    """Wrap a path (a store directory or a pack) in a StoreView."""
    if isinstance(p, (DirStore, PackStore)):
        return p
    path = Path(p)
    return PackStore(path) if path.is_file() and is_pack(path) else DirStore(path)


def resolve_stores(d: str | Path | Sequence[str | Path], marker: str = "meta.json") -> list[StoreView]:
    """Expand a store dir, a pack, comma-separated paths, or a parent directory (of packs or of store dirs).

    marker picks the kind in a directory of packs: ``labels_meta.json`` the ``*.labels.tar``, else the raw ``*.tar``.
    """
    raw = [Path(x) for x in (d.split(",") if isinstance(d, str) else d if isinstance(d, (list, tuple)) else [d])]
    out: list[StoreView] = []
    for p in raw:
        if p.is_file() and is_pack(p):
            out.append(PackStore(p))
        elif (p / marker).exists():
            out.append(DirStore(p))
        elif p.is_dir() and any(is_pack(c) for c in p.iterdir()):
            out.extend(open_packs(p, "labels" if marker == "labels_meta.json" else "raw"))
        elif p.is_dir():
            kids = [c for c in sorted(p.iterdir()) if c.is_dir() and (c / marker).exists()]
            out.extend(DirStore(c) for c in kids) if kids else out.append(DirStore(p))
        else:
            out.append(DirStore(p))
    return out

