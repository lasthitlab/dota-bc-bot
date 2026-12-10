"""The pack format: one store directory (raw or labels) as an uncompressed tar of zstd members.

A pack ``NNNN.tar`` (raw) or ``NNNN.labels.tar`` (labels) is a plain POSIX tar holding, in order:

- ``pack.json`` (uncompressed): ``{"format": "dotapack", "version": 1, "blocks": B, "members": [...]}``, one entry per
  file of the store directory, ``{"name", "size", "codec", "dict"}``:
    * ``"zstb"``: a block-partitioned stream (``u.ev.bin``, ``sm_lane.Yt.bin``, ...), stored as ``<name>.zst``: one
      zstd frame per block holding the block's bytes of the file (blocks in order; an empty slice has no frame);
      with ``"dict": true`` the frames use the zstd dictionary ``<name>.dict`` (stored just before);
    * ``"zst"``: any other file, stored as ``<name>.zst`` (one frame).
  A pack copied with members left out (``subset``) also has ``"subset_of": {"bytes": ..., "dropped": [...]}``.
- ``pack.frames.zst``: the ``zstb`` members' frame sizes, one zstd frame of uint32 ``[2, n_zstb, B]`` (compressed,
  decompressed bytes), members in ``pack.json`` order.
- the members.

Every ``.zst`` member is a standard zstd file (frames concatenate), so ``tar x`` then ``zstd -d *.zst`` (``-D
<name>.dict`` for the members with a dictionary) restores the store directory byte for byte. Readers memory-map the tar
and decompress single blocks of the ``zstb`` members (``PackStore.frames``) or whole members (``read_bytes``).

Which files are block-partitioned, and how, is the producer's knowledge: ``write_pack`` takes each ``zstb`` member's
per-block byte lengths. ``store_parts`` derives them for this project's stores: a table stream ``<t>.<s>.bin`` by its
rows per block (``<t>.cnt.npy``), a small-label array ``sm_<frame>.<k>.bin`` ([G, Tg, ...]) by its games' block steps.
"""
from __future__ import annotations

import hashlib
import io
import json
import mmap
import os
import shutil
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

FORMAT, VERSION = "dotapack", 1
MANIFEST, FRAMES = "pack.json", "pack.frames.zst"
LEVEL = 19
DICT_MIN, DICT_SIZE, DICT_SAMPLES = 4 << 20, 64 << 10, 1000   # members with a dictionary: at least DICT_MIN bytes
_PER = {"tk": 0, "tn": 0, "base": 0, "mode": 0, "rs": 1, "rl": 1, "ev": 3, "d8": 4}   # a stream's counts column
_NET_FSTYPES = frozenset({"lustre", "nfs", "nfs4", "fuse", "fuse.gcsfuse", "gpfs", "ceph", "glusterfs", "cifs", "smb3"})


def pack_kind(p: str | Path) -> str | None:
    """"raw" for ``NNNN.tar``, "labels" for ``NNNN.labels.tar``, else None (NNNN: a name without dots)."""
    stem, _, rest = Path(p).name.partition(".")
    if not stem or stem.startswith("_"):
        return None
    return {"tar": "raw", "labels.tar": "labels"}.get(rest)


def is_pack(p: str | Path) -> bool:
    return pack_kind(p) is not None


# ------------------------------------------------------------------------------------------------------- writing

def _starts_of(e: Mapping[str, Any]) -> np.ndarray:
    """A game's block first steps (dataset.starts_of)."""
    from dotabc.data.dataset import starts_of
    return np.asarray(starts_of(dict(e)), np.int64)


def store_parts(src: Path, episodes: Sequence[Mapping[str, Any]] | None = None) -> tuple[int, dict[str, np.ndarray]]:
    """(blocks, {member: per-block byte lengths [blocks] int64}) of the block-partitioned files of store dir src.

    Table streams ``<t>.<s>.bin`` are cut by ``<t>.cnt.npy`` (rows per stored block); small-label arrays
    ``sm_*.bin`` ([G, Tg, ...], from ``labels_meta.json``) by each game's blocks' first steps (``episodes``: the raw
    store's ``episodes.json``; a labels store has none of its own), the first block from step 0 and the last to Tg.
    """
    src = Path(src)
    cnts = {p.name[:-len(".cnt.npy")]: np.load(p) for p in src.glob("*.cnt.npy")}
    if not cnts:
        raise ValueError(f"{src}: no <table>.cnt.npy: not a store directory")
    NB = {len(c) for c in cnts.values()}
    assert len(NB) == 1, f"{src}: tables disagree on the block count {NB}"
    NB = NB.pop()
    parts: dict[str, np.ndarray] = {}
    sm = sorted(src.glob("sm_*.bin"))
    if sm:
        lm = json.loads((src / "labels_meta.json").read_text())
        if episodes is None:
            raise ValueError(f"{src}: small-label arrays need the raw store's episodes")
        B = [_starts_of(e) for e in episodes]
        nb = np.array([len(b) for b in B], np.int64)
        assert int(nb.sum()) == NB, f"{src}: {int(nb.sum())} blocks in the episodes, {NB} stored"
        G = len(B)
        Ball = np.concatenate(B) if G else np.zeros(0, np.int64)
        first = np.r_[0, np.cumsum(nb)[:-1]]
        last = first + nb - 1
    for p in sorted(src.glob("*.bin")):
        nm = p.name
        size = p.stat().st_size
        if nm.startswith("sm_"):
            fr, k = nm[len("sm_"):-len(".bin")].split(".", 1)
            dt, sh = lm["small"][fr][k]
            assert sh[0] == G, f"{nm}: {sh[0]} games, {G} in the episodes"
            Tg = int(sh[1])
            sub = np.dtype(dt).itemsize * int(np.prod(sh[2:], dtype=np.int64))
            assert size == G * Tg * sub, (nm, size, G, Tg, sub)
            lo = np.minimum(Ball, Tg)
            lo[first] = 0
            hi = np.r_[lo[1:], Tg]
            hi[last] = Tg
            parts[nm] = (hi - lo) * sub
        else:
            t, s = nm[:-len(".bin")].split(".")
            rows = cnts[t][:, _PER[s]].astype(np.int64)
            n = int(rows.sum())
            rb = size // n if n else 0
            assert rb * n == size, f"{nm}: {size} bytes for {n} rows"
            parts[nm] = rows * rb
    for nm, ln in parts.items():
        assert int(ln.sum()) == (src / nm).stat().st_size, nm
    return NB, parts


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = size, 0o644, 0, 0, 0, "", ""
    return ti


def _train_dict(data: np.ndarray, off: np.ndarray, *, level: int, threads: int) -> bytes | None:
    """A DICT_SIZE zstd dictionary from up to DICT_SAMPLES of a member's non-empty blocks (fixed choice), or None."""
    import zstandard as zstd
    nz = np.flatnonzero(np.diff(off) > 0)
    if len(nz) < 8:
        return None
    pick = np.sort(np.random.default_rng(0).choice(nz, min(DICT_SAMPLES, len(nz)), replace=False))
    try:
        d = zstd.train_dictionary(DICT_SIZE, [data[off[j]:off[j + 1]].tobytes() for j in pick.tolist()],
                                  level=level, threads=threads)
    except zstd.ZstdError:
        return None
    return d.as_bytes()


def write_pack(src: str | Path, dst: str | Path, blocks: int, parts: Mapping[str, np.ndarray], *,
               level: int = LEVEL, threads: int = 8, dicts: bool = True) -> dict[str, Any]:
    """Write store directory src as the pack dst (atomically): ``parts`` are its block-partitioned members'
    per-block byte lengths (store_parts); members of at least DICT_MIN bytes get a trained dictionary (``dicts``).
    Returns the pack's summary {name, bytes, raw_bytes, blocks, members}."""
    import zstandard as zstd
    src, dst = Path(src), Path(dst)
    files = sorted(p for p in src.iterdir() if p.is_file() and not p.name.startswith("."))
    members = []
    for p in files:
        size = p.stat().st_size   # an empty stream is one (empty) frame: a 0-byte file is not a zstd file
        members.append({"name": p.name, "size": size, "codec": "zstb" if p.name in parts and size else "zst"})
    zstb = [m["name"] for m in members if m["codec"] == "zstb"]
    assert set(zstb) <= set(parts) and all(not (src / n).stat().st_size for n in set(parts) - set(zstb)), src
    tls = threading.local()
    zdicts: dict[str, Any] = {}

    def cctx(nm: str | None = None) -> Any:
        """This thread's compressor for member nm's dictionary (one kept a thread: level 19 holds ~100 MB)."""
        key = nm if nm in zdicts else None
        c = getattr(tls, "c", None)
        if c is None or c[0] != key:
            c = tls.c = (key, zstd.ZstdCompressor(level=level, write_content_size=True, write_checksum=False,
                                                  dict_data=zdicts.get(key)))
        return c[1]

    def whole(m: dict[str, Any]) -> bytes:
        return cctx().compress((src / m["name"]).read_bytes())

    dict_b: dict[str, bytes] = {}
    with ThreadPoolExecutor(max(1, threads)) as ex:
        fut_w = {m["name"]: ex.submit(whole, m) for m in members if m["codec"] != "zstb"}
        zb: dict[str, tuple[list[Any], np.ndarray]] = {}
        for m in members:
            if m["codec"] != "zstb":
                continue
            nm = m["name"]
            data = np.fromfile(src / nm, np.uint8)
            ln = np.asarray(parts[nm], np.int64)
            assert len(ln) == blocks and int(ln.sum()) == len(data), (nm, len(ln), blocks)
            off = np.r_[0, np.cumsum(ln)]
            d = _train_dict(data, off, level=level, threads=threads) if dicts and len(data) >= DICT_MIN else None
            m["dict"] = d is not None
            if d is not None:
                dict_b[nm] = d
                zdicts[nm] = zstd.ZstdCompressionDict(d)
            # within a member, its blocks in parallel slices (members of the previous iterations still compressing)
            step = max(1, blocks // (4 * max(1, threads)))
            fs = [ex.submit(_compress_range, lambda nm_=nm: cctx(nm_), data, off, a_, min(blocks, a_ + step))
                  for a_ in range(0, blocks, step)]
            zb[nm] = (fs, ln)
        comp = {nm: [f for fs in zb[nm][0] for f in fs.result()] for nm in zstb}
        whole_b = {nm: f.result() for nm, f in fut_w.items()}
    sizes = np.zeros((2, len(zstb), blocks), np.uint32)
    for i, nm in enumerate(zstb):
        sizes[0, i] = np.fromiter(map(len, comp[nm]), np.int64, blocks)
        sizes[1, i] = zb[nm][1]
    manifest = {"format": FORMAT, "version": VERSION, "blocks": int(blocks), "members": members}
    body = {nm: [*([dict_b[nm]] if nm in dict_b else []), comp.pop(nm)] for nm in zstb}
    body.update({nm: [b] for nm, b in whole_b.items()})
    _write_tar(dst, manifest, zstd.ZstdCompressor(level=level).compress(sizes.tobytes()), body)
    return {"name": dst.name, "bytes": dst.stat().st_size, "raw_bytes": sum(m["size"] for m in members),
            "blocks": int(blocks), "members": len(members)}


def _write_tar(dst: Path, manifest: dict[str, Any], frames: bytes, body: Mapping[str, list[Any]]) -> None:
    """The pack file (atomically): manifest, frame table, then per member (manifest order) its [dict,] stored bytes
    (body[name]: [dict bytes,] bytes or a list of frames)."""
    mj = json.dumps(manifest, indent=1).encode()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f, tarfile.open(fileobj=f, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            tf.addfile(_tarinfo(MANIFEST, len(mj)), io.BytesIO(mj))
            tf.addfile(_tarinfo(FRAMES, len(frames)), io.BytesIO(frames))
            for m in manifest["members"]:
                nm = m["name"]
                parts = body[nm]
                if m.get("dict"):
                    tf.addfile(_tarinfo(f"{nm}.dict", len(parts[0])), io.BytesIO(bytes(parts[0])))
                    parts = parts[1:]
                fl = parts[0] if isinstance(parts[0], list) else [parts[0]]
                tf.addfile(_tarinfo(f"{nm}.zst", sum(map(len, fl))), _Chain(fl))
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _compress_range(cctx: Callable[[], Any], data: np.ndarray, off: np.ndarray, a: int, b: int) -> list[bytes]:
    c = cctx()
    return [c.compress(data[off[j]:off[j + 1]]) if off[j + 1] > off[j] else b"" for j in range(a, b)]


class _Chain(io.RawIOBase):
    """A readable over a list of byte strings (tarfile.addfile copies from it)."""

    def __init__(self, parts: list[bytes]) -> None:
        self.parts, self.i, self.o = parts, 0, 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        n = 0
        mv = memoryview(b)
        while n < len(mv) and self.i < len(self.parts):
            p = self.parts[self.i]
            k = min(len(mv) - n, len(p) - self.o)
            mv[n:n + k] = p[self.o:self.o + k]
            n += k
            self.o += k
            if self.o == len(p):
                self.i, self.o = self.i + 1, 0
        return n

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            out = b"".join([self.parts[self.i][self.o:], *self.parts[self.i + 1:]])
            self.i, self.o = len(self.parts), 0
            return out
        buf = bytearray(size)
        return bytes(buf[:self.readinto(buf)])


def pack_store(src: str | Path, dst: str | Path, *, episodes: Sequence[Mapping[str, Any]] | None = None,
               level: int = LEVEL, threads: int = 8) -> dict[str, Any]:
    """store_parts + write_pack. A raw store's own episodes.json is used when episodes is None."""
    src = Path(src)
    if episodes is None and (src / "episodes.json").is_file():
        episodes = json.loads((src / "episodes.json").read_text())
    nb, parts = store_parts(src, episodes)
    return write_pack(src, dst, nb, parts, level=level, threads=threads)


# ------------------------------------------------------------------------------------------------------- reading

class PackStore:
    """Read-only StoreView over a pack (memory-mapped).

    ``open_bin`` / ``read_bytes`` decompress whole members; ``frames(name)`` gives a ``zstb`` member's frames for
    block-level reads (BlockFrameStore); ``placeholder`` a zero-memory array of a member's shape (WholeStream's stream
    tables when the blocks are served from frames).
    """

    is_pack = True

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.name = self.path.name[:-len(".tar")]
        with open(self.path, "rb") as f:
            self._mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        self._mv = memoryview(self._mm)
        self._index: dict[str, tuple[int, int]] = {}
        with open(self.path, "rb") as f, tarfile.open(fileobj=f, mode="r:") as tf:   # headers only (seeks)
            for m in tf:
                if m.isfile():
                    self._index[m.name] = (m.offset_data, m.size)
        man = json.loads(self._slice(MANIFEST).tobytes())
        if man.get("format") != FORMAT or man.get("version") != VERSION:
            raise ValueError(f"{self.path}: not a {FORMAT} v{VERSION} pack")
        self.blocks = int(man["blocks"])
        self.members = {m["name"]: m for m in man["members"]}
        zstb = [m["name"] for m in man["members"] if m["codec"] == "zstb"]
        import zstandard as zstd
        sz = np.frombuffer(zstd.ZstdDecompressor().decompress(self._slice(FRAMES)), np.uint32)
        sz = sz.reshape(2, len(zstb), self.blocks).astype(np.int64)
        self._frames = {nm: (np.r_[0, np.cumsum(sz[0, i])], sz[1, i]) for i, nm in enumerate(zstb)}

    # tar members
    def _slice(self, tar_name: str) -> memoryview:
        off, sz = self._index[tar_name]
        return self._mv[off:off + sz]

    def _stored(self, name: str) -> memoryview:
        return self._slice(f"{name}.zst")

    def dict_bytes(self, name: str) -> memoryview | None:
        """The zstd dictionary of member name's frames, or None."""
        return self._slice(f"{name}.dict") if self.members[name].get("dict") else None

    def close(self) -> None:
        self._mv.release()
        try:
            self._mm.close()
        except BufferError:
            pass

    # StoreView
    def exists(self, name: str) -> bool:
        return name in self.members

    def size(self, name: str) -> int:
        return int(self.members[name]["size"])

    def read_buffer(self, name: str) -> Any:
        """The member's bytes."""
        m = self.members[name]
        import zstandard as zstd
        if m["codec"] == "zst":
            return zstd.ZstdDecompressor().decompress(self._stored(name), max_output_size=max(1, m["size"]))
        out = bytearray(m["size"])
        if m["size"]:
            off, raw = self._frames[name]
            blob = self._stored(name)
            nz = np.flatnonzero(raw)
            fr = [blob[off[j]:off[j + 1]] for j in nz.tolist()]
            d = self.dict_bytes(name)
            dctx = zstd.ZstdDecompressor(dict_data=None if d is None else zstd.ZstdCompressionDict(bytes(d)))
            res = dctx.multi_decompress_to_buffer(fr, threads=min(8, os.cpu_count() or 1))
            pos = np.r_[0, np.cumsum(raw)]
            ov = memoryview(out)
            for j, seg in zip(nz.tolist(), res):
                ov[pos[j]:pos[j + 1]] = memoryview(seg)
        return out

    def read_bytes(self, name: str) -> bytes:
        return bytes(self.read_buffer(name))

    def read_text(self, name: str) -> str:
        return self.read_bytes(name).decode("utf-8")

    def read_json(self, name: str) -> Any:
        return json.loads(self.read_text(name))

    def load_npy(self, name: str) -> np.ndarray:
        return np.load(io.BytesIO(self.read_buffer(name)))

    def load_npz(self, name: str, keys: Sequence[str]) -> dict[str, np.ndarray]:
        with np.load(io.BytesIO(self.read_buffer(name))) as z:
            return {k: np.array(z[k]) for k in keys}

    def read_parquet(self, name: str, columns: list[str] | None = None):
        import pyarrow as pa
        import pyarrow.parquet as pq
        return pq.read_table(pa.BufferReader(pa.py_buffer(self.read_buffer(name))), columns=columns)

    def parquet_num_rows(self, name: str) -> int:
        import pyarrow as pa
        import pyarrow.parquet as pq
        return pq.read_metadata(pa.BufferReader(pa.py_buffer(self.read_buffer(name)))).num_rows

    def open_bin(self, name: str, dtype: Any, shape: Sequence[int], eager: bool = False) -> np.ndarray:
        """The whole member as an array (decompressed)."""
        if int(np.prod(shape)) == 0:
            return np.zeros(tuple(shape), dtype)
        return np.frombuffer(self.read_buffer(name), dtype).reshape(tuple(shape))

    def placeholder(self, name: str, dtype: Any, shape: Sequence[int]) -> np.ndarray:
        """A read-only zero array of the member's shape that holds no memory (its blocks are read via frames)."""
        return np.broadcast_to(np.zeros((), dtype), tuple(shape))

    def frames(self, name: str) -> tuple[memoryview, np.ndarray, np.ndarray, memoryview | None]:
        """A zstb member's (stored bytes, frame offsets [B + 1], decompressed bytes [B] (no frame where 0),
        dictionary or None)."""
        if name not in self._frames and self.members[name]["size"] == 0:   # an empty stream: no frames
            return memoryview(b""), np.zeros(self.blocks + 1, np.int64), np.zeros(self.blocks, np.int64), None
        off, raw = self._frames[name]
        return self._stored(name), off, raw, self.dict_bytes(name)

    def prefetch_paths(self, bin_names: Sequence[str]) -> list[Path]:
        return []


def open_packs(d: str | Path, kind: str) -> list[PackStore]:
    """The packs of directory d of a kind ("raw": NNNN.tar, "labels": NNNN.labels.tar), in name order."""
    d = Path(d)
    ps = sorted(p for p in d.iterdir() if pack_kind(p) == kind)
    with ThreadPoolExecutor(min(16, max(1, len(ps)))) as ex:
        return list(ex.map(PackStore, ps))


def subset(src: str | Path, dst: str | Path, drop: Callable[[str], bool]) -> dict[str, Any]:
    """Copy pack src to dst without the members drop(name) selects (stored bytes copied, nothing recompressed)."""
    import zstandard as zstd
    ps = PackStore(src)
    body: dict[str, list[Any]] = {}
    try:
        man = json.loads(ps._slice(MANIFEST).tobytes())
        keep = [m for m in man["members"] if not drop(m["name"])]
        dropped = [m["name"] for m in man["members"] if drop(m["name"])]
        zstb = [m["name"] for m in keep if m["codec"] == "zstb"]
        sizes = np.zeros((2, len(zstb), ps.blocks), np.uint32)
        for i, nm in enumerate(zstb):
            off, raw = ps._frames[nm]
            sizes[0, i], sizes[1, i] = np.diff(off), raw
        prev = man.get("subset_of", {})
        man = {**man, "members": keep, "subset_of": {"bytes": prev.get("bytes", ps.path.stat().st_size),
                                                     "dropped": sorted({*prev.get("dropped", []), *dropped})}}
        body = {m["name"]: [*([ps.dict_bytes(m["name"])] if m.get("dict") else []), ps._stored(m["name"])]
                for m in keep}
        _write_tar(Path(dst), man, zstd.ZstdCompressor(level=LEVEL).compress(sizes.tobytes()), body)
    finally:
        body.clear()
        ps.close()
    return {"name": Path(dst).name, "bytes": Path(dst).stat().st_size, "dropped": dropped}


def read_manifest(path: str | Path) -> dict[str, Any] | None:
    """A pack's pack.json (the tar's first member), or None if path is not a pack."""
    try:
        with open(path, "rb") as f, tarfile.open(fileobj=f, mode="r:") as tf:
            m = tf.next()
            if m is None or m.name != MANIFEST:
                return None
            return json.loads(tf.extractfile(m).read())
    except (OSError, tarfile.TarError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------------- local copies

def _gcs_bucket(url: str) -> tuple[Any, str]:
    from google.cloud import storage
    bucket, _, prefix = url[len("gs://"):].partition("/")
    return storage.Client().bucket(bucket), prefix


def _fstype(path: Path) -> str:
    try:
        target = str(path.resolve())
        best_mp, best_fs = "", ""
        with open("/proc/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3 and (target == parts[1] or target.startswith(parts[1].rstrip("/") + "/")) \
                        and len(parts[1]) >= len(best_mp):
                    best_mp, best_fs = parts[1], parts[2]
        return best_fs
    except OSError:
        return ""


def is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content")


def resolve_cache_dir(src: str, cache_dir: str | Path | None = "auto", tag: str = "") -> Path | None:
    """Where the packs of src are copied and memory-mapped from (None: in place).

    ``"none"``/``""``/None: in place (a gs:// src needs a cache). A path: ``<path>/<key>`` (so ``--data``,
    ``--labels``, and different datasets or frames never collide). ``"auto"``: in place on a local disk; else
    ``/dev/shm/dotabc/<key>`` on Colab, ``$TMPDIR/dotabc/<key>`` when set (clusters: node-local, freed with the
    job), ``~/.cache/dotabc/<key>`` (key: src's last part, a hash of src, and tag).
    """
    s = "" if cache_dir is None else str(cache_dir).strip()
    key = f"{src.rstrip('/').rsplit('/', 1)[-1]}-{hashlib.sha1(src.rstrip('/').encode()).hexdigest()[:8]}"
    key += f"-{tag}" if tag else ""
    if s.lower() == "auto":
        if not src.startswith("gs://"):
            fs = _fstype(Path(src))
            if fs and fs not in _NET_FSTYPES:
                return None
        if is_colab() and os.path.isdir("/dev/shm"):
            return Path("/dev/shm/dotabc") / key
        tmp = os.environ.get("TMPDIR")
        if tmp and os.path.isdir(tmp):
            return Path(tmp) / "dotabc" / key
        return Path.home() / ".cache" / "dotabc" / key
    if not s or s.lower() == "none":
        if src.startswith("gs://"):
            raise ValueError(f"{src}: a gs:// source needs a cache directory")
        return None
    return Path(s) / key


def materialize(src: str, cache_dir: str | Path | None = "auto", *, drop: Callable[[str], bool] | None = None,
                tag: str = "", workers: int = 8, log: Callable[[str], None] = print) -> Path:
    """A local directory holding the packs (and any other top-level files) of src: src itself, or its copy in the
    cache directory (files already there are kept, so later runs on the machine start at once).

    drop: members left out of the copied packs (subset), e.g. the ones a training run never reads; tag names that
    choice in the automatic cache directory. A pack used in place keeps every member.
    """
    import time
    dst = resolve_cache_dir(src, cache_dir, tag)
    if dst is None:
        return Path(src)
    if src.startswith("gs://"):
        bucket, prefix = _gcs_bucket(src)
        prefix = prefix.rstrip("/") + "/"
        listing = [(b.name[len(prefix):], int(b.size)) for b in bucket.list_blobs(prefix=prefix, delimiter="/")
                   if "/" not in b.name[len(prefix):] and b.name[len(prefix):]]

        def fetch(name: str, tmp: Path) -> None:
            bucket.blob(prefix + name).download_to_filename(str(tmp))
    else:
        root = Path(src)
        listing = [(p.name, p.stat().st_size) for p in sorted(root.iterdir()) if p.is_file()]

        def fetch(name: str, tmp: Path) -> None:
            shutil.copyfile(root / name, tmp)
    dst.mkdir(parents=True, exist_ok=True)
    total = sum(sz for _, sz in listing)
    free = shutil.disk_usage(dst).free
    def have(n: str, sz: int) -> bool:
        p = dst / n
        if not p.is_file():
            return False
        if drop is not None and is_pack(n):   # the same source, cut by the same rule
            man = read_manifest(p)
            if man is None or man.get("subset_of", {}).get("bytes", p.stat().st_size) != sz:
                return False
            return (all(drop(x) for x in man.get("subset_of", {}).get("dropped", []))
                    and not any(drop(m["name"]) for m in man["members"]))
        return p.stat().st_size == sz
    todo = [(n, sz) for n, sz in listing if not have(n, sz)]
    need = sum(sz for _, sz in todo)
    # the space it takes: the new files less the copies they replace, plus a download in flight per worker
    old = sum((dst / n).stat().st_size for n, _ in todo if (dst / n).is_file())
    room = need - old + min(len(todo), max(1, workers)) * max((sz for _, sz in todo), default=0)
    if room > free:
        held = sum((dst / n).stat().st_size for n, _ in listing if (dst / n).is_file())
        hint = (f"; on Colab: mount -o remount,size={int(np.ceil((held + room + (2 << 30)) / 2 ** 30))}G /dev/shm"
                if str(dst).startswith("/dev/shm") else "")
        raise OSError(f"{dst}: {free / 2**30:.1f} GiB free, {room / 2**30:.1f} GiB needed to copy {src}{hint}")
    t0 = time.time()

    def one(n_sz: tuple[str, int]) -> None:
        n, _ = n_sz
        tmp = dst / f".{n}.{os.getpid()}.{threading.get_ident()}.part"   # not _write_tar's .tmp name
        try:
            fetch(n, tmp)
            if drop is not None and is_pack(n):
                subset(tmp, dst / n, drop)
                tmp.unlink()
            else:
                os.replace(tmp, dst / n)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(one, todo))
    held = sum((dst / n).stat().st_size for n, _ in listing)
    log(f"packs: {src} -> {dst}: {len(listing)} files, {total / 2**30:.2f} GiB, {held / 2**30:.2f} GiB held "
        f"({len(todo)} copied, {need / 2**30:.2f} GiB in {time.time() - t0:.1f} s)")
    return dst


# ------------------------------------------------------------------------------------------------------- CLI

def _cli(argv: Sequence[str] | None = None) -> None:
    import argparse
    import time
    ap = argparse.ArgumentParser(prog="python -m dotabc.data.pack",
                                 description="Pack store directories, or check that a pack restores its source.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="store dir -> pack (labels stores need --episodes: the raw store dir or pack)")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--episodes", type=Path, help="the raw store (dir or pack) whose episodes.json cut sm_* arrays")
    p.add_argument("--level", type=int, default=LEVEL)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    u = sub.add_parser("unpack", help="pack -> store dir (what tar x + zstd -d gives)")
    u.add_argument("src", type=Path)
    u.add_argument("dst", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        eps = None
        if a.episodes is not None:
            if a.episodes.is_file():
                ep_ps = PackStore(a.episodes)
                try:
                    eps = ep_ps.read_json("episodes.json")
                finally:
                    ep_ps.close()
            else:
                eps = json.loads((a.episodes / "episodes.json").read_text())
        t0 = time.time()
        r = pack_store(a.src, a.dst, episodes=eps, level=a.level, threads=a.threads)
        print(json.dumps({**r, "seconds": round(time.time() - t0, 1)}))
    else:
        ps = PackStore(a.src)
        try:
            a.dst.mkdir(parents=True, exist_ok=True)
            for nm in ps.members:
                (a.dst / nm).write_bytes(ps.read_buffer(nm))
        finally:
            ps.close()


if __name__ == "__main__":
    _cli()
