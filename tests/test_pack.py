"""The pack format (dotabc.data.pack) and block-level reads of packs (dotabc.data.framestore).

- the bundled fixture packs and restores byte for byte (our reader, and tar + zstd when the CLI is there);
- WholeStream over the pack serves the same packed() / labels as over the directory;
- with DOTABC_PACK_TEST_RAW / _LBL (directories holding NNNN.tar / NNNN.labels.tar of real data, and their unpacked
  store dirs in DOTABC_PACK_TEST_RAW_DIR / _LBL_DIR), the same on a real pack, small labels included.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dotabc.data import pack

FIX = Path(__file__).resolve().parent / "fixtures" / "tiny"
REAL = {k: os.environ.get(f"DOTABC_PACK_TEST_{k}") for k in ("RAW", "LBL", "RAW_DIR", "LBL_DIR")}
needs_real = pytest.mark.skipif(not all(REAL.values()), reason="no DOTABC_PACK_TEST_* packs")


def _same_dirs(a: Path, b: Path) -> None:
    na = sorted(p.name for p in a.iterdir())
    assert na == sorted(p.name for p in b.iterdir())
    for n in na:
        assert (a / n).read_bytes() == (b / n).read_bytes(), n


def _crop_sets(n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    k = min(64, n)
    return [rng.choice(n, k, replace=False) for _ in range(3)] + [np.arange(0, n, max(1, n // 50)), np.arange(n - k, n)]


def _setup_inputs() -> None:
    from dotabc.data import features as inputs
    from dotabc.training.train import MOD_SUBSET
    inputs.set_subset(MOD_SUBSET)
    inputs.set_kv_sets("A=6987,B=6997")


def test_fixture_pack_roundtrip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(pack, "DICT_MIN", 1 << 14)      # the fixture's members are small: dictionaries for most
    monkeypatch.setattr(pack, "DICT_SIZE", 4 << 10)
    r = pack.pack_store(FIX, tmp_path / "packs" / "0000.tar", level=3, threads=2)
    assert r["blocks"] > 0
    ps = pack.PackStore(tmp_path / "packs" / "0000.tar")
    assert sum(bool(m.get("dict")) for m in ps.members.values()) >= 3
    out = tmp_path / "back"
    out.mkdir()
    for nm in ps.members:
        (out / nm).write_bytes(ps.read_buffer(nm))
    _same_dirs(out, FIX)
    zst = shutil.which("zstd")
    if zst:   # a pack is plain tar + zstd
        std = tmp_path / "std"
        std.mkdir()
        subprocess.run(["tar", "-xf", str(tmp_path / "packs" / "0000.tar"), "-C", str(std)], check=True)
        for f in std.glob("*.zst"):
            d = f.with_suffix(".dict")
            subprocess.run([zst, "-dq", "--rm", *(["-D", str(d)] if d.exists() else []), str(f)], check=True)
        for f in (pack.MANIFEST, pack.FRAMES[:-len(".zst")], *(p.name for p in std.glob("*.dict"))):
            (std / f).unlink()
        _same_dirs(std, FIX)


@pytest.mark.parametrize("c_zstd", [True, False])
def test_fixture_stream_over_pack_matches_dir(tmp_path: Path, monkeypatch, c_zstd: bool):
    from dotabc.data import expand_cpu
    from dotabc.data.dataset import WholeStream
    _setup_inputs()
    monkeypatch.setattr(pack, "DICT_MIN", 1 << 14)
    monkeypatch.setattr(pack, "DICT_SIZE", 4 << 10)
    if not c_zstd:   # the Python fallback
        monkeypatch.setattr(expand_cpu, "zstd_frames", lambda *a, **k: False)
    pack.pack_store(FIX, tmp_path / "packs" / "0000.tar", level=3, threads=2)
    ref = WholeStream(FIX, world=False, hist=0)
    ws = WholeStream(tmp_path / "packs", world=False, hist=0)
    assert ws.frames is not None and ref.frames is None
    sets = _crop_sets(len(ref.C))
    for i, ids in enumerate(sets):
        if i + 1 < len(sets):
            ws.prefetch_chunk(sets[i + 1])
        for a, b in zip(ref.packed(ids, pad_to=len(ids)), ws.packed(ids, pad_to=len(ids))):
            np.testing.assert_array_equal(a, b)
    ws.close()


@needs_real
def test_real_pack_matches_dirs():
    from dotabc.data.dataset import WholeStream
    _setup_inputs()
    ref = WholeStream(REAL["RAW_DIR"], world=False, hist=0, labels=REAL["LBL_DIR"])
    ws = WholeStream(REAL["RAW"], world=False, hist=0, labels=REAL["LBL"])
    sets = _crop_sets(len(ref.C))
    for i, ids in enumerate(sets):
        if i + 1 < len(sets):
            ws.prefetch_chunk(sets[i + 1])
        a = (*ref.packed(ids, pad_to=len(ids)), *ref.lazy_small.batch(ids), *ref.lazy_small.batch_type_valid(ids))
        b = (*ws.packed(ids, pad_to=len(ids)), *ws.lazy_small.batch(ids), *ws.lazy_small.batch_type_valid(ids))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
    for x, y in zip(ref.lazy_small.startup_summary(), ws.lazy_small.startup_summary()):
        np.testing.assert_array_equal(x, y)
    ws.close()


def test_subset_and_materialize_drop(tmp_path: Path):
    pack.pack_store(FIX, tmp_path / "src" / "0000.tar", level=3, threads=2)
    full = pack.PackStore(tmp_path / "src" / "0000.tar")
    drop = lambda n: n.startswith("h.") or n == "kills.parquet"
    logs: list[str] = []
    dst = pack.materialize(str(tmp_path / "src"), tmp_path / "cache", drop=drop, log=logs.append)
    sub = pack.PackStore(dst / "0000.tar")
    assert set(sub.members) == {n for n in full.members if not drop(n)} and sub.blocks == full.blocks
    for n in sub.members:
        assert bytes(sub.read_buffer(n)) == bytes(full.read_buffer(n)), n
    assert sub.path.stat().st_size < full.path.stat().st_size and "1 copied" in logs[-1]
    pack.materialize(str(tmp_path / "src"), tmp_path / "cache", drop=drop, log=logs.append)
    assert "0 copied" in logs[-1]
    drop2 = lambda n: drop(n) or n == "vecs.parquet"                         # another rule: copied again
    pack.materialize(str(tmp_path / "src"), tmp_path / "cache", drop=drop2, log=logs.append)
    assert "1 copied" in logs[-1] and not pack.PackStore(dst / "0000.tar").exists("vecs.parquet")
    pack.materialize(str(tmp_path / "src"), tmp_path / "cache", drop=drop, log=logs.append)   # members back
    assert "1 copied" in logs[-1] and pack.PackStore(dst / "0000.tar").exists("vecs.parquet")


def test_resolve_cache_dir_and_materialize(tmp_path: Path, monkeypatch):
    assert pack.resolve_cache_dir(str(tmp_path), "none") is None
    explicit = pack.resolve_cache_dir(str(tmp_path / "pack_raw"), str(tmp_path / "c"), tag="train-lane")
    assert explicit is not None and explicit.parent == tmp_path / "c" and explicit.name.startswith("pack_raw-") and explicit.name.endswith("-train-lane")
    assert explicit != pack.resolve_cache_dir(str(tmp_path / "pack_labels"), str(tmp_path / "c"), tag="train-lane")
    with pytest.raises(ValueError):
        pack.resolve_cache_dir("gs://bucket/data", "none")
    monkeypatch.setattr(pack, "is_colab", lambda: False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    d = pack.resolve_cache_dir("gs://bucket/r742v2/pack_raw", "auto")
    assert d is not None and d.parent == tmp_path / "dotabc" and d.name.startswith("pack_raw-")
    monkeypatch.setattr(pack, "_fstype", lambda p: "ext4")
    assert pack.resolve_cache_dir(str(tmp_path), "auto") is None          # local disk: in place
    monkeypatch.setattr(pack, "_fstype", lambda p: "lustre")
    assert pack.resolve_cache_dir(str(tmp_path), "auto").parent == tmp_path / "dotabc"

    src = tmp_path / "src"
    src.mkdir()
    (src / "0000.tar").write_bytes(b"x" * 100)
    (src / "manifest.json").write_text("{}")
    logs: list[str] = []
    dst = pack.materialize(str(src), tmp_path / "cache", log=logs.append)
    assert dst.parent == tmp_path / "cache" and (dst / "0000.tar").read_bytes() == b"x" * 100
    assert "2 copied" in logs[-1]
    pack.materialize(str(src), tmp_path / "cache", log=logs.append)        # kept: nothing copied again
    assert "0 copied" in logs[-1]


def test_parse_args_cache_dir():
    from dotabc.training.train import parse_args
    a = parse_args(["--data", "gs://bucket/raw", "--labels", "gs://bucket/labels", "--steps", "100",
                    "--cache-dir", "/dev/shm/dotabc", "--eval-test", "false"])
    assert a.cache_dir == "/dev/shm/dotabc" and a.eval_test is False


def test_pack_kind():
    from dotabc.data.pack import pack_kind
    assert [pack_kind(n) for n in ("0000.tar", "0000.labels.tar", "0000.debug.tar", "0000.tar.zst", ".0000.tar.1.tmp",
                                   "_meta.tar", "x/0001.tar")] == ["raw", "labels", None, None, None, None, "raw"]
