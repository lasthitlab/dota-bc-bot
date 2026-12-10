"""Unit tests for zero-copy multi-pack Track Store loading (ChunkedArray, open_mmap_array, resolve_store_dirs)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from dotabc.data import streams
from dotabc.data.dataset import resolve_store_dirs


def test_open_mmap_array_zero_open_fds(tmp_path: Path) -> None:
    arrs = []
    fd_dir = Path("/proc/self/fd")
    before = len(list(fd_dir.iterdir())) if fd_dir.exists() else None
    for i in range(40):
        p = tmp_path / f"a{i}.bin"
        src = np.arange(i * 10, (i + 1) * 10, dtype=np.int32).reshape(5, 2)
        p.write_bytes(src.tobytes())
        a = streams.open_mmap_array(p, np.int32, (5, 2))
        assert np.array_equal(a, src)
        arrs.append(a)
    if before is not None and sys.version_info >= (3, 13):
        after = len(list(fd_dir.iterdir()))
        assert after - before <= 2, f"Leaked file descriptors: before={before}, after={after}"
    assert len(arrs) == 40


def test_chunked_array_gather_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # 3 packs (including an empty middle pack for one stream), 4 blocks per pack
    c_u = np.array([
        [3, 2, 5, 4, 6],
        [2, 1, 3, 0, 2],
        [0, 0, 0, 0, 0],
        [4, 3, 7, 2, 5],
        [1, 1, 2, 1, 1],
        [3, 2, 4, 3, 4],
    ], dtype=np.int64)
    # Split blocks as [0,1] (pack 0), [2] (pack 1, empty), [3,4,5] (pack 2)
    splits = [(0, 2), (2, 3), (3, 6)]
    per = {"tk": 0, "tn": 0, "base": 0, "mode": 0, "rs": 1, "rl": 1, "ev": 3, "d8": 4}
    shapes = {"tk": (2,), "tn": (), "base": (3,), "mode": (3,), "rs": (), "rl": (), "ev": (3,), "d8": ()}
    dtypes = {"tk": np.int16, "tn": np.int64, "base": np.int32, "mode": np.uint8,
              "rs": np.int64, "rl": np.int64, "ev": np.int16, "d8": np.int32}

    single_st = {}
    chunked_st = {}
    for s_, col in per.items():
        sh, dt = shapes[s_], dtypes[s_]
        parts = []
        for idx, (a, b) in enumerate(splits):
            n = int(c_u[a:b, col].sum())
            arr = rng.integers(0, 100, size=(n, *sh), dtype=dt) if n else np.zeros((0, *sh), dtype=dt)
            if n:
                p = tmp_path / f"p{idx}_{s_}.bin"
                p.write_bytes(arr.tobytes())
                parts.append(streams.open_mmap_array(p, dt, (n, *sh)))
            else:
                parts.append(arr)
        single_st[s_] = np.concatenate(parts, axis=0)
        chunked_st[s_] = streams.ChunkedArray(parts, dt, sh)

    S_single = {"tables": {"u": (single_st, c_u)}, "meta": {"hi": np.arange(len(c_u), dtype=np.int32)}}
    S_chunk = {"tables": {"u": (chunked_st, c_u)}, "meta": {"hi": np.arange(len(c_u), dtype=np.int32)}}

    # Test contiguous run crossing all 3 pack boundaries + non-contiguous order
    for ids in ([0, 1, 2, 3, 4, 5], [4, 5, 0, 1, 3], [2, 3]):
        P1 = streams.gather(S_single, ids, threads=2)
        P2 = streams.gather(S_chunk, ids, threads=2)
        assert np.array_equal(P1["cnt"]["u"], P2["cnt"]["u"])
        for s_ in per:
            assert np.array_equal(P1[f"u.{s_}"], P2[f"u.{s_}"]), f"Mismatch on u.{s_} for ids={ids}"


def test_resolve_store_dirs(tmp_path: Path) -> None:
    root = tmp_path / "stores"
    for name in ("0002", "0000", "0001"):
        d = root / name
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")
    (root / "not_a_pack").mkdir()

    # Parent directory auto-discovers sorted pack stores
    got = resolve_store_dirs(root)
    assert [p.name for p in got] == ["0000", "0001", "0002"]

    # Single pack directory returns itself
    assert resolve_store_dirs(root / "0001") == [root / "0001"]

    # Comma-separated string preserves order
    got_csv = resolve_store_dirs(f"{root / '0002'},{root / '0000'}")
    assert [p.name for p in got_csv] == ["0002", "0000"]


def test_relabel_decode_block_vectorized_and_subset() -> None:
    from dotabc.labels import convert, relabel

    rng = np.random.default_rng(7)
    ep = np.zeros(300, np.int64)
    step = np.concatenate([np.arange(100), np.arange(100), np.arange(100)])
    ent = np.concatenate([np.full(100, 10), np.full(100, 20), np.full(100, 30)])
    vals = np.zeros((300, 5), np.int16)
    vals[:, 0] = 7
    vals[:, 1] = rng.integers(-500, 500, size=300)
    vals[:, 2] = np.concatenate([np.arange(100) * 3, np.arange(100) * -2, np.arange(100) * 5])
    w1 = np.cumsum(rng.integers(-5, 6, size=100))
    w1[50:] += 400
    w2 = np.cumsum(rng.integers(-4, 5, size=100)) - 200
    w3 = np.cumsum(rng.integers(-6, 7, size=100))
    vals[:, 3] = np.concatenate([w1, w2, w3])
    vals[:, 4] = -vals[:, 3]

    S, cnt = convert.encode_table(ep, step, [ent], vals, 1, "u", 5)
    starts = np.zeros_like(cnt)
    st_d, tk_d, v_full = relabel._decode_block(S, cnt, starts, 0, col_indices=None)
    st_s, tk_s, v_sub = relabel._decode_block(S, cnt, starts, 0, col_indices=(0, 3, 4))
    st_0, tk_0, v_0 = relabel._decode_block(S, cnt, starts, 0, col_indices=())

    o = np.lexsort((st_d, tk_d[:, 0]))
    assert np.array_equal(v_full[o], vals)
    assert np.array_equal(v_sub[o], vals[:, [0, 3, 4]])
    assert v_0.shape == (300, 0) and np.array_equal(st_0, st_d) and np.array_equal(tk_0, tk_d)


def test_rune_codes_np_bits() -> None:
    from dotabc.consts import RUNE_ENT
    from dotabc.labels.relabel import _rune_codes_np

    # ep 0 step 0: hero + enemy within THEM_R + rune spot 0 -> bits 0,1,2 = 0b0111 = 7
    # ep 0 step 1: hero + enemy far (>1600) + rune spot 1 -> bits 0,3 = 0b1001 = 9
    # ep 1 step 2: hero only -> bit 0 = 1
    units = {
        "ep": np.array([0, 0, 0, 0, 0, 0, 1], np.int32),
        "step": np.array([0, 0, 0, 1, 1, 1, 2], np.int16),
        "kind": np.array([0, 1, 6, 0, 1, 6, 0], np.int16),
        "ent": np.array([1, 2, RUNE_ENT, 1, 2, RUNE_ENT + 1, 1], np.int16),
        "x": np.array([0, 500, 0, 0, 2000, 0, 0], np.int16),
        "y": np.array([0, 0, 0, 0, 0, 0, 0], np.int16),
        "wx": np.array([0, 2000, 0, 0, 300, 0, 0], np.int16),
        "wy": np.array([0, 0, 0, 0, 0, 0, 0], np.int16),
    }
    rc_lane = _rune_codes_np(units, n_eps=2, Tg=4, world=False)
    rc_world = _rune_codes_np(units, n_eps=2, Tg=4, world=True)
    assert rc_lane.dtype == np.int8 and rc_lane.shape == (2, 4)
    assert rc_lane[0, 0] == 7 and rc_lane[0, 1] == 9 and rc_lane[1, 2] == 1 and rc_lane[1, 0] == 0
    assert rc_world[0, 0] == 5 and rc_world[0, 1] == 11 and rc_world[1, 2] == 1


def test_lazy_items_matches_static_one_crop(tmp_path: Path) -> None:
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dotabc.data import features

    d = tmp_path / "p0"
    d.mkdir()
    (d / "episodes.json").write_text(json.dumps([{"ep": 0, "steps": 20}, {"ep": 1, "steps": 15}]))
    pq.write_table(pa.table({
        "ep": [0, 0, 0, 1],
        "kind": [0, 1, 2, 0],
        "a": [0, 5, 0, 1],
        "s0": [2, 4, 0, 3],
        "s1": [12, 10, 20, 14],
        "item": [5, 5, 0, 9],
        "charges": [3, 0, 500, 1],
        "cd10": [30, 0, 0, 0],
    }), d / "items.parquet")
    pq.write_table(pa.table({
        "ep": [0, 1],
        "step": [6, 10],
        "slot": [0, 1],
        "item": [5, 9],
    }), d / "item_labels.parquet")

    I, D, YL, MM = features.build_items([d], 2, 20)
    C = np.array([[0, 0, 0, 10], [0, 5, 5, 15], [1, 8, 8, 15]], np.int64)
    lazy = features.LazyItems([d], C, L=10, Tg=20)
    bI, bD, bYL, bMM = lazy.batch([0, 1, 2])

    for k, (gi, cs) in enumerate([(0, 0), (0, 5), (1, 8)]):
        t = np.arange(cs, cs + 10)
        ok = t < 20
        tc = np.minimum(t, 19)
        assert np.array_equal(bI[k], np.where(ok[:, None], I[gi, tc], 0))
        assert np.array_equal(bD[k], np.where(ok[:, None, None], D[gi, tc], 0))
        assert np.array_equal(bYL[k], np.where(ok, YL[gi, tc], -1))
        assert np.array_equal(bMM[k], np.where(ok, MM[gi, tc], 0))


def test_pack_store_ops_and_items(tmp_path: Path) -> None:
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dotabc.data import features
    from dotabc.data.pack import PackStore, write_pack
    from dotabc.data.store import resolve_stores

    # A synthetic store dir -> a pack (u.ev.bin cut into 3 blocks); every StoreView op reads it back
    src = tmp_path / "raw_0000"
    src.mkdir()
    arr_bin = np.arange(24, dtype=np.int16).reshape(6, 4)
    (src / "u.ev.bin").write_bytes(arr_bin.tobytes())
    np.save(src / "blocks.npy", np.array([[0, 2], [2, 1]], dtype=np.int32))
    np.savez(src / "small_lane.npz", M=np.ones((2, 5, 2), dtype=bool))
    (src / "meta.json").write_text(json.dumps({"G": 2, "E": 3}))
    (src / "episodes.json").write_text(json.dumps([{"ep": 0, "steps": 20}, {"ep": 1, "steps": 15}]))
    pq.write_table(pa.table({
        "ep": [0, 1], "kind": [0, 0], "a": [0, 1], "s0": [2, 3], "s1": [10, 12],
        "item": [5, 9], "charges": [3, 1], "cd10": [0, 0],
    }), src / "items.parquet")
    pq.write_table(pa.table({"ep": [0], "step": [6], "slot": [0], "item": [5]}), src / "item_labels.parquet")

    root = tmp_path / "stores"
    write_pack(src, root / "0000.tar", 3, {"u.ev.bin": np.array([16, 0, 32])})
    stores = resolve_stores(root, "meta.json")
    assert len(stores) == 1 and isinstance(stores[0], PackStore)
    ps = stores[0]
    assert ps.is_pack and ps.name == "0000" and ps.blocks == 3
    assert ps.exists("u.ev.bin") and not ps.exists("nonexistent.bin")
    assert np.array_equal(ps.open_bin("u.ev.bin", np.int16, (6, 4)), arr_bin)
    blob, off, raw, dic = ps.frames("u.ev.bin")
    assert dic is None
    assert raw.tolist() == [16, 0, 32] and off[1] == off[2]
    assert ps.placeholder("u.ev.bin", np.int16, (6, 4)).shape == (6, 4)
    assert np.array_equal(ps.load_npy("blocks.npy"), np.array([[0, 2], [2, 1]], dtype=np.int32))
    assert ps.load_npz("small_lane.npz", ["M"])["M"].shape == (2, 5, 2)
    assert ps.read_json("meta.json") == {"G": 2, "E": 3}
    assert ps.parquet_num_rows("items.parquet") == 2

    # LazyItems reads a pack like a directory
    C = np.array([[0, 0, 0, 10], [1, 2, 2, 12]], np.int64)
    b_dir = features.LazyItems([src], C, L=10, Tg=20).batch([0, 1])
    b_pack = features.LazyItems([ps], C, L=10, Tg=20).batch([0, 1])
    for x, y in zip(b_dir, b_pack):
        assert np.array_equal(x, y)


def test_epoch_order() -> None:
    from dotabc.data.dataset import epoch_order

    tri = np.arange(300, dtype=np.int64)
    a = epoch_order(tri, 8, np.random.default_rng(123))
    assert len(a) == 296 and len(np.unique(a)) == 296 and np.isin(a, tri).all()
    assert np.array_equal(a, epoch_order(tri, 8, np.random.default_rng(123)))


def test_lazy_small_matches_eager_and_summary(tmp_path: Path) -> None:
    from dotabc.data.dataset import LazySmall, SMALL_BIN_KEYS

    rng = np.random.default_rng(99)
    # 2 stores: store 0 has 3 games (Tg=12), store 1 has 2 games (Tg=10)
    specs = [(3, 12), (2, 10)]
    arrs = {k: [] for k in SMALL_BIN_KEYS}
    for G_s, Tg in specs:
        arrs["Yt"].append(rng.integers(0, 5, size=(G_s, Tg), dtype=np.int32))
        arrs["Yg"].append(rng.integers(-1, 10, size=(G_s, Tg), dtype=np.int32))
        arrs["Yc"].append(rng.integers(-1, 64, size=(G_s, Tg), dtype=np.int32))
        arrs["V"].append(rng.integers(0, 2, size=(G_s, Tg)).astype(bool))
        arrs["Ys"].append(rng.integers(-1, 4, size=(G_s, Tg), dtype=np.int32))
        arrs["Yu"].append(rng.integers(-1, 16, size=(G_s, Tg), dtype=np.int32))
        arrs["Yq"].append(rng.integers(-1, 64, size=(G_s, Tg), dtype=np.int32))
        u_cnt = rng.integers(1, 12, size=(G_s, Tg), dtype=np.uint8)
        u_cnt[0, 3] = 0  # inject a gap before a present step -> has_gap must be True
        arrs["u_cnt"].append(u_cnt)
        arrs["NMPS"].append(rng.integers(0, 20, size=(G_s, Tg), dtype=np.int16))

    C = np.array([
        [0, 0, 0, 6],   # store 0, game 0 (has gap at step 3)
        [2, 6, 6, 12],  # store 0, game 2
        [3, 2, 4, 10],  # store 1, game 0
        [4, 5, 5, 10],  # store 1, game 1 (extends past Tg=10 -> padded)
    ], dtype=np.int64)
    ls = LazySmall(arrs, C, L=8, g_offs=np.array([0, 3]), g_tgs=np.array([12, 10]))

    Yt, Yg, Yc, V, CW, Ys, Yu, Yq = ls.batch([0, 1, 2, 3])
    assert Yt.shape == (4, 8) and CW.dtype == np.float32
    # Check cast masking and out-of-Tg padding on crop 3 (store 1 game 1, cs=5, Tg=10 -> steps 5..9 valid, 10..12 padded)
    assert not V[3, 5:].any()
    assert (Yg[Yt == 4] == -1).all()
    assert np.array_equal(CW, np.where(V & (Yt != 0), 1.0, 0.0).astype(np.float32))

    TOK, UNI, NMP, has_valid, has_gap = ls.startup_summary()
    assert has_gap is True
    assert np.array_equal(has_valid, V.any(1))
    # Verify exact UNI and NMP sums on crop 0 (store 0 game 0, steps 0..8)
    assert UNI[0] == int(arrs["u_cnt"][0][0, 0:8].sum())
    assert TOK[0] == 8 + UNI[0]
    assert NMP[0] == int(arrs["NMPS"][0][0, 0:8].sum())
