"""Equivalence tests for C++ items_crops_f / f32_to_f16_f and compact CropRecords / _EpRows."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

RAW, LBL = os.environ.get("DOTABC_FRAME_TEST_RAW"), os.environ.get("DOTABC_FRAME_TEST_LBL")
needs_pack = pytest.mark.skipif(not (RAW and LBL), reason="no DOTABC_FRAME_TEST_RAW / _LBL packs")


def test_f32_to_f16_matches_numpy():
    from dotabc.data import expand_cpu
    lib = expand_cpu.get_lib()
    assert lib is not None
    rng = np.random.default_rng(0)
    bits = np.concatenate([rng.integers(0, 2 ** 32, 4_000_000, dtype=np.uint64).astype(np.uint32),
                           np.arange(0x33000000, 0x48000000, 97, dtype=np.uint32)])
    x = bits.view(np.float32)
    got = np.empty(len(x), np.uint16)
    lib.f32_to_f16_f(x.ctypes.data, got.ctypes.data, len(x))
    with np.errstate(over="ignore"):
        want = x.astype(np.float16).view(np.uint16)
    nan = np.isnan(x)
    np.testing.assert_array_equal(got[~nan], want[~nan])
    assert np.isnan(got[nan].view(np.float16)).all()


def test_items_cpp_matches_python_synthetic(monkeypatch):
    """Synthetic multi-episode CSR items test (runs without external packs)."""
    from dotabc.data import expand_cpu
    from dotabc.data.features import Items, LazyItems, S_SLOTS, _EpRows

    assert expand_cpu.get_lib() is not None
    rng = np.random.default_rng(42)
    n_ep, Tg, L = 12, 400, 64

    sp_ep, sp_rows = [], []
    ef_ep, ef_rows = [], []
    mm_ep, mm_rows = [], []
    lb_ep, lb_rows = [], []
    for e in range(n_ep):
        if e == 3:
            continue  # episode with zero rows
        for _ in range(15):
            s0 = int(rng.integers(0, Tg - 20))
            s1 = int(rng.integers(s0 + 1, min(Tg, s0 + 120)))
            slot = int(rng.integers(-2, S_SLOTS))
            item = int(rng.integers(1, 30))
            charges = int(rng.integers(0, 25))
            cd10 = int(rng.integers(0, 400))
            sp_ep.append(e)
            sp_rows.append([slot, s0, s1, item, charges, cd10])
        for _ in range(5):
            s0 = int(rng.integers(0, Tg - 10))
            s1 = int(rng.integers(s0 + 1, min(Tg, s0 + 60)))
            ef_ep.append(e)
            ef_rows.append([int(rng.integers(1, 30)), s0, s1, 0, 0, 0])
        mm_ep.append(e)
        mm_rows.append([0, 0, Tg, 0, int(rng.integers(200, 900)), 0])
        for _ in range(6):
            lb_ep.append(e)
            lb_rows.append([int(rng.integers(0, Tg)), int(rng.integers(0, S_SLOTS)), int(rng.integers(1, 30))])

    it = Items.__new__(Items)
    it.spans = _EpRows([(np.array(sp_ep, np.int64), np.array(sp_rows, np.int64))], n_ep)
    it.eff = _EpRows([(np.array(ef_ep, np.int64), np.array(ef_rows, np.int64))], n_ep)
    it.mm = _EpRows([(np.array(mm_ep, np.int64), np.array(mm_rows, np.int64))], n_ep)
    it.lab = _EpRows([(np.array(lb_ep, np.int64), np.array(lb_rows, np.int64))], n_ep)

    C = np.array([[e, cs, 0, L] for e in range(n_ep) for cs in (0, 50, 200, 360)], np.int64)
    li = LazyItems.__new__(LazyItems)
    li.items, li.C, li.L, li.Tg = it, C, L, Tg

    ids = np.arange(len(C))
    got = li.batch(ids)
    monkeypatch.setenv("DOTABC_ITEMS_PY", "1")
    want = li.batch(ids)
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    assert (want[0] != 0).any() and (want[3] != 0).any()


def test_crop_records():
    from dotabc.data.dataset import CropRecords

    G = [{"hero": 1, "steps": 200}, {"hero": 2, "steps": 300}]
    C = np.array([[0, 0, 0, 64], [0, 64, 0, 64], [1, 10, 0, 64]], np.int64)
    E = CropRecords(G, C, 64)
    assert len(E) == 3
    assert E[2] == {"hero": 2, "steps": 64, "ep": 2, "crop": [1, 10, 0, 64]}
    assert E[-1] == E[2]
    assert [e["ep"] for e in E] == [0, 1, 2]
    assert len(E[1:3]) == 2


@needs_pack
def test_items_cpp_matches_python(monkeypatch):
    from dotabc.data import expand_cpu, features as inputs
    from dotabc.data.dataset import WholeStream
    from dotabc.training.train import MOD_SUBSET
    assert expand_cpu.get_lib() is not None
    inputs.set_subset(MOD_SUBSET)
    inputs.set_kv_sets("A=6987,B=6997")
    ws = WholeStream(RAW, world=False, hist=0, labels=LBL)
    IT = inputs.LazyItems(ws.item_dirs, ws.C, ws.L, max(e["steps"] for e in ws.G))
    ids = np.arange(len(ws.C))
    t = time.perf_counter()
    got = IT.batch(ids)
    t_c = time.perf_counter() - t
    monkeypatch.setenv("DOTABC_ITEMS_PY", "1")
    t = time.perf_counter()
    want = IT.batch(ids)
    t_p = time.perf_counter() - t
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    assert (want[0] != 0).any() and (want[2] >= 0).any() and (want[3] != 0).any()
    print(f"\n{len(ids)} crops: C++ {t_c * 1e3:.0f} ms, Python {t_p * 1e3:.0f} ms ({t_p / t_c:.0f}x)")
