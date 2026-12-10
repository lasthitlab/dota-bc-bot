"""OpenMP C++17 host-CPU expander for WholeStream (drop-in fast replacement for XLA CPU expand_host)."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dotabc.consts import (
    ATTACK_ACTS, BOUNTY_PERIOD, LAGE_CAP, MAXU, NF, NG, NGROUND, NSPOT, NTYPE,
    POWER_PERIOD, RUNE_ENT, WAVE_PERIOD,
)
from dotabc.data import features as inputs
from dotabc.data import streams as _streams

_LIB: ctypes.CDLL | None = None
_LIB_FAILED: bool = False


class _TablePtrs(ctypes.Structure):
    _fields_ = [
        ("cnt", ctypes.c_void_p),
        ("tk", ctypes.c_void_p),
        ("tn", ctypes.c_void_p),
        ("rs", ctypes.c_void_p),
        ("rl", ctypes.c_void_p),
        ("base", ctypes.c_void_p),
        ("mode", ctypes.c_void_p),
        ("ev", ctypes.c_void_p),
        ("d8", ctypes.c_void_p),
        ("C", ctypes.c_int32),
        ("nkeys", ctypes.c_int32),
    ]


class _ExpandCfg(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int32),
        ("T", ctypes.c_int32),
        ("nb", ctypes.c_int32),
        ("world", ctypes.c_int32),
        ("MAXU", ctypes.c_int32),
        ("NF", ctypes.c_int32),
        ("NG", ctypes.c_int32),
        ("NGROUND", ctypes.c_int32),
        ("NSPOT", ctypes.c_int32),
        ("NTYPE", ctypes.c_int32),
        ("NSLOT", ctypes.c_int32),
        ("NA", ctypes.c_int32),
        ("KMOD", ctypes.c_int32),
        ("THEM_R", ctypes.c_int32),
        ("RUNE_ENT", ctypes.c_int32),
        ("att0", ctypes.c_int32),
        ("att1", ctypes.c_int32),
        ("att2", ctypes.c_int32),
        ("n_beh", ctypes.c_int32),
        ("n_ab_bits", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("mod_words", ctypes.c_int32),
        ("aura_kind", ctypes.c_int32),
        ("LAGE_CAP", ctypes.c_float),
        ("WAVE_PERIOD", ctypes.c_float),
        ("POWER_PERIOD", ctypes.c_float),
        ("BOUNTY_PERIOD", ctypes.c_float),
    ]


def _cpu_fingerprint() -> str:
    """Short stable fingerprint of the host CPU (arch + model/flags) so -march=native .so files never collide on shared cache dirs."""
    parts = [platform.machine()]
    try:
        for ln in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if ln.startswith(("model name", "flags", "Features")):
                parts.append(ln.split(":", 1)[-1].strip())
                if len(parts) >= 3:
                    break
    except OSError:
        parts.append(platform.processor() or "unknown")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:10]


def _warn_fallback(reason: str) -> None:
    msg = (
        f"[dotabc.expand_cpu] WARNING: C++ host expander unavailable ({reason}); "
        "falling back to XLA CPU expand_host (~33x slower on TPU). Install g++/clang++ to enable fast path."
    )
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


_LIB_LOCK = threading.Lock()


def get_lib() -> ctypes.CDLL | None:
    """Compile (once, cached by source + CPU fingerprint hash) and load `_expand_cpu.so` (thread-safe)."""
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        return _get_lib()


def _get_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_FAILED
    if _LIB is not None:
        return _LIB
    if _LIB_FAILED:
        return None
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        _LIB_FAILED = True
        _warn_fallback("no g++ or clang++ found in PATH")
        return None
    src = Path(__file__).with_name("_expand_cpu.cpp")
    if not src.is_file():
        _LIB_FAILED = True
        _warn_fallback(f"missing source file {src}")
        return None
    src_h = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cpu_h = _cpu_fingerprint()
    cache_dir = Path(os.environ.get("DOTABC_CACHE_DIR", Path(tempfile.gettempdir()) / "dotabc_cpp_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    so = cache_dir / f"expand_cpu_{src_h}_{cpu_h}.so"
    if not so.is_file():
        tmp = cache_dir / f".expand_cpu_{src_h}_{cpu_h}.{os.getpid()}.so"
        cmd = [cxx, "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-fopenmp", str(src), "-o", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            # Fallback without -march=native
            cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp", str(src), "-o", str(tmp)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                _LIB_FAILED = True
                _warn_fallback(f"compiler exited {r.returncode}: {r.stderr.strip()[:200]}")
                return None
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.expand_cpu_f.argtypes = [
        ctypes.POINTER(_ExpandCfg),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(_TablePtrs), ctypes.POINTER(_TablePtrs), ctypes.POINTER(_TablePtrs),
        ctypes.POINTER(_TablePtrs), ctypes.POINTER(_TablePtrs),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.expand_cpu_f.restype = None
    lib.gather_runs_f.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int64,
    ]
    lib.gather_runs_f.restype = ctypes.c_int32
    lib.items_crops_f.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p] + \
        [ctypes.c_int32] * 6 + [ctypes.c_void_p] * 4
    lib.items_crops_f.restype = None
    lib.f32_to_f16_f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.f32_to_f16_f.restype = None
    lib.zstd_available_f.argtypes = []
    lib.zstd_available_f.restype = ctypes.c_int
    lib.zstd_frames_f.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64, ctypes.c_int]
    lib.zstd_frames_f.restype = ctypes.c_int64
    lib.zstd_ddict_f.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    lib.zstd_ddict_f.restype = ctypes.c_void_p
    lib.zstd_ddict_free_f.argtypes = [ctypes.c_void_p]
    lib.zstd_ddict_free_f.restype = None
    _LIB = lib
    return _LIB


def zstd_ddict(buf: Any, by_ref: bool = False) -> int:
    """A digested zstd dictionary for zstd_frames (an address; free it with zstd_ddict_free), or 0 without the
    C++ helper or libzstd. by_ref: it refers to buf's memory (which must outlive it) instead of a copy."""
    lib = get_lib()
    if lib is None or not lib.zstd_available_f():
        return 0
    b = np.frombuffer(buf, np.uint8)
    return int(lib.zstd_ddict_f(b.ctypes.data, len(b), int(by_ref)) or 0)


def zstd_ddict_free(h: int) -> None:
    if h:
        get_lib().zstd_ddict_free_f(h)


def zstd_frames(src: np.ndarray, srcsz: np.ndarray, dst: np.ndarray, dstsz: np.ndarray, threads: int,
                ddict: np.ndarray | None = None) -> bool:
    """Decompress n zstd frames (uint64 addresses + int64 sizes; ddict: each frame's zstd_ddict, 0 none) into place
    with the C++ helper (OpenMP + the system libzstd, GIL released). False when the helper or libzstd is unavailable
    (the caller falls back)."""
    lib = get_lib()
    if lib is None or not lib.zstd_available_f():
        return False
    a = [np.ascontiguousarray(x, t) for x, t in ((src, np.uint64), (srcsz, np.int64), (dst, np.uint64), (dstsz, np.int64))]
    dd = None if ddict is None else np.ascontiguousarray(ddict, np.uint64)
    assert dd is None or len(dd) == len(a[0])
    r = lib.zstd_frames_f(*(x.ctypes.data for x in a), None if dd is None else dd.ctypes.data, len(a[0]), int(threads))
    if r != 0:
        raise RuntimeError(f"zstd: frame {r - 1} of {len(a[0])} failed to decompress to its size")
    return True


def expand_packed_cpp(
    P: dict[str, Any],
    T: int,
    tabs: dict[str, np.ndarray],
    div: np.ndarray,
    *,
    world: bool,
    bitpack_mods: bool = False,
) -> tuple[np.ndarray, ...]:
    """Expand unpacked P dict into the 11 host NumPy arrays (already sliced to L = T - 1 steps).

    When `bitpack_mods=True`, slots (4, 5, 6) are `(mod_bits uint32[n,L,MAXU,W], mf_sum bf16[n,L,MAXU,3], dummy int8[n,1])`
    instead of legacy `(MI, MR, MS)` int16, eliminating the 32ms on-TPU bitpack bottleneck.
    """
    import ml_dtypes

    lib = get_lib()
    if lib is None:
        raise RuntimeError("C++ expand_cpu library unavailable")

    n = int(P["meta"]["hi"].shape[0])
    L = T - 1
    nb = int(P["cnt"]["u"].shape[0])
    keep_refs: list[np.ndarray] = []

    def _c(arr: Any, dt: Any) -> int:
        a = np.ascontiguousarray(arr, dtype=dt)
        keep_refs.append(a)
        return a.ctypes.data

    def _mk_tbl(k: str) -> _TablePtrs:
        keys, cols = _streams.TABLES[k]
        return _TablePtrs(
            cnt=_c(P["cnt"][k], np.int32),
            tk=_c(P[f"{k}.tk"], np.int32),
            tn=_c(P[f"{k}.tn"], np.int32),
            rs=_c(P[f"{k}.rs"], np.int32),
            rl=_c(P[f"{k}.rl"], np.int32),
            base=_c(P[f"{k}.base"], np.int32),
            mode=_c(P[f"{k}.mode"], np.uint8),
            ev=_c(P[f"{k}.ev"], np.int32),
            d8=_c(P[f"{k}.d8"], np.int8),
            C=len(cols),
            nkeys=len(keys),
        )

    tu, tm, ta, tg, th = (_mk_tbl(k) for k in ("u", "m", "a", "g", "h"))
    bits = np.ascontiguousarray(tabs["bits"], dtype=np.float32)
    t2 = np.ascontiguousarray(tabs["t2"], dtype=np.float32)
    keep = np.ascontiguousarray(tabs["keep"], dtype=np.uint8)
    cell = np.ascontiguousarray(tabs["cell"], dtype=np.float32)
    div_f = np.ascontiguousarray(div, dtype=np.float32)
    n_keep = int(keep.shape[0])
    if bitpack_mods:
        if inputs.KEEP is not None:
            keep_ids = np.array([0] + sorted(inputs.KEEP), dtype=np.int32)
            sub_lut = np.zeros(n_keep, dtype=np.int32)
            valid = keep_ids < n_keep
            sub_lut[keep_ids[valid]] = np.arange(len(keep_ids), dtype=np.int32)[valid]
            n_sub = len(keep_ids)
        else:
            sub_lut = np.arange(n_keep, dtype=np.int32)
            n_sub = n_keep
        mod_words = (n_sub + 31) // 32
        kind_lut = np.zeros(n_keep, dtype=np.int32)
        if inputs.KINDS:
            k_n = min(n_keep, len(inputs.KIND))
            kind_lut[:k_n] = np.asarray(inputs.KIND[:k_n], dtype=np.int32)
        aura_kind = (inputs.KINDS.index("aura") + 1) if ("aura" in inputs.KINDS) else 0
    else:
        sub_lut = np.zeros(1, dtype=np.int32)
        kind_lut = np.zeros(1, dtype=np.int32)
        mod_words = 0
        aura_kind = 0
    keep_refs.extend([bits, t2, keep, sub_lut, kind_lut, cell, div_f])

    FA = 19 + int(bits.shape[2])
    bf16 = np.dtype(ml_dtypes.bfloat16)
    X = np.empty((n, L, MAXU, NF), dtype=bf16)
    G = np.empty((n, L, NG), dtype=np.float32)
    M = np.empty((n, L, MAXU), dtype=bool)
    ENT = np.empty((n, L, MAXU), dtype=np.int16)
    if bitpack_mods:
        MI = np.empty((n, L, MAXU, mod_words), dtype=np.uint32)
        MR = np.empty((n, L, MAXU, 3), dtype=bf16)
        MS = np.zeros((n, 1), dtype=np.int8)
    else:
        MI = np.empty((n, L, MAXU, inputs.KMOD), dtype=np.int16)
        MR = np.empty((n, L, MAXU, inputs.KMOD), dtype=np.int16)
        MS = np.empty((n, L, MAXU, inputs.KMOD), dtype=np.int16)
    A = np.empty((n, L, _streams.NA, FA), dtype=bf16)
    AI = np.empty((n, L, _streams.NA), dtype=np.int32)
    AM = np.empty((n, L, _streams.NA), dtype=bool)
    HI = np.array(P["meta"]["hi"], copy=True)

    cfg = _ExpandCfg(
        n=n, T=T, nb=nb, world=int(bool(world)),
        MAXU=MAXU, NF=NF, NG=NG, NGROUND=NGROUND, NSPOT=NSPOT, NTYPE=NTYPE,
        NSLOT=_streams.NSLOT, NA=_streams.NA, KMOD=inputs.KMOD,
        THEM_R=_streams.THEM_R, RUNE_ENT=RUNE_ENT,
        att0=ATTACK_ACTS[0], att1=ATTACK_ACTS[1], att2=ATTACK_ACTS[2],
        n_beh=int(bits.shape[2]), n_ab_bits=int(bits.shape[1]), n_keep=n_keep,
        mod_words=mod_words, aura_kind=aura_kind,
        LAGE_CAP=float(LAGE_CAP), WAVE_PERIOD=float(WAVE_PERIOD),
        POWER_PERIOD=float(POWER_PERIOD), BOUNTY_PERIOD=float(BOUNTY_PERIOD),
    )

    lib.expand_cpu_f(
        ctypes.byref(cfg),
        _c(P["blk"]["c"], np.int32),
        _c(P["blk"]["base"], np.int32),
        _c(P["blk"]["mf"], np.int32),
        _c(P["blk"]["s0"], np.int32),
        _c(P["meta"]["hi"], np.int32),
        _c(P["meta"]["rad"], np.int32),
        ctypes.byref(tu), ctypes.byref(tm), ctypes.byref(ta), ctypes.byref(tg), ctypes.byref(th),
        div_f.ctypes.data, bits.ctypes.data, t2.ctypes.data, keep.ctypes.data,
        sub_lut.ctypes.data, kind_lut.ctypes.data, cell.ctypes.data,
        X.ctypes.data, G.ctypes.data, M.ctypes.data, ENT.ctypes.data,
        MI.ctypes.data, MR.ctypes.data, MS.ctypes.data,
        A.ctypes.data, AI.ctypes.data, AM.ctypes.data,
    )
    return (X, G, M, ENT, MI, MR, MS, A, AI, AM, HI)
