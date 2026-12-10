"""Behaviour cloning on a whole-game conversion, then the export of the best (validation) parameters.

    python scripts/train.py --config configs/w64.json --data DIR --steps 20000 --out out/model.txt --metrics out/m.json

(`python -m dotabc.training.train` takes the same arguments.) The split is the stored one (episodes.json split / fold:
dotabc.data.stored_split). Training runs `steps` AdamW updates (linear warmup, cosine decay) on batches of `batch`
crops, evaluates the validation crops every `eval_every` updates and keeps the best; at the end it reports the test
crops (overall and by POV hero) and writes, beside --out: model.txt (the policy), model_inputs.txt (vocab hash,
abilities, KV rows, modifiers), model_items.txt (the item head). docs/training.md has the loss and the outputs in
detail.

The pieces, top-down: train() = load_data() -> fit(); fit() builds the loss (make_loss), the batch feed (Feed) and the
evaluator (make_evaluator), runs the update loop and calls export().
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import json
import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from dotabc.training import export as export_
from dotabc.data import features as inputs
from dotabc.models import attention as kernel, policy as model
from dotabc.common import flat_fields, parse_config, print0
from dotabc.consts import ABILITIES, BOUNTY_PERIOD, LAYOUT_VERSION, NSPOT_G, NTYPE, RADII
from dotabc.models.policy import LABEL_MASKED, Cap, MidLanePolicy, ModelArgs, cast_label_ok, cast_none_mask

Array = Any   # a numpy or jax array

MOD_SUBSET = Path(__file__).resolve().parents[2] / "configs" / "modifier_inputs.json"
SINCE_CAP = 30
EB = 64                 # the evaluation batch
EVAL_HOLD, EVAL_BLOCK = 4096, 512   # eval sets up to EVAL_HOLD crops stay on the device; larger ones stream by blocks
CAP_ROUND = 8192        # token capacities are rounded up to this, so few batch shapes compile
TRAIN_PARQUETS = ("items.parquet", "item_labels.parquet", "vecs.parquet")   # the side tables training reads


@dataclass
class TrainArgs:
    """A training run: the data, the outputs, the network and the optimisation.

    Attributes:
        data: the raw data: a directory (or gs:// prefix) of packs (dotabc.data.pack), or store directories,
            comma-joined.
        out: the weight file to write (model.txt); its companions go beside it.
        metrics: a JSON of the run's metrics.
        model: the network's shape (ModelArgs).
        batch: crops per update.
        stream_chunk: batches expanded on the device at a time.
        steps: AdamW updates.
        lr: the peak learning rate; default min(2e-3, 2e-3 * 128 / width).
        adamw: decoupled weight decay; default min(0.5, 18 / (lr * steps)).
        warmup: linear warmup updates; default min(steps / 20, 1000).
        eval_every: the validation interval in updates; default steps / 22.
        seed: the parameter init and shuffle seed.
        val_fold: the validation crops: split train, this fold.
        val_max: at most this many validation crops (whole matches).
        kv_sets: NAME=BUILD,..: the static KV set of each game build (dota-tables' dotatables/tables/builds/BUILD, or a directory of
            the same files; an episode's set: meta.json ep_meta kvs); the last is the export's.
        mod_vocab: the modifier subset.
        cast_weight: the cast heads' weight in the loss.
        hist: context steps before each 256-step loss window (-1 whole games).
        frame: the coordinate frame of the inputs: lane or world.
        expand: where streams.expand runs: auto (host CPU on TPU, device on GPU/CPU), device, or host.
        aux: comma-separated auxiliary tasks (uhpd, uhp, trade, act, or all), optionally with '=weight'.
        aux_weight: default loss weight for auxiliary tasks without an explicit '=weight'.
        aux_detach: stop gradients from auxiliary heads into the policy backbone (representation probe).
        aux_linear: use linear auxiliary heads instead of 1-hidden-layer MLPs.
        aux_anneal: if > 0 (e.g. 0.85), linearly anneal auxiliary backbone gradient scale to 0 after this fraction of steps.
        schedule: learning-rate schedule ('cosine', 'wsd' constant plateau, or 'cooldown' linear decay).
        save_at: comma-separated update counts at which to save resumable (p, st, u) checkpoints.
        resume: path to a saved checkpoint (.pkl) to resume parameters and optimiser state from.
        train_packs: if > 0, restrict training crops to the first N packs while keeping val/test on all packs.
        cache_dir: where packs from --data / --labels are copied and memory-mapped from: "auto" (in place on a local
            disk; /dev/shm on Colab; $TMPDIR on clusters; else ~/.cache/dotabc), "none" (in place), or a directory.
            Copies are kept, so later runs on the machine start at once.
        eval_test: whether to run the final test evaluation pass after training.
    """

    data: str | None = None
    out: Path | None = None
    metrics: Path | None = None
    model: ModelArgs = field(default_factory=ModelArgs)
    batch: int = 64
    stream_chunk: int = 4
    steps: int | None = None
    lr: float | None = None
    adamw: float | None = None
    warmup: int | None = None
    eval_every: int | None = None
    seed: int = 0
    val_fold: int = 1
    val_max: int = 2048
    kv_sets: str = "A=6987,B=6997"
    mod_vocab: Path = MOD_SUBSET
    cast_weight: float = 1.0
    hist: int = 0
    frame: str = "lane"
    labels: str | None = None
    expand: str = "auto"
    aux: str = ""
    aux_weight: float = 0.1
    aux_detach: bool = False
    aux_linear: bool = False
    aux_anneal: float = 0.0
    schedule: str = "cosine"
    save_at: str = ""
    resume: Path | None = None
    train_packs: int = 0
    cache_dir: str = "auto"
    eval_test: bool = True

    def resolved(self) -> "TrainArgs":
        """A copy with the schedule defaults (lr, adamw, warmup, eval_every) filled in.

        Returns:
            The resolved arguments.
        """
        lr = self.lr if self.lr is not None else min(2e-3, 2e-3 * 128 / self.model.width)
        adamw = self.adamw if self.adamw is not None else min(0.5, 18 / (lr * self.steps))
        warmup = self.warmup if self.warmup is not None else (0 if self.schedule == "cooldown" else min(self.steps // 20, 1000))
        eval_every = self.eval_every if self.eval_every is not None else max(self.steps // 22, 1)
        ma = dataclasses.replace(self.model, tattn_heads=model.resolve_tattn_heads(self.model.core_width or self.model.width, self.model.tattn_heads))
        return dataclasses.replace(self, model=ma, lr=lr, adamw=adamw, warmup=warmup, eval_every=eval_every)

    def flat(self) -> dict[str, Any]:
        """Every leaf field in flag order (the model's fields in place of `model`).

        Returns:
            {field name: value}.
        """
        src = {**vars(self.model), **{k: v for k, v in vars(self).items() if k != "model"}}
        return {k: src[k] for k in flat_fields(TrainArgs)}


CHOICES = {"attn": model.ATTN_FLAGS, "layout": model.LAYOUT_FLAGS, "frame": ("lane", "world"),
           "expand": ("auto", "device", "host"),
           "core_moe": ("none", "hero_r16_both", "swiglu4x", "swiglu6x", "swiglu8x"),
           "schedule": ("cosine", "wsd", "cooldown")}


def parse_args(argv: Sequence[str] | None = None) -> TrainArgs:
    """TrainArgs from `--config FILE.json` (field values) and flags (which override it).

    Args:
        argv: the command-line arguments (default sys.argv[1:]).

    Returns:
        The arguments; data and steps are required.
    """
    return parse_config(TrainArgs, argv, "dotabc.training.train", __doc__, CHOICES, required=("data", "steps"))


# ------------------------------------------------------------------------------------------------------------- data

def steps_since_click(Yt: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Steps since the last order, capped at SINCE_CAP (the act gate's hazard baseline).

    Args:
        Yt: [crops, L] int, the type label (0 noop).
        V: [crops, L] bool, valid steps.

    Returns:
        [crops, L] int64.
    """
    E_, T_ = Yt.shape
    t = np.broadcast_to(np.arange(T_), (E_, T_))
    last = np.where((Yt != 0) & V, t, -10 ** 6)
    prev = np.concatenate([np.full((E_, 1), -10 ** 6), np.maximum.accumulate(last, 1)[:, :-1]], 1)
    return np.minimum(t - prev, SINCE_CAP).astype(np.int64)


@dataclass
class Data:
    """The loaded crops and their host-side labels.

    Attributes:
        stream: the loader (dotabc.data.WholeStream).
        M: [crops, L, MAXU] bool, present unit slots.
        Yt: [crops, L] int, the type label.
        Yg: [crops, L] int, the attack target label (-1 none; -1 on cast steps).
        Yc: [crops, L] int, the move cell label (-1 none).
        V: [crops, L] bool, valid label steps.
        E: the crops' episode records.
        Ys: [crops, L] int, the cast slot label (-1 none).
        Yu: [crops, L] int, the cast unit label.
        Yq: [crops, L] int, the cast cell label.
        NMP: [crops] int64, (unit, modifier) pairs per crop.
        IT: the item arrays per crop (I, D, YL, MM).
        attn: the resolved attention kernel mode.
    """

    stream: Any
    M: np.ndarray | None
    Yt: np.ndarray | None
    Yg: np.ndarray | None
    Yc: np.ndarray | None
    V: np.ndarray | None
    E: list[dict]
    Ys: np.ndarray | None
    Yu: np.ndarray | None
    Yq: np.ndarray | None
    NMP: np.ndarray
    IT: Any
    attn: str
    small: Any = None
    TOK: np.ndarray | None = None
    UNI: np.ndarray | None = None
    has_valid: np.ndarray | None = None


def load_data(a: TrainArgs, t0: float) -> Data:
    """Load the conversion, its labels and the item arrays (the input settings are applied at load time).

    Args:
        a: the resolved arguments.
        t0: the run's start time (for the log).

    Returns:
        The loaded data.
    """
    import jax
    from dotabc.data import dataset as data
    inputs.set_subset(a.mod_vocab)
    inputs.set_kv_sets(a.kv_sets)
    from dotabc.data import pack
    # the cache holds what training reads: of the side tables (parquet) only TRAIN_PARQUETS, of the small labels
    # only this frame's (a new upstream table stays out until training reads it and it is added here)
    other = "lane" if a.frame == "world" else "world"
    drop = lambda n: (n.endswith(".parquet") and n not in TRAIN_PARQUETS) or n.startswith(f"sm_{other}.")
    local = lambda src: (str(pack.materialize(src, a.cache_dir, drop=drop, tag=f"train-{a.frame}", log=print0))
                         if src and "," not in src and (src.startswith("gs://") or (Path(src).is_dir() and any(
                             pack.is_pack(c) for c in Path(src).iterdir()))) else src)
    stream = data.WholeStream(local(a.data), a.frame == "world", a.hist, labels=local(a.labels) if a.labels else None)
    E = stream.E
    assert stream.item_dirs, "the conversion has no items.parquet / item_labels.parquet"
    t_it = time.time()
    IT = inputs.LazyItems(stream.item_dirs, stream.C, stream.L, max(e_["steps"] for e_ in stream.G))
    n_uses = len(IT.items.lab.rows)
    print0(f"items: lazy ({len(IT.items.spans)} eps with spans, {n_uses} uses) in {time.time() - t_it:.1f} s")

    if stream.lazy_small is not None:
        t_s = time.time()
        sum_cache: Path | None = None
        if getattr(stream, "_label_stores", None):
            lbl_root = stream._label_stores[0].path.parent
            sum_cache = lbl_root / f"_startup_summary_{a.frame}_h{a.hist}_{len(stream._label_stores)}_{len(E)}.npz"
        loaded_cache = False
        if sum_cache is not None and sum_cache.is_file():
            try:
                with np.load(sum_cache) as z:
                    TOK, UNI, NMP = z["TOK"], z["UNI"], z["NMP"]
                    has_valid, has_gap = z["has_valid"], bool(z["has_gap"])
                loaded_cache = True
            except Exception:
                loaded_cache = False
        if not loaded_cache:
            TOK, UNI, NMP, has_valid, has_gap = stream.lazy_small.startup_summary()
            if sum_cache is not None:
                try:
                    tmp_s = sum_cache.with_name(f".{sum_cache.name}.tmp.{os.getpid()}.npz")
                    np.savez(tmp_s, TOK=TOK, UNI=UNI, NMP=NMP, has_valid=has_valid, has_gap=np.bool_(has_gap))
                    os.replace(tmp_s, sum_cache)
                except OSError:
                    pass
        dummy_m = np.ones((1, 3, 1), bool)
        if has_gap:
            dummy_m[0, 1, 0] = False
        attn = kernel.select(a.model.attn, jax.default_backend(), dummy_m)
        src_tag = "cached" if loaded_cache else "scanned"
        print0(f"lazy_small: {len(E)} crops summary ({src_tag}, has_gap={has_gap}, valid_crops={int(has_valid.sum())}) "
               f"in {time.time() - t_s:.1f} s (total load {time.time() - t0:.1f} s)")
        return Data(stream, None, None, None, None, None, E, None, None, None, NMP, IT, attn,
                    small=stream.lazy_small, TOK=TOK, UNI=UNI, has_valid=has_valid)

    M, Yt, Yg, Yc, V0, _ = stream.small()
    Ys, Yu, Yq, _, NMP, _ = stream.cast_small
    attn = kernel.select(a.model.attn, jax.default_backend(), M)
    V0 = V0 & ~((Yt == 4) & (Ys < 0))    # a cast click with no cast label (an item, a talent): no label
    Yg = np.where(Yt == 4, -1, Yg)
    print0(f"casts labelled {int((Ys >= 0).sum())} (unit {int((Yu >= 0).sum())}, point {int((Yq >= 0).sum())}); "
           f"{len(E)} crops in {time.time() - t0:.0f} s")
    return Data(stream, M, Yt, Yg, Yc, V0, E, Ys, Yu, Yq, NMP, IT, attn)


class Capacities:
    """Static capacities (tokens, modifier pairs, unit rows) of batches of crops: the batch's own count or a floor
    of mean + 4.5 sd for the batch size, whichever is larger, rounded up to CAP_ROUND.

    Args:
        M: [crops, L, MAXU] bool, present unit slots.
        NMP: [crops] int64, (unit, modifier) pairs per crop.
    """

    def __init__(self, M: np.ndarray | None, NMP: np.ndarray, TOK: np.ndarray | None = None, UNI: np.ndarray | None = None):
        if TOK is not None and UNI is not None:
            self.TOK = TOK.astype(np.int64, copy=False)
            self.UNI = UNI.astype(np.int64, copy=False)
        else:
            assert M is not None
            self.UNI = M.reshape(len(M), -1).sum(1).astype(np.int64)
            self.TOK = (M.shape[1] + self.UNI).astype(np.int64)
        self.NMP = NMP
        self._ms = {k: (float(v.mean()), float(v.std()))
                    for k, v in (("tok", self.TOK), ("pair", NMP), ("unit", self.UNI))}

    @staticmethod
    def round(need: int) -> int:
        """need rounded up to a multiple of CAP_ROUND."""
        return int(-(-int(need) // CAP_ROUND) * CAP_ROUND)

    def floor(self, n: int, kind: str = "tok") -> int:
        """The typical-batch floor for n crops: n mean + 4.5 sqrt(n) sd of `kind` (tok, pair or unit)."""
        m_, s_ = self._ms[kind]
        return int(n * m_ + 4.5 * math.sqrt(n) * s_)

    def cap(self, tok_need: int, rows: Array, n: int | None = None) -> Cap:
        """The Cap of a batch.

        Args:
            tok_need: the token count to fit.
            rows: [..., n] crop ids (the batches' rows).
            n: the batch size (default rows' last dimension).

        Returns:
            The token / pair / unit capacities.
        """
        n_ = np.shape(rows)[-1] if n is None else n
        P_ = self.round(max(int(self.NMP[np.asarray(rows)].sum(-1).max()), self.floor(n_, "pair"), 1))
        U_ = self.round(max(int(self.UNI[np.asarray(rows)].sum(-1).max()), self.floor(n_, "unit"), 1))
        return Cap(self.round(tok_need), P_, U_)

    def need(self, ids: np.ndarray, batch: int) -> int:
        """The token count a chunk's batches must fit: its largest batch, at least the floor."""
        return max(self.TOK[ids].reshape(-1, batch).sum(1).max(), self.floor(batch))


MAX_INFLIGHT = int(os.environ.get("DOTABC_MAX_INFLIGHT", "2"))   # chunks dispatched ahead of the device, at most


class _SeqPerm:
    """Marker for contiguous batch order 0..nb*bs-1 (lets make_epoch scan reshaped slices without jnp.take gather)."""
    __slots__ = ("shape",)
    def __init__(self, nb: int, bs: int):
        self.shape = (nb, bs)


class FeedProf:
    """Stage timers of `Feed.segments` (off unless the environment asks; docs/training.md "Feed profiling").

    DOTABC_PROF=N prints the stages' mean ms a chunk every N chunks; DOTABC_PROF_SYNC=1 also blocks on each chunk's
    transfer and loss (h2d and step are then real durations, at the cost of the overlap); DOTABC_PROF_BENCH=1 runs
    one-shot isolated ceilings on the first chunk (pack, expand by OpenMP thread count, transfer, step).
    """

    KEYS = ("frames", "pack", "expand", "put_wait", "get_wait", "h2d", "body")

    def __init__(self) -> None:
        self.every = int(os.environ.get("DOTABC_PROF", "0") or 0)
        self.sync = os.environ.get("DOTABC_PROF_SYNC", "0") == "1"
        self.bench = os.environ.get("DOTABC_PROF_BENCH", "0") == "1"
        self.bench_step = self.bench
        self.on = self.every > 0
        self._reset()

    def _reset(self) -> None:
        self.t = dict.fromkeys(self.KEYS, 0.0)
        self.chunks = self.batches = self.nbytes = 0
        self.t0 = time.perf_counter()

    def add(self, key: str, dt: float) -> None:
        self.t[key] += dt

    def tick(self, batches: int, nbytes: int) -> None:
        """A chunk went through the consumer: count it and print the window when it is full."""
        self.chunks += 1
        self.batches += batches
        self.nbytes += nbytes
        if not self.on or self.chunks < self.every:
            return
        wall = time.perf_counter() - self.t0
        ms = " ".join(f"{k} {1e3 * v / self.chunks:.1f}" for k, v in self.t.items())
        print0(f"prof: {self.chunks} chunks {self.batches / wall:.2f} upd/s wall {1e3 * wall / self.chunks:.1f} ms/chunk | "
               f"{ms} | {self.nbytes / self.chunks / 2 ** 20:.1f} MiB/chunk {self.nbytes / wall / 2 ** 20:.0f} MiB/s"
               f"{' (sync)' if self.sync else ''}")
        self._reset()


def prof_step_breakdown(loss_fn: Callable, run_chunk: Callable, p: Any, st: Any, D: tuple, cap: Any, bs: int,
                        nit: int, has_aux: bool) -> None:
    """Where one update's device time goes (DOTABC_PROF_STEP=1): forward and gradient timed with parts stubbed out.

    Each variant re-jits the loss on one batch with a part of the model replaced by a cheap stand-in of the same
    output shape; the baseline minus the variant is that part's cost (forward, and forward + backward).
    """
    import jax
    import jax.numpy as jnp
    from dotabc.models import policy as pol

    def timed(fn: Callable, args: tuple, reps: int = 10) -> tuple[float, float, float]:
        t_ = time.perf_counter()
        jax.block_until_ready(fn(*args))
        tc = time.perf_counter() - t_
        ts = []
        for _ in range(reps):
            t_ = time.perf_counter()
            jax.block_until_ready(fn(*args))
            ts.append(time.perf_counter() - t_)
        return min(ts), sorted(ts)[len(ts) // 2], tc

    def measure(name: str, batch: tuple) -> tuple[float, float]:
        f_fwd = jax.jit(lambda p_, *b: loss_fn(p_, *b, cap=cap)[0])
        f_grd = jax.jit(lambda p_, *b: jax.value_and_grad(lambda q: loss_fn(q, *b, cap=cap)[0])(p_))
        fw, fwm, fwc = timed(f_fwd, (p, *batch))
        gr, grm, grc = timed(f_grd, (p, *batch))
        print0(f"prof-step: {name:<34s} fwd {1e3 * fw:7.2f} ms (med {1e3 * fwm:7.2f})  fwd+bwd {1e3 * gr:7.2f} ms "
               f"(med {1e3 * grm:7.2f})  [compile {fwc:.0f}+{grc:.0f} s]")
        return fw, gr

    @contextlib.contextmanager
    def patched(obj: Any, name: str, new: Any):
        old = getattr(obj, name)
        setattr(obj, name, new)
        try:
            yield
        finally:
            setattr(obj, name, old)

    B1 = tuple(x[:bs] for x in D)
    print0(f"prof-step: one batch of {bs} crops, leaves {[tuple(x.shape[1:]) for x in B1[:3]]}, cap {int(cap)}")
    r1 = run_chunk.__wrapped__ if hasattr(run_chunk, "__wrapped__") else run_chunk
    t1 = timed(lambda: r1(p, st, _SeqPerm(1, bs), B1, cap)[2], ())
    print0(f"prof-step: {'full update (grad + adam), 1 batch':<34s} {1e3 * t1[0]:7.2f} ms (med {1e3 * t1[1]:7.2f})")
    nb = D[0].shape[0] // bs
    if nb > 1:
        tn = timed(lambda: r1(p, st, _SeqPerm(nb, bs), D, cap)[2], (), 5)
        print0(f"prof-step: {f'full update, scan of {nb} batches':<34s} {1e3 * tn[0] / nb:7.2f} ms/update (chunk {1e3 * tn[0]:.1f} ms)")
    base = measure("baseline", B1)

    def run(name: str, ctx: list, batch: tuple = B1) -> None:
        try:
            with contextlib.ExitStack() as es:
                for c in ctx:
                    es.enter_context(c)
                fw, gr = measure(name, batch)
            print0(f"prof-step:   -> saves fwd {1e3 * (base[0] - fw):7.2f} ms, fwd+bwd {1e3 * (base[1] - gr):7.2f} ms "
                   f"({100 * (base[1] - gr) / base[1]:.0f}% of the gradient step)")
        except Exception as e:   # a stub that does not fit this configuration: skip it
            print0(f"prof-step: {name}: skipped ({type(e).__name__}: {str(e)[:200]})")

    def core_id(self, s_, M, band, attn="einsum"):
        return pol.rms_norm(s_, self.tln[...])

    def attend_id(q, k, v, ok, n, mode, band):
        return v

    def spatial_id(self, hg, hu, M_mask, dtype=None):
        dt = dtype or jnp.float32
        B_, T_, _, W_ = hu.shape
        lat = jnp.broadcast_to(hg[:, :, None, :].astype(dt), (B_, T_, self.latents, W_))
        return jnp.concatenate([hg.astype(dt), hu.max(2).astype(dt), lat.reshape(B_, T_, self.latents * W_)], -1), hu

    def item_zero(ih, core, *a_, **k_):
        z = 0.0 * core.sum()
        return z, z, z, z

    run("no temporal core (identity)", [patched(pol.TemporalCore, "__call__", core_id)])
    run("core without attention kernel", [patched(kernel, "attend", attend_id)])
    run("no fast10 spatial hops", [patched(pol.Fast10SpatialEncoder, "__call__", spatial_id)])
    run("no item loss head", [patched(inputs, "item_loss", item_zero)])
    run("no core + no spatial + no item", [patched(pol.TemporalCore, "__call__", core_id),
                                           patched(pol.Fast10SpatialEncoder, "__call__", spatial_id),
                                           patched(inputs, "item_loss", item_zero)])
    if not has_aux and inputs.KEEP is not None:
        i0 = 3 + 5 + nit   # ABM[0] = MI in the batch tuple
        keep_ = np.array([0] + sorted(inputs.KEEP), np.int32)

        @jax.jit
        def bitpack(MI, MR, MS, M):
            MI_ = MI.astype(jnp.int32)
            on = (MI_ > 0) & M[..., None]
            sub_ = np.zeros(max(len(inputs.KIND), int(keep_.max()) + 1), np.int32)
            sub_[keep_] = np.arange(len(keep_))
            m_idx = jnp.asarray(sub_)[MI_]
            ki = jnp.asarray(inputs.KIND)[MI_] if inputs.KINDS else None
            mf = (inputs.mod_features(MR, MS, jnp, ki) * on.astype(jnp.float32)[..., None]).sum(-2)
            n_words = (len(keep_) + 31) // 32
            m_u = m_idx.astype(jnp.uint32)
            w_idx, b_msk = m_u >> jnp.uint32(5), jnp.uint32(1) << (m_u & jnp.uint32(31))
            bits = jnp.stack([jnp.bitwise_or.reduce(jnp.where((w_idx == wi) & on, b_msk, jnp.uint32(0)), axis=-1)
                              for wi in range(n_words)], -1)
            return bits, mf.astype(jnp.bfloat16)
        try:
            bits, mf = jax.block_until_ready(bitpack(B1[i0], B1[i0 + 1], B1[i0 + 2], B1[2]))
            tb = timed(bitpack, (B1[i0], B1[i0 + 1], B1[i0 + 2], B1[2]))
            print0(f"prof-step: {'modifier bitpack alone':<34s} {1e3 * tb[0]:7.2f} ms (bits {tuple(bits.shape)} uint32)")
            run("modifiers pre-bitpacked (host)", [], (*B1[:i0], bits, mf, *B1[i0 + 2:]))
        except Exception as e:
            print0(f"prof-step: pre-bitpacked modifiers: skipped ({type(e).__name__}: {str(e)[:200]})")
    for b_ in (bs // 2, bs // 4):
        if b_ >= 1:
            fw, gr = measure(f"baseline at batch {b_}", tuple(x[:b_] for x in D))
            print0(f"prof-step:   -> {100 * gr / base[1]:.0f}% of the batch-{bs} gradient step (linear would be {100 * b_ / bs:.0f}%)")
    run("gather paths (backend check = gpu)", [patched(jax, "default_backend", lambda: "gpu")])


class Feed:
    """The device side of the crops: expansion, label chunks and a background loader of an epoch's chunks.

    Args:
        a: the resolved arguments.
        d: the data.
        caps: the batch capacities.
        labels: the per-crop label arrays (Yt, Yg, Yc, V, CW) put beside the inputs.
    """

    def __init__(self, a: TrainArgs, d: Data, caps: Capacities, labels: tuple, *, keep_ent: bool = False):
        import jax
        self.a, self.d, self.caps, self.labels = a, d, caps, labels
        self.keep_ent = keep_ent
        self.shapes: set = set()
        self.host_expand = (a.expand == "host") or (a.expand == "auto" and jax.default_backend() == "tpu")
        self.dense_layout = model.resolve_layout(a.model.layout, jax.default_backend()) == "dense"
        self.chunk_crops = a.stream_chunk * a.batch
        self._io_lock = threading.Lock()
        self.prof = FeedProf()
        from dotabc.data import expand_cpu
        self.cpp_expand = bool(self.host_expand and expand_cpu.get_lib() is not None)
        self.bitpack_mods = bool(self.cpp_expand and a.model.enc_type == "fast10")
        mode = ("host-cpp(omp,bitpack)" if self.bitpack_mods else "host-cpp(omp)") if self.cpp_expand else (
            "host-cpu" if self.host_expand else "device")
        print0(f"feed: expand={mode} (--expand {a.expand}, backend {jax.default_backend()})")

    def _cap_for(self, ids: np.ndarray) -> Cap:
        """Static Cap for a chunk's batches (constant Cap(0, 0, 0) on dense layout to avoid XLA recompiles)."""
        if self.dense_layout:
            return Cap(0, 0, 0)
        return self.caps.cap(self.caps.need(ids, self.a.batch), ids.reshape(-1, self.a.batch))

    def close(self) -> None:
        pass

    def _expand_arrays(self, ids: np.ndarray, *, to_device: bool = True) -> tuple[tuple, tuple]:
        """Crops ids -> ((X, G, M[, ENT]), (MI, MR, MS, A, AI, AM, Ys, Yu, Yq, HI)) on host CPU or device."""
        import jax
        pk_ = self.d.stream.packed(ids)
        k_ = tuple(x.shape for x in pk_)
        if k_ not in self.shapes:
            self.shapes.add(k_)
            print0(f"expand: shape set {len(self.shapes)}: {sum(x.nbytes for x in pk_) / 2 ** 20:.1f} MiB a chunk")
        if self.host_expand:
            o = jax.block_until_ready(self.d.stream.expand_host(pk_, bitpack_mods=self.bitpack_mods))
            if to_device:
                dev0 = jax.devices()[0]
                o = tuple(jax.device_put(x, dev0) for x in o)
        else:
            o = jax.block_until_ready(self.d.stream.expand_dev(tuple(jax.device_put(x) for x in pk_)))
        MI_, MR_, MS_, A_, AI_, AM_, HI_ = o[4:]
        head = o[:4] if self.keep_ent else o[:3]
        if self.d.small is not None:
            _, _, _, _, _, Ys_, Yu_, Yq_ = self.d.small.batch(ids)
            return head, (MI_, MR_, MS_, A_, AI_, AM_, Ys_, Yu_, Yq_, HI_)
        return head, (MI_, MR_, MS_, A_, AI_, AM_, *(x[ids] for x in (self.d.Ys, self.d.Yu, self.d.Yq)), HI_)

    def expand(self, ids: np.ndarray) -> tuple[tuple, tuple]:
        """Crops ids -> ((X, G, M), (MI, MR, MS, A, AI, AM, Ys, Yu, Yq, HI)) on the device."""
        return self._expand_arrays(ids, to_device=True)

    def chunk(self, ids: np.ndarray, *, to_device: bool = True) -> tuple[tuple, Cap]:
        """A chunk's arrays (X, G, M, labels, items, abmod) and its Cap."""
        xgm_, abm_ = self._expand_arrays(ids, to_device=to_device)
        it_ = self.d.IT.batch(ids) if hasattr(self.d.IT, "batch") else tuple(x[ids] for x in self.d.IT)
        if self.d.small is not None:
            Yt_, Yg_, Yc_, V_, CW_, Ys_, Yu_, Yq_ = self.d.small.batch(ids)
            abm_ = (*abm_[:6], Ys_, Yu_, Yq_, abm_[9])
            lab_ = [Yt_, Yg_, Yc_, V_, CW_, *it_]
        else:
            lab_ = [*(x[ids] for x in self.labels), *it_]
        return (*xgm_, *lab_, *abm_), self.caps.cap(self.caps.need(ids, self.a.batch), ids.reshape(-1, self.a.batch))

    def _prof_bench(self, sl: np.ndarray, pk_: tuple, exp_: tuple | None, lab_: tuple, cast_y: tuple) -> None:
        """Isolated ceilings of the host stages on one chunk (DOTABC_PROF_BENCH=1; the producer is parked first)."""
        import ctypes
        from concurrent.futures import ThreadPoolExecutor
        import jax
        ch = self.chunk_crops
        nb = max(1, len(sl) // self.a.batch)

        def best(fn: Callable, reps: int = 3) -> float:
            ts = []
            for _ in range(reps):
                t_ = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t_)
            return min(ts)

        def line(name: str, dt: float, extra: str = "") -> None:
            print0(f"prof-bench: {name:<28s} {1e3 * dt:8.1f} ms/chunk  -> {nb / dt:7.1f} upd/s ceiling {extra}")

        print0(f"prof-bench: chunk {len(sl)} crops ({nb} updates), cpus {os.cpu_count()}, "
               f"affinity {len(os.sched_getaffinity(0))}, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
        sl_pad = sl if len(sl) >= ch else np.concatenate([sl, np.full(ch - len(sl), sl[-1], dtype=np.int64)])
        with self._io_lock:
            line("packed()", best(lambda: self.d.stream.packed(sl, pad_to=ch)), f"({sum(x.nbytes for x in pk_) / 2 ** 20:.1f} MiB packed)")
            if os.environ.get("DOTABC_PROF_PACK", "0") == "1":   # where packed()'s time goes
                import cProfile, io, pstats
                pr_ = cProfile.Profile()
                pr_.enable()
                for _ in range(5):
                    self.d.stream.packed(sl, pad_to=ch)
                pr_.disable()
                for key_ in ("cumulative", "tottime"):
                    buf_ = io.StringIO()
                    pstats.Stats(pr_, stream=buf_).sort_stats(key_).print_stats(28)
                    print0(f"prof-pack ({key_}, 5 calls):\n" + buf_.getvalue())
            if self.d.small is not None:
                line("labels small.batch()", best(lambda: self.d.small.batch(sl_pad)))
            if hasattr(self.d.IT, "batch"):
                line("items IT.batch()", best(lambda: self.d.IT.batch(sl_pad)))
        if exp_ is not None:
            mib = sum(x.nbytes for x in exp_) / 2 ** 20
            line("expand_host (default thr)", best(lambda: self.d.stream.expand_host(pk_, bitpack_mods=self.bitpack_mods)), f"({mib:.1f} MiB out)")
            try:
                gomp = ctypes.CDLL("libgomp.so.1")
                n0 = gomp.omp_get_max_threads()
                for nt in (1, 2, 4, 6, 8, 12, 16, 24):
                    if nt > 2 * (os.cpu_count() or 1):
                        break
                    gomp.omp_set_num_threads(nt)
                    line(f"expand_host omp={nt}", best(lambda: self.d.stream.expand_host(pk_, bitpack_mods=self.bitpack_mods)))
                gomp.omp_set_num_threads(n0)
            except Exception as e:   # no libgomp: the default-thread line stands
                print0(f"prof-bench: omp thread sweep skipped ({type(e).__name__}: {e})")
            bufs = [np.empty_like(x) for x in exp_]
            def touch_fresh():
                for x in exp_:
                    np.empty_like(x).reshape(-1).view(np.uint8)[::4096] = 0
            def touch_reused():
                for b in bufs:
                    b.reshape(-1).view(np.uint8)[::4096] = 0
            touch_reused()
            line("page-touch fresh buffers", best(touch_fresh), "(1 thread; what np.empty costs every chunk)")
            line("page-touch reused buffers", best(touch_reused))
            def copy_all():
                for b, x in zip(bufs, exp_):
                    np.copyto(b, x)
            line("memcpy expanded (1 thr)", best(copy_all), f"({mib / best(copy_all, 1):.0f} MiB/s host copy)")
            host = (*exp_, *lab_, *cast_y)
        else:
            host = (*lab_, *cast_y)
        dev0 = jax.devices()[0]
        tot = sum(np.asarray(x).nbytes for x in host) / 2 ** 20
        dt = best(lambda: jax.block_until_ready(tuple(jax.device_put(x, dev0) for x in host)), 5)
        line("device_put all + block", dt, f"({tot:.1f} MiB -> {tot / dt:.0f} MiB/s H2D)")
        big = sorted(((np.asarray(x).nbytes, i, x) for i, x in enumerate(host)), key=lambda z: -z[0])[:6]
        for nby, i, x in big:
            d1 = best(lambda: jax.block_until_ready(jax.device_put(x, dev0)), 3)
            print0(f"prof-bench:   leaf {i:2d} {str(np.asarray(x).dtype):>9s} {str(np.asarray(x).shape):<22s} "
                   f"{nby / 2 ** 20:7.1f} MiB {1e3 * d1:7.1f} ms {nby / 2 ** 20 / d1:6.0f} MiB/s")
        with ThreadPoolExecutor(max_workers=4) as ex:
            dtp = best(lambda: jax.block_until_ready(tuple(ex.map(lambda x: jax.device_put(x, dev0), host))), 3)
        line("device_put 4 threads + block", dtp, f"({tot / dtp:.0f} MiB/s H2D)")

    def segments(self, order: np.ndarray) -> Iterator[tuple[Array, tuple, Cap]]:
        """The chunks of an epoch's order (stream_chunk batches each), loaded in background threads.

        Every chunk is padded to a fixed `stream_chunk * batch` crop count before expansion so
        `expand_dev`/`expand_host` compiles a single static shape for the entire run; `perm` indexes only
        the real crops `0..len(ids)-1`.

        With host expansion (TPU), a second thread expands each packed chunk (C++ OpenMP) while the next is packed.

        Args:
            order: [n batch] crop ids.

        Yields:
            (perm [batches, batch] row ids into the chunk, the chunk's device arrays, its Cap).
        """
        import jax
        ch = self.chunk_crops
        slices = [order[i:i + ch] for i in range(0, len(order), ch)]

        def _pad_ids(ids: np.ndarray) -> np.ndarray:
            if 0 < len(ids) < ch:
                return np.concatenate([ids, np.full(ch - len(ids), ids[-1], dtype=np.int64)])
            return ids

        from concurrent.futures import ThreadPoolExecutor
        q_pack: queue.Queue = queue.Queue(maxsize=2)
        q: queue.Queue = queue.Queue(maxsize=2)
        stop = threading.Event()
        prof = self.prof

        def _put(qq: queue.Queue, val: Any) -> None:
            while not stop.is_set():
                try:
                    qq.put(val, timeout=0.05)
                    return
                except queue.Full:
                    continue

        def pack_worker():
            """Stage 1: parallel packed() + IT.batch() + small.batch() inside _io_lock."""
            use_bf = self.d.stream.frames is not None
            try:
                with ThreadPoolExecutor(max_workers=3) as ex:
                    for i_sl, sl in enumerate(slices):
                        if stop.is_set():
                            return
                        sl_pad = _pad_ids(sl)
                        t_p0 = time.perf_counter()
                        if use_bf:
                            if i_sl == 0:
                                self.d.stream.prefetch_chunk(sl_pad)
                            for j_ in (i_sl + 1, i_sl + 2):
                                if j_ < len(slices):
                                    self.d.stream.prefetch_chunk(_pad_ids(slices[j_]))
                            self.d.stream.stage_chunk(sl_pad)
                            prof.add("frames", time.perf_counter() - t_p0)
                            t_p0 = time.perf_counter()
                        with self._io_lock:
                            f_pk = ex.submit(self.d.stream.packed, sl, pad_to=ch)
                            if hasattr(self.d.IT, "batch"):
                                f_it = ex.submit(self.d.IT.batch, sl_pad)
                            else:
                                f_it = ex.submit(lambda s=sl_pad: tuple(x[s] for x in self.d.IT))
                            if self.d.small is not None:
                                f_sm = ex.submit(self.d.small.batch, sl_pad)
                            else:
                                f_sm = None
                            pk_ = f_pk.result()
                            it_ = f_it.result()
                            if f_sm is not None:
                                Yt_, Yg_, Yc_, V_, CW_, Ys_, Yu_, Yq_ = f_sm.result()
                                lab_ = (Yt_, Yg_, Yc_, V_, CW_, *it_)
                                cast_y = (Ys_, Yu_, Yq_)
                            else:
                                lab_ = (*(x[sl_pad] for x in self.labels), *it_)
                                cast_y = tuple(x[sl_pad] for x in (self.d.Ys, self.d.Yu, self.d.Yq))
                        t_p1 = time.perf_counter()
                        cap_ = self._cap_for(sl)
                        prof.add("pack", t_p1 - t_p0)
                        if self.cpp_expand:
                            _put(q_pack, (sl, pk_, lab_, cast_y, cap_))
                        else:
                            _put(q, (sl, pk_, None, lab_, cast_y, cap_))
                            prof.add("put_wait", time.perf_counter() - t_p1)
                if not stop.is_set():
                    _put(q_pack if self.cpp_expand else q, None)
            except BaseException as e:   # re-raised in the consumer
                if not stop.is_set():
                    _put(q_pack if self.cpp_expand else q, e)

        def expand_worker():
            """Stage 2: overlaps C++ OpenMP expand_host(bitpack_mods) with Stage 1 packing."""
            try:
                while not stop.is_set():
                    try:
                        it = q_pack.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if it is None or isinstance(it, BaseException):
                        _put(q, it)
                        return
                    sl, pk_, lab_, cast_y, cap_ = it
                    t_e0 = time.perf_counter()
                    exp_ = self.d.stream.expand_host(pk_, bitpack_mods=self.bitpack_mods)
                    t_e1 = time.perf_counter()
                    _put(q, (sl, pk_, exp_, lab_, cast_y, cap_))
                    prof.add("expand", t_e1 - t_e0)
                    prof.add("put_wait", time.perf_counter() - t_e1)
            except BaseException as e:
                if not stop.is_set():
                    _put(q, e)

        prod_t = threading.Thread(target=pack_worker, daemon=True, name="dotabc_packer")
        prod_t.start()
        exp_t = threading.Thread(target=expand_worker, daemon=True, name="dotabc_expander") if self.cpp_expand else None
        if exp_t is not None:
            exp_t.start()
        try:
            while True:
                t_c0 = time.perf_counter()
                item = q.get()
                prof.add("get_wait", time.perf_counter() - t_c0)
                if isinstance(item, BaseException):
                    raise item
                if item is None:
                    break
                sl_, pk_, exp_, lab_, cast_y, cap_ = item
                n_real = len(sl_)
                if prof.bench:
                    prof.bench = False
                    t_w = time.perf_counter()
                    while not q.full() and prod_t.is_alive() and time.perf_counter() - t_w < 10.0:
                        time.sleep(0.05)   # park the producer on a full queue: the bench then has the CPUs
                    time.sleep(0.5)
                    self._prof_bench(sl_, pk_, exp_, lab_, cast_y)
                t_c1 = time.perf_counter()
                k_ = tuple(x.shape for x in pk_)
                if k_ not in self.shapes:
                    self.shapes.add(k_)
                    print0(f"expand: shape set {len(self.shapes)}: {sum(x.nbytes for x in pk_) / 2 ** 20:.1f} MiB a chunk")
                if exp_ is not None:
                    dev0 = jax.devices()[0]
                    head = tuple(jax.device_put(x, dev0) for x in (exp_[:4] if self.keep_ent else exp_[:3]))
                    MI_, MR_, MS_, A_, AI_, AM_, HI_ = (jax.device_put(x, dev0) for x in exp_[4:])
                elif self.host_expand:
                    dev0 = jax.devices()[0]
                    o = tuple(jax.device_put(x, dev0) for x in jax.block_until_ready(self.d.stream.expand_host(pk_, bitpack_mods=self.bitpack_mods)))
                    head = o[:4] if self.keep_ent else o[:3]
                    MI_, MR_, MS_, A_, AI_, AM_, HI_ = o[4:]
                else:
                    o = self.d.stream.expand_dev(tuple(jax.device_put(x) for x in pk_))
                    head = o[:4] if self.keep_ent else o[:3]
                    MI_, MR_, MS_, A_, AI_, AM_, HI_ = o[4:]
                lab_d = tuple(jax.device_put(v) for v in lab_)
                cast_d = tuple(jax.device_put(v) for v in cast_y)
                dev = (*head, *lab_d, MI_, MR_, MS_, A_, AI_, AM_, *cast_d, HI_)
                if prof.sync:
                    jax.block_until_ready(dev)
                t_c2 = time.perf_counter()
                prof.add("h2d", t_c2 - t_c1)
                yield _SeqPerm(n_real // self.a.batch, self.a.batch), dev, cap_
                prof.add("body", time.perf_counter() - t_c2)
                if prof.on:
                    prof.tick(n_real // self.a.batch, sum(np.asarray(x).nbytes for x in ((exp_ or pk_) + tuple(lab_) + tuple(cast_y))))
        finally:
            stop.set()
            for th in (prod_t, exp_t):
                if th is None:
                    continue
                while th.is_alive():
                    for qq in (q_pack, q):
                        try:
                            qq.get_nowait()
                        except queue.Empty:
                            pass
                    th.join(timeout=0.05)


# ------------------------------------------------------------------------------------------------------- the loss

def make_loss(a: TrainArgs, d: Data, graphdef: Any, nmask: Array, nit: int, cdt: Any,
              aux_gdef: Any = None) -> Callable:
    """The training loss.

    Every term is summed over the batch's steps and divided by its valid step count (the joint loss).
    When `aux_gdef` is provided, `p` is `(p_policy, p_aux)` and `ENT` precedes `(Yt, Yg, Yc, V, CW)`.
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx

    def loss_fn(p, X, G, M, *rest, cap=0, grad_scale=None):
        if aux_gdef is not None:
            ENT = rest[0]
            Yt, Yg, Yc, V, CW = rest[1:6]
            tail = rest[6:]
            p_pol, p_aux = p
        else:
            ENT = None
            Yt, Yg, Yc, V, CW = rest[:5]
            tail = rest[5:]
            p_pol, p_aux = p, None
        IT, ABM = tail[:nit], tail[nit:]
        net = nnx.merge(graphdef, p_pol)
        pre_it = inputs.item_feats(G, IT[0], IT[1], ABM[9][:, 2:3])
        out = net(X, G, M, attn=d.attn, dtype=cdt, compact=cap, with_core=True, with_ent=(aux_gdef is not None),
                  inv=pre_it[:2], abmod=(*ABM[:7], ABM[9]),
                  cast_slot=ABM[6])
        lt, lc, lg = out[:3]
        lt = lt + nmask
        wt = model.type_weights(Yg, V, CW)
        cn_ = cast_none_mask(ABM[3], ABM[5])
        lt = lt.at[..., 4].add(jnp.where(cn_, -1e9, 0.0))
        wt = wt * ~(cn_ & (Yt == 4))
        ce = lambda logits, y: -jnp.take_along_axis(jax.nn.log_softmax(logits, -1), y[..., None], -1)[..., 0]
        jden = jnp.maximum(V.astype(jnp.float32).sum(), 1.0)
        l_type = (ce(lt, Yt) * wt).sum() / jden
        mc = ((Yc >= 0) & V) * CW
        l_cell = (model.cell_loss_terms(lc, Yc) * mc).sum() / jden
        mg = ((Yg >= 0) & (Yt == 2) & V) * CW
        l_tgt = 1.0 * (ce(lg, jnp.maximum(Yg, 0)) * mg).sum() / jden
        z = out[3]
        yz = (CW > 0).astype(jnp.float32)
        l_chg = ((jax.nn.softplus(z) - yz * z) * V).sum() / jden
        Ys_, Yu_, Yq_ = ABM[6:9]
        zs, zu, zq = out[4]
        cok = cast_label_ok(ABM[3], ABM[5], Ys_, jnp)
        l_cast = 0.0
        for z_, y_ in ((zs, Ys_), (zu, Yu_), (zq, Yq_)):
            mk_ = ((y_ >= 0) & V & cok) * CW
            l_cast = l_cast + (ce(z_, jnp.maximum(y_, 0)) * mk_).sum() / jden
        l_cast = a.cast_weight * l_cast
        core = out[5]
        si, ni, _, _ = inputs.item_loss(net.ih, core, G, M, *IT, ABM[9][:, 2:3], pre_item=pre_it)
        l_item = 1.0 * si / jden
        total = l_type + l_cell + l_tgt + l_chg + l_item + l_cast
        if aux_gdef is not None:
            aux_net = nnx.merge(aux_gdef, p_aux)
            aterms = aux_net.terms(core, out[6], X, M, ENT, Yt, Yg, V, detach=a.aux_detach, grad_scale=grad_scale)
            total = total + aux_net.total_loss(aterms)
        return total, (l_type, l_cell, l_tgt)
    return loss_fn


# -------------------------------------------------------------------------------------------------------- optimiser

def lr_at(t: Array, lr: float, warmup: int = 0, steps: int = 0, schedule: str = "cosine") -> Array:
    """Update t's learning rate: cosine, wsd (warmup + constant plateau), or cooldown (linear decay to 0).

    Args:
        t: the update count (1-based, relative to phase start).
        lr: the peak rate.
        warmup: warmup updates.
        steps: the total updates in this phase.
        schedule: 'cosine', 'wsd', or 'cooldown'.

    Returns:
        The rate (a scalar).
    """
    import jax.numpy as jnp
    if schedule == "wsd":
        f = jnp.minimum(t / warmup, 1.0) if warmup else 1.0
        return lr * f
    if schedule == "cooldown":
        f = 1.0 - jnp.clip(t / max(steps, 1), 0.0, 1.0)
        return lr * f
    f = jnp.minimum(t / warmup, 1.0) if warmup else 1.0
    f = f * 0.5 * (1 + jnp.cos(jnp.pi * jnp.clip((t - warmup) / max(steps - warmup, 1), 0.0, 1.0)))
    return lr * f


def adam_step(p: Any, st: tuple, gr: Any, lr: float | Callable, b1: float = 0.9, b2: float = 0.999, wd: float = 0.0,
              decay: Any = None) -> tuple[Any, tuple]:
    """One AdamW update (bias-corrected, eps 1e-8).

    Args:
        p: the parameter tree.
        st: (m, v, t) the moments and the update count.
        gr: the gradient tree.
        lr: a rate, or a function of the new count t.
        b1: the first moment's decay.
        b2: the second moment's decay.
        wd: the decoupled weight decay.
        decay: a tree of bools, the leaves wd applies to.

    Returns:
        (new parameters, new state).
    """
    import jax
    import jax.numpy as jnp
    m, v, t = st
    t = t + 1
    m = jax.tree_util.tree_map(lambda x, y: b1 * x + (1 - b1) * y, m, gr)
    v = jax.tree_util.tree_map(lambda x, y: b2 * x + (1 - b2) * y * y, v, gr)
    lr = lr(t) if callable(lr) else lr
    upd = lambda w, x, y: w - lr * (x / (1 - b1 ** t)) / (jnp.sqrt(y / (1 - b2 ** t)) + 1e-08)
    p = jax.tree_util.tree_map(lambda w, x, y, d: upd(w, x, y) - lr * wd * w if d else upd(w, x, y), p, m, v, decay)
    return p, (m, v, t)


def make_epoch(loss_fn: Callable, sched: Callable, wd: float, decay: Any,
               aux_anneal: float = 0.0, total_steps: int = 0, full_batches: int = 0) -> Callable:
    """The jitted chunk step (a scan of AdamW updates over a chunk's batches), logging each compile.

    When `full_batches > 1`, tail chunks with `1 < n_batches < full_batches` are executed as `n_batches`
    single-batch steps so XLA only ever compiles at most 2 batch-count shapes (`full_batches` and `1`).
    """
    import jax
    import jax.numpy as jnp
    compiles: dict = {}

    def adam(p, st, gr):
        return adam_step(p, st, gr, sched, 0.9, 0.999, wd, decay)

    @functools.partial(jax.jit, static_argnums=4)
    def epoch(p, st, perm, D, cap=0):
        def body(c, idx):
            p, st = c
            batch = tuple(jnp.take(d, idx, axis=0) for d in D)
            if aux_anneal > 0.0 and total_steps > 0:
                t0_ = aux_anneal * total_steps
                span = max(total_steps - t0_, 1.0)
                gs = jnp.clip(1.0 - (st[2].astype(jnp.float32) - t0_) / span, 0.0, 1.0)
            else:
                gs = None
            (l, _), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, *batch, cap=cap, grad_scale=gs)
            p, st = adam(p, st, gr)
            return (p, st), l
        (p, st), ls = jax.lax.scan(body, (p, st), perm)
        return p, st, ls.mean()

    @functools.partial(jax.jit, static_argnums=(3, 4))
    def epoch_seq(p, st, D, nb_bs, cap=0):
        """Contiguous scan over D reshaped to [nb, batch, ...] — avoids slow dynamic jnp.take gather on TPU."""
        nb_, bs_ = nb_bs
        D_b = tuple(d[:nb_ * bs_].reshape(nb_, bs_, *d.shape[1:]) for d in D)

        def body(c, batch):
            p, st = c
            if aux_anneal > 0.0 and total_steps > 0:
                t0_ = aux_anneal * total_steps
                span = max(total_steps - t0_, 1.0)
                gs = jnp.clip(1.0 - (st[2].astype(jnp.float32) - t0_) / span, 0.0, 1.0)
            else:
                gs = None
            (l, _), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, *batch, cap=cap, grad_scale=gs)
            p, st = adam(p, st, gr)
            return (p, st), l
        (p, st), ls = jax.lax.scan(body, (p, st), D_b)
        return p, st, ls.mean()

    def _run_one(p, st, perm, D, cap=0):
        nb_, bs_ = int(perm.shape[0]), int(perm.shape[1])
        use_seq = isinstance(perm, _SeqPerm)
        k_ = (int(cap), getattr(cap, "pairs", 0), (nb_, bs_), use_seq)
        fn = (lambda: epoch_seq(p, st, D, (nb_, bs_), cap)) if use_seq else (lambda: epoch(p, st, perm, D, cap))
        if k_ in compiles:
            return fn()
        t_ = time.time()
        r_ = fn()
        compiles[k_] = time.time() - t_
        print0(f"compile: cap {k_[0]} pairs {k_[1]} batches {nb_} in {compiles[k_]:.1f} s")
        return r_

    def run(p, st, perm, D, cap=0):
        nb, bs = int(perm.shape[0]), int(perm.shape[1])
        if full_batches > 1 and 1 < nb < full_batches:
            l_sum = 0.0
            for i in range(nb):
                if isinstance(perm, _SeqPerm):
                    D_i = tuple(d[i * bs:(i + 1) * bs] for d in D)
                    p, st, l_i = _run_one(p, st, _SeqPerm(1, bs), D_i, cap)
                else:
                    p, st, l_i = _run_one(p, st, perm[i:i + 1], D, cap)
                l_sum = l_sum + l_i
            return p, st, l_sum / nb
        return _run_one(p, st, perm, D, cap)
    return run


# -------------------------------------------------------------------------------------------------------- the run

def train(args: TrainArgs) -> dict:
    """Train, evaluate and export.

    Args:
        args: the run (schedule defaults are resolved here).

    Returns:
        The metrics dict (also written to --metrics).
    """
    a = args.resolved()
    assert a.steps > a.warmup, "--steps past --warmup"
    t0 = time.time()
    d = load_data(a, t0)
    return fit(a, d, t0)


def fit(a: TrainArgs, d: Data, t0: float) -> dict:
    """The training loop on loaded data: split, init, updates with periodic validation, test, export.

    Args:
        a: the resolved arguments.
        d: the data.
        t0: the run's start time.

    Returns:
        The metrics dict.
    """
    import jax
    import jax.numpy as jnp
    from dotabc.data import dataset as data
    M, Yt, Yg, Yc, V, E = d.M, d.Yt, d.Yg, d.Yc, d.V, d.E
    tr, va, te = data.stored_split(E, a.val_fold, a.val_max)
    if a.train_packs > 0 and getattr(d.stream, "crop_store", None) is not None:
        tr &= (d.stream.crop_store < a.train_packs)
        print0(f"train_packs: restricted train to first {a.train_packs}/{len(d.stream._stores)} packs "
               f"({int(tr.sum())} train crops; val/test unchanged)")
    hs = lambda m_: dict(sorted(collections.Counter(e.get("hero") for e, x in zip(E, m_) if x).items()))
    if d.small is not None:
        tr &= d.has_valid
    else:
        V &= np.isin(Yt, np.arange(NTYPE))
        tr &= V.any(1)
    print0(f"split: train {int(tr.sum())}, val {int(va.sum())} (fold {a.val_fold}), test {int(te.sum())} crops; "
           f"POV heroes train {hs(tr)} val {hs(va)} test {hs(te)}")
    ma = a.model
    W = ma.width
    CDT = jnp.bfloat16
    from flax import nnx
    policy = MidLanePolicy(
        ma, jax.random.PRNGKey(a.seed),
        items=inputs.ITEM_TABS[0].shape[2] + inputs.ND,
        abmod=(len(ABILITIES) + 1, len(inputs.vocab())),
        rune_targets=NSPOT_G,
    )
    graphdef, p_pol = nnx.split(policy, nnx.Param)
    total_params = int(sum(np.size(v) for v in jax.tree_util.tree_leaves(p_pol)))
    core_params = int(sum(np.size(v) for v in jax.tree_util.tree_leaves(nnx.state(policy.temporal, nnx.Param)))) if policy.temporal else 0
    print0(f"params: {total_params} (the temporal core {core_params})")
    from dotabc.models.aux import AuxHeads, parse_aux_spec
    aux_tasks = parse_aux_spec(a.aux, a.aux_weight)
    if aux_tasks:
        aux_mod = AuxHeads(W, aux_tasks, jax.random.PRNGKey(a.seed + 100003), linear=a.aux_linear)
        aux_gdef, p_aux = nnx.split(aux_mod, nnx.Param)
        aux_params = int(sum(np.size(v) for v in jax.tree_util.tree_leaves(p_aux)))
        print0(f"aux: {aux_tasks} ({aux_params} params, detach={a.aux_detach}, linear={a.aux_linear}, anneal={a.aux_anneal})")
        p: Any = (p_pol, p_aux)
    else:
        aux_gdef, p = None, p_pol
    if d.small is not None:
        tr_idx = np.flatnonzero(tr)
        _cs0 = getattr(d.stream, "crop_store", None)
        if _cs0 is not None and len(tr_idx) > 25000:
            # Restrict act-gate hazard sample to the first 4 packs (~40k crops = 2k matches) to avoid 129-pack random mmap faults at startup
            local_tr = tr_idx[_cs0[tr_idx] < 4]
            pool_idx = local_tr if len(local_tr) >= 25000 else tr_idx
        else:
            pool_idx = tr_idx
        s_rng = np.random.default_rng(a.seed + 7919)
        samp = pool_idx if len(pool_idx) <= 25000 else s_rng.choice(pool_idx, 25000, replace=False)
        Yt_s, V_s = d.small.batch_type_valid(samp) if hasattr(d.small, "batch_type_valid") else d.small.batch(samp)[0:4:3]
        since_s = steps_since_click(Yt_s, V_s)
        k = since_s[V_s]
        y = (Yt_s != 0)[V_s]
        haz = np.clip(np.bincount(k, weights=y, minlength=SINCE_CAP + 1)
                      / np.maximum(np.bincount(k, minlength=SINCE_CAP + 1), 1), 1e-4, 1 - 1e-4)
        yt_prior = Yt_s[V_s]
        print0(f"act gate (sample {len(samp)} crops): {int(y.sum())} orders of {int(V_s.sum())} valid steps ({y.mean():.3f})")
        CW = None
        since = None
        caps = Capacities(None, d.NMP, TOK=d.TOK, UNI=d.UNI)
        feed_labels = ()
    else:
        CH = V & (Yt != 0)                              # an order this step: the act gate's positive
        CW = np.where(CH, 1.0, 0.0).astype(np.float32)  # the type / cell / target / cast losses: on the order steps
        since = steps_since_click(Yt, V)
        k = since[tr][V[tr]]
        y = (Yt[tr] != 0)[V[tr]]
        haz = np.clip(np.bincount(k, weights=y, minlength=SINCE_CAP + 1)
                      / np.maximum(np.bincount(k, minlength=SINCE_CAP + 1), 1), 1e-4, 1 - 1e-4)
        yt_prior = Yt[tr][V[tr]]
        print0(f"act gate: {CH.sum()} orders of {V.sum()} valid steps ({CH.sum() / V.sum():.3f})")
        caps = Capacities(M, d.NMP)
        feed_labels = (Yt, Yg, Yc, V, CW)
    nmask = jnp.asarray([-1e9 if k_ == 0 else 0.0 for k_ in range(NTYPE)], jnp.float32)   # noop: the gate's
    CW_core = ma.core_width or W
    print0(f"temporal core: {ma.tattn} blocks, width {CW_core}, rope {model.TATTN_ROPE}, RMSNorm, no linear bias, "
           f"{ma.tattn_heads} heads (head dim {CW_core // ma.tattn_heads}), band {ma.band}, bf16 matmuls")
    loss_fn = make_loss(a, d, graphdef, nmask, len(d.IT), CDT, aux_gdef=aux_gdef)
    t_start, skip_left = 0, 0
    if a.resume is not None:
        import pickle
        with open(a.resume, "rb") as _f:
            _ck = pickle.load(_f)
        p = jax.device_put(_ck["p"])
        st = jax.device_put(_ck["st"])
        t_start = int(_ck["st"][2])
        skip_left = int(_ck["u"])
        print0(f"resume: {a.resume} (t_start={t_start}, skip_batches={skip_left}, schedule={a.schedule})")
    else:
        st = (jax.tree_util.tree_map(jnp.zeros_like, p), jax.tree_util.tree_map(jnp.zeros_like, p), 0)
    sched = lambda t: lr_at(t - t_start, a.lr, a.warmup, a.steps, a.schedule)
    def _is_weight_matrix(path, _v):
        # nnx.State leaf path ends with DictKey('w') or GetAttrKey('raw_value') after DictKey('w')
        keys = [getattr(e, "key", getattr(e, "name", None)) for e in path]
        return any(k == "w" for k in keys[-2:])
    decay = jax.tree_util.tree_map_with_path(_is_weight_matrix, p)
    dl = [(jax.tree_util.keystr(k_), np.size(v)) for (k_, v), dd in
          zip(jax.tree_util.tree_leaves_with_path(p), jax.tree_util.tree_leaves(decay)) if dd]
    print0(f"lr {a.lr:g} ({a.schedule}), warmup {a.warmup}, adamw {a.adamw:g}: decayed {sum(n for _, n in dl)} of "
           f"{sum(np.size(v) for v in jax.tree_util.tree_leaves(p))} parameters")
    feed = Feed(a, d, caps, feed_labels, keep_ent=(aux_gdef is not None))
    run_chunk = make_epoch(loss_fn, sched, a.adamw, decay, aux_anneal=a.aux_anneal, total_steps=a.steps,
                           full_batches=a.stream_chunk)
    rng = np.random.default_rng(a.seed)
    tri = np.flatnonzero(tr)
    nb = max(1, len(tri) // a.batch)
    epochs = math.ceil((a.steps + skip_left) / nb)
    save_targets = sorted(int(x) for x in a.save_at.split(",") if x.strip()) if a.save_at else []
    ckpt_dir = a.metrics.parent if a.metrics else (a.out.parent if a.out else Path("."))
    u, nxt, best, best_p, hist = 0, 1, None, None, []
    from dotabc.data.dataset import epoch_order
    print0(f"shuffle: global over {len(tri)} crops")
    ev = make_evaluator(a, d, graphdef, feed, caps, V, haz, since, nmask, CDT, aux_gdef=aux_gdef)
    inflight: collections.deque = collections.deque()
    try:
        for ep in range(epochs):
            w_ids = epoch_order(tri, a.batch, rng)
            if skip_left > 0:
                n_wb = len(w_ids) // a.batch
                if skip_left >= n_wb:
                    skip_left -= n_wb
                    continue
                w_ids = w_ids[skip_left * a.batch:]
                skip_left = 0
            for perm, D_, cap_ in feed.segments(w_ids):
                p, st, l = run_chunk(p, st, perm, D_, cap_)
                # Bound async JAX dispatch so a fast host feed doesn't pile up H2D buffers in host RAM.
                inflight.append(l)
                if len(inflight) > MAX_INFLIGHT:
                    jax.block_until_ready(inflight.popleft())
                if feed.prof.sync:
                    jax.block_until_ready(l)
                if os.environ.get("DOTABC_PROF_STEP", "0") == "1" and not getattr(feed.prof, "step_done", False):
                    feed.prof.step_done = True
                    jax.block_until_ready(l)
                    prof_step_breakdown(loss_fn, run_chunk, p, st, D_, cap_, a.batch, len(d.IT), aux_gdef is not None)
                if feed.prof.bench_step:
                    feed.prof.bench_step = False
                    jax.block_until_ready(l)
                    ts_ = []
                    for _ in range(5):
                        t_b = time.perf_counter()
                        jax.block_until_ready(run_chunk(p, st, perm, D_, cap_)[2])
                        ts_.append(time.perf_counter() - t_b)
                    print0(f"prof-bench: {'device step (no feed)':<28s} {1e3 * min(ts_):8.1f} ms/chunk  -> "
                           f"{perm.shape[0] / min(ts_):7.1f} upd/s ceiling (median {1e3 * sorted(ts_)[2]:.1f} ms)")
                u += perm.shape[0]
                while save_targets and u >= save_targets[0]:
                    import pickle
                    tgt = save_targets.pop(0)
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    ckp = ckpt_dir / f"ckpt_{tgt}.pkl"
                    with open(ckp, "wb") as _f:
                        pickle.dump({"p": jax.device_get(p), "st": jax.device_get(st), "u": u + (t_start if a.resume else 0)}, _f)
                    print0(f"saved checkpoint: {ckp} (update {u})")
                end = u >= a.steps
                if u < nxt and not end:
                    continue
                nxt = (u // a.eval_every + 1) * a.eval_every
                r = ev(p, va)
                hist.append({"update": u, "epoch": ep + 1, "train_loss": float(l), "val_nll": r["nll"],
                             **{k_: r[k_] for k_ in r if k_.startswith("nll_")}, "seconds": round(time.time() - t0, 1)})
                print0(json.dumps(hist[-1]))
                if best is None or r["nll"] < best[2]["nll"]:
                    best, best_p = (-r["nll"], u, r), p
                if end:
                    break
            if d.stream.frames is not None:
                print0(f"epoch {ep + 1} {d.stream.frames.stats_str()}")
            if u >= a.steps:
                break
    finally:
        feed.close()
    if not a.eval_test:
        print0("final (test skipped)", json.dumps({"update": u, "history": hist}))
        d.stream.close()
        return {"update": u, "history": hist}
    try:
        if best[1] == u:
            rt, by_hero = ev(best_p, te, return_by_hero=True)
            rf = rt
        else:
            rf = ev(p, te)
            rt, by_hero = ev(best_p, te, return_by_hero=True)
    finally:
        if d.stream.frames is not None:
            print0(f"final {d.stream.frames.stats_str()}")
        d.stream.close()
    print0("final", json.dumps({"update": u, "train_loss": hist[-1]["train_loss"], "val_nll": hist[-1]["val_nll"],
                                "test": {k_: round(float(rf[k_]), 4) for k_ in rf if k_.startswith("nll")}}))
    p = best_p
    print0("test by hero", json.dumps(by_hero))
    keys = ("nll", "nll_all", "nll_type", "nll_cell", "nll_cell_d", "nll_target", "nll_gate", "nll_item",
            "nll_item_uses",
            "type_on_actions", "direction", "target", "chg_auc", "act_ll", "act_ll_base", "nll_slot", "nll_cast_unit",
            "nll_cast_cell")
    clean = lambda r_: {k_: float(r_[k_]) for k_ in keys if k_ in r_}
    m = {"args": {k_: str(v) for k_, v in a.flat().items()},
         "update": best[1], "updates": u, "seconds": round(time.time() - t0, 1), "n_train": int(tr.sum()),
         "n_val": int(va.sum()), "n_test": int(te.sum()), "val": clean(best[2]), "test": clean(rt),
         "test_by_hero": by_hero, "history": hist, "load_inputs": d.stream.load_inputs}
    if aux_gdef is not None:
        m["val_aux"] = best[2].get("aux", {})
        m["test_aux"] = rt.get("aux", {})
    print0("test", json.dumps(m["test"]))
    if aux_gdef is not None:
        print0("test_aux", json.dumps(m["test_aux"]))
    if a.metrics:
        a.metrics.parent.mkdir(parents=True, exist_ok=True)
        a.metrics.write_text(json.dumps(m, indent=1))
    if a.out:
        p_exp = best_p[0] if aux_gdef is not None else best_p
        export(a, d, nnx.merge(graphdef, p_exp), yt_prior, linear_bag=feed.bitpack_mods or jax.default_backend() == "tpu")
    return m


# ------------------------------------------------------------------------------------------------------- evaluation

def make_evaluator(a: TrainArgs, d: Data, graphdef: Any, feed: Feed, caps: Capacities, V: np.ndarray, haz: np.ndarray,
                   since: np.ndarray, nmask: Array, cdt: Any, aux_gdef: Any = None) -> Callable:
    """The evaluator: ev(p, mask, hold=True) -> the metrics of the crops in mask.

    nll = nll_type + nll_cell + nll_target + nll_gate (each a mean over its own steps); nll_all adds the cast heads.
    Sets of at most EVAL_HOLD crops stay on the device between calls (hold); larger ones stream by EVAL_BLOCK.
    """
    import jax
    import jax.numpy as jnp
    Yt, Yg, Yc = d.Yt, d.Yg, d.Yc
    lp = lambda z, y, m_=0.0: jnp.take_along_axis(z + m_ - jax.nn.logsumexp(z + m_, -1, keepdims=True), y[..., None],
                                                  -1)[..., 0]
    TM_ = nmask

    def evb_(p, idx, X_, G_, M_, cap=0, IT_=(), ABM_=(), Y_=None, ENT_=None, V_=None):
        from flax import nnx
        p_pol, p_aux = p if aux_gdef is not None else (p, None)
        D_ = tuple(jnp.take(x, idx, 0) for x in (X_, G_, M_, *IT_[:2], *ABM_[:7], ABM_[9]))
        net = nnx.merge(graphdef, p_pol)
        o = net(*D_[:3], attn=d.attn, dtype=cdt, compact=cap, with_core=True, with_ent=(aux_gdef is not None),
                inv=inputs.item_feats(D_[1], *D_[3:5], D_[12][:, 2:3])[:2], abmod=D_[5:13], cast_slot=D_[11])
        Mb, Yb = jnp.take(M_, idx, 0), jnp.take(Y_, idx, 0)
        lt, lc, lg = o[:3]
        Ab_, AMb_ = jnp.take(ABM_[3], idx, 0), jnp.take(ABM_[5], idx, 0)
        cn_ = cast_none_mask(Ab_, AMb_)
        lt = lt.at[..., 4].add(jnp.where(cn_, -1e9, 0.0))
        r = dict(pt=(lt + nmask).argmax(-1), lpt=lp(lt, Yb[..., 0], TM_), pc=lc.argmax(-1),
                 lpc=lp(lc, jnp.maximum(Yb[..., 1], 0)), pg=lg.argmax(-1), lpg=lp(lg, jnp.maximum(Yb[..., 2], 0)),
                 nu=Mb.sum(-1), lpcd=model.cell_dir_logp(lc, Yb[..., 1]))
        r["cnc"] = cn_ & (Yb[..., 0] == 4)
        r["lpt"] = jnp.where(r["cnc"], 0.0, r["lpt"])
        r["z"] = o[3]
        r["cast"] = tuple(lp(z_, jnp.maximum(Yb[..., 3 + i_], 0))
                          for i_, z_ in enumerate(o[4]))
        r["cok"] = cast_label_ok(Ab_, AMb_, Yb[..., 3], jnp)
        G1, M1, *I1 = (jnp.take(x, idx, 0) for x in (G_, M_, *IT_))
        r["isum"] = inputs.item_loss(net.ih, o[5], G1, M1, *I1, D_[12][:, 2:3])
        if aux_gdef is not None:
            aux_net = nnx.merge(aux_gdef, p_aux)
            ENTb = jnp.take(ENT_, idx, 0)
            Vb = jnp.take(V_, idx, 0)
            r["aux"] = aux_net.terms(o[5], o[6], D_[0], Mb, ENTb, Yb[..., 0], Yb[..., 2], Vb, detach=True)
        return r
    evb = jax.jit(evb_, static_argnums=5)
    def _labs_and_v(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if d.small is not None:
            yt_, yg_, yc_, v_, _, ys_, yu_, yq_ = d.small.batch(ids)
            return np.stack([yt_, yc_, yg_, ys_, yu_, yq_], -1).astype(np.int32), v_
        return np.stack([Yt[ids], Yc[ids], Yg[ids], *(y_[ids] for y_ in (d.Ys, d.Yu, d.Yq))], -1).astype(np.int32), V[ids]

    held: dict = {}
    held_small: dict = {}

    def ev(p, mask, hold=True, *, return_by_hero: bool = False):
        idx = np.flatnonzero(mask) if mask.dtype == bool else mask
        outs = []
        ev_blk = EB if (feed.host_expand or jax.default_backend() == "tpu") else EVAL_BLOCK
        big = feed.host_expand or len(idx) > EVAL_HOLD or not hold
        ENTs = Vs = None
        h_cpu = None
        if not big:
            key = idx.tobytes()
            if key not in held:
                # Cache compact unexpanded Track-Delta packed blocks in CPU RAM (~180 MB vs ~2.5 GB dense;
                # zero permanent GPU VRAM, zero disk I/O on repeat evals, ~5 ms/block GPU expand_dev).
                blks = []
                sb_all: list[tuple[np.ndarray, ...]] = []
                for c0 in range(0, len(idx), ev_blk):
                    bi_c = idx[c0:c0 + ev_blk]
                    pk_c = d.stream.packed(bi_c, pad_to=ev_blk)
                    it_c = d.IT.batch(bi_c) if hasattr(d.IT, "batch") else tuple(x[bi_c] for x in d.IT)
                    if d.small is not None:
                        _sb = d.small.batch(bi_c)
                        sb_all.append(_sb)
                        yl_c = np.stack([_sb[0], _sb[2], _sb[1], _sb[5], _sb[6], _sb[7]], -1).astype(np.int32)
                        v_c = _sb[3]
                        cast_c = (_sb[5], _sb[6], _sb[7])
                    else:
                        yl_c, v_c = _labs_and_v(bi_c)
                        cast_c = tuple(x[bi_c] for x in (d.Ys, d.Yu, d.Yq))
                    blks.append((pk_c, tuple(np.asarray(x) for x in it_c), cast_c, yl_c, v_c, len(bi_c)))
                held[key] = blks
                if sb_all:
                    yt_a = np.concatenate([p_[0] for p_ in sb_all], 0)
                    v_a = np.concatenate([p_[3] for p_ in sb_all], 0)
                    held_small[key] = (
                        yt_a,
                        np.concatenate([p_[1] for p_ in sb_all], 0),
                        np.concatenate([p_[2] for p_ in sb_all], 0),
                        v_a,
                        np.concatenate([p_[5] for p_ in sb_all], 0),
                        np.concatenate([p_[6] for p_ in sb_all], 0),
                        np.concatenate([p_[7] for p_ in sb_all], 0),
                        steps_since_click(yt_a, v_a),
                    )
            h_cpu = held[key]
        isum = np.zeros(4)
        _small_parts: list[tuple[np.ndarray, ...]] = []
        for i in range(0, len(idx), EB):
            if not big and i % ev_blk == 0:
                pk_c, it_c, cast_c, yl_c, v_c, n_c = h_cpu[i // ev_blk]
                if feed.host_expand:
                    dev0 = jax.devices()[0]
                    o_ex = tuple(jax.device_put(x[:n_c], dev0) for x in jax.block_until_ready(d.stream.expand_host(pk_c, bitpack_mods=feed.bitpack_mods)))
                else:
                    o_ex = tuple(x[:n_c] for x in d.stream.expand_dev(tuple(jax.device_put(x) for x in pk_c)))
                Xs, Gs, Ms = o_ex[:3]
                ENTs = o_ex[3] if aux_gdef is not None else None
                MI_, MR_, MS_, A_, AI_, AM_, HI_ = o_ex[4:]
                ABMs = (MI_, MR_, MS_, A_, AI_, AM_, *(jax.device_put(x) for x in cast_c), HI_)
                ITs = tuple(jax.device_put(x) for x in it_c)
                YLs = jax.device_put(yl_c)
                Vs = jax.device_put(v_c) if aux_gdef is not None else None
                at = np.r_[np.full(i, -1), np.arange(n_c)]
            elif big and i % ev_blk == 0:
                bi = idx[i:i + ev_blk]
                bi_exp = np.pad(bi, (0, ev_blk - len(bi)), constant_values=bi[0]) if (feed.host_expand and len(bi) < ev_blk) else bi
                xgm_, abm_ = feed.expand(bi_exp)
                Xs, Gs, Ms = (jax.device_put(v[:len(bi)]) for v in xgm_[:3])
                ENTs = jax.device_put(xgm_[3][:len(bi)]) if aux_gdef is not None else None
                if d.small is not None:
                    _sb = d.small.batch(bi)
                    _small_parts.append(_sb)
                    yl_bi = np.stack([_sb[0], _sb[2], _sb[1], _sb[5], _sb[6], _sb[7]], -1).astype(np.int32)
                    v_bi = _sb[3]
                else:
                    yl_bi, v_bi = _labs_and_v(bi)
                Vs = jax.device_put(v_bi) if aux_gdef is not None else None
                it_bi = d.IT.batch(bi) if hasattr(d.IT, "batch") else tuple(x[bi] for x in d.IT)
                ITs = tuple(jax.device_put(x) for x in it_bi)
                ABMs = tuple(jax.device_put(x[:len(bi)]) for x in abm_)
                at = np.r_[np.full(i, -1), np.arange(len(bi))]
                YLs = jax.device_put(yl_bi)
            j = at[i:i + EB]
            k = np.pad(j, (0, EB - len(j)), constant_values=j[0])
            ep_ = np.pad(idx[i:i + EB], (0, EB - len(j)), constant_values=idx[i])
            cp_ = Cap(0, 0, 0) if feed.dense_layout else caps.cap(max(caps.TOK[ep_].sum(), caps.floor(EB)), ep_[None])
            un = lambda z, n=len(j): np.asarray(z)[:n]
            o_ = evb(p, jnp.asarray(k), Xs, Gs, Ms, cp_, ITs, ABMs, YLs, ENTs, Vs)
            outs.append((un, jax.device_get(o_) if big else o_))
        if not big:
            outs = [(un, jax.device_get(o)) for un, o in outs]
        cat = lambda f: np.concatenate([un(f(o)) for un, o in outs])
        aux_acc: dict[str, list[float]] = {}
        for un, o in outs:
            isum += np.array([float(x) for x in o["isum"]])
            if "aux" in o:
                for ak, (ls_, cn_) in o["aux"].items():
                    pair = aux_acc.setdefault(ak, [0.0, 0.0])
                    pair[0] += float(ls_)
                    pair[1] += float(cn_)
        if not big and d.small is not None and key in held_small:
            yt, yg, yc, v, ys, yu, yq, since_idx = held_small[key]
        elif _small_parts:
            yt = np.concatenate([p_[0] for p_ in _small_parts], 0)
            yg = np.concatenate([p_[1] for p_ in _small_parts], 0)
            yc = np.concatenate([p_[2] for p_ in _small_parts], 0)
            v = np.concatenate([p_[3] for p_ in _small_parts], 0)
            ys = np.concatenate([p_[5] for p_ in _small_parts], 0)
            yu = np.concatenate([p_[6] for p_ in _small_parts], 0)
            yq = np.concatenate([p_[7] for p_ in _small_parts], 0)
            since_idx = steps_since_click(yt, v)
        elif d.small is not None:
            yt, yg, yc, v, _, ys, yu, yq = d.small.batch(idx)
            since_idx = steps_since_click(yt, v)
        else:
            v = V[idx]
            yt, yc, yg = Yt[idx], Yc[idx], Yg[idx]
            ys, yu, yq = d.Ys[idx], d.Yu[idx], d.Yq[idx]
            since_idx = since[idx]
        pt = cat(lambda o: o["pt"])
        act = (yt != 0) & v
        mc = (yc >= 0) & v
        pc = cat(lambda o: o["pc"])
        mg = (yg >= 0) & (yt == 2) & v
        pg = cat(lambda o: o["pg"])
        r = dict(type_on_actions=float((pt == yt)[act].mean()), cell=float((pc == yc)[mc].mean()),
                 direction=float((pc // len(RADII) == yc // len(RADII))[mc].mean()),
                 target=float((pg == yg)[mg].mean()))
        z = cat(lambda o: o["z"])
        ch = (yt != 0) & v
        pos, neg = z[ch], z[v & ~ch]
        rk = np.concatenate([pos, neg]).argsort().argsort() + 1
        r["chg_auc"] = float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / max(1, len(pos) * len(neg)))
        pz = 1 / (1 + np.exp(-z[v]))
        yv = ch[v]
        bce = lambda q: float(-(yv * np.log(np.clip(q, 1e-06, 1)) + (1 - yv) * np.log(np.clip(1 - q, 1e-06, 1))).mean())
        r.update(act_ll=bce(pz), act_ll_base=bce(haz[since_idx[v]]))
        cnc_ = cat(lambda o: o["cnc"]) & v
        wt_ = act & (yg != LABEL_MASKED) & ~cnc_
        lpt, lpc, lpg = (cat(lambda o, k_=k_: o[k_]) for k_ in ("lpt", "lpc", "lpg"))
        r["nll_type"] = float(-lpt[wt_].mean()) if wt_.any() else 0.0
        r["nll_cell"] = float(-lpc[mc].mean()) if mc.any() else 0.0
        r["nll_target"] = float(-lpg[mg].mean()) if mg.any() else 0.0
        r["nll_cell_d"] = float(-cat(lambda o: o["lpcd"])[mc].mean()) if mc.any() else 0.0
        r["nll_gate"] = r["act_ll"]
        cok_ = cat(lambda o: o["cok"])
        for nm_, i_, y_ in (("slot", 0, ys), ("cast_unit", 1, yu), ("cast_cell", 2, yq)):
            mk_ = (y_ >= 0) & v & cok_
            r[f"nll_{nm_}"] = float(-cat(lambda o: o["cast"][i_])[mk_].mean()) if mk_.any() else 0.0
            r[f"n_{nm_}"] = int(mk_.sum())
        r["nll_item"] = float(isum[0] / max(isum[1], 1))
        r["nll_item_uses"] = float(isum[2] / max(isum[3], 1))
        r["nll"] = r["nll_type"] + r["nll_cell"] + r["nll_target"] + r["nll_gate"]
        r["nll_all"] = r["nll"] + r["nll_slot"] + r["nll_cast_unit"] + r["nll_cast_cell"]
        if aux_acc:
            r["aux"] = {ak: round(ls_ / max(cn_, 1.0), 4) for ak, (ls_, cn_) in sorted(aux_acc.items())}
        if return_by_hero:
            E = d.stream.E
            h_arr = np.array([str(E[i].get("hero")) for i in idx])
            by_hero: dict[str, dict[str, Any]] = {}
            for h in sorted(set(h_arr.tolist())):
                mh = h_arr == h
                m2 = mh[:, None]
                nt = float(-lpt[m2 & wt_].mean()) if (m2 & wt_).any() else 0.0
                nc = float(-lpc[m2 & mc].mean()) if (m2 & mc).any() else 0.0
                ng = float(-lpg[m2 & mg].mean()) if (m2 & mg).any() else 0.0
                vm = m2 & v
                if vm.any():
                    pzh = 1 / (1 + np.exp(-z[vm]))
                    yvh = ch[vm]
                    ngate = float(-(yvh * np.log(np.clip(pzh, 1e-06, 1)) + (1 - yvh) * np.log(np.clip(1 - pzh, 1e-06, 1))).mean())
                else:
                    ngate = 0.0
                by_hero[h] = {
                    "nll": round(nt + nc + ng + ngate, 4),
                    "nll_type": round(nt, 4),
                    "nll_cell": round(nc, 4),
                    "nll_target": round(ng, 4),
                    "nll_gate": round(ngate, 4),
                    "crops": int(mh.sum()),
                }
            return r, by_hero
        return r
    return ev


# ----------------------------------------------------------------------------------------------------------- export

def export(a: TrainArgs, d: Data, best_p: Any, yt_train: np.ndarray, linear_bag: bool) -> None:
    """Write model.txt and its companions beside a.out (dotabc.training.export.write_model).

    Args:
        a: the resolved arguments.
        d: the data (the stream's crop length).
        best_p: the parameters to export.
        yt_train: [n] int, the training type labels at valid steps (the type prior).
        linear_bag: the run trained the modifier bag linear (bit-packed inputs or TPU), else with its ReLU.
    """
    layout = [LAYOUT_VERSION, a.frame == "world", a.hist if a.hist >= 0 else d.stream.L, a.model.band, BOUNTY_PERIOD]
    export_.write_model(a.out, best_p, a.model.width, yt_train, layout, model.TATTN_ROPE, mod_bag=0 if linear_bag else 1)


def main(argv: Sequence[str] | None = None) -> dict:
    """Parse the arguments and train.

    Args:
        argv: the command-line arguments (default sys.argv[1:]).

    Returns:
        The metrics dict.
    """
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
