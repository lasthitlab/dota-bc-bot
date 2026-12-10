"""Equivalence tests for the C++ host expander, host modifier bitpacking, and GIL-free gather_runs_f."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
FIX = Path(__file__).resolve().parent / "fixtures" / "tiny"


class ExpandCppEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from dotabc.data import expand_cpu, features as inputs
        from dotabc.training.train import MOD_SUBSET

        cls.lib = expand_cpu.get_lib()
        if cls.lib is None:
            raise unittest.SkipTest("g++/clang++ unavailable; skipping C++ expander tests")
        inputs.set_subset(MOD_SUBSET)
        inputs.set_kv_sets([("A", "6987"), ("B", "6997")])

    def _xla_expand(self, ws, pk):
        import jax
        from dotabc.data import streams

        cpu = jax.devices("cpu")[0]
        fn = jax.jit(ws._expand_fn())
        div = jax.device_put(streams.div_tables(), cpu)
        leaves = tuple(jax.device_put(x, cpu) for x in pk)
        return tuple(np.asarray(x) for x in fn(div, leaves))

    def test_cpp_expand_matches_xla(self) -> None:
        """C++ expand_host must match XLA _expand_fn across all 11 outputs (lane and world frames)."""
        from dotabc.data.dataset import WholeStream

        for world in (False, True):
            ws = WholeStream(FIX, world=world, hist=0)
            ids = np.arange(0, 8, dtype=np.int64)
            pk = ws.packed(ids)
            cpp_out = tuple(np.asarray(x) for x in ws.expand_host(pk, bitpack_mods=False))
            xla_out = self._xla_expand(ws, pk)
            self.assertEqual(len(cpp_out), len(xla_out))

            names = ("X", "G", "M", "ENT", "MI", "MR", "MS", "A", "AI", "AM", "HI")
            for nm, c_arr, x_arr in zip(names, cpp_out, xla_out):
                self.assertEqual(c_arr.shape, x_arr.shape, f"{nm} shape mismatch (world={world})")
                self.assertEqual(c_arr.dtype, x_arr.dtype, f"{nm} dtype mismatch (world={world})")
                if nm in ("M", "ENT", "MI", "MR", "MS", "AI", "AM", "HI"):
                    np.testing.assert_array_equal(c_arr, x_arr, err_msg=f"{nm} exact mismatch (world={world})")
                elif nm in ("X", "A"):
                    np.testing.assert_allclose(
                        c_arr.astype(np.float32), x_arr.astype(np.float32),
                        rtol=2e-2, atol=2e-2, err_msg=f"{nm} bf16 mismatch (world={world})",
                    )
                else:  # G (float32)
                    np.testing.assert_allclose(
                        c_arr, x_arr, rtol=1e-4, atol=1e-4, err_msg=f"{nm} f32 mismatch (world={world})",
                    )

    def test_host_bitpack_matches_device_bitpack(self) -> None:
        """Host C++ bitpack (uint32[15] + mf_sum bf16[3]) must match device bitpack computed from (MI, MR, MS, M)."""
        import jax
        import jax.numpy as jnp
        from dotabc.data import features as inputs
        from dotabc.data.dataset import WholeStream

        ws = WholeStream(FIX, world=False, hist=0)
        ids = np.arange(0, 8, dtype=np.int64)
        pk = ws.packed(ids)

        leg = tuple(np.asarray(x) for x in ws.expand_host(pk, bitpack_mods=False))
        bp = tuple(np.asarray(x) for x in ws.expand_host(pk, bitpack_mods=True))

        M = leg[2]
        MI, MR, MS = leg[4], leg[5], leg[6]
        bits_host, mf_host = bp[4], bp[5]

        # Reference device bitpack (same formula as policy.py / train.py prof-step)
        keep_ = np.array([0] + sorted(inputs.KEEP), dtype=np.int32)
        sub_ = np.zeros(max(len(inputs.KIND), int(keep_.max()) + 1), dtype=np.int32)
        sub_[keep_] = np.arange(len(keep_), dtype=np.int32)
        MI_ = jnp.asarray(MI, dtype=jnp.int32)
        on = (MI_ > 0) & jnp.asarray(M)[..., None]
        m_idx = jnp.asarray(sub_)[MI_]
        ki = jnp.asarray(inputs.KIND)[MI_] if inputs.KINDS else None
        mf_ref = np.asarray(
            (inputs.mod_features(jnp.asarray(MR), jnp.asarray(MS), jnp, ki) * on.astype(jnp.float32)[..., None])
            .sum(-2)
            .astype(jnp.bfloat16)
        )
        n_words = (len(keep_) + 31) // 32
        m_u = m_idx.astype(jnp.uint32)
        w_idx, b_msk = m_u >> jnp.uint32(5), jnp.uint32(1) << (m_u & jnp.uint32(31))
        bits_ref = np.asarray(
            jnp.stack(
                [jnp.bitwise_or.reduce(jnp.where((w_idx == wi) & on, b_msk, jnp.uint32(0)), axis=-1)
                 for wi in range(n_words)],
                axis=-1,
            )
        )

        # Where a unit has <= KMOD modifiers (true for virtually all units), bits and mf_sum must match exactly
        under_cap = (MI > 0).sum(-1) < inputs.KMOD
        self.assertTrue(bool(under_cap.any()))
        np.testing.assert_array_equal(bits_host[under_cap], bits_ref[under_cap])
        np.testing.assert_allclose(
            mf_host[under_cap].astype(np.float32),
            mf_ref[under_cap].astype(np.float32),
            rtol=2e-2, atol=2e-2,
        )

    def test_gather_runs_matches_python_with_placeholders(self) -> None:
        """gather_runs_f must match ChunkedArray.copy_into with lazy broadcast_to placeholders and guard nullptr."""
        from dotabc.data import streams

        rng = np.random.default_rng(7)
        # 129 parts: 125 unmounted non-contiguous broadcast_to placeholders + 4 mounted contiguous packs
        parts = [np.broadcast_to(np.zeros((), dtype=np.int32), (1000, 3)) for _ in range(129)]
        ca = streams.ChunkedArray(parts, np.int32, (3,))
        self.assertEqual(int((ca._ptrs == 0).sum()), 129)

        for idx in (10, 11, 50, 51):
            ca.set_part(idx, rng.integers(1, 999, size=(1000, 3), dtype=np.int32))
        self.assertEqual(int((ca._ptrs != 0).sum()), 4)

        lo = np.array([10500, 10950, 50100, 50980], dtype=np.int64)
        n_ = np.array([100, 120, 200, 60], dtype=np.int64)
        d0 = np.cumsum(n_) - n_
        tot = int(n_.sum())
        cp = tot + 50

        out = np.full((cp, 3), -7, dtype=np.int32)
        rc = self.lib.gather_runs_f(
            ca._ptrs.ctypes.data, ca.offsets.ctypes.data, ca.ends.ctypes.data,
            len(ca.parts), out.itemsize * 3,
            out.ctypes.data, lo.ctypes.data, d0.ctypes.data, n_.ctypes.data,
            len(lo), tot, cp,
        )
        self.assertEqual(rc, 0)

        ref = np.full((cp, 3), -7, dtype=np.int32)
        for l_, d_, k_ in zip(lo.tolist(), d0.tolist(), n_.tolist()):
            ca.copy_into(ref, d_, l_, k_)
        ref[tot:] = 0
        np.testing.assert_array_equal(out, ref)

        # Hitting an unmounted placeholder must return rc == -1 cleanly without crashing
        lo_bad = np.array([100], dtype=np.int64)
        n_bad = np.array([10], dtype=np.int64)
        d0_bad = np.array([0], dtype=np.int64)
        rc_bad = self.lib.gather_runs_f(
            ca._ptrs.ctypes.data, ca.offsets.ctypes.data, ca.ends.ctypes.data,
            len(ca.parts), out.itemsize * 3,
            out.ctypes.data, lo_bad.ctypes.data, d0_bad.ctypes.data, n_bad.ctypes.data,
            1, 10, cp,
        )
        self.assertEqual(rc_bad, -1)


if __name__ == "__main__":
    unittest.main()
