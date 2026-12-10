"""Verify `dotapolicy` runs completely standalone with zero `dotabc` imports and explicit `FeatureTables`."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def make_synthetic_tables(n_ab=16, n_lv=5, k_abkv=4, n_heroes=8, k_hkv=6, n_units=7, k_ukv=5, n_mod=20):
    from dotapolicy import FeatureTables

    rng = np.random.default_rng(42)
    return FeatureTables(
        abkv_s=rng.normal(size=(2, n_ab + 1, n_lv + 1, k_abkv)).astype(np.float32),
        hkv_s=rng.normal(size=(2, n_heroes + 1, k_hkv)).astype(np.float32),
        ukv_s=rng.normal(size=(2, n_units + 1, k_ukv)).astype(np.float32),
        tower_t2_s=np.array([1500.0, 1500.0], dtype=np.float32),
        keep=(1, 3, 5, 7, 11),
        kinds=("timed", "permanent", "aura"),
        kind=np.array([0] + [(i % 3) + 1 for i in range(n_mod)], dtype=np.int32),
    )


def make_synthetic_batch(rng, B, T, U=16, K=8, NA=12, n_ab=16, n_mod=20):
    import jax.numpy as jnp
    from dotapolicy.consts import KA, NF, NG

    X = rng.normal(size=(B, T, U, NF)).astype(np.float32) * 0.2
    X[..., 0] = 0.0
    X[..., 0, 0] = 1.0  # our hero in slot 0
    X[..., 1] = 0.0
    X[..., 1, 1] = 1.0  # enemy hero in slot 1
    X[..., 1, 12] = 1.0  # enemy hero visible
    G = rng.normal(size=(B, T, NG)).astype(np.float32) * 0.2
    M = rng.random(size=(B, T, U)) > 0.3
    M[..., 0] = True

    MI = rng.integers(0, n_mod + 1, size=(B, T, U, K), dtype=np.int32)
    MR = rng.uniform(-1.0, 100.0, size=(B, T, U, K)).astype(np.float32)
    MS = rng.integers(0, 5, size=(B, T, U, K)).astype(np.float32)
    A = np.zeros((B, T, NA, KA), dtype=np.float32)
    A[..., :6, 0] = 1.0
    A[..., 6:, 1] = 1.0
    A[..., :6, 8] = 0.25   # level 1
    A[..., :6, 9] = 1.0    # learnt
    A[..., :6, 14] = 1.0   # ok/castable
    A[..., :6, 16] = 0.0   # not hidden
    AI = rng.integers(1, n_ab + 1, size=(B, T, NA), dtype=np.int32)
    AM = np.ones((B, T, NA), dtype=bool)
    HI = np.zeros((B, 3), dtype=np.int32)
    HI[:, 0] = 1
    HI[:, 1] = 2
    HI[:, 2] = 0  # kv set 0

    abmod = (
        jnp.asarray(MI),
        jnp.asarray(MR),
        jnp.asarray(MS),
        jnp.asarray(A),
        jnp.asarray(AI),
        jnp.asarray(AM),
        None,
        jnp.asarray(HI),
    )
    return jnp.asarray(X), jnp.asarray(G), jnp.asarray(M), abmod


class StandaloneTest(unittest.TestCase):
    def test_no_dotabc_dependency(self):
        # in a fresh interpreter: other tests in the same run import dotabc themselves
        code = ("import sys, dotapolicy; "
                "print([m for m in sys.modules if m == 'dotabc' or m.startswith('dotabc.')])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, "[]", f"dotapolicy unexpectedly imported dotabc: {out}")

    def test_explicit_tables_forward(self):
        import jax
        from dotapolicy import MidLanePolicy, ModelArgs

        tables = make_synthetic_tables()
        rng = np.random.default_rng(0)
        X, G, M, abmod = make_synthetic_batch(rng, B=2, T=12)

        for enc_type in ("fast10",):
            args = ModelArgs(width=32, layers=2, latents=4, tattn=2, tattn_heads=2, band=8, layout="dense", enc_type=enc_type)
            pol = MidLanePolicy(args, jax.random.PRNGKey(0), items=0, abmod=(17, 20), rune_targets=2, tables=tables)
            out = pol.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
            self.assertEqual(out.type_logits.shape, (2, 12, 6))
            self.assertEqual(out.cell_logits.shape, (2, 12, 64))
            self.assertEqual(out.target_logits.shape, (2, 12, 18))
            self.assertEqual(out.gate_logit.shape, (2, 12))
            self.assertEqual(out.cast_slot_logits.shape, (2, 12, 6))
            self.assertTrue(np.isfinite(np.asarray(out.core)).all(), enc_type)


if __name__ == "__main__":
    unittest.main()
