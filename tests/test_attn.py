"""The temporal core's cuDNN attention paths (dotabc.kernel) against the einsum path, on CPU: the same jax.nn.dot_product_attention
arguments with implementation "xla" (the masking, banding and length semantics; not the cuDNN kernel's numerics).

    JAX_PLATFORMS=cpu python -m unittest tests.test_attn
"""
import os
import unittest

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def presence(rng, B, T, U, lens):
    M = np.zeros((B, T, U), bool)
    for b, n in enumerate(lens):
        M[b, :n, rng.integers(0, U, n)] = True
    return M


def make_core(W, L, H=4):
    import jax
    from dotabc.models.policy import TemporalCore
    k2 = iter(jax.random.split(jax.random.PRNGKey(1), 64))
    return TemporalCore(W, L, H, k2)


class Attn(unittest.TestCase):
    def setUp(self):
        from dotabc.models import attention as kernel, policy as model
        self.model, self.kernel, self.saved = model, kernel, kernel.CUDNN_IMPL
        self.saved_pallas = kernel.PALLAS_INTERPRET
        kernel.CUDNN_IMPL = "xla"
        kernel.PALLAS_INTERPRET = True

    def tearDown(self):
        self.kernel.CUDNN_IMPL = self.saved
        self.kernel.PALLAS_INTERPRET = self.saved_pallas

    def run_core(self, mode, graphdef, state, s, M, band):
        import jax, jax.numpy as jnp
        from flax import nnx
        pr = jnp.asarray(M.any(2))
        core = lambda st: nnx.merge(graphdef, st)(s, jnp.asarray(M), band, mode)
        f = lambda st: (core(st) * pr[..., None]).sum()   # the present steps' sum
        return np.asarray(core(state), np.float32), jax.grad(f)(state)

    def test_attend(self):
        import jax.numpy as jnp
        kn = self.kernel
        rng = np.random.default_rng(0)
        B, T, H, D, band = 6, 96, 4, 16, 24
        lens = [96, 60, 30, 5, 1, 0]                        # short crops: padded queries past the band of any key
        M = presence(rng, B, T, 3, lens)
        bf = lambda x: jnp.asarray(x, jnp.bfloat16).astype(jnp.float32)
        q, k, v = (bf(rng.normal(size=(B, T, H, D))) for _ in range(3))
        ii, jj = np.arange(T)[:, None], np.arange(T)[None]
        dl = ii - jj
        ok = jnp.asarray((dl >= 0)[None, None] & (M.any(2)[:, None, None, :] | (dl == 0)[None, None]) & (dl < band)[None, None])
        n = jnp.maximum(jnp.asarray(M.any(2).sum(1)), 1).astype(jnp.int32)
        ref = np.asarray(kn.attend(q, k, v, ok, n, "einsum", band))
        pr = M.any(2)
        for mode in ("cudnn", "cudnn_mask", "pallas"):
            o = np.asarray(kn.attend(q, k, v, ok, n, mode, band), np.float32)
            self.assertTrue(np.isfinite(o).all(), mode)
            err = np.abs(o - ref)[pr].max()
            self.assertLess(err, 2e-2, mode)              # bf16 probabilities in the fused path
            if mode == "cudnn_mask":
                self.assertLess(np.abs(o - ref).max(), 2e-2)  # the exact mask: padded queries too

    def test_core_and_grad(self):
        import jax
        from flax import nnx
        rng = np.random.default_rng(1)
        B, T, W, band = 4, 80, 32, 32
        M = presence(rng, B, T, 3, [80, 41, 7, 1])
        s = jax.numpy.asarray(rng.normal(size=(B, T, W)), jax.numpy.float32)
        graphdef, state = nnx.split(make_core(W, 2), nnx.Param)
        ref, gref = self.run_core("einsum", graphdef, state, s, M, band)
        pr = M.any(2)
        leaves = lambda g: [np.asarray(x, np.float32) for x in jax.tree_util.tree_leaves(g)]
        gs = {}
        for mode in ("cudnn", "cudnn_mask", "pallas"):
            out, g = self.run_core(mode, graphdef, state, s, M, band)
            self.assertTrue(np.isfinite(out).all(), mode)
            rel = np.abs(out - ref)[pr].max() / np.abs(ref[pr]).max()
            self.assertLess(rel, 3e-2, mode)
            gs[mode] = leaves(g)
            for a, b in zip(gs[mode], leaves(gref)):      # the einsum path's softmax is bf16: a relative norm
                self.assertTrue(np.isfinite(a).all(), mode)
                self.assertLess(np.linalg.norm(a - b), 5e-2 * max(np.linalg.norm(b), 1e-6), mode)
        for a, b in zip(gs["cudnn"], gs["cudnn_mask"]):  # the two encodings of the mask: the same loss gradient
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)

    def test_mode_choice(self):
        kn = self.kernel
        M = presence(np.random.default_rng(2), 3, 10, 2, [10, 4, 0])
        self.assertEqual(kn.present_prefix(M), 0)
        self.assertEqual(kn.select("auto", "cpu", M), "einsum")
        self.assertEqual(kn.select("einsum", "gpu", M), "einsum")
        self.assertEqual(kn.select("auto", "gpu", M), "cudnn")
        self.assertEqual(kn.select("auto", "tpu", M), "einsum")
        self.assertEqual(kn.select("pallas", "tpu", M), "pallas")
        M[1, 7] = True                                     # a present step after an absent one
        self.assertEqual(kn.present_prefix(M), 1)
        self.assertEqual(kn.select("cudnn", "gpu", M), "cudnn_mask")
        self.assertEqual(kn.select("auto", "tpu", M), "einsum")
        self.assertEqual(kn.select("pallas", "tpu", M), "einsum")


if __name__ == "__main__":
    unittest.main()
