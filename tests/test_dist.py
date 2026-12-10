"""Unit tests for `dotapolicy.dist` (sampling, masking, log_prob, entropy, KL, finite gradients)."""
from __future__ import annotations

import os
import unittest

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")


class ActionDistTest(unittest.TestCase):
    def test_sample_logp_kl_and_grads(self):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from dotapolicy import MidLanePolicy, ModelArgs, can_issue, dist
        from tests.test_policy_standalone import make_synthetic_batch, make_synthetic_tables

        tables = make_synthetic_tables()
        rng = np.random.default_rng(123)
        X, G, M, abmod = make_synthetic_batch(rng, B=2, T=8)

        args = ModelArgs(width=32, layers=1, latents=2, tattn=2, tattn_heads=2, band=8, layout="dense", enc_type="fast10")
        pol = MidLanePolicy(args, jax.random.PRNGKey(0), items=0, abmod=(17, 20), rune_targets=2, tables=tables)
        pol_ref = MidLanePolicy(args, jax.random.PRNGKey(99), items=0, abmod=(17, 20), rune_targets=2, tables=tables)

        out = pol.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
        out_ref = pol_ref.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
        slot_mask = can_issue(abmod[3], abmod[5])
        masks = dist.default_masks(out, M, slot_mask)

        # 1. Sample + logp consistency
        act, lp_sample = dist.sample(pol, out, masks, jax.random.PRNGKey(7))
        lp_eval, ent, _ = dist.log_prob_and_entropy(pol, out, masks, act)
        np.testing.assert_allclose(np.asarray(lp_sample), np.asarray(lp_eval), rtol=1e-6, atol=1e-6)
        self.assertTrue((np.asarray(lp_eval) <= 1e-6).all())
        self.assertTrue((np.asarray(ent) >= -1e-6).all())

        # 2. KL(p || p) == 0, KL(p || q) >= 0
        kl_self = np.asarray(dist.kl_divergence(out, out, masks, act))
        np.testing.assert_allclose(kl_self, 0.0, atol=1e-6)
        kl_diff = np.asarray(dist.kl_divergence(out, out_ref, masks, act))
        self.assertTrue((kl_diff >= -1e-6).all())
        self.assertGreater(float(kl_diff.mean()), 0.0)

        # 3. Finite gradients through PPO-style surrogate + entropy + KL
        graphdef, state = nnx.split(pol, nnx.Param)

        def ppo_loss(st):
            p = nnx.merge(graphdef, st)
            o = p.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
            lp, e, _ = dist.log_prob_and_entropy(p, o, masks, act)
            kl = dist.kl_divergence(o, out_ref, masks, act)
            ratio = jnp.exp(lp - jax.lax.stop_gradient(lp_sample))
            return -(ratio.mean() + 0.01 * e.mean() - 0.1 * kl.mean())

        loss_val, grads = jax.value_and_grad(ppo_loss)(state)
        self.assertTrue(np.isfinite(float(loss_val)))
        for leaf in jax.tree_util.tree_leaves(grads):
            self.assertTrue(np.isfinite(np.asarray(leaf)).all())


if __name__ == "__main__":
    unittest.main()
