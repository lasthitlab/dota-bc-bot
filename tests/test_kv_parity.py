"""Parity tests: single-step KV-cache `step()` vs full-sequence `forward()`.

Tests:
  1. `TemporalCore.step()` vs `TemporalCore.__call__()` with:
     - `T > band` (ring-buffer wrap-around!)
     - absent steps (`M.any(-1) == False`) mixed into the sequence
  2. Vectorized `reset_cache(cache, reset_mask)` mid-rollout matches a fresh sequence from step 0.
  3. Full `MidLanePolicy.step()` vs `MidLanePolicy.forward()` for both `stack` and `fast10` encoders.
"""
from __future__ import annotations

import os
import unittest

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")


class KVCacheParityTest(unittest.TestCase):
    def test_temporal_core_step_vs_seq_with_wrap_and_absent(self):
        import jax
        import jax.numpy as jnp
        from dotapolicy import TemporalCore

        rng = np.random.default_rng(7)
        B, T, W, L, H, band = 3, 25, 32, 2, 2, 8  # T=25 > band=8 exercises >3 ring wrap-arounds
        k2 = iter(jax.random.split(jax.random.PRNGKey(3), 64))
        core = TemporalCore(W, L, H, k2)

        s = jnp.asarray(rng.normal(size=(B, T, W)), dtype=jnp.float32)
        M = rng.random(size=(B, T, 4)) > 0.35
        # Force some completely absent steps in the middle and start
        M[0, 3, :] = False
        M[0, 10, :] = False
        M[1, 0, :] = False
        M[2, 7:10, :] = False
        M_j = jnp.asarray(M)

        seq_out = np.asarray(core(s, M_j, band, attn="einsum"), np.float32)

        cache = core.init_cache(B, band)
        step_fn = jax.jit(lambda x, v, c: core.step(x, v, c))
        step_outs = []
        for t in range(T):
            y_t, cache = step_fn(s[:, t], M_j[:, t].any(-1), cache)
            step_outs.append(np.asarray(y_t, np.float32))
        step_out = np.stack(step_outs, axis=1)

        atol = 2e-2 if jax.default_backend() == "tpu" else 2e-3
        np.testing.assert_allclose(step_out, seq_out, rtol=2e-3, atol=atol)

    def test_reset_cache_mid_batch(self):
        import jax
        import jax.numpy as jnp
        from dotapolicy import TemporalCore, reset_cache

        rng = np.random.default_rng(11)
        B, T1, T2, W, L, H, band = 2, 10, 9, 32, 2, 2, 6
        k2 = iter(jax.random.split(jax.random.PRNGKey(5), 64))
        core = TemporalCore(W, L, H, k2)

        s1 = jnp.asarray(rng.normal(size=(B, T1, W)), dtype=jnp.float32)
        s2 = jnp.asarray(rng.normal(size=(B, T2, W)), dtype=jnp.float32)
        M1 = jnp.ones((B, T1, 4), dtype=jnp.bool_)
        M2 = jnp.ones((B, T2, 4), dtype=jnp.bool_)

        # Run T1 steps on both slots, then reset slot 0 ONLY, then run T2 steps
        cache = core.init_cache(B, band)
        for t in range(T1):
            _, cache = core.step(s1[:, t], M1[:, t].any(-1), cache)

        cache = reset_cache(cache, jnp.array([True, False]))
        outs = []
        for t in range(T2):
            y_t, cache = core.step(s2[:, t], M2[:, t].any(-1), cache)
            outs.append(np.asarray(y_t, np.float32))
        outs = np.stack(outs, axis=1)

        # Slot 0 should match a fresh sequence of s2[0:1] alone
        ref_slot0 = np.asarray(core(s2[0:1], M2[0:1], band, attn="einsum"), np.float32)[0]
        # Slot 1 should match the concatenated sequence s1[1:2] + s2[1:2]
        s_cat = jnp.concatenate([s1[1:2], s2[1:2]], axis=1)
        m_cat = jnp.concatenate([M1[1:2], M2[1:2]], axis=1)
        ref_slot1 = np.asarray(core(s_cat, m_cat, band, attn="einsum"), np.float32)[0, T1:]

        atol = 2e-2 if jax.default_backend() == "tpu" else 2e-3
        np.testing.assert_allclose(outs[0], ref_slot0, rtol=2e-3, atol=atol)
        np.testing.assert_allclose(outs[1], ref_slot1, rtol=2e-3, atol=atol)

    def test_midlane_policy_step_vs_forward(self):
        import jax
        from dotapolicy import MidLanePolicy, ModelArgs
        from tests.test_policy_standalone import make_synthetic_batch, make_synthetic_tables

        tables = make_synthetic_tables()
        rng = np.random.default_rng(19)
        B, T, band = 2, 14, 6
        X, G, M, abmod = make_synthetic_batch(rng, B=B, T=T)

        for enc_type in ("stack", "fast10"):
            args = ModelArgs(
                width=32, layers=2, latents=2, tattn=2, tattn_heads=2, band=band, layout="dense", enc_type=enc_type
            )
            pol = MidLanePolicy(args, jax.random.PRNGKey(2), items=0, abmod=(17, 20), rune_targets=2, tables=tables)
            seq = pol.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")

            cache = pol.init_cache(B)
            step_type, step_cell, step_tgt, step_gate, step_slot, step_core = [], [], [], [], [], []
            for t in range(T):
                abmod_t = tuple(arr[:, t] if (i < 6 and arr is not None) else arr for i, arr in enumerate(abmod))
                po, cache = pol.step(X[:, t], G[:, t], M[:, t], cache, abmod=abmod_t)
                step_type.append(np.asarray(po.type_logits, np.float32))
                step_cell.append(np.asarray(po.cell_logits, np.float32))
                step_tgt.append(np.asarray(po.target_logits, np.float32))
                step_gate.append(np.asarray(po.gate_logit, np.float32))
                step_slot.append(np.asarray(po.cast_slot_logits, np.float32))
                step_core.append(np.asarray(po.core, np.float32))

            # TemporalCore uses bfloat16 matmuls (TPU MXU 1-2 ULP ~ 1.5e-2; CPU ~ 3e-3).
            atol = 2e-2 if jax.default_backend() == "tpu" else 5e-3
            np.testing.assert_allclose(np.stack(step_core, 1), np.asarray(seq.core), rtol=2e-3, atol=atol, err_msg=enc_type)
            np.testing.assert_allclose(np.stack(step_type, 1), np.asarray(seq.type_logits), rtol=2e-3, atol=atol, err_msg=enc_type)
            np.testing.assert_allclose(np.stack(step_cell, 1), np.asarray(seq.cell_logits), rtol=2e-3, atol=atol, err_msg=enc_type)
            np.testing.assert_allclose(np.stack(step_tgt, 1), np.asarray(seq.target_logits), rtol=2e-3, atol=atol, err_msg=enc_type)
            np.testing.assert_allclose(np.stack(step_gate, 1), np.asarray(seq.gate_logit), rtol=2e-3, atol=atol, err_msg=enc_type)
            np.testing.assert_allclose(np.stack(step_slot, 1), np.asarray(seq.cast_slot_logits), rtol=2e-3, atol=atol, err_msg=enc_type)

    def test_hero_r16_both_zero_init_and_kv_parity(self):
        import jax
        import jax.numpy as jnp
        from dotapolicy import MidLanePolicy, ModelArgs
        from tests.test_policy_standalone import make_synthetic_batch, make_synthetic_tables

        tables = make_synthetic_tables()
        rng = np.random.default_rng(23)
        B, T, band = 2, 10, 6
        X, G, M, abmod = make_synthetic_batch(rng, B=B, T=T)

        base_args = ModelArgs(width=32, layers=2, latents=2, tattn=2, tattn_heads=2, band=band, layout="dense", enc_type="fast10")
        moe_args = ModelArgs(width=32, layers=2, latents=2, tattn=2, tattn_heads=2, band=band, layout="dense", enc_type="fast10",
                             core_moe="hero_r16_both")
        p0 = MidLanePolicy(base_args, jax.random.PRNGKey(5), items=0, abmod=(17, 20), rune_targets=2, tables=tables)
        p1 = MidLanePolicy(moe_args, jax.random.PRNGKey(5), items=0, abmod=(17, 20), rune_targets=2, tables=tables)
        # Step 0 zero-init matches dense baseline exactly
        s0 = p0.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
        s1 = p1.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
        np.testing.assert_array_equal(np.asarray(s0.core), np.asarray(s1.core))

        # With non-zero residual LoRA weights, step() matches forward()
        from flax import nnx
        for blk in p1.temporal.blocks:
            blk.res_b.w = nnx.Param(jax.nn.initializers.normal(0.05)(jax.random.PRNGKey(7), blk.res_b.w[...].shape))
            blk.res_b2.w = nnx.Param(jax.nn.initializers.normal(0.05)(jax.random.PRNGKey(8), blk.res_b2.w[...].shape))
        seq = p1.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
        assert not np.allclose(np.asarray(s0.core), np.asarray(seq.core))
        cache = p1.init_cache(B)
        step_core = []
        for t in range(T):
            abmod_t = tuple(arr[:, t] if (i < 6 and arr is not None) else arr for i, arr in enumerate(abmod))
            po, cache = p1.step(X[:, t], G[:, t], M[:, t], cache, abmod=abmod_t)
            step_core.append(np.asarray(po.core, np.float32))
        np.testing.assert_allclose(np.stack(step_core, 1), np.asarray(seq.core), rtol=5e-3, atol=1.5e-2)

    def test_swiglu4x_kv_parity(self):
        import jax
        from dotapolicy import MidLanePolicy, ModelArgs
        from tests.test_policy_standalone import make_synthetic_batch, make_synthetic_tables

        tables = make_synthetic_tables()
        rng = np.random.default_rng(29)
        B, T, band = 2, 10, 6
        X, G, M, abmod = make_synthetic_batch(rng, B=B, T=T)
        args = ModelArgs(width=32, layers=2, latents=2, tattn=2, tattn_heads=2, band=band, layout="dense",
                         enc_type="fast10", core_moe="swiglu4x")
        pol = MidLanePolicy(args, jax.random.PRNGKey(9), items=0, abmod=(17, 20), rune_targets=2, tables=tables)
        seq = pol.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
        cache = pol.init_cache(B)
        step_core = []
        for t in range(T):
            abmod_t = tuple(arr[:, t] if (i < 6 and arr is not None) else arr for i, arr in enumerate(abmod))
            po, cache = pol.step(X[:, t], G[:, t], M[:, t], cache, abmod=abmod_t)
            step_core.append(np.asarray(po.core, np.float32))
        atol = 2.5e-2 if jax.default_backend() == "tpu" else 5e-3
        np.testing.assert_allclose(np.stack(step_core, 1), np.asarray(seq.core), rtol=2e-3, atol=atol)

    def test_decoupled_core_width_kv_parity(self):
        import jax
        from dotapolicy import MidLanePolicy, ModelArgs
        from tests.test_policy_standalone import make_synthetic_batch, make_synthetic_tables

        tables = make_synthetic_tables()
        rng = np.random.default_rng(31)
        B, T, band = 2, 10, 6
        X, G, M, abmod = make_synthetic_batch(rng, B=B, T=T)
        args = ModelArgs(width=32, core_width=64, layers=2, latents=4, tattn=4, tattn_heads=2, band=band,
                         layout="dense", enc_type="fast10", core_moe="swiglu4x")
        pol = MidLanePolicy(args, jax.random.PRNGKey(11), items=12, abmod=(17, 20), rune_targets=2, tables=tables)
        seq = pol.forward(X, G, M, attn="einsum", abmod=abmod, layout="dense")
        assert seq.core.shape == (B, T, 64) and seq.ent.shape[-1] == 32 and seq.abt.shape[-1] == 32
        cache = pol.init_cache(B)
        step_core, step_tgt, step_slot = [], [], []
        for t in range(T):
            abmod_t = tuple(arr[:, t] if (i < 6 and arr is not None) else arr for i, arr in enumerate(abmod))
            po, cache = pol.step(X[:, t], G[:, t], M[:, t], cache, abmod=abmod_t)
            step_core.append(np.asarray(po.core, np.float32))
            step_tgt.append(np.asarray(po.target_logits, np.float32))
            step_slot.append(np.asarray(po.cast_slot_logits, np.float32))
        atol = 2.5e-2 if jax.default_backend() == "tpu" else 8e-3
        np.testing.assert_allclose(np.stack(step_core, 1), np.asarray(seq.core), rtol=2e-3, atol=atol)
        np.testing.assert_allclose(np.stack(step_tgt, 1), np.asarray(seq.target_logits), rtol=2e-3, atol=atol)
        np.testing.assert_allclose(np.stack(step_slot, 1), np.asarray(seq.cast_slot_logits), rtol=2e-3, atol=atol)


if __name__ == "__main__":
    unittest.main()
