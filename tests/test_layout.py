"""Parity tests between compact (GPU) and dense (TPU) execution layouts in MidLanePolicy."""
from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from dotabc.consts import ABILITIES, NSPOT_G
from dotabc.data import features as inputs
from dotabc.models.policy import MidLanePolicy, ModelArgs, resolve_layout
from dotabc.training.bench import _make_synthetic_batch, _setup_tables
from dotabc.training.train import MOD_SUBSET


class LayoutParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _setup_tables("A=6987,B=6997", MOD_SUBSET)

    def test_resolve_layout(self) -> None:
        self.assertEqual(resolve_layout("auto", "tpu"), "dense")
        self.assertEqual(resolve_layout("auto", "gpu"), "compact")
        self.assertEqual(resolve_layout("auto", "cpu"), "compact")
        self.assertEqual(resolve_layout("dense", "gpu"), "dense")
        self.assertEqual(resolve_layout("compact", "tpu"), "compact")

    def test_forward_and_grad_parity_f32(self) -> None:
        B, T = 2, 16
        X, G, M, Yt, Yg, Yc, V, CW, IT, ABM, cap = _make_synthetic_batch(B, T, seed=42, in_dtype=jnp.float32)
        ma = ModelArgs(width=64, layers=2, latents=2, tattn=2, tattn_heads=4, band=16)
        policy = MidLanePolicy(
            ma, jax.random.PRNGKey(0),
            items=inputs.ITEM_TABS[0].shape[2] + inputs.ND,
            abmod=(len(ABILITIES) + 1, len(inputs.vocab())),
            rune_targets=NSPOT_G,
        )
        graphdef, state = nnx.split(policy, nnx.Param)

        def run(st, layout: str):
            net = nnx.merge(graphdef, st)
            return net(
                X, G, M, attn="einsum", dtype=None, compact=cap, with_core=True,
                inv=inputs.item_feats(G, IT[0], IT[1], ABM[9][:, 2:3])[:2],
                abmod=(*ABM[:7], ABM[9]), cast_slot=ABM[6], layout=layout,
            )

        out_c = run(state, "compact")
        out_d = run(state, "dense")
        leaves_c = jax.tree_util.tree_leaves(out_c)
        leaves_d = jax.tree_util.tree_leaves(out_d)
        self.assertEqual(len(leaves_c), len(leaves_d))
        for i, (lc, ld) in enumerate(zip(leaves_c, leaves_d)):
            lc_np, ld_np = np.asarray(lc), np.asarray(ld)
            mask = np.isfinite(lc_np) & (lc_np > -1e8)
            max_diff = float(np.max(np.abs(lc_np[mask] - ld_np[mask]))) if mask.any() else 0.0
            self.assertLess(max_diff, 1e-4, f"forward leaf {i} max_diff={max_diff}")

        def loss_fn(st, layout: str):
            lt, lc, ltg, lch, (zs, zu, zc), core = run(st, layout)
            return (
                jnp.mean(lt ** 2)
                + jnp.mean(lc ** 2)
                + jnp.mean(jnp.where(ltg > -1e8, ltg, 0.0) ** 2)
                + jnp.mean(lch ** 2)
                + jnp.mean(jnp.where(zs > -1e8, zs, 0.0) ** 2)
                + jnp.mean(jnp.where(zu > -1e8, zu, 0.0) ** 2)
                + jnp.mean(zc ** 2)
                + jnp.mean(core ** 2)
            )

        vc, gc = jax.value_and_grad(lambda s: loss_fn(s, "compact"))(state)
        vd, gd = jax.value_and_grad(lambda s: loss_fn(s, "dense"))(state)
        self.assertAlmostEqual(float(vc), float(vd), places=4)
        for path, g_c, g_d in zip(
            [p for p, _ in jax.tree_util.tree_leaves_with_path(gc)],
            jax.tree_util.tree_leaves(gc),
            jax.tree_util.tree_leaves(gd),
        ):
            diff = float(np.max(np.abs(np.asarray(g_c) - np.asarray(g_d))))
            self.assertLess(diff, 2e-4, f"grad mismatch at {path}: max_diff={diff}")


if __name__ == "__main__":
    unittest.main()
