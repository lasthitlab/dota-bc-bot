"""Tests for training-only auxiliary heads (dotabc.models.aux) and training/export integration."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dotabc.models.aux import AuxHeads, parse_aux_spec
from dotabc.training import train as tr

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny"


class TestAuxHeads(unittest.TestCase):
    def test_parse_aux_spec(self):
        self.assertEqual(parse_aux_spec(""), {})
        self.assertEqual(parse_aux_spec("uhpd,trade", 0.1), {"uhpd": 0.1, "trade": 0.1})
        self.assertEqual(parse_aux_spec("uhpd=0.2,act=0.05"), {"uhpd": 0.2, "act": 0.05})
        self.assertEqual(set(parse_aux_spec("all", 0.15).keys()), {"uhpd", "uhp", "trade", "act"})
        with self.assertRaises(ValueError):
            parse_aux_spec("unknown_task")

    def test_aux_terms_and_detach(self):
        B, T, U, W = 2, 24, 16, 32
        rng = np.random.default_rng(0)
        core = jnp.asarray(rng.standard_normal((B, T, W)).astype(np.float32))
        ent = jnp.asarray(rng.standard_normal((B, T, U, W)).astype(np.float32))
        X = np.zeros((B, T, U, 45), np.float32)
        X[:, :, 0, 0] = 1.0          # our hero
        X[:, :, 0, 39] = np.linspace(0.65, 0.40, T)[None, :]   # vh / 1000
        X[:, :, 0, 26] = 0.55        # 55 dmg
        X[:, :, 1, 1] = 1.0          # enemy hero
        X[:, :, 1, 39] = np.linspace(0.60, 0.35, T)[None, :]
        X[:, :, 1, 12] = 1.0
        X[:, :, 2, 2] = 1.0          # melee creep
        X[:, :, 2, 11] = np.linspace(0.55, 0.05, T)[None, :]
        X[:, :, 2, 12] = 1.0
        X[:, :, 2, 10] = np.linspace(0.9, 0.1, T)[None, :]
        M = np.zeros((B, T, U), bool)
        M[:, :, :3] = True
        ENT = np.full((B, T, U), -32768, np.int16)
        ENT[:, :, 0] = -1
        ENT[:, :, 1] = -2
        ENT[:, :, 2] = 101
        Yt = np.zeros((B, T), np.int32)
        Yt[:, 4] = 2
        Yg = np.full((B, T), -1, np.int32)
        Yg[:, 4] = 2
        V = np.ones((B, T), bool)

        aux = AuxHeads(W, parse_aux_spec("all", 0.1), jax.random.PRNGKey(42))
        def f(c, e, detach):
            t = aux.terms(c, e, jnp.asarray(X), jnp.asarray(M), jnp.asarray(ENT),
                          jnp.asarray(Yt), jnp.asarray(Yg), jnp.asarray(V), detach=detach)
            return aux.total_loss(t), t

        (loss_val, terms), (gc, ge) = jax.value_and_grad(lambda c, e: f(c, e, False), argnums=(0, 1), has_aux=True)(core, ent)
        self.assertTrue(np.isfinite(float(loss_val)))
        self.assertGreater(float(jnp.abs(gc).max()), 0.0)
        self.assertGreater(float(jnp.abs(ge).max()), 0.0)
        self.assertIn("uhpd_d5", terms)
        self.assertIn("tr_u50", terms)
        self.assertIn("act_tgt", terms)

        _, (gc_d, ge_d) = jax.value_and_grad(lambda c, e: f(c, e, True), argnums=(0, 1), has_aux=True)(core, ent)
        self.assertEqual(float(jnp.abs(gc_d).max()), 0.0)
        self.assertEqual(float(jnp.abs(ge_d).max()), 0.0)

    def test_train_with_aux_and_export(self):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "model_aux.txt"
            met_p = Path(td) / "metrics.json"
            args = tr.parse_args([
                "--data", str(FIXTURE),
                "--steps", "2",
                "--warmup", "1",
                "--batch", "4",
                "--stream-chunk", "1",
                "--width", "32",
                "--tattn", "2",
                "--tattn-heads", "2",
                "--aux", "uhpd,trade",
                "--aux-weight", "0.1",
                "--aux-anneal", "0.5",
                "--out", str(out_p),
                "--metrics", str(met_p),
            ])
            m = tr.train(args)
            self.assertIn("test_aux", m)
            self.assertIn("uhpd_d5", m["test_aux"])
            self.assertIn("tr_u50", m["test_aux"])
            self.assertTrue(out_p.is_file())


if __name__ == "__main__":
    unittest.main()
