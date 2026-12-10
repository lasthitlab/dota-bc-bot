"""The chain on the bundled fixture (tests/fixtures/tiny, 4 games / 8 episodes cut to 800 steps, de-identified):
load -> two CPU training updates -> export -> reload.

    JAX_PLATFORMS=cpu python -m unittest tests.test_chain
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
FIX = Path(__file__).resolve().parent / "fixtures" / "tiny"


class Chain(unittest.TestCase):
    def test_vocab(self):
        from dotabc import vocab
        meta = json.loads((FIX / "meta.json").read_text())
        self.assertEqual(meta["input"]["vocab"], vocab.vocab_hash())

    def test_split(self):
        from dotabc.data import dataset as data
        E = json.loads((FIX / "episodes.json").read_text())
        tr, va, te = data.stored_split(E, 1, 2048)
        self.assertFalse((tr & va).any() or (tr & te).any() or (va & te).any())
        mt = lambda m: {e["match"] for e, x in zip(E, m) if x}
        self.assertFalse(mt(tr) & mt(va) or mt(tr) & mt(te) or mt(va) & mt(te))

    def test_config(self):
        from dotabc.training import train
        cfg = FIX.parents[2] / "configs" / "w64.json"
        a = train.parse_args(["--config", str(cfg), "--data", "D", "--steps", "100", "--width", "128", "--lr", "1e-3"])
        self.assertEqual((a.model.width, a.batch, a.frame, a.lr), (128, 64, "lane", 1e-3))
        r = a.resolved()
        self.assertEqual((r.warmup, r.eval_every, r.adamw, r.schedule), (5, 4, 0.1, "wsd"))  # the recipe fixes adamw
        self.assertEqual(list(r.flat())[:5], ["data", "out", "metrics", "width", "layers"])
        with self.assertRaises(SystemExit):
            train.parse_args(["--config", str(cfg), "--steps", "1"])   # --data missing

    def test_train_export_reload(self):
        from dotabc import consts
        from dotabc.training import export, train
        with tempfile.TemporaryDirectory() as td:
            out = Path(td, "model.txt")
            m = train.main(["--config", str(FIX.parents[2] / "configs" / "w64.json"), "--data", str(FIX), "--batch", "4",
                            "--stream-chunk", "1", "--steps", "2", "--out", str(out), "--metrics", str(Path(td, "m.json"))])
            self.assertEqual(m["updates"], 2)
            self.assertTrue(np.isfinite(m["val"]["nll"]) and np.isfinite(m["test"]["nll"]))
            for f in ("model.txt", "model_inputs.txt", "model_items.txt", "model_game.json"):
                self.assertTrue(Path(td, f).stat().st_size > 0, f)
            game = json.loads(Path(td, "model_game.json").read_text())
            self.assertEqual(game["version"], 1)
            self.assertEqual(set(game["towers"]), {"1", "2"})
            self.assertEqual(game["creeps"]["melee"]["proj"], 0)
            self.assertGreater(game["creeps"]["ranged"]["proj"], 0)
            names = Path(td, "model_inputs.txt").read_text().splitlines()
            self.assertEqual(names[0], "inputs 1")
            self.assertTrue(names[1].startswith("vocab "))
            policy, W, extra = export.load(out)
            self.assertEqual(W, 64)
            self.assertEqual(set(extra), {"type_logprior", "trope", "trms", "layout", "crop", "tower_t2", "fast10", "mod_bag"})
            self.assertEqual(extra.pop("fast10").tolist(), [2, 4])
            mod_bag = int(extra.pop("mod_bag")[0])
            self.assertEqual(mod_bag, 1)  # CPU, unpacked inputs: the ReLU bag
            self.assertEqual(extra["layout"][0], consts.LAYOUT_VERSION)
            names = [l.split(" ", 1)[0] for l in out.read_text().splitlines()[1:]]
            self.assertFalse([n for n in names if n.startswith("tattn") and (n.endswith(".rel") or n.endswith(".b"))])
            self.assertEqual(policy.temporal.blocks[0].qkv.w[...].shape, (64, 3, 4, 16))
            again = Path(td, "again.txt")
            extra = {
                **extra,
                "chg.w": np.asarray(policy.chg_head.w[...], np.float32),
                "chg.b": np.asarray(policy.chg_head.b[...], np.float32),
                "inv1.w": np.asarray(policy.inv1.w[...], np.float32),
                "inv1.b": np.asarray(policy.inv1.b[...], np.float32),
                "inv2.w": np.asarray(policy.inv2.w[...], np.float32),
                "inv2.b": np.asarray(policy.inv2.b[...], np.float32),
            }
            export.export(policy, W, again, extra, band=int(extra["layout"][3]), mod_bag=mod_bag)
            self.assertEqual(out.read_bytes(), again.read_bytes())
            export.convert_bf16(out, Path(td, "model.bin"))
            b = Path(td, "model.bin").read_bytes()
            self.assertTrue(b.startswith(f"bot_neth 3 64 {consts.NF} {consts.NG} 16 6 64\n".encode()))
            self.assertEqual((consts.NF, consts.NG), (45, 78))
            self.assertLess(len(b), out.stat().st_size)


if __name__ == "__main__":
    unittest.main()
