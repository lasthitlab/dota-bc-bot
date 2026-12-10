"""The layout flag's resolution (the fast10 encoder runs the same either way)."""
from __future__ import annotations

import unittest

from dotabc.models.policy import resolve_layout
from dotabc.training.bench import _setup_tables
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


if __name__ == "__main__":
    unittest.main()
