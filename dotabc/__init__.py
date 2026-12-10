"""Behaviour cloning for the Dota 2 mid lane.

Package layout:
  dotabc.labels    Label cleaning, relabeling (Track Store -> small_*.npz + h), and legacy Parquet conversion.
  dotabc.data      WholeStream dataset, crop sampling, Track-Delta GPU expansion, and feature/KV tables.
  dotabc.models    JAX policy network (fast10 entity encoder + Banded Causal Temporal Core + Multi-Head Action Decoder).
  dotabc.training  AdamW training loop, evaluation, and C++/Lua weight export.
"""
from __future__ import annotations

from dotabc import consts, types, vocab

__all__ = ["consts", "types", "vocab"]
