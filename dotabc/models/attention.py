"""Backwards-compatible alias to `dotapolicy.attention`."""
from __future__ import annotations

import sys

import dotapolicy.attention as _attn

sys.modules[__name__] = _attn
