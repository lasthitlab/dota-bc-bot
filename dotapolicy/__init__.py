"""dotapolicy: shared Flax NNX policy network, KV-cache inference, and action distribution."""
from __future__ import annotations

from dotapolicy import attention, consts, dist, kv_cache, policy, tables
from dotapolicy.dist import ActionMasks, ActionSample, ActionTemperatures
from dotapolicy.kv_cache import KVCache, init_cache, reset_cache
from dotapolicy.policy import (
    Cap,
    Fast10SpatialEncoder,
    ItemHead,
    Linear,
    MidLanePolicy,
    ModelArgs,
    ModifierEncoder,
    NoBiasBF16Linear,
    PolicyOutputs,
    TemporalCore,
    TokenStackBlock,
    resolve_layout,
    resolve_tattn_heads,
)
from dotapolicy.tables import FeatureTables, can_issue, their_seen

__all__ = [
    "ActionMasks",
    "ActionSample",
    "ActionTemperatures",
    "Cap",
    "Fast10SpatialEncoder",
    "FeatureTables",
    "ItemHead",
    "KVCache",
    "Linear",
    "MidLanePolicy",
    "ModelArgs",
    "ModifierEncoder",
    "NoBiasBF16Linear",
    "PolicyOutputs",
    "TemporalCore",
    "TokenStackBlock",
    "attention",
    "can_issue",
    "consts",
    "dist",
    "init_cache",
    "kv_cache",
    "policy",
    "reset_cache",
    "resolve_layout",
    "resolve_tattn_heads",
    "tables",
    "their_seen",
]
