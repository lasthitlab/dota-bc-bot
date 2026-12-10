"""Backwards-compatible bridge re-exporting `dotapolicy.policy` with `dotabc.data.features` fallback.

All model architecture code now lives in the standalone `dotapolicy` subpackage (`packages/dota-policy`).
This module wires `dotabc.data.features` globals into `dotapolicy.policy.set_default_tables_provider`
so legacy `dotabc` callers omitting `tables=` continue working unchanged.
"""
from __future__ import annotations

from dotabc.data import features as _inputs
from dotapolicy import policy as _policy
from dotapolicy.policy import (  # noqa: F401
    ATTN_FLAGS,
    LABEL_MASKED,
    LAYOUT_FLAGS,
    POOL_HEADS,
    TATTN_HEAD_DIM,
    TATTN_ROPE,
    Array,
    Cap,
    Fast10HopBlock,
    Fast10LatentBlock,
    Fast10SpatialEncoder,
    ItemHead,
    Linear,
    MidLanePolicy,
    ModelArgs,
    ModifierEncoder,
    NoBiasBF16Linear,
    Params,
    PolicyOutputs,
    TemporalBlock,
    TemporalCore,
    TokenStackBlock,
    _CompactMaps,
    _pointer_logits,
    cast_label_ok,
    cast_none_mask,
    cell_dir_logp,
    cell_loss_terms,
    emb_take,
    layer_norm,
    masked_take,
    resolve_layout,
    resolve_tattn_heads,
    rms_norm,
    type_weights,
)
from dotapolicy.tables import FeatureTables


def tables_from_dotabc() -> FeatureTables:
    """Snapshot current `dotabc.data.features` module globals into an immutable `FeatureTables`."""
    has_kv = _inputs.KV is not None
    return FeatureTables(
        abkv_s=_inputs.ABKV_S if has_kv else None,
        hkv_s=_inputs.HKV_S if has_kv else None,
        ukv_s=_inputs.UKV_S if has_kv else None,
        tower_t2_s=_inputs.TOWER_T2_S if has_kv else None,
        keep=tuple(sorted(_inputs.KEEP)) if _inputs.KEEP is not None else None,
        kinds=tuple(_inputs.KINDS),
        kind=_inputs.KIND if len(_inputs.KIND) > 1 or _inputs.KINDS else None,
        ka_dyn=_inputs.KA,
        item_ctx_dim=_inputs.NC,
    )


_policy.set_default_tables_provider(tables_from_dotabc)
