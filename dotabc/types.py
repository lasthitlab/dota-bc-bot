"""Named data structures for BC observations, action labels, and policy outputs.

Replaces opaque tuple unpacking (e.g. M, Yt, Yg, Yc, V, cp, Ys, Yu, Yq) with self-documenting fields and shape
conventions:
  B = batch size (crops), T = steps per crop, U = MAXU unit slots, F = NF unit features, G = NG global features.
"""
from __future__ import annotations

from typing import Any, NamedTuple

Array = Any  # numpy.ndarray or jax.Array
Params = dict[str, Any]


class ActionLabels(NamedTuple):
    """Per-crop action and mask arrays returned by WholeStream.small().

    Attributes:
        unit_mask:   [B, T, U] bool   True where unit slot u is present at step t.
        order_type:  [B, T] int8      0=noop, 1=move, 2=attack, 3=hold, 4=cast, 5=stop.
        attack_tgt:  [B, T] int16     Target slot in [0, U + NSPOT_G), -1 none, -2 masked (LABEL_MASKED).
        move_cell:   [B, T] int16     Discretized direction x radius cell in [0, NCELL), -1 none.
        valid:       [B, T] bool      True inside the crop's loss window on valid game steps.
        act_gate:    [B, T] bool      True on steps where the player issued an order (change point).
    """

    unit_mask: Array
    order_type: Array
    attack_tgt: Array
    move_cell: Array
    valid: Array
    act_gate: Array


class CastLabels(NamedTuple):
    """Per-crop ability-cast targets and token counts (WholeStream.cast_small).

    Attributes:
        slot:        [B, T] int8      Cast ability slot in [0, 6), -1 none.
        unit_tgt:    [B, T] int16     Cast target unit slot in [0, U), -1 none.
        point_cell:  [B, T] int16     Cast ground target cell in [0, NCELL), -1 none.
        n_abil:      [B] int64        Ability token rows per crop.
        n_mod_pairs: [B] int64        (unit, modifier) pairs per crop.
        n_their_ab:  [B] int64        Enemy hero ability token rows per crop.
    """

    slot: Array
    unit_tgt: Array
    point_cell: Array
    n_abil: Array
    n_mod_pairs: Array
    n_their_ab: Array


class StepObs(NamedTuple):
    """Expanded device observation tensors for a batch of crops (streams.expand).

    Attributes:
        units:       [B, T, U, F] f32   Unit token features.
        globals_:    [B, T, G] f32      Global/hero features (ground rings, mana, time-of-day, standing order).
        unit_mask:   [B, T, U] bool     Present unit mask.
        ent_ids:     [B, T, U] int32    Entity ids per slot (used for entity-id matching).
        mod_ids:     [B, T, U, M] int16 Active modifier vocab ids per unit slot.
        mod_rem:     [B, T, U, M] f32   Remaining modifier duration.
        mod_stacks:  [B, T, U, M] f32   Modifier stack count.
        abil_feats:  [B, T, 2, 6, A]    Our (0) and enemy (1) hero ability features.
        abil_ids:    [B, T, 2, 6] int16 Ability vocab ids.
        abil_mask:   [B, T, 2, 6] bool  Present ability mask.
        hero_ids:    [B, 2|3] int32     (our_hero_id, their_hero_id[, kv_set_idx]).
    """

    units: Array
    globals_: Array
    unit_mask: Array
    ent_ids: Array
    mod_ids: Array
    mod_rem: Array
    mod_stacks: Array
    abil_feats: Array
    abil_ids: Array
    abil_mask: Array
    hero_ids: Array
