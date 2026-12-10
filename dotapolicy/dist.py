"""Unified hierarchical action distribution for Dota 2 mid-lane BC, RL rollout, and PPO.

Hierarchy:
  1. `gate`       ~ Bernoulli(sigmoid(gate_logit / temp_gate))
     If gate == 1 (issue an order):
  2. `order_type` ~ Categorical(type_logits / temp_type, masked by `type_mask`)
     Conditional on `order_type`:
       - ORDER_MOVE   -> `move_cell` ~ Categorical(cell_logits / temp_cell)
       - ORDER_ATTACK -> `target`    ~ Categorical(target_logits / temp_target, masked by `target_mask`)
       - ORDER_CAST   -> `cast_slot` ~ Categorical(cast_slot_logits / temp_slot, masked by `slot_mask`)
                         -> conditioned on `cast_slot` via `policy.cast_target_logits(...)`:
                            - `cast_unit` (if unit-targeted) ~ Categorical(cast_unit_logits / temp_cast_unit, masked by `M`)
                            - `cast_cell` (if point-targeted) ~ Categorical(cast_cell_logits / temp_cast_cell)

Using one pure-JAX implementation for both TPU rollout sampling and PPO replay eliminates
log-probability drift between actor and learner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from dotapolicy.consts import ORDER_ATTACK, ORDER_CAST, ORDER_MOVE
from dotapolicy.policy import MidLanePolicy, PolicyOutputs

Array = Any


@dataclass(frozen=True)
class ActionTemperatures:
    """Per-head sampling temperatures (default 1.0 = unscaled)."""

    gate: float = 1.0
    order_type: float = 1.0
    cell: float = 1.0
    target: float = 1.0
    cast_slot: float = 1.0
    cast_unit: float = 1.0
    cast_cell: float = 1.0


class ActionSample(NamedTuple):
    """Sampled hierarchical discrete action (JAX PyTree via NamedTuple)."""

    gate: Array        # [...] bool (True = issue order)
    order_type: Array  # [...] int32 in [0, NTYPE)
    cell: Array        # [...] int32 in [0, NCELL)
    target: Array      # [...] int32 in [0, MAXU + rune_targets)
    cast_slot: Array   # [...] int32 in [0, NSLOT)
    cast_unit: Array   # [...] int32 in [0, MAXU)
    cast_cell: Array   # [...] int32 in [0, NCELL)


class ActionMasks(NamedTuple):
    """Valid-action masks for a step or sequence (all boolean arrays)."""

    type_mask: Array       # [..., NTYPE]
    target_mask: Array     # [..., MAXU + rune_targets]
    cast_slot_mask: Array  # [..., NSLOT]
    unit_mask: Array       # [..., MAXU] (same as M)
    cast_needs_unit: Array | None = None  # [...] bool: whether chosen cast_slot uses unit target
    cast_needs_cell: Array | None = None  # [...] bool: whether chosen cast_slot uses point target


def _masked_logits(logits: Array, mask: Array, temp: float = 1.0) -> Array:
    import jax.numpy as jnp

    safe_mask = mask | ~mask.any(-1, keepdims=True)
    scaled = logits.astype(jnp.float32) / float(temp)
    return jnp.where(safe_mask, scaled, -1e9)


def _cat_logp_and_ent(logits: Array, mask: Array, action: Array, temp: float = 1.0) -> tuple[Array, Array]:
    import jax
    import jax.numpy as jnp

    safe_mask = mask | ~mask.any(-1, keepdims=True)
    ml = _masked_logits(logits, safe_mask, temp)
    lp_all = jax.nn.log_softmax(ml, axis=-1)
    p_all = jnp.where(safe_mask, jax.nn.softmax(ml, axis=-1), 0.0)
    lp = jnp.take_along_axis(lp_all, jnp.clip(action, 0, ml.shape[-1] - 1)[..., None], axis=-1)[..., 0]
    ent = -(p_all * jnp.where(safe_mask, lp_all, 0.0)).sum(axis=-1)
    return lp, ent


def _cat_kl(logits_p: Array, logits_q: Array, mask: Array, temp: float = 1.0) -> Array:
    """KL(p || q) over a masked categorical head."""
    import jax
    import jax.numpy as jnp

    safe_mask = mask | ~mask.any(-1, keepdims=True)
    ml_p = _masked_logits(logits_p, safe_mask, temp)
    ml_q = _masked_logits(logits_q, safe_mask, temp)
    lp_p = jax.nn.log_softmax(ml_p, axis=-1)
    lp_q = jax.nn.log_softmax(ml_q, axis=-1)
    p = jnp.where(safe_mask, jax.nn.softmax(ml_p, axis=-1), 0.0)
    return (p * jnp.where(safe_mask, lp_p - lp_q, 0.0)).sum(axis=-1)


def _bern_logp_and_ent(logit: Array, action: Array, temp: float = 1.0) -> tuple[Array, Array]:
    import jax
    import jax.numpy as jnp

    z = logit.astype(jnp.float32) / float(temp)
    lp1 = jax.nn.log_sigmoid(z)
    lp0 = jax.nn.log_sigmoid(-z)
    p1 = jax.nn.sigmoid(z)
    lp = jnp.where(action, lp1, lp0)
    ent = -(p1 * lp1 + (1.0 - p1) * lp0)
    return lp, ent


def _bern_kl(logit_p: Array, logit_q: Array, temp: float = 1.0) -> Array:
    import jax
    import jax.numpy as jnp

    zp = logit_p.astype(jnp.float32) / float(temp)
    zq = logit_q.astype(jnp.float32) / float(temp)
    p1 = jax.nn.sigmoid(zp)
    return p1 * (jax.nn.log_sigmoid(zp) - jax.nn.log_sigmoid(zq)) + (1.0 - p1) * (
        jax.nn.log_sigmoid(-zp) - jax.nn.log_sigmoid(-zq)
    )


def default_masks(outputs: PolicyOutputs, M: Array, cast_slot_mask: Array) -> ActionMasks:
    """Build standard `ActionMasks` directly from `M` and issuable ability slots."""
    import jax.numpy as jnp

    lead = outputs.type_logits.shape[:-1]
    n_type = outputs.type_logits.shape[-1]
    has_cast = cast_slot_mask.any(-1)
    type_mask = jnp.ones(lead + (n_type,), dtype=jnp.bool_)
    type_mask = type_mask.at[..., ORDER_CAST].set(has_cast)

    n_extra = outputs.target_logits.shape[-1] - M.shape[-1]
    if n_extra > 0:
        target_mask = jnp.concatenate([M, jnp.ones(lead + (n_extra,), dtype=jnp.bool_)], axis=-1)
    else:
        target_mask = M
    return ActionMasks(
        type_mask=type_mask,
        target_mask=target_mask,
        cast_slot_mask=cast_slot_mask,
        unit_mask=M,
    )


def sample(
    policy: MidLanePolicy,
    outputs: PolicyOutputs,
    masks: ActionMasks,
    rng_key: Array,
    temps: ActionTemperatures = ActionTemperatures(),
) -> tuple[ActionSample, Array]:
    """Sample a hierarchical `ActionSample` and return `(action, total_log_prob)` on device."""
    import jax
    import jax.numpy as jnp

    k_gate, k_type, k_cell, k_tgt, k_slot, k_cu, k_cc = jax.random.split(rng_key, 7)

    # 1. Gate
    p_gate = jax.nn.sigmoid(outputs.gate_logit.astype(jnp.float32) / float(temps.gate))
    gate = jax.random.bernoulli(k_gate, p_gate)

    # 2. Order type
    ml_type = _masked_logits(outputs.type_logits, masks.type_mask, temps.order_type)
    order_type = jax.random.categorical(k_type, ml_type, axis=-1).astype(jnp.int32)

    # 3. Move cell & attack target
    cell = jax.random.categorical(k_cell, outputs.cell_logits.astype(jnp.float32) / float(temps.cell), axis=-1).astype(jnp.int32)
    ml_tgt = _masked_logits(outputs.target_logits, masks.target_mask, temps.target)
    target = jax.random.categorical(k_tgt, ml_tgt, axis=-1).astype(jnp.int32)

    # 4. Cast slot -> conditional cast unit / cast cell
    ml_slot = _masked_logits(outputs.cast_slot_logits, masks.cast_slot_mask, temps.cast_slot)
    cast_slot = jax.random.categorical(k_slot, ml_slot, axis=-1).astype(jnp.int32)
    cu_logits, cc_logits = policy.cast_target_logits(outputs.core, outputs.ent, outputs.abt, masks.unit_mask, cast_slot)
    ml_cu = _masked_logits(cu_logits, masks.unit_mask, temps.cast_unit)
    cast_unit = jax.random.categorical(k_cu, ml_cu, axis=-1).astype(jnp.int32)
    cast_cell = jax.random.categorical(k_cc, cc_logits.astype(jnp.float32) / float(temps.cast_cell), axis=-1).astype(jnp.int32)

    action = ActionSample(
        gate=gate,
        order_type=order_type,
        cell=cell,
        target=target,
        cast_slot=cast_slot,
        cast_unit=cast_unit,
        cast_cell=cast_cell,
    )
    logp, _, _ = log_prob_and_entropy(policy, outputs, masks, action, temps)
    return action, logp


def log_prob_and_entropy(
    policy: MidLanePolicy,
    outputs: PolicyOutputs,
    masks: ActionMasks,
    action: ActionSample,
    temps: ActionTemperatures = ActionTemperatures(),
) -> tuple[Array, Array, dict[str, Array]]:
    """Compute exact hierarchical `(total_log_prob, total_entropy, per_head_dict)`."""
    import jax.numpy as jnp

    lp_gate, ent_gate = _bern_logp_and_ent(outputs.gate_logit, action.gate, temps.gate)
    lp_type, ent_type = _cat_logp_and_ent(outputs.type_logits, masks.type_mask, action.order_type, temps.order_type)
    all_cells = jnp.ones_like(outputs.cell_logits, dtype=jnp.bool_)
    lp_cell, ent_cell = _cat_logp_and_ent(outputs.cell_logits, all_cells, action.cell, temps.cell)
    lp_tgt, ent_tgt = _cat_logp_and_ent(outputs.target_logits, masks.target_mask, action.target, temps.target)
    lp_slot, ent_slot = _cat_logp_and_ent(outputs.cast_slot_logits, masks.cast_slot_mask, action.cast_slot, temps.cast_slot)

    cu_logits, cc_logits = policy.cast_target_logits(outputs.core, outputs.ent, outputs.abt, masks.unit_mask, action.cast_slot)
    lp_cu, ent_cu = _cat_logp_and_ent(cu_logits, masks.unit_mask, action.cast_unit, temps.cast_unit)
    lp_cc, ent_cc = _cat_logp_and_ent(cc_logits, all_cells, action.cast_cell, temps.cast_cell)

    on = action.gate.astype(jnp.bool_)
    is_move = on & (action.order_type == ORDER_MOVE)
    is_atk = on & (action.order_type == ORDER_ATTACK)
    is_cast = on & (action.order_type == ORDER_CAST) & masks.cast_slot_mask.any(-1)

    need_cu = is_cast & (masks.cast_needs_unit if masks.cast_needs_unit is not None else False)
    need_cc = is_cast & (masks.cast_needs_cell if masks.cast_needs_cell is not None else False)

    total_lp = (
        lp_gate
        + jnp.where(on, lp_type, 0.0)
        + jnp.where(is_move, lp_cell, 0.0)
        + jnp.where(is_atk, lp_tgt, 0.0)
        + jnp.where(is_cast, lp_slot, 0.0)
        + jnp.where(need_cu, lp_cu, 0.0)
        + jnp.where(need_cc, lp_cc, 0.0)
    )
    total_ent = (
        ent_gate
        + jnp.where(on, ent_type, 0.0)
        + jnp.where(is_move, ent_cell, 0.0)
        + jnp.where(is_atk, ent_tgt, 0.0)
        + jnp.where(is_cast, ent_slot, 0.0)
        + jnp.where(need_cu, ent_cu, 0.0)
        + jnp.where(need_cc, ent_cc, 0.0)
    )
    stats = dict(
        lp_gate=lp_gate, lp_type=lp_type, lp_cell=lp_cell, lp_target=lp_tgt,
        lp_cast_slot=lp_slot, lp_cast_unit=lp_cu, lp_cast_cell=lp_cc,
        ent_gate=ent_gate, ent_type=ent_type, ent_cell=ent_cell, ent_target=ent_tgt,
        ent_cast_slot=ent_slot, ent_cast_unit=ent_cu, ent_cast_cell=ent_cc,
    )
    return total_lp, total_ent, stats


def kl_divergence(
    outputs_p: PolicyOutputs,
    outputs_q: PolicyOutputs,
    masks: ActionMasks,
    action: ActionSample,
    temps: ActionTemperatures = ActionTemperatures(),
) -> Array:
    """Hierarchical KL(p || q) along the sampled branch (matching PPO KL-to-reference regularization)."""
    import jax.numpy as jnp

    kl_gate = _bern_kl(outputs_p.gate_logit, outputs_q.gate_logit, temps.gate)
    kl_type = _cat_kl(outputs_p.type_logits, outputs_q.type_logits, masks.type_mask, temps.order_type)
    all_cells = jnp.ones_like(outputs_p.cell_logits, dtype=jnp.bool_)
    kl_cell = _cat_kl(outputs_p.cell_logits, outputs_q.cell_logits, all_cells, temps.cell)
    kl_tgt = _cat_kl(outputs_p.target_logits, outputs_q.target_logits, masks.target_mask, temps.target)
    kl_slot = _cat_kl(outputs_p.cast_slot_logits, outputs_q.cast_slot_logits, masks.cast_slot_mask, temps.cast_slot)

    on = action.gate.astype(jnp.bool_)
    is_move = on & (action.order_type == ORDER_MOVE)
    is_atk = on & (action.order_type == ORDER_ATTACK)
    is_cast = on & (action.order_type == ORDER_CAST) & masks.cast_slot_mask.any(-1)

    return (
        kl_gate
        + jnp.where(on, kl_type, 0.0)
        + jnp.where(is_move, kl_cell, 0.0)
        + jnp.where(is_atk, kl_tgt, 0.0)
        + jnp.where(is_cast, kl_slot, 0.0)
    )
