"""Training-only auxiliary prediction heads attached to the policy's temporal core and unit tokens.

All auxiliary targets are derived causally on-device from the expanded observation tensors (X, M, ENT)
and action labels (Yt, Yg), requiring no extra dataset preprocessing and adding zero inference or
export overhead (auxiliary parameters are discarded on export).

Supported tasks:
  - uhpd:  Per-creep binary death and 1-hit-killable indicators at +0.5 s and +1.0 s (BCE).
  - uhp:   Per-creep log-scaled health lost over +0.5 s and +1.0 s (MSE).
  - trade: Bidirectional hero damage taken over +1.0 s for self and visible enemy hero at
           thresholds {50, 150, 300} HP (BCE).
  - act:   Action-conditioned 1.0 s outcome on attack clicks (self hurt MSE + 4-class target
           damage/kill outcome CE).
"""
from __future__ import annotations

import math
from typing import Any

from flax import nnx

from dotabc.consts import NTYPE
from dotabc.models.policy import Linear

Array = Any

# Feature indices in X [B, T, MAXU, NF] (dotabc.data.streams.expand)
_OUR_HERO_COL = 0
_THEIR_HERO_COL = 1
_CREEP_COLS = (2, 3, 4)      # melee, ranged, siege
_HP_FRAC_COL = 10            # hp / 255
_HEALTH_COL = 11             # creep/tower health / 1000
_SEEN_COL = 12
_DMG_COL = 26                # attack damage / 100
_ARMOR_COL = 31              # armor / 100
_HERO_HEALTH_COL = 39        # U_VIT: hero vital health (vh / 1000)

H_UHP = (5, 10)              # 0.5 s and 1.0 s horizons (10 Hz steps)
H_ACT = 10                   # 1.0 s horizon for trade / attack outcome
HURT_MAX = 600.0
UHP_DEAD_HP = 450.0          # creep disappearing at <= this HP counts as dead
TRADE_TH = (50.0, 150.0, 300.0)
NTGT_CLS = 4                 # 0: no drop, 1: small drop, 2: big drop, 3: dead

VALID_TASKS = ("uhpd", "uhp", "trade", "act")

TERM_TO_TASK: dict[str, str] = {
    "uhpd_d5": "uhpd",
    "uhpd_d10": "uhpd",
    "uhpd_k5": "uhpd",
    "uhpd_k10": "uhpd",
    "uhp5": "uhp",
    "uhp10": "uhp",
    "tr_u50": "trade",
    "tr_u150": "trade",
    "tr_u300": "trade",
    "tr_e50": "trade",
    "tr_e150": "trade",
    "tr_e300": "trade",
    "act_hurt": "act",
    "act_tgt": "act",
}


def parse_aux_spec(spec: str, default_weight: float = 0.1) -> dict[str, float]:
    """Parse `--aux` spec string such as 'uhpd,trade' or 'uhpd=0.1,trade=0.05' into {task: weight}."""
    if not spec or not spec.strip():
        return {}
    out: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, w_s = item.split("=", 1)
            name, w = name.strip(), float(w_s)
        else:
            name, w = item, float(default_weight)
        if name == "all":
            for t in VALID_TASKS:
                out[t] = w
            continue
        if name not in VALID_TASKS:
            raise ValueError(f"unknown aux task {name!r}; expected one of {VALID_TASKS} or 'all'")
        out[name] = w
    return out


class AuxHeads(nnx.Module):
    """Training-only auxiliary heads reading the policy's temporal `core` [B, T, W] and unit tokens `ent` [B, T, U, W]."""

    def __init__(self, width: int, tasks: dict[str, float], key: Array, linear: bool = False):
        import jax
        import jax.numpy as jnp

        self.width = width
        self.tasks = dict(tasks)
        self.linear = linear
        ks = iter(jax.random.split(key, 32))

        if "uhpd" in self.tasks:
            n_out = 2 * len(H_UHP)
            if linear:
                self.uhpd_c = Linear(width, n_out, next(ks), scale=0.02)
                self.uhpd_e = Linear(width, n_out, next(ks), scale=0.02)
                self.uhpd_o = None
            else:
                self.uhpd_c = Linear(width, width, next(ks))
                self.uhpd_e = Linear(width, width, next(ks))
                self.uhpd_o = Linear(width, n_out, next(ks), scale=0.02)
        else:
            self.uhpd_c = self.uhpd_e = self.uhpd_o = None

        if "uhp" in self.tasks:
            n_out = len(H_UHP)
            if linear:
                self.uhp_c = Linear(width, n_out, next(ks), scale=0.02)
                self.uhp_e = Linear(width, n_out, next(ks), scale=0.02)
                self.uhp_o = None
            else:
                self.uhp_c = Linear(width, width, next(ks))
                self.uhp_e = Linear(width, width, next(ks))
                self.uhp_o = Linear(width, n_out, next(ks), scale=0.02)
        else:
            self.uhp_c = self.uhp_e = self.uhp_o = None

        if "trade" in self.tasks:
            n_out = 2 * len(TRADE_TH)
            self.tr_temb = nnx.Param(jax.random.normal(next(ks), (NTYPE, width)) * 0.1)
            in_d = 3 * width
            if linear:
                self.tr1 = Linear(in_d, n_out, next(ks), scale=0.02)
                self.tr2 = None
            else:
                self.tr1 = Linear(in_d, width, next(ks))
                self.tr2 = Linear(width, n_out, next(ks), scale=0.02)
        else:
            self.tr_temb = self.tr1 = self.tr2 = None

        if "act" in self.tasks:
            n_out = 1 + NTGT_CLS
            self.act_temb = nnx.Param(jax.random.normal(next(ks), (NTYPE, width)) * 0.1)
            in_d = 3 * width
            if linear:
                self.act1 = Linear(in_d, n_out, next(ks), scale=0.02)
                self.act2 = None
            else:
                self.act1 = Linear(in_d, width, next(ks))
                self.act2 = Linear(width, n_out, next(ks), scale=0.02)
        else:
            self.act_temb = self.act1 = self.act2 = None

    def _unit_head(self, c_lin: Linear, e_lin: Linear, o_lin: Linear | None, core: Array, ent: Array) -> Array:
        import jax
        h = c_lin(core)[:, :, None, :] + ent @ e_lin.w[...]
        if o_lin is not None:
            return o_lin(jax.nn.relu(h))
        return h

    def _action_input(self, temb: Array, core: Array, ent: Array, M: Array, Yt: Array, Yg: Array) -> Array:
        import jax.numpy as jnp
        U = M.shape[2]
        at = (Yt == 2) & (Yg >= 0) & (Yg < U)
        slot = jnp.clip(Yg, 0, U - 1).astype(jnp.int32)
        tok = jnp.take_along_axis(ent, slot[..., None, None], 2)[:, :, 0]
        te = temb[jnp.clip(Yt, 0, NTYPE - 1)]
        return jnp.concatenate([core, te, tok * at[..., None].astype(core.dtype)], -1)

    def terms(
        self,
        core: Array,
        ent: Array,
        X: Array,
        M: Array,
        ENT: Array,
        Yt: Array,
        Yg: Array,
        V: Array,
        *,
        detach: bool = False,
        grad_scale: Array | float | None = None,
    ) -> dict[str, tuple[Array, Array]]:
        """Compute per-term (loss_sum, valid_count) pairs for every active auxiliary task."""
        import jax
        import jax.numpy as jnp

        if detach:
            core = jax.lax.stop_gradient(core)
            ent = jax.lax.stop_gradient(ent)
        core = core.astype(jnp.float32)
        ent = ent.astype(jnp.float32)
        if not detach and grad_scale is not None:
            g = jnp.asarray(grad_scale, jnp.float32)
            core = jax.lax.stop_gradient(core) + g * (core - jax.lax.stop_gradient(core))
            ent = jax.lax.stop_gradient(ent) + g * (ent - jax.lax.stop_gradient(ent))

        B, T, U = M.shape
        Vb = V.astype(bool)
        Mb = M.astype(bool)
        bce = lambda z, y: jax.nn.softplus(z) - y * z
        ce = lambda z, y: -jnp.take_along_axis(jax.nn.log_softmax(z, -1), jnp.maximum(y, 0)[..., None], -1)[..., 0]
        shift = lambda A, h, fill: jnp.concatenate([A[:, h:], jnp.full((B, h) + A.shape[2:], fill, A.dtype)], 1)

        out: dict[str, tuple[Array, Array]] = {}

        # --- Per-creep future health & death / 1-hit-killable (uhpd, uhp) ---
        if self.uhpd_c is not None or self.uhp_c is not None:
            hl0 = X[..., _HEALTH_COL].astype(jnp.float32) * 1000.0
            creep = (X[..., _CREEP_COLS[0]] + X[..., _CREEP_COLS[1]] + X[..., _CREEP_COLS[2]]) > 0.5
            ok0 = Mb & creep & (X[..., _SEEN_COL] > 0.5) & Vb[..., None]
            z_uhpd = self._unit_head(self.uhpd_c, self.uhpd_e, self.uhpd_o, core, ent) if self.uhpd_c is not None else None
            z_uhp = self._unit_head(self.uhp_c, self.uhp_e, self.uhp_o, core, ent) if self.uhp_c is not None else None

            # Effective single-hit damage of our hero against each unit (standard Dota 2 armor formula)
            our_dmg = X[:, :, 0:1, _DMG_COL].astype(jnp.float32) * 100.0
            armor = X[..., _ARMOR_COL].astype(jnp.float32) * 100.0
            mult = 1.0 - (0.06 * armor) / (1.0 + 0.06 * jnp.abs(armor))
            eff_dmg = jnp.maximum(our_dmg * mult, 1.0)
            killable_now = hl0 <= eff_dmg

            t_idx = jnp.arange(T)[None, :, None]
            for i, hh in enumerate(H_UHP):
                E1 = shift(ENT, hh, -32768)
                M1 = shift(Mb, hh, False)
                H1 = shift(hl0, hh, 0.0)
                S1 = shift(X[..., _SEEN_COL].astype(jnp.float32), hh, 0.0)
                mt = (ENT[..., :, None] == E1[..., None, :]) & M1[..., None, :]
                pres = mt.any(-1)
                hf = (mt * H1[..., None, :]).sum(-1)
                sf = (mt * S1[..., None, :]).sum(-1)
                here = pres & (sf > 0.5)
                dead = (~pres) & (hl0 <= UHP_DEAD_HP)
                m = ok0 & (here | dead) & (t_idx < T - hh)
                mc = m.astype(jnp.float32).sum()

                if z_uhpd is not None:
                    yd = jax.lax.stop_gradient(dead.astype(jnp.float32))
                    ld = jnp.where(m, bce(z_uhpd[..., i], yd), 0.0).sum()
                    out[f"uhpd_d{hh}"] = (ld, mc)

                    K1 = shift(killable_now.astype(jnp.float32), hh, 0.0)
                    kf = (mt * K1[..., None, :]).sum(-1)
                    yk = jax.lax.stop_gradient((here & (kf > 0.5)).astype(jnp.float32))
                    lk = jnp.where(m, bce(z_uhpd[..., len(H_UHP) + i], yk), 0.0).sum()
                    out[f"uhpd_k{hh}"] = (lk, mc)

                if z_uhp is not None:
                    lost = jnp.clip(jnp.where(here, hl0 - hf, hl0), 0.0, HURT_MAX)
                    r = jax.lax.stop_gradient(jnp.log1p(lost) / math.log1p(HURT_MAX))
                    lp = jnp.where(m, (z_uhp[..., i] - r) ** 2, 0.0).sum()
                    out[f"uhp{hh}"] = (lp, mc)

        # --- Self & enemy hero 1.0 s damage taken (trade) ---
        if self.tr1 is not None or self.act1 is not None:
            t_ok = jnp.arange(T)[None, :] < T - H_ACT
            # Self hero is always slot 0 when present; hero HP lives in U_VIT (vh / 1000)
            u_has0 = Mb[:, :, 0] & (X[:, :, 0, _OUR_HERO_COL] > 0.5)
            u_hp0 = X[:, :, 0, _HERO_HEALTH_COL].astype(jnp.float32) * 1000.0
            u_has1 = shift(u_has0, H_ACT, False)
            u_hp1 = shift(u_hp0, H_ACT, 0.0)
            mu = Vb & t_ok & u_has0 & u_has1
            u_lost = jax.lax.stop_gradient(jnp.clip(u_hp0 - u_hp1, 0.0, HURT_MAX))

        if self.tr1 is not None:
            inp = self._action_input(self.tr_temb[...], core, ent, M, Yt, Yg)
            z = self.tr1(inp) if self.tr2 is None else self.tr2(jax.nn.relu(self.tr1(inp)))
            mu_c = mu.astype(jnp.float32).sum()
            for i, th in enumerate(TRADE_TH):
                yu = (u_lost >= th).astype(jnp.float32)
                out[f"tr_u{int(th)}"] = (jnp.where(mu, bce(z[..., i], yu), 0.0).sum(), mu_c)

            is_e = (X[..., _THEIR_HERO_COL] > 0.5) & Mb & (X[..., _SEEN_COL] > 0.5)
            e_has0 = is_e.any(-1)
            e_hp0 = (is_e * X[..., _HERO_HEALTH_COL].astype(jnp.float32)).sum(-1) * 1000.0
            e_has1 = shift(e_has0, H_ACT, False)
            e_hp1 = shift(e_hp0, H_ACT, 0.0)
            e_dead = (~e_has1) & (e_hp0 <= 400.0)
            me = Vb & t_ok & e_has0 & (e_has1 | e_dead)
            e_lost = jax.lax.stop_gradient(jnp.clip(jnp.where(e_has1, e_hp0 - e_hp1, e_hp0), 0.0, HURT_MAX))
            me_c = me.astype(jnp.float32).sum()
            for i, th in enumerate(TRADE_TH):
                ye = (e_lost >= th).astype(jnp.float32)
                out[f"tr_e{int(th)}"] = (jnp.where(me, bce(z[..., len(TRADE_TH) + i], ye), 0.0).sum(), me_c)

        # --- Action-conditioned attack outcome + self hurt (act) ---
        if self.act1 is not None:
            inp = self._action_input(self.act_temb[...], core, ent, M, Yt, Yg)
            z = self.act1(inp) if self.act2 is None else self.act2(jax.nn.relu(self.act1(inp)))
            r_u = jnp.log1p(u_lost) / math.log1p(HURT_MAX)
            out["act_hurt"] = (jnp.where(mu, (z[..., 0] - r_u) ** 2, 0.0).sum(), mu.astype(jnp.float32).sum())

            # 4-class target outcome 1.0 s after an attack click
            slot = jnp.clip(Yg, 0, U - 1).astype(jnp.int32)
            at = (Yt == 2) & (Yg >= 0) & (Yg < U)
            tk = lambda A: jnp.take_along_axis(A, slot[..., None], 2)[..., 0]
            e0 = tk(ENT)
            hp0 = tk(X[..., _HP_FRAC_COL]).astype(jnp.float32)
            m0 = tk(Mb)
            E1 = shift(ENT, H_ACT, -32768)
            M1 = shift(Mb, H_ACT, False)
            hp1 = shift(X[..., _HP_FRAC_COL].astype(jnp.float32), H_ACT, 0.0)
            match = (E1 == e0[..., None]) & M1
            pres = match.any(-1)
            hpn = (hp1 * match).sum(-1)
            d = hpn - hp0
            cls = jnp.where(
                pres,
                jnp.where(d >= -0.02, 0, jnp.where(d > -0.15, 1, 2)),
                jnp.where(hp0 <= 0.5, 3, -1),
            )
            yt = jax.lax.stop_gradient(jnp.where(at & m0 & t_ok, cls, -1).astype(jnp.int32))
            mt_ok = (yt >= 0) & Vb
            out["act_tgt"] = (jnp.where(mt_ok, ce(z[..., 1:], yt), 0.0).sum(), mt_ok.astype(jnp.float32).sum())

        return out

    def total_loss(self, term_sums: dict[str, tuple[Array, Array]]) -> Array:
        """Weighted sum of per-term mean losses across active auxiliary tasks."""
        import jax.numpy as jnp
        total = jnp.asarray(0.0, jnp.float32)
        for name, (lsum, cnt) in term_sums.items():
            w = self.tasks.get(TERM_TO_TASK[name], 0.0)
            if w > 0.0:
                total = total + w * (lsum / jnp.maximum(cnt, 1.0))
        return total
