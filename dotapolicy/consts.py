"""Pure model-layout constants shared by BC training, RL training, and TPU inference.

Zero dependency on `dotabc` or `dotatables` so `dotapolicy` can be imported standalone.
"""
from __future__ import annotations

import numpy as np

# Unit & global feature dimensions
MAXU = 16
NF = 45
U_FOG, U_ABS, U_VIT = 34, 36, 39

NGROUND = 32
NSPOT_G, G_RSPOT = 2, 13
G_HP, G_LAST = 0, 1
G_MOVE = G_LAST + 6
G_AGE = G_MOVE + 3
G_GROUND = G_AGE + 1
G_MANA = G_GROUND + NGROUND
G_RAD, G_TIME = G_MANA + 1, G_MANA + 2
G_ALIVE = G_TIME + 6
G_RUNE = G_ALIVE + 1
NG = G_RUNE + NSPOT_G * G_RSPOT

# Action space dimensions
NTYPE = 6  # noop, move, attack, hold, cast, stop
ORDER_NOOP = 0
ORDER_MOVE = 1
ORDER_ATTACK = 2
ORDER_HOLD = 3
ORDER_CAST = 4
ORDER_STOP = 5

NDIR = 16
RADII = np.array([200.0, 400.0, 800.0, 1200.0])
NCELL = NDIR * len(RADII)
NSPOT = 2

# Ability, modifier, and inventory feature constants
KMOD = 8
NSLOT = 6
NA = 2 * NSLOT
BEH_BITS = ("NO_TARGET", "UNIT_TARGET", "POINT", "AOE", "CHANNELLED", "TOGGLE", "AUTOCAST", "PASSIVE")
PASSIVE_BIT_INDEX = BEH_BITS.index("PASSIVE")
KA = 2 + NSLOT + 11 + len(BEH_BITS)  # 27 dynamic ability features
NC = 3  # item head context dim
AURA_FIXED = (0.0, 0.0)
