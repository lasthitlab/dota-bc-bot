"""Layout constants shared by the loader, the model and the weight file.

Two layouts exist:

* the stored conversion's (what `small_*.npz` and the streams were written with, dotaparse's): its unit rows hold the
  conversion's columns (`dotabc.data.streams.TABLES`), the two power-rune spots as unit rows (MAXU_STORED slots);
* the model's (MAXU, NF, NG below): the rune spots are global state (G_RUNE ..), not unit rows. The expansion
  (`dotabc.data.streams.expand`) converts the first into the second on the device.

Index names follow docs/spec.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dotatables.vocab import (  # noqa: F401
    ABILITIES,
    ATTACK_ACTS,
    BEH,
    BUILDS,
    EFFECTS,
    HEROES,
    VOCAB,
    hero_key,
)

TABLES = Path(__file__).resolve().parent / "tables"  # model-side tables (item_embed.json)

# unit-row and global feature columns: docs/spec.md ("Model inputs")
LAGE_CAP = 3.0
MAXU_STORED = 18    # the conversion's unit slots (16 + the 2 rune spots)

# the model's unit tokens: MAXU slots of NF features; U_FOG the fog row, U_ABS the world position, U_VIT the vitals
MAXU, NF = 16, 45
U_FOG, U_ABS, U_VIT = 34, 36, 39
# the model's globals: G_HP our health / 255, G_LAST the standing order's type one-hot (NTYPE: noop, move, attack, hold,
# cast, stop), G_MOVE a standing move's cell (cos, sin, radius / 1200), G_AGE steps since the standing order changed / 10,
# G_GROUND the ground's height around our hero (16 directions x (200, 400), relative, / 100), G_MANA our mana / 1000, G_RAD
# the radiant flag, G_TIME the game clock's 6, G_ALIVE their hero alive, G_RUNE per power-rune spot its record (G_RSPOT:
# AVAILABLE, MISSING, min(since in 0.1 s steps / 600, 1): saturating at 60 s, type one-hot 10)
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
LAYOUT_VERSION = 5  # the weight file's layout tensor version (its first value): this global layout

# the clock's periods (s; G_TIME). Game rules with no game-file source (the npc KeyValues hold none), measured from
# replays: on 500 games of builds 6989-6993 the rune spawners' successive bounty runes are 240.0 s apart (1000 gaps,
# 239.97-240.07 s), the water and power runes 120 s (water at 2:00 and 4:00, power from 6:00), lane creep waves 30 s
WAVE_PERIOD, POWER_PERIOD, BOUNTY_PERIOD = 30, 120, 240

NTYPE = 6           # noop, move, attack, hold, cast, stop
NDIR = 16
RADII = np.array([200.0, 400.0, 800.0, 1200.0])
NCELL = NDIR * len(RADII)

# rune spots (the two river power-rune spots); a spot's unit row in the conversion has ent RUNE_ENT + slot
NSPOT = 2
RUNE_ENT = -20
