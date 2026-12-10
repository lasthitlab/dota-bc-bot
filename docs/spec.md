# dotabc data and model-interface specification

This document specifies the converted behaviour-cloning dataset read by the `dotabc` package and the arrays its model
consumes. It is also the technical section of the dataset card. The code is the reference: where this text and the code
disagree, the code wins. The column construction lives in `dotabc.data.streams.expand`, the loader in
`dotabc.data.dataset`, the ability, modifier, KV and inventory inputs in `dotabc.data.features` (`features.*` below),
the network in `dotapolicy.policy`, and the weight files in `dotabc.training.export`.
Training and the weight-file export are covered in [training.md](training.md).

Contents

1. [Overview](#1-overview)
2. [Files of a conversion directory](#2-files-of-a-conversion-directory)
3. [Blocks, crops and the split](#3-blocks-crops-and-the-split)
4. [The track streams](#4-the-track-streams)
5. [Stored tables and their columns](#5-stored-tables-and-their-columns)
6. [small_lane.npz / small_world.npz](#6-small_lanenpz--small_worldnpz)
7. [Sidecar parquets](#7-sidecar-parquets)
8. [episodes.json and meta.json](#8-episodesjson-and-metajson)
9. [Model input arrays](#9-model-input-arrays)
10. [Heads and label encodings](#10-heads-and-label-encodings)
11. [Lookup tables (dota-tables)](#11-lookup-tables-dota-tables)
12. [Weight-file extras](#12-weight-file-extras)

---

## 1. Overview

- **Game and scope.** The games are the 1v1 mid lanes of ranked Dota 2 games (patches 7.42 and 7.42a), recorded from
  human replays. Each game is stored once per side, and each stored copy is an **episode**. The **POV hero** is the side
  the episode is seen from; MidDuel covers all 127 heroes on either side.
- **Time.** One step is 0.1 s. Step 0 is the game's horn (game time 0). An episode runs from step 0 to `steps`.
- **Format.** One format is described here. It uses the frozen id vocabularies with a hash check (section 8.3) and
  has the `vecs.parquet` and `attacks.parquet` sidecars.
- **Two game builds.** The episodes come from two game builds. Each build has its own static KV set: set A is
  `builds/6987` and set B is `builds/6997` (section 11). Each episode names its set in `meta.json` `ep_meta` (`kvs`).
  The KV sets hold derived numbers, not game files.
- **Storage.** The per-step tables are stored as compact track streams (section 4). They are decoded and expanded into
  the model's dense arrays on the device, crop by crop (`WholeStream.expand_dev`). The labels and the per-step counts
  are stored as dense per-game arrays (`small_*.npz`). Labels and information that are not per-step tables are stored
  as parquet sidecars.

Two frames exist:

| frame | axes | used by |
|---|---|---|
| lane (default, `--frame lane`) | The POV side's mid-lane frame. +x points along the mid lane toward the enemy towers, +y to its left. The origin is as stored. | unit columns `x y fx fy sx sy`, ground `g0..g31`, history `la_t cell age tgt`, label cells in `small_lane.npz`, `px py vx vy` |
| world (`--frame world`) | Map coordinates. | unit columns `wx wy wfx wfy wsx wsy`, ground `w0..w31`, history `wla_t wcell wage wtgt`, `small_world.npz`, `wpx wpy wvx wvy` |

In the world frame the `w*` columns take the place of the lane-frame columns, and three more inputs are switched on: the
absolute position columns X[36..38] and the radiant flag G[36].

## 2. Files of a conversion directory

`WholeStream` takes a list of such directories, either as a list or comma-joined. They are concatenated in order, and
games, blocks and sidecar `ep` values are renumbered across them.

| file | dtype / shape | content |
|---|---|---|
| `meta.json` | JSON | Conversion settings, stream file shapes, counts and per-episode metadata (section 8.2). |
| `episodes.json` | JSON list `[G]` | One record per game (section 8.1). Its order defines the game index used everywhere (`ep` in the sidecars, rows of `blocks.npy`, `fi.npy`, `small_*.npz`). |
| `blocks.npy` | int64 `[G, 2]` | Per game: (first block index, number of blocks) into the block axis of the streams. |
| `fi.npy` | int32 `[G]` | Per game: the index of its source sub-directory in `meta.json` `dirs` (and `input.episodes_md5`). |
| `{t}.cnt.npy`, t in `u m a g h` | int64 `[E, 5]` | Per block, the counts of table t's streams: (tracks, runs, rows, events, d8). |
| `{t}.{s}.bin`, s in `tk tn rs rl base mode ev d8` | raw little-endian arrays; dtype and shape in `meta.json` `files["{t}.{s}"]` | Table t's track streams, flat over all blocks in block order (section 4). |
| `small_lane.npz`, `small_world.npz` | npz of `[G, Tg, ...]` arrays | Labels, validity and per-step token counts per game, one file per frame (section 6). |
| `items.parquet`, `item_labels.parquet` | parquet | POV hero inventory spans and item-use labels (section 7.1). Required by `dotabc.training.train`. |
| `kills.parquet` | parquet | Lane-creep deaths (section 7.2). |
| `vecs.parquet` | parquet | Vector-targeted casts: start point and second point (section 7.3). |
| `attacks.parquet` | parquet | Who attacks whom over time (section 7.4). |
| `dirs.txt` | text | The source sub-directories, one per line (the same list as `meta.json` `dirs`). |
| `done` | text (`ok`) | Marker of a completed conversion. |

E is the number of stored blocks (`meta.json` `E`). The loader appends one empty block at index E. It uses that block
to pad a batch of crops to a fixed number of blocks per crop.

Set the environment variable `DOTABC_RAM=1` to read the streams into RAM. Otherwise they are memory-mapped.

## 3. Blocks, crops and the split

### 3.1 Blocks

Each game's steps are cut into blocks at the starts `B = unique(0, grid, grid + 300, grid + 600, ... < steps)`
(`data.starts_of`). Here `grid` is the game's crop-grid offset in [0, 300) (section 3.2). Block k holds game steps
`[max(B[k] - 1, 0), B[k+1])`:

- Every block after the first starts one step early. Its local step 0 repeats the last step of the block before. That
  step only supplies the previous-step values for the delta features (X[19..22]). It is never a token: the decoder
  marks it invalid through `mf`.
- A block holds at most `meta.json` `T` = 301 steps (BLOCK = 300, plus the leading step).
- Each block is an independent "episode" of the track streams, and its steps are local (0-based).

### 3.2 Crops

Training reads **crops** (`data.crops`):

- The game's **loss windows** are `[d + LOSS j, d + LOSS (j + 1))` for every integer j, cut to `[0, steps)`, with
  `LOSS = 256` (`data.LOSS`).
  - `d = grid(e)`: the episode's `grid` field if present, else `offset(e) = md5("{match}:{pov}") mod 300`.
  - The first window can be shorter than LOSS steps.
- A crop is its loss window plus `hist` context steps before it: steps `[max(0, lo - hist), hi)`. Its length is
  `L = hist + LOSS`, and short crops are padded.
  - `hist = 0` is the shipped configuration: isolated 256-step crops.
  - `hist = -1` makes one crop per whole game.
- `WholeStream.C` is `[crops, 4]`: (game, crop start, loss from, loss to).
- `WholeStream.E` holds one record per crop. Each record is the game's `episodes.json` record plus `ep` (the crop
  index), `lane`, `steps = L` and `crop = [game, start, lo, hi]`.
- The labels (`V`, `cp`) count only inside the loss window.

A crop is decoded only from the blocks that cover it.

### 3.3 The stored split

`dotabc.data.stored_split(E, val_fold, val_max)` reads only `episodes.json` `split` and `fold`. It returns boolean masks
over crops:

| part | rule |
|---|---|
| test | `split == "test"` (these episodes carry `fold == -1`) |
| val | `split == "train"` and `fold == --val-fold` (default 1). Capped at `--val-max` crops (default 2048) by taking whole matches in sorted `match` order. |
| train | `split == "train"` and `fold != --val-fold` |

- Crops of the validation fold beyond the cap are used for neither val nor train.
- Both sides of a match share the same split and fold. The function asserts that no match falls in two parts.
- `dotabc.training.train` also drops train crops that have no valid label step.

## 4. The track streams

Each of the five tables (u units, m modifiers, a abilities, g globals, h standing order) is stored per block as
**tracks**:

- A track is one key's values over the block's steps: one unit (u), one (unit, modifier) occurrence (m), one ability
  slot (a), or the whole block (g, h).
- A track's steps form one or more **runs** of consecutive steps.
- The track's **rows** are its runs' steps in order.
- The block's rows are its tracks' rows, concatenated in track-key order.

Every value is an integer: int16 on disk, int32 after decoding.

| stream | dtype | shape | meaning |
|---|---|---|---|
| `tk` | int16 | `[tracks, nkeys]` | Track keys. u: `(ent,)`. m: `(ut, mod)`. a: `(who, slot)`. g, h: none (width 0). |
| `tn` | uint16 | `[tracks]` | Number of runs of the track. |
| `rs` | uint16 | `[runs]` | First (block-local) step of each run. |
| `rl` | uint16 | `[runs]` | Length of each run, in steps (= rows). |
| `base` | int16 | `[tracks, C]` | The value of each column at the track's first row. |
| `mode` | uint8 | `[tracks, C]` | How each column changes after the first row (table below). |
| `ev` | int16 | `[events, 3]` | `(row, col << 1 \| kind, value)`. `row` is the row index within the block's table; read it as uint16, low 16 bits. kind 0 sets the value. kind 1 sets a new per-row delta. |
| `d8` | int8 | `[n]` | Per-row deltas. For each (track, column) in mode 3, in (track, column) order, there are `rows_of_track - 1` deltas, one for each row after the first. |

| mode | name | decoding of column c at row r of a track |
|---|---|---|
| 0 | constant | `base` |
| 1 | value events | The value of the latest kind-0 event at or before r, else `base`. |
| 2 | delta events | `value(r) = value(r - 1) + delta(r)`. `delta(r)` is the value of the latest kind-1 event at or before r, and 0 before any. |
| 3 | int8 deltas | `value(r) = value(r - 1) + d8`. A delta with \|d\| > 127 is stored as a kind-0 value event at that row, and the event overrides the d8 value. |

`{t}.cnt.npy` gives each block's counts. A reader gathers a block's slice of each stream with the cumulative sums of
those counts: `tk tn base mode` by tracks, `rs rl` by runs, `ev` by events, `d8` by the d8 count. The rows count gives
the row base for `ev`. `dotabc.data.streams.decode_table` is the reference decoder: it uses scatters, forward fills and
segmented cumulative sums, under `jit`.

Within a step, the u rows decode in `ent` order. That order breaks ties in the slot order (section 9.1).

## 5. Stored tables and their columns

The column order below is the on-disk order (`dotabc.data.streams.TABLES`). Scales are those of the stored integers.

### 5.1 u: units (key `ent`, 41 columns)

One row is one unit in one step: our hero, their hero (while our team sees it, or as a remembered "fog" row), lane
creeps and mid towers near us, and the two power-rune spots.

`ent` (track key): -1 our hero, -2 their hero, -20 and -19 rune spots 0 and 1 (`RUNE_ENT + spot`), otherwise the
unit's entity index. Entity indices are reused after a unit's death.

| # | column | meaning, units |
|---|---|---|
| 0 | `kind` | 0 our hero, 1 their hero, 2 melee creep, 3 ranged creep, 4 siege creep, 5 tower, 6 rune spot |
| 1 | `side` | 0 our team, 1 theirs |
| 2-4 | `x y z` | Position in the lane frame, game units. `z` is the height. |
| 5 | `hp` | Health fraction x 255 |
| 6 | `health` | Raw health (creeps and towers; 0 on heroes) |
| 7 | `seen` | Their hero: visible to our team this step (0 on a remembered row). Creeps and towers: 1. Our hero's value is not an input (section 9.1, X[12]). |
| 8-9 | `fx fy` | Facing, lane frame, (cos, sin) x 100. 0 on towers. |
| 10 | `act` | The unit's animation activity id. 1503-1505 are the attack activities. |
| 11 | `lage` | Time since the unit's last attack, in 1/30 s. 255 means none or longer. |
| 12 | `inc` | Attack projectiles launched at it in the last 1 s |
| 13 | `sp` | 1 if its last attack projectile was launched within 2 s at a unit in this step's rows |
| 14-15 | `sx sy` | That projectile target's position minus its own, lane frame |
| 16 | `dmg` | Attack damage |
| 17 | `spa` | Seconds per attack x 1000 |
| 18 | `apt` | Attack point x 1000 (s) |
| 19 | `proj` | Projectile speed (0 melee) |
| 20 | `rng` | Base attack range |
| 21 | `rngb` | Attack-range bonus not in `rng` (heroes; 0 on creeps and towers) |
| 22 | `armor` | Armor x 10 |
| 23 | `hlvl` | Hero level (0 if not a hero; theirs only on seen or remembered rows) |
| 24 | `bdp` | Tower backdoor protection active (towers of tier 2 and up; 0 otherwise) |
| 25-26 | `wx wy` | Position, world frame |
| 27-28 | `wfx wfy` | Facing, world frame, x 100 |
| 29-30 | `wsx wsy` | Projectile target minus own position, world frame |
| 31 | `fog` | Their hero's remembered row: steps since it was last seen. 0 on a seen row. The row keeps the last-seen values, with `seen` 0 and no activity, attack or projectile values. It is cleared when the hero dies. |
| 32-37 | `vh vmh vm vmm vhr vmr` | Heroes: health, max health, mana, max mana, health regen x 100, mana regen x 100 |
| 38 | `rst` | Rune-spot rows: our team's record of the spot. 0 unknown, 1 available, 2 missing. |
| 39 | `rty` | Rune-spot rows: the recorded rune type, as an index into `doubledamage haste illusion invisibility regeneration bounty arcane water wisdom shield`. -1 means none. |
| 40 | `rsn` | Rune-spot rows: steps since the record was stamped |

Rune spot 0 is the top-river power spot, at world (-1640, 1112). Spot 1 is the bottom-river spot, at (1180, -1216).
The rune-sight columns are computed by the replay parser (dota-parse) and stored in the dataset; this package only reads them.

### 5.2 m: modifiers (keys `ut`, `mod`; 2 columns)

One row is one modifier on one unit row in one step: the modifiers the bot API shows on that unit.

- `ut`: the unit's track index within the block's u table. -1 means no unit track; such rows are dropped.
- `mod`: the modifier id (`vocab/modifiers.json`, `id = index + 1`).
- Two modifiers of the same name on one unit get separate tracks.

| # | column | meaning |
|---|---|---|
| 0 | `rem` | Remaining duration in 0.1 s. -1 means permanent. |
| 1 | `st` | Stack count |

### 5.3 a: abilities (keys `who`, `slot`; 11 columns)

One row is one ability slot of a hero in one step.

- Keys: `who` is 0 for our hero and 1 for theirs. `slot` is 0-5, the hero's ability slots that hold an ability.
  Talents and hidden placeholder slots are not stored.
- Their hero's rows exist only while our team sees that hero. They hold only what a human sees in the UI: `ab`, `ph`,
  `hd`, `ac`, `tg`, `au`. Their `lvl`, `mc`, `ok` and `ch` are 0 and their `cd` is -1.

| # | column | meaning |
|---|---|---|
| 0 | `ab` | Ability id (`vocab/abilities.json`, `id = index + 1`, 0 unknown) |
| 1 | `lvl` | Level (0 = not learnt) |
| 2 | `ph` | 1 while the ability is in its cast phase (wind-up) |
| 3 | `cd` | Cooldown left in 0.1 s. -1 means hidden. |
| 4 | `mc` | Mana cost |
| 5 | `ok` | Castable now: learnt, activated, off cooldown, and enough mana |
| 6 | `ch` | Charges |
| 7 | `hd` | Hidden |
| 8 | `ac` | Activated |
| 9 | `au` | Autocast state |
| 10 | `tg` | Toggle state (stored, not a model input) |

### 5.4 g: globals (no key; 67 columns)

One row per step.

| # | column | meaning |
|---|---|---|
| 0-31 | `g0..g31` | Ground height around our hero, lane frame. Sample i is at direction `(i // 2) x 22.5 deg` and radius 200 (even i) or 400 (odd i). |
| 32 | `mana` | Our mana |
| 33-64 | `w0..w31` | Ground ring in world axes |
| 65 | `tod` | Time of day x 10000. A fraction of the day/night cycle in [0, 1); day is [0.25, 0.75). |
| 66 | `alive` | Their hero is alive |

### 5.5 h: standing order (no key; 8 columns)

One row per step. The **standing order** is the most recent order label before this step. The table stores, per step,
the order type, its move cell measured from this step's hero position, how long it has stood, and its attack target.

| # | column | meaning |
|---|---|---|
| 0 | `la_t` | 0 means no standing order. Otherwise 1 + its type (types as in section 10). |
| 1 | `cell` | A move order's destination cell (0-63, section 10.2), measured from our hero this step |
| 2 | `age` | Steps since the standing order changed |
| 3 | `tgt` | An attack order's target, as a u-table `ent` |
| 4-7 | `wla_t wcell wage wtgt` | The same, in the world frame |

## 6. small_lane.npz / small_world.npz

There is one file per frame. All arrays are `[G, Tg, ...]`, where `Tg` is `meta.json` `Tg`, the longest game. Steps past
a game's end are padding. The two files differ only in the move and cast cells (`Yc`, `Yq`), which are computed in each
frame's axes.

These arrays use the conversion's slot layout:

- 18 unit slots: our hero, their hero (if it is a token), the present rune spots in spot order, then the other units.
- On load, `data.model_small` remaps them to the model layout. The rune slots are removed from `M`. An attack label on
  a rune slot becomes `16 + spot`. A cast-unit label on a rune slot becomes -1.

| array | dtype | shape | meaning (after the remap) |
|---|---|---|---|
| `M` | bool | `[G, Tg, 18]` (16 after the remap) | Unit slot present |
| `Yt` | int32 | `[G, Tg]` | Order type label 0-5 (section 10.1) |
| `Yg` | int32 | `[G, Tg]` | Attack target: unit slot 0-15, or `16 + spot` for a rune pickup. -1 none. -2 = `LABEL_MASKED` (no type, cell or target loss at this step). |
| `Yc` | int32 | `[G, Tg]` | Move cell 0-63, -1 none |
| `V` | bool | `[G, Tg]` | Step valid (a usable label step) |
| `cp` | bool | `[G, Tg]` | Change point: a valid step whose label differs from the previous step's. That means a different type, a move in a different direction, or an attack whose target is not the standing attack's target. Kept by the loader but not used by the shipped loss. |
| `Ys` | int32 | `[G, Tg]` | Cast label: our ability slot 0-5, -1 none |
| `Yu` | int32 | `[G, Tg]` | The cast's unit target slot (0-15), -1 none |
| `Yq` | int32 | `[G, Tg]` | The cast's point target cell (0-63), -1 none |
| `NATS` | int16 | `[G, Tg]` | Ability rows present at the step |
| `NMPS` | int16 | `[G, Tg]` | (unit slot, modifier) pairs at the step. This sizes the model's modifier pass. |
| `NATHS` | int16 | `[G, Tg]` | Their hero's ability rows present at the step |

The converter applies these labelling rules:

- Of two orders in one step, the later one is the label.
- Move-to and attack-move count as move.
- A repeat attack click on the same target within 0.5 s of that run's latest click is not a label.
- A cast click while the ability is already in its wind-up is not a label.
- A rune pickup is an attack label on that spot.

`dotabc.training.train` applies further rules:

- A cast-type step with no cast label (an item or a talent) is invalid.
- `Yg` is set to -1 on cast steps.
- `V` is restricted to types 0-5.

## 7. Sidecar parquets

The `ep` column in every sidecar is the game index in `episodes.json`. Steps are game steps.

A conversion may also carry the optional label-provenance sidecars `label_src.parquet`, `cast_src.parquet` and
`clicks.parquet` (the raw order behind each label, and every hero click with its fate). This package never reads them;
they are specified in dota-parse's documentation.

### 7.1 items.parquet and item_labels.parquet

`items.parquet` holds spans of steps `[s0, s1)`:

| column | dtype | meaning |
|---|---|---|
| `ep` | int32 | Game |
| `kind` | int8 | 0: inventory slot `a` holds `item`. 1: the effect modifier of item `a` is on our hero. 2: our max mana (in `charges`). |
| `a` | int16 | kind 0: slot 0-8 (0-5 inventory, 6-8 backpack). kind 1: the item id. |
| `s0`, `s1` | int16 | Span of steps |
| `item` | int16 | Item id (`vocab/items.json` order, 0 unknown) |
| `charges` | uint16 | kind 0: charges. kind 2: max mana. |
| `cd10` | int16 | kind 0: cooldown left at `s0` in 0.1 s. It counts down 0.1 s per step. |

`item_labels.parquet` holds one row per item use by our hero:

| column | dtype | meaning |
|---|---|---|
| `ep` | int32 | Game |
| `step` | int16 | Step of the use |
| `slot` | int8 | Inventory slot used |
| `item` | int16 | Item id. The label counts only if the slot holds this item at that step. |

`dotabc.data.features.build_items` turns these into the item inputs (section 9.6).

### 7.2 kills.parquet

One row per lane-creep death. The loader detects the file and counts its rows. The shipped loss does not use it.

| column | dtype | meaning |
|---|---|---|
| `ep` | int32 | Game |
| `step` | int16 | The last step before the death. The creep is still in that step's rows. |
| `ent` | int32 | The creep's entity (its u-table `ent`) |
| `own` | int8 | 1 if the creep is on our side |
| `who` | int8 | Killer: 1 our hero, 2 their hero, 0 not a hero |
| `deny` | int8 | 1 if the killer is on the creep's team |
| `rclick` | int8 | 1 if killed by a right-click attack, 0 by a spell or other source |

Our last hit is `who == 1 & deny == 0`. Our deny is `who == 1 & deny == 1`.

### 7.3 vecs.parquet

One row per vector-targeted cast of ours (e.g. Void Spirit's Aether Remnant).

| column | dtype | meaning |
|---|---|---|
| `ep` | int32 | Game |
| `step` | int16 | Step of the cast label |
| `slot` | int16 | Our ability slot |
| `ab` | int16 | Ability id |
| `px py` | int16 | Start point (the cast click), lane frame |
| `vx vy` | int16 | Second point (the vector order sent just before the click), lane frame |
| `wpx wpy wvx wvy` | int16 | The same points, world frame |

`WholeStream.vec_labels(K)` turns these rows into direction labels `[crops, L]` int16 (`dotabc.data.dataset.direction_labels`):

- The label is the angle from start point to second point, in K centred bins. The default is K = 16. Bin 0 points along
  +x and bins go counter-clockwise, the same as the cell head's directions.
- The value is -1 where there is no label, or where the two points are closer than 16 units apart.
- A row counts only at a step whose `Ys` equals its slot.

Only the direction is labelled, because the remnant's length is fixed. **The model has no direction head yet**
(nothing in `dotapolicy.policy` or `dotabc.training.train` reads these labels). They are provided for such a head.

### 7.4 attacks.parquet

Who attacks whom: one row per attack. `WholeStream.attacks()` loads the table as arrays. The shipped loss does not use it.

| column | dtype | meaning |
|---|---|---|
| `ep` | int32 | Game |
| `s0`, `s1` | int16 | The attacker is attacking the target on steps `s0 .. s1 - 1`. The span runs from the attack's start (the wind-up) until its next attack starts, or 1.5 s after the start, whichever comes first. |
| `att` | int32 | Attacker's entity index (raw; heroes are not remapped to -1/-2) |
| `tgt` | int32 | Target's entity index (raw) |
| `how` | int8 | How the pair was established: 0 a matched melee hit, 1 an attack projectile, 2 a tower's networked attack target, 3 an unmatched melee creep swing assigned to the nearest enemy in front of it |

## 8. episodes.json and meta.json

### 8.1 episodes.json (one record per game)

| field | type | meaning |
|---|---|---|
| `ep` | int | Game index (0-based, file order) |
| `match` | str | The replay's public match id. Both sides of a match share it. |
| `pov` | str | POV side: `"rad"` or `"dire"`. Sets the radiant flag G[36] in the world frame. |
| `hero`, `them` | str | POV hero and opponent, as replay class names without their prefix (e.g. `Void_Spirit`, `SandKing`, `QueenOfPain`). `dotabc.consts.hero_key` maps them to internal names. |
| `steps` | int | Number of steps (0.1 s each) from the horn |
| `split` | str | `"train"` or `"test"` |
| `fold` | int | 0-3 for train, -1 for test |
| `grid` | int | Crop-grid offset in [0, 300). It overrides the derived offset (section 3.2). |
| `lane` | str | Episode label: match id, replay-clock offset and POV hero (informational) |
| `true_start_s`, `offset_s`, `clock_basis` | float, float, str | Time of step 0 on the game clock (0 = horn), and the replay-clock offset with its basis. Informational. |
| `seed`, `order_dt`, `source` | int, float, str | Constant bookkeeping fields (0, 0.0, `"heroes"`) |

### 8.2 meta.json

| field | meaning |
|---|---|
| `input` | The conversion settings the loader checks (section 8.3) |
| `T` | Block length in steps (301) |
| `Tg` | Length of the `small_*.npz` step axis (the longest game) |
| `E` | Number of stored blocks |
| `G` | Number of games |
| `pmax` | Most unit rows in one step, rounded up to a multiple of 8. This sizes the slot sort. |
| `files` | `{"{t}.{s}": [dtype, row_shape, n]}` for every stream file |
| `bytes` | Total stream bytes |
| `dirs` | The source sub-directories (relative names), indexed by `fi.npy` |
| `ep_meta` | Per-game metadata: `{"cols": ["match", "build", "kvs"], "rows": [[match, build, kvs], ...]}` in `episodes.json` order. `build` is the game build number. `kvs` names the static KV set (`A`, `B` or `C`, dota-tables' snapshots) for that build. |

### 8.3 Input checks (`data.check_input`)

`input.vocab` must equal `dotabc.vocab.vocab_hash()`. The hash is computed as follows:

```
content = {"ab":    vocab/abilities.json names,
           "items": vocab/items.json names without "?" (id order = sorted name order, ids from 1),
           "mods":  vocab/modifiers.json names,
           "own":   sorted(vocab/modifiers.json own)}
vocab_hash = md5(json.dumps(content, sort_keys=True, separators=(",", ":")))
```

With the shipped tables the hash is `dac1aae62d05c323d83926cd72e37b3e`. A mismatch raises an error, because the stored
ids would point at other names. The hash covers the name lists only, not file bytes or paths.

The loader also requires `layout_version` 2 (the stored layout this page describes). The modifier subset and the KV
sets are applied at load time, never at conversion. Other `input` fields are informational:

- `episodes_md5`: one md5 per source `episodes.json`.
- `src_md5`, `whole_md5`: md5s of the converter's sources.
- `producer`: the converter's name, commit and version.

## 9. Model input arrays

`WholeStream.expand_dev(packed(ids))` returns 11 arrays for a batch of n crops of L steps. The expansion first builds
L + 1 steps and then drops the leading one. `MidLanePolicy.forward` (`dotapolicy.policy`) consumes them.

| array | dtype | shape | content |
|---|---|---|---|
| `X` | float16 | `[n, L, 16, 45]` | Unit-token features (9.1) |
| `G` | float32 | `[n, L, 78]` | Global features (9.2) |
| `M` | bool | `[n, L, 16]` | Unit slot present |
| `ENT` | int16 | `[n, L, 16]` | Each slot's `ent` (-32768 empty). Not a network input. |
| `MI` | int16 | `[n, L, 16, 8]` | Modifier ids per unit slot (0 = none) (9.3) |
| `MR` | int16 | `[n, L, 16, 8]` | Modifier remaining time (0.1 s, -1 permanent) |
| `MS` | int16 | `[n, L, 16, 8]` | Modifier stacks |
| `A` | float16 | `[n, L, 12, 27]` | Ability rows: ours in rows 0-5, theirs in rows 6-11, indexed `who x 6 + slot` (9.4) |
| `AI` | int32 | `[n, L, 12]` | Ability ids |
| `AM` | bool | `[n, L, 12]` | Ability row present |
| `HI` | int32 | `[n, 3]` | (POV hero id, their hero id, KV set index) (9.5) |

### 9.1 X: unit tokens (NF = 45)

**Slot order.** The slots are filled in this order:

- Slot 0: our hero.
- Slot 1: their hero, if its row is present and within 1600 units of ours (`THEM_R`). Otherwise their hero is not a
  token.
- Then creeps and towers, nearest to our hero first. Ties go by `ent` order.
- Up to 16 slots (`MAXU`).

Rune-spot rows are never tokens: they become global features (9.2). **Notation:**

- `d` is a unit's offset from our hero, in the frame's axes.
- `prev` is the same unit's row at the previous valid step. "has prev" requires that row to exist and that neither row
  is a fog row.
- `sk` = (seen > 0, or slot 0).
- "our ..." refers to our hero's row at the same step.

| idx | feature | formula |
|---|---|---|
| 0 | our hero | kind == 0 |
| 1 | their hero | kind == 1 |
| 2 | melee creep | kind == 2 |
| 3 | ranged creep | kind == 3 |
| 4 | siege creep | kind == 4 |
| 5 | side | side (0 ours, 1 theirs) |
| 6 | dx | d.x / 1000 |
| 7 | dy | d.y / 1000 |
| 8 | distance | \|d\| / 1000 |
| 9 | dz | (z - our z) / 100 |
| 10 | health fraction | hp / 255 |
| 11 | raw health | health / 1000 |
| 12 | seen | seen. Slot 0 (our hero) is 0. |
| 13 | attacking | sk and act in {1503, 1504, 1505} |
| 14 | tower | kind == 5 |
| 15 | time since last attack | sk ? min(lage / 30, 3) / 3 : 0. 1 means 3 s or more, or none. |
| 16 | incoming projectiles | sk ? inc / 3 : 0 |
| 17, 18 | shot target offset | sk and sp ? (sx, sy) / 1000 : 0 |
| 19, 20 | moved since previous step | has prev ? (x - prev.x, y - prev.y) / 100 : 0 |
| 21 | health change | has prev ? (hp - prev.hp) / 255 : 0 |
| 22 | has prev | has prev |
| 23, 24 | facing | (fx, fy) / 100 |
| 25 | standing attack target | The standing order is an attack (h `la_t == 3`) and `ent == h.tgt` |
| 26 | damage | dmg / 100 |
| 27 | attack interval | spa / 2000 (seconds per attack / 2) |
| 28 | attack point | apt / 1000 (s) |
| 29 | projectile speed | proj / 1000 (0 melee) |
| 30 | attack range | (rng + rngb) / 1000 |
| 31 | armor | armor / 100 (that is, armor / 10) |
| 32 | hero level | kind <= 1 and (sk or fog) ? hlvl / 30 : 0 |
| 33 | backdoor protection | kind == 5 and dmg > the KV set's `tower_t2_min_dmg` (131: tier 2 and up) ? bdp : 0 |
| 34 | remembered row | fog > 0 |
| 35 | time since seen | min(fog / 600, 1) (60 s cap) |
| 36-38 | absolute position | World frame only: (wx / 4096, wy / 4096, z / 256). 0 in the lane frame. |
| 39-44 | hero vitals | vh, vmh, vm, vmm, vhr, vmr, each / 1000. That is health, max health, mana and max mana / 1000, and regens / 10. |

There is no hits-to-kill or hit-landing-time column: the network gets their raw inputs (raw health 11, distance 8,
damage 26, attack point 28, projectile speed 29, armor 31; our hero's in slot 0) and forms such quantities itself.

In the world frame, the u columns `wx wy wfx wfy wsx wsy` replace `x y fx fy sx sy` in every formula above.

### 9.2 G: global features (NG = 78)

`gpres` means the step has a g row. The names are `dotabc.consts`' (G_HP .. G_RUNE).

| idx | feature | formula |
|---|---|---|
| 0 | our health fraction (G_HP) | our hp / 255 |
| 1-6 | standing order type (G_LAST) | la_t > 0 ? one-hot of la_t - 1 over the 6 types (noop, move, attack, hold, cast, stop) : 0 |
| 7-9 | standing move cell (G_MOVE) | the standing order is a move (la_t - 1 == 1) ? (cos, sin, radius / 1200) of h.cell (10.2) : 0 |
| 10 | standing order age (G_AGE) | la_t > 0 ? age / 10 : 0 |
| 11-42 | ground ring (G_GROUND) | gpres ? (g_i - our z) / 100 : 0, for i = 0..31 (world frame: w_i) |
| 43 | our mana (G_MANA) | gpres ? mana / 1000 : 0 |
| 44 | radiant (G_RAD) | pov == "rad" (world frame only; 0 in the lane frame) |
| 45 | game time (G_TIME) | t / 600, where t = step / 10 is seconds since the horn |
| 46 | wave phase | (t mod 30) / 30 |
| 47 | day | 0.25 <= tod < 0.75, with tod = g.tod / 10000 |
| 48 | to day/night switch | (next switch - tod) x 2. The next switch is 0.25, 0.75 or 1.25. |
| 49 | to power rune | (120 - t mod 120) / 120 |
| 50 | to bounty rune | (240 - t mod 240) / 240 |
| 51 | their hero alive (G_ALIVE) | g.alive |
| 52-64 | rune spot 0 (G_RUNE) | available (rst == 1), missing (rst == 2), min(rsn / 600, 1), then a one-hot of rty over the 10 types |
| 65-77 | rune spot 1 | The same, for spot 1 |

Columns 11-51 are 0 at a step without a g row. Columns 52-77 are 0 when the spot has no row at that step. The stored
values are the parser's rune-sight columns. Whether their team sees our hero is not an input (no human sees it): our
token's seen column (X[12] of slot 0) is 0.

### 9.3 Modifiers (MI, MR, MS)

- Each unit slot gets up to KMOD = 8 modifiers. They are taken in (mod id, occurrence) order and only from unit rows
  that are tokens.
- Ids outside the training subset are dropped at load time:
  - The subset comes from `--mod-vocab`, default `configs/modifier_inputs.json`, field `ids`.
  - Three more ids are always dropped: `modifier_tower_aura_bonus`, `modifier_path_movespeed` and
    `modifier_invulnerable`.
- The subset file also gives each modifier a kind (`mod_kinds`: timed, permanent, aura).
- The model embeds each pair as `relu(emb[id] + kemb[kind] + m1(features))`. It sums the pairs per token and adds
  `m2(sum)` to the token.

The pair features come from `features.mod_features`:

| # | feature |
|---|---|
| 0 | MR >= 0 ? min(MR, 600) / 100 : 0 (remaining s / 10, capped at 6) |
| 1 | MR < 0 (permanent) |
| 2 | log1p(max(MS, 0)) / 4 |

Aura-kind modifiers get features 0 and 1 fixed at (0, 0).

### 9.4 Ability rows (A, AI, AM)

`A` has KA = 27 columns. Inside the model, KV columns are appended (9.5), giving `inputs.ka()` = 59 in total. "Ours
only" columns are 0 on their rows.

| idx | feature |
|---|---|
| 0 | present (1) |
| 1 | who (1 theirs) |
| 2-7 | slot one-hot (0-5) |
| 8 | lvl / 4 (ours only) |
| 9 | learnt: lvl > 0 (ours only) |
| 10 | ph (in cast phase) |
| 11 | cooldown known: cd >= 0 |
| 12 | max(cd, 0) / 100 (seconds / 10) |
| 13 | mc / 200 (ours only) |
| 14 | ok, castable (ours only) |
| 15 | ch / 5 (ours only) |
| 16 | hd (hidden) |
| 17 | ac (activated) |
| 18 | au (autocast) |
| 19-26 | Behaviour bits from the episode's KV set's `cast_points.json`: NO_TARGET, UNIT_TARGET, POINT, AOE, CHANNELLED, TOGGLE, AUTOCAST, PASSIVE |

- `AI` is the `ab` id (`vocab/abilities.json` index + 1), and `AM` marks a present row.
- Each row is encoded and has a learnt embedding of its id added.
- Each hero's rows (ours, theirs) are max-pooled. The result is added to our hero's token, and to their hero's token when that hero
  is seen this step (X[1] and X[12]).
- **Castable slot** (`features.can_issue`): a slot of ours is castable when it is present, learnt (A[9]) and castable
  (A[14]), not hidden (A[16]), and not passive (A[26]). This one rule sets the support of the slot pointer, decides
  whether a cast label counts, and decides whether the cast type is offered.

### 9.5 HI and the static KV tables

`HI[:, 0]` and `HI[:, 1]` are hero ids. `HI[:, 2]` is the episode's KV set index.

- Hero ids are 1-based over the sorted hero keys of the KV `heroes` table (`features.HERO_ID`). 0 means unknown.
- `HI[:, 2]` is the position of `ep_meta` `kvs` in `--kv-sets` (default `A=6987,B=6997`, the directories `builds/6987` and `builds/6997`).

Each table row is normalised as `min(value / scale, clip)`, with `clip = 3`. Three tables feed the model:

| table | indexed by | added to |
|---|---|---|
| abilities (`name:level`, 32 columns) | (KV set, ability id, level). Their rows use level 1. A missing level takes the nearest lower one, so level 0 uses level 1. | Appended to the ability row, before `ab1` |
| heroes (23 columns) | (KV set, hero id) | Our hero token gets `hkv(row) + hemb[id]` from HI[0], their hero token from HI[1] |
| units (15 columns) | (KV set, unit type) | Non-hero tokens get `ukv(row)` |

The unit type (`features.unit_type`) is:

- 1: tier-1 tower (X[14] and X[26] x 100 <= the KV set's `tower_t2_min_dmg`, 131).
- 2: tier-2 or higher tower.
- 3, 4, 5: melee, ranged and siege creep.
- 0: anything else.

The `items` table of the KV sets is not a model input.

The training metrics record each KV set's md5 (`load_inputs.kv_sets`, `features.kv_md5`): the md5 of
`json.dumps({tables, cast, attr, game}, sort_keys=True)` over the parsed content (the `{abilities, heroes, units,
items}` tables, the cast points, the item attributes and `game.json` without its source), not over file bytes.
Set A is `db0daee5e4dbb6c8f0c8c2518cac5e10`, set B `075d4dce0d1b53a00b54586a6e820231`.

### 9.6 Inventory inputs (dotabc.data.features)

`features.build_items` builds the inventory inputs per game. `WholeStream.crop` then cuts them per crop:

- `II` int16 `[.., 9]`: item id per slot.
- `ID` float16 `[.., 9, 5]`: slot state.
- `IY` int8 `[..]`: the used slot (-1 none).
- `IM` float16 `[..]`: max mana.

| ID column | content |
|---|---|
| 0 | min(charges, 20) / 5 |
| 1 | cooldown left / 30 s |
| 2 | usable now (filled on the device by `item_feats`) |
| 3 | the item's effect modifier is active on our hero |
| 4 | in the backpack (slots 6-8) |

A slot's feature vector is the item's static row followed by ID. The static row is `sem` (16, `item_embed.json`) and
`attr` (26, the episode's KV set's `items.json`), so a slot has 47 features.

A slot is **usable** when all of these hold:

- The item is active and not excluded. Excluded items: TP scroll, wards, Power Treads, branches, Smoke, Dust, Travel
  Boots, Battle Fury, Quelling Blade, Blink and the madstone bundle.
- Cooldown left is at most 0.11 s.
- Our mana (G[35] x 1000) is at least the mana cost.
- The item has charges, if it needs them.
- The slot is in the main inventory (0-5).

The occupied slots are encoded and summed into the global token.

## 10. Heads and label encodings

All heads read the temporal core's state at each step.

| head | output | label | loss mask (training) |
|---|---|---|---|
| act gate `chg` | 1 logit | Whether an order is issued at this step (`Yt != 0`) | All valid steps (logistic) |
| type | 6 logits | `Yt` | Order steps. noop is masked out of the softmax (it belongs to the gate). cast is masked where no slot is castable. Steps with `Yg == -2` are excluded. |
| cell | 64 logits | `Yc` | Order steps with `Yc >= 0` |
| target `tgt` | 16 unit slots + 2 rune spots | `Yg` | Order steps with `Yt == 2` and `Yg >= 0`. Absent slots are masked. |
| cast slot | 6 (our slots) | `Ys` | Order steps with `Ys >= 0` whose slot is castable |
| cast unit | 16 | `Yu` | As above, with `Yu >= 0`. Conditioned on the label's slot (teacher forcing). |
| cast cell | 64 | `Yq` | As above, with `Yq >= 0` |
| items | 9 slots + none | `IY` | Steps with a usable slot. A use of an unusable slot counts as "none". |
| direction | K = 16 bins | `vec_labels` | **No head yet** |

All three cast terms are scaled by `--cast-weight` (default 0.1). Every term is divided by the number of valid steps.
[training.md](training.md) gives the loss and the metrics in detail.

### 10.1 Order types (NTYPE = 6)

| id | type |
|---|---|
| 0 | noop (no order this step) |
| 1 | move (includes move-to and attack-move) |
| 2 | attack (a unit, or a rune pickup at a spot) |
| 3 | hold |
| 4 | cast (an ability; item uses go to the item head) |
| 5 | stop |

### 10.2 Cells (NCELL = 64)

Cells are used for moves (`Yc`), cast points (`Yq`) and the standing order (h `cell`). They are measured from our hero's
position at the step, in the frame's axes:

```
dir    = round(atan2(dy, dx) / (2 pi / 16)) mod 16          # 0 along +x, counter-clockwise
radius = argmin_k | log(RADII[k] / max(hypot(dx, dy), 1)) |  # RADII = 200, 400, 800, 1200
cell   = dir * 4 + radius
```

`model.cell_dir_logp` gives the direction-only log probability, with the radius marginalised.

### 10.3 Targets

- `Yg` in 0-15 is a model unit slot (9.1). `Yg = 16 + k` is a pickup of the rune at spot k: the target head's learnt
  keys `remb`.
- `Yu` is a unit slot. Rune spots cannot be cast targets.

## 11. Lookup tables (dota-tables)

The vocabularies and per-build tables below ship in [dota-tables](https://github.com/lasthitlab/dota-tables) under
`dotatables/tables/`, whose `SOURCES.md` gives the source of each table and the md5 of each generated file. Only
`item_embed.json` lives here, in `dotabc/tables/`.

| file | content |
|---|---|
| `vocab/abilities.json` | `names`: ability vocabulary (1125 names, sorted; `id = index + 1`, 0 unknown); `extras_seen_in_replays` the 16 non-hero names |
| `vocab/items.json` | `names` (226, `"?"` first; `id = index`) |
| `vocab/modifiers.json` | `names` (636; `id = index + 1`, 0 none), `own` (modifiers kept on our hero only) |
| `vocab/heroes.json` | `names`: hero internal names (the targets of `hero_key`) |
| `item_embed.json` | `sem` per `vocab/items.json` name: a 16-d PCA of a text embedding of the item's description (numbers only; frozen, not regenerable) |
| `builds/<build>/abilities.json` | `clip`, `tables.abilities` = `{columns, scale, rows}`: the static ability rows (`name:level`, 32 columns) |
| `builds/<build>/units.json` | `clip`, `tables.heroes` (23 columns) and `tables.units` (15 columns) |
| `builds/<build>/items.json` | `attr` (26 normalised attributes per `vocab/items.json` name, names in `attrs`) |
| `builds/<build>/cast_points.json` | `abilities[name] = {cp, behavior}`: the first cast point (s) and the behaviour flag string, from which `features.beh_bits` derives the BEH bits |
| `builds/<build>/game.json` | the towers' stats and tier split, the melee matching distances, the attack-range bonuses (`tables/SOURCES.md`) |

The vocabularies are frozen and append-only (the data contract, section 8.3). `builds/6987` (set A) and `builds/6997`
(set B) are generated by dota-tables' `scripts/update_tables.py` from the game's npc KeyValues files at pinned commits of
GameTracking-Dota2. A KV set (`features.load_kv`) is a build's files: the `tables` of `abilities.json`, `units.json` and
`items.json`, the item attributes, the cast points and behaviour flags, and `game.json`. Every episode reads its own
set's values; the export writes the last set's.

The training modifier subset is `configs/modifier_inputs.json`: 464 of the vocabulary's 636 modifiers, those seen in an
early five-hero sample (Earthshaker, Sand King, Invoker, Queen of Pain, Void Spirit; on the hero, the other mid hero of
any kind, mid creeps and towers), `ids`, `names`, `mod_kinds`, `mod_kind` (name -> kind), plus selection statistics. It is
a statistic of that sample, not a vocabulary: the released model reads these 461 (3 always-on ones dropped), and a
modifier outside them is not an input even when the data records it.

## 12. Weight-file extras

`dotabc.training.train` writes `model.txt` and four companion files:

- `model_inputs.txt`: vocab hash, modifier kinds, abilities with their behaviour bits, KV rows of the last KV set, and the
  kept modifiers.
- `model_items.txt`: the item head.
- `model_items.npz`: the item head's parameters.
- `model_game.json` (version 1): the export KV set's tower stats, `tower_t2`, the backdoor rule, the clock periods, the
  lane creeps' attack point / projectile speed / base armor and each hero's attack point and projectile speed
  (`export.game_values`), so a runtime builds those inputs from the model's own KV set.

`model.txt` is a text file. Its header is `bot_net 3 W NF NG MAXU NTYPE NCELL`, i.e. `bot_net 3 W 45 78 16 6 64`. One
line per tensor follows (`name n v1 .. vn`, matrices `[in, out]` row-major). The temporal core is the meta tensor
`tattn` = `[blocks, heads, band]`, then per block `tattn{i}.{qkv,o,ff1,ff2}.w` (no biases) and `tattn{i}.{ln1,ln2}`,
then `tln`; there are no `rel` offset tables (rotary positions) and `export.load` refuses a file that has `rel` or
core `.b` lines. These extra tensors follow:

| extra | content |
|---|---|
| `type_logprior` | log of the training type frequencies (each at least 0.1) |
| `trope`, `trms` | Temporal-core markers: rotary base, RMSNorm |
| `layout` | `[5, world, hist (or L for whole games), band, bounty_period]` (5: this global layout) |
| `crop` | A training crop's loss steps (`data.LOSS`, 256) |
| `tower_t2` | The export KV set's tower tier split (`tower_t2_min_dmg`) |
| `chg.w`, `chg.b` | Act gate |
| `inv1.*`, `inv2.*` | Inventory encoder |

`python scripts/export.py IN.txt OUT.bin` converts the text file to a bf16 binary form, about 6x smaller. The marker
and meta tensors stay float64 in that form. [training.md](training.md) covers the export in detail.
