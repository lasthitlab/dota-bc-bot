# Third-party software and trademarks

## Python dependencies

dotabc does not vendor any third-party code. It depends on these packages (installed separately, under their own
licenses):

| package | license |
|---|---|
| jax, jaxlib | Apache License 2.0 |
| numpy | BSD 3-Clause |
| scipy | BSD 3-Clause |
| pyarrow (Apache Arrow) | Apache License 2.0 |
| ml-dtypes | Apache License 2.0 |
| opt-einsum | MIT |

## Game data

The tables in `dotabc/tables/` hold derived numbers only: names of heroes, abilities, items and modifiers
(`vocab/`), and per-build cast points, behaviour flags and static values (ranges, cooldowns, mana costs, damage, ...)
scaled into model inputs (`builds/`), plus a small PCA of a text embedding of the item descriptions (`item_embed.json`,
numbers only). `scripts/update_tables.py` derives `builds/` from the game's npc KeyValues files as published by
[GameTracking-Dota2](https://github.com/SteamTracking/GameTracking-Dota2) at pinned commits; those files are fetched
into a local cache and are not included in this repository. `dotabc/tables/SOURCES.md` lists the sources. No game
files, game text or art are included.

## Trademarks

Dota and Dota 2 are trademarks and/or registered trademarks of Valve Corporation. This project is not affiliated with,
endorsed by or sponsored by Valve Corporation. All other trademarks are the property of their respective owners.
