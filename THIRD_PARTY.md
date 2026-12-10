# Third-party software and trademarks

## Python dependencies

dotabc does not vendor any third-party code. It depends on these packages (installed separately, under their own
licenses):

| package | license |
|---|---|
| jax, jaxlib | Apache License 2.0 |
| flax | Apache License 2.0 |
| numpy | BSD 3-Clause |
| scipy | BSD 3-Clause |
| pyarrow (Apache Arrow) | Apache License 2.0 |
| ml-dtypes | Apache License 2.0 |
| opt-einsum | MIT |
| zstandard (python-zstandard) | BSD 3-Clause |
| dotatables ([dota-tables](https://github.com/lasthitlab/dota-tables)) | MIT (code); its game data: see its THIRD_PARTY.md |
| google-cloud-storage (optional, `gcs` extra) | Apache License 2.0 |
| pytest (optional, `test` extra) | MIT |

## Game data

`dotabc/tables/` holds one file, `item_embed.json`: a small PCA of a text embedding of the item descriptions (numbers
only). The vocabularies and per-build game tables come from [dota-tables](https://github.com/lasthitlab/dota-tables),
a dependency, whose `THIRD_PARTY.md` and `SOURCES.md` describe their sources and terms. This repository includes no game
files, game text or art.

## Trademarks

Dota and Dota 2 are trademarks and/or registered trademarks of Valve Corporation. This project is not affiliated with,
endorsed by or sponsored by Valve Corporation. All other trademarks are the property of their respective owners.
