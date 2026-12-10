<div align="center">

# dota-bc-bot

**Behaviour cloning for the Dota 2 mid lane, from human replays to a bot that runs in the game client**

<a href="LICENSE"><img alt="Code License" src="https://img.shields.io/badge/Code_License-MIT-f5de53"/></a>
<img alt="Data License" src="https://img.shields.io/badge/Data_License-CC_BY--NC_4.0-f5de53"/>
<img alt="Game Version" src="https://img.shields.io/badge/Dota_2-7.42_%7C_7.42a-c23c2a"/>

**[Technical Report](https://github.com/lasthitlab/midduel-report)** | **[Dataset (Hugging Face)](https://huggingface.co/datasets/lasthitlab/MidDuel)**

</div>

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Dataset](#2-dataset)
3. [Quick Start](#3-quick-start)
4. [Architecture & File Structure](#4-architecture--file-structure)
5. [License](#5-license)
6. [Citation](#6-citation)
7. [Contact](#7-contact)

## 1. Introduction

We release a dataset and the training code for a Dota 2 mid-lane policy learned purely by behaviour cloning from
human replays. Each step pairs what a bot is allowed to observe (the intersection of what a replay records and what
the game's bot API exposes, under the team's own fog of war) with the order the human player gave. The policy is a
small network over unit, ability, item and modifier tokens with a causal temporal core, and it exports to a weight
file compact enough to run inside the game's own Lua bot runtime.

- **MidDuel, all 127 heroes, patches 7.42 and 7.42a**: 272,112 episodes from 136,056 public high-MMR ranked matches,
  the first six minutes of the mid lane from both mid players' points of view.
- **Bot-observable inputs only**: hidden information (enemy cooldowns, creep and tower attack targets) is never an
  input; the model infers it from history.
- **End to end**: the loader reads the released conversions, `scripts/train.py` trains the policy, and
  `scripts/export.py` exports the weights the in-game runtime reads.

## 2. Dataset

MidDuel is 287 observation packs (66.5 GiB) and 287 label packs (6.0 GiB), zstd-compressed tar files that the loader
reads directly. [lasthitlab/MidDuel](https://huggingface.co/datasets/lasthitlab/MidDuel) on Hugging Face hosts the
first 38 of each (`pack_raw/000000.tar` to `000037.tar`, 9.3 GiB, and their `pack_labels/`).

```bash
hf download lasthitlab/MidDuel --repo-type dataset --local-dir data/MidDuel --include "pack_raw/00000*" "pack_labels/00000*"
```

The data is released as merged conversion directories: binary track streams (units, modifiers, abilities, standing
orders, globals), per-step label arrays and Parquet sidecars (items, kills, attacks, vector-cast targets).
[docs/spec.md](docs/spec.md) specifies every file, column and label.

- Each episode keeps the public match id of its replay; the data contains no account ids or player names.
- The train / validation / test split is stored with the data, so results are reproducible across releases.
- Every column, including the rune-sight records, is computed by the replay parser (dota-parse, released separately).

## 3. Quick Start

### Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- JAX 0.12.0 (CPU by default; the `gpu` extra installs the CUDA 12 build)

### Installation

```bash
git clone https://github.com/lasthitlab/dota-bc-bot.git
cd dota-bc-bot
uv sync                 # CPU
uv sync --extra gpu     # GPU machine
```

### Training and export

```bash
# a few MidDuel packs (see 2. Dataset)
hf download lasthitlab/MidDuel --repo-type dataset --local-dir data/MidDuel --include "pack_raw/00000*" "pack_labels/00000*"

# train the W64 recipe; --out writes model.txt (+ _inputs.txt, _items.txt, _game.json) for the in-game runtime
uv run python scripts/train.py --config configs/w64.json --data data/MidDuel/pack_raw --labels data/MidDuel/pack_labels \
    --steps 20000 --out out/model.txt --metrics out/m.json

# optional: the same weights in bf16 binary form
uv run python scripts/export.py out/model.txt out/model.bin
```

The released model's two runs (70k WSD updates, then a 10k cooldown) are in
[docs/training.md](docs/training.md#the-released-model); [dota-workshop](https://github.com/lasthitlab/dota-workshop)
turns `model.txt` into the bot's Lua files. Flags given after `--config` override the recipe's values. The temporal core uses cuDNN attention on GPU and an exact einsum path on CPU (`--attn auto`, the default; force one
with `--attn cudnn` or `--attn einsum`).

### Relabeling a Track Store

Observation streams (`u`, `m`, `a`, `g`) from [dota-parse](https://github.com/lasthitlab/dota-parse) are lossless and
independent of BC label heuristics. To generate (or re-generate after editing `dotabc/labels/clean.py`) the BC label
layer (`small_lane.npz`, `small_world.npz`, standing-order stream `h`, `label_src.parquet`, `cast_src.parquet`):

```bash
# write labels in-place into STORE (or pass --out LABELS to keep multiple label versions side-by-side)
uv run python -m dotabc.labels.relabel STORE --out LABELS --workers 16
```

### Game tables

The frozen vocabularies and per-build game tables come from [dota-tables](https://github.com/lasthitlab/dota-tables)
(pinned in `pyproject.toml`).

### Tests

```bash
JAX_PLATFORMS=cpu uv run --extra test pytest tests
```

The test chain trains for two updates on a tiny fixture, exports, reloads and checks that the re-export is
byte-identical.

## 4. Architecture & File Structure

```mermaid
flowchart LR
    TS["dota-parse Track Store<br/>(u/m/a/g + orders/swings)"] --> LAB["dotabc.labels<br/>clean.py -> relabel.py<br/>(small_*.npz + h)"]
    TS --> DATA["dotabc.data<br/>WholeStream + streams.py<br/>(mmap + GPU JIT expand)"]
    LAB --> DATA
    DATA --> MOD["dotapolicy<br/>fast10 encoder -> Banded Core<br/>-> Action Heads"]
    MOD --> TRN["dotabc.training<br/>train.py -> export.py<br/>(model.txt / model.bin)"]
```

- [docs/spec.md](docs/spec.md): the dataset format, the model inputs and the heads.
- [docs/pack.md](docs/pack.md): the `dotapack` file format of the released packs.
- [docs/training.md](docs/training.md): the recipe, the loss, the split, the outputs and the attention kernels.

### File structure

```text
.
├── configs/
│   ├── w64.json                 # W64 recipe (the released model, fast10 encoder)
│   ├── w384.json                # Same recipe at width 384 (not trained for the release)
│   └── modifier_inputs.json     # Modifier subset fed to the model
├── docs/
│   ├── spec.md                  # Dataset format, model inputs and heads
│   ├── pack.md                  # dotapack v1, the released packs' format
│   └── training.md              # Recipe, loss, split, outputs, kernel parity
├── dotabc/
│   ├── types.py                 # Named data structures (ActionLabels, CastLabels, StepObs)
│   ├── consts.py                # Shared constants (MAXU, NDIR, NCELL, NTYPE, RADII)
│   ├── common.py                # Logging (print0) and config plumbing
│   ├── vocab.py                 # Re-exported frozen vocabularies from dotatables
│   ├── tables/
│   │   └── item_embed.json      # Frozen item text embeddings
│   ├── labels/                  # 1. BC label cleaning & relabeling
│   │   ├── clean.py             # Order cleaning rules (windup, repeats, stophold, amove, implicit, mask)
│   │   ├── relabel.py           # Track Store -> small_*.npz + h stream + label/cast_src
│   │   ├── expand.py            # Sparse step indexing, move-cell discretization, slot assignment
│   │   ├── tokens.py            # Cast target labels & per-step token counts
│   │   ├── convert.py           # Track-stream encoder & merge
│   │   ├── traj.py              # Track-stream helpers, sidecars & producer metadata
│   │   └── whole.py             # Block cutting (BLOCK=300) & world-frame view
│   ├── data/                    # 2. Dataset & stream decoding
│   │   ├── dataset.py           # WholeStream loader, crop grid, stored split, direction labels
│   │   ├── pack.py              # dotapack v1 reader / writer, local pack cache
│   │   ├── store.py, framestore.py  # Directory and per-block (libzstd) views of a store
│   │   ├── streams.py           # Track-Delta gather & JIT decode/expand
│   │   ├── expand_cpu.py        # C++ OpenMP host expander (_expand_cpu.cpp)
│   │   └── features.py          # KV/modifier subsets, ability/item features & losses
│   ├── models/                  # 3. dotapolicy bridge, auxiliary heads
│   │   ├── policy.py            # dotapolicy re-exported with dotabc's tables
│   │   ├── aux.py               # Optional auxiliary prediction heads
│   │   └── attention.py         # Banded causal attention (cuDNN / einsum)
│   └── training/                # 4. Training loop & export
│       ├── train.py             # TrainArgs, AdamW training loop & evaluation
│       ├── bench.py             # Synthetic data / forward / train benchmarks
│       └── export.py            # Serialization to model.txt / model.bin
├── dotapolicy/                  # The policy network (Flax NNX), shared by BC and RL
│   ├── policy.py                # ModelArgs, fast10 encoder, temporal core, heads
│   ├── attention.py, kv_cache.py  # Core attention kernels, incremental KV cache
│   ├── dist.py                  # Action distributions
│   └── tables.py, consts.py     # Feature tables and constants
├── scripts/
│   ├── bench.py                 # Zero-data synthetic benchmarks (data/forward/train on CPU/GPU/TPU)
│   ├── train.py                 # CLI entrypoint for dotabc.training.train
│   └── export.py                # CLI entrypoint for dotabc.training.export
├── tests/                       # Chain test on tiny fixture, attention & producer tests
├── LICENSE
├── THIRD_PARTY.md
└── pyproject.toml
```

## 5. License

This code repository is licensed under the [MIT License](LICENSE). The dataset is licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Third-party notices are in
[THIRD_PARTY.md](THIRD_PARTY.md).

Dota 2 is a trademark of Valve Corporation. This project is not affiliated with or endorsed by Valve. The dataset
contains derived features only, no replay files or game assets.

## 6. Citation

```bibtex
@misc{lasthitlab2026midduel,
      title={MidDuel: A Dataset of Dota 2 Mid-Lane Play for Behaviour Cloning},
      author={lasthitlab},
      year={2026},
      publisher={Hugging Face},
      howpublished={\url{https://huggingface.co/datasets/lasthitlab/MidDuel}},
}
@misc{lasthitlab2026dotabc,
      title={dota-bc-bot: Behaviour Cloning for the Dota 2 Mid Lane},
      author={lasthitlab},
      year={2026},
      publisher={GitHub},
      howpublished={\url{https://github.com/lasthitlab/dota-bc-bot}},
}
```

## 7. Contact

If you have any questions, please raise an issue or contact us at [lasthitlab@proton.me](mailto:lasthitlab@proton.me).
To request the removal of data, please email us; we handle removal requests promptly.
