# Training and export

This page covers training the behaviour-cloning policy on a conversion directory and exporting it as a weight file.
[spec.md](spec.md) describes the data, the model inputs and the heads.

## Layout

| path | |
|---|---|
| `dotabc/data/dataset.py` | the loader (`WholeStream`), the stored split, the vector-cast direction labels |
| `dotabc/data/streams.py`, `expand_cpu.py` | decoding the stored streams and expanding them into the model's arrays (on the device, or the C++ host expander) |
| `dotabc/data/pack.py`, `store.py`, `framestore.py` | the pack format and the store views ([pack.md](pack.md)) |
| `dotabc/data/features.py` | ability, modifier, static-KV and inventory inputs; the item-use head's loss |
| `dotabc/labels/` | the conversion: built directories -> track streams, label cleaning and relabeling |
| `dotapolicy/policy.py` | `ModelArgs`, the parameters, the forward pass, the loss pieces (shared with RL and inference) |
| `dotapolicy/attention.py` | the temporal core's attention kernels (`--attn`) |
| `dotapolicy/dist.py`, `kv_cache.py` | the action distribution; the KV cache for step-by-step inference |
| `dotabc/models/aux.py` | the training-only auxiliary heads |
| `dotabc/training/train.py` | `TrainArgs` and the training loop |
| `dotabc/training/export.py` | the weight files: text, bf16 binary, item head, `write_model` |
| `dotabc/common.py` | `print0` and the dataclass / argparse / JSON config plumbing |
| `dotabc/consts.py`, `vocab.py`, `tables/` | the layout constants, the id vocabularies and their hash, item embeddings (the vocabularies and per-build tables come from [dota-tables](https://github.com/lasthitlab/dota-tables)) |
| `scripts/train.py`, `export.py` | the entry points |
| `configs/` | the recipes (`w64.json`, `w384.json`) and the modifier subset |

## Install

```
uv sync                      # CPU: jax / jaxlib 0.12.0, numpy, pyarrow, scipy (pinned in pyproject.toml)
uv sync --extra gpu          # the CUDA 12 build of jax, on a GPU machine
```

## Run

```
uv run python scripts/train.py --config configs/w64.json --data PACKS/pack_raw --labels PACKS/pack_labels \
    --steps S --out out/model.txt --metrics out/m.json
```

* `--data` takes a directory of observation packs (MidDuel's `pack_raw/`) with `--labels` its label packs
  (`pack_labels/`), or one or more merged conversion directories (comma-joined). Each one must carry this package's
  vocab hash (`meta.json` input.vocab); the loader refuses any other.
* `--config configs/w64.json` reads the recipe from a JSON object of field values (the flag names with underscores,
  e.g. `"tattn_heads": 4`). Flags given on the command line override it. `python -m dotabc.training.train` takes the same arguments.
* `configs/w384.json` is the same recipe at width 384 (not trained for the release). The interface is the same and so
  are the output files.
* `DOTABC_RAM=1` reads the streams into RAM. By default they are memory-mapped.

The test chain runs on CPU in about a minute: `JAX_PLATFORMS=cpu uv run python -m unittest tests.test_chain`.

### The released model

The release's W64 (dota-workshop's `w64`) is two runs of `configs/w64.json` on the first 129 MidDuel packs: 70k updates
on the WSD schedule's plateau, saved at the end, then a 10k-update linear cooldown from that checkpoint (test nll 3.5892):

```
uv run python scripts/train.py --config configs/w64.json --data P/pack_raw --labels P/pack_labels \
    --steps 70000 --save-at 70000 --metrics out/wsd/m.json
uv run python scripts/train.py --config configs/w64.json --data P/pack_raw --labels P/pack_labels \
    --steps 10000 --schedule cooldown --resume out/wsd/ckpt_70000.pkl --out out/model.txt --metrics out/m.json
```

## The recipe

| flag | value | |
|---|---|---|
| `--width` | 64 (384 in `w384.json`) | token / core width W |
| `--enc-type`, `--layers`, `--latents` | fast10, 2, 4 | the entity encoder (`Fast10SpatialEncoder`): 2 hops, each pooling the unit tokens into 4 latents (a softmax over the units per latent), a 4W SiLU MLP over the latents with mixing between them, and a per-unit bottleneck MLP gated by the latents' mean; the pooled state is the global token, the max over the units and the latents |
| `--tattn`, `--tattn-heads`, `--band` | 6, 4, 256 | the temporal core: 6 causal self-attention blocks over the steps, rotary positions (base 10000), RMSNorm, linears without bias, bf16 matmuls; a step attends to the previous 255 steps and itself |
| `--attn` | auto | the core's attention kernel: `cudnn` (cuDNN's fused attention, bf16 q / k / v, float32 softmax) on a GPU, `einsum` (masked einsum attention) otherwise; see "Attention kernels" below |
| `--batch`, `--stream-chunk` | 64, 4 | crops per update; batches expanded on the device at a time |
| `--lr` | min(2e-3, 2e-3 x 128 / W) | AdamW (b1 0.9, b2 0.999, eps 1e-8) |
| `--adamw` | min(0.5, 18 / (lr x steps)); 0.1 in the recipe | decoupled weight decay, on the weight matrices only (biases, norms, embeddings of the `w`-less leaves excluded) |
| `--schedule` | cosine (`wsd` in the recipe) | `cosine`: decay to 0 at `--steps`; `wsd`: constant after the warmup; `cooldown`: linear decay to 0 (resume a `wsd` checkpoint with it) |
| `--warmup` | min(steps / 20, 1000) (0 on `cooldown`) | linear warmup |
| `--eval-every` | steps / 22 | validation interval; the best validation `nll` is exported |
| `--val-fold`, `--val-max` | 1, 2048 | the validation crops (stored split, below) |
| `--cast-weight` | 1.0 | the cast heads' weight in the loss |
| `--hist`, `--frame` | 0, lane | 256-step loss windows with no extra context; the lane frame |
| `--kv-sets` | `A=6987,B=6997` | the static KV set of each game build (`dotatables/tables/builds/<build>` of dota-tables, or a directory of the same files); an episode names its set in `meta.json` ep_meta `kvs`; the last set goes into the export |
| `--mod-vocab` | `configs/modifier_inputs.json` | the modifier subset fed to the model (3 always-on modifiers dropped) |

The entity encoder runs in bf16. Whether the enemy sees our hero is not an input
(our token's feature 12 is 0). The standing order enters as globals: its type one-hot, a move's cell and its age.

The inputs are game state only. The unit tokens carry no hand-derived last-hitting quantities (hits to kill, an attack's
landing time). The network gets the raw columns those come from (health, damage, armor, attack point, projectile speed,
distance) and learns the combinations itself.

### Split

The split is the stored one (`dotabc.data.stored_split`):

* test = episodes with split `test`;
* val = split `train` and fold == `--val-fold`, capped at `--val-max` crops by whole matches in sorted order;
* train = every other `train` crop.

A match never falls into two parts. Every POV hero (including Queen of Pain) is trained on.


### Loss

A crop is 256 steps (`dotabc.data.dataset.LOSS`). V marks the valid steps (the POV hero present and the label usable). Every term is summed over the
crop's steps and divided by the batch's valid step count.

* **act gate**: binary cross-entropy of `chg` against "an order was issued at this step", on every valid step.
* **type**: cross-entropy over (move, attack, hold, cast, stop) on the order steps. noop is masked out of the type head,
  because the gate decides it. CAST is masked on steps with no castable ability slot.
* **cell**: cross-entropy over the 64 move cells (16 directions x radii 200 / 400 / 800 / 1200) on order steps with a
  cell label.
* **target**: cross-entropy over the unit slots and the 2 rune spots, on attack orders with a target.
* **cast** (x `--cast-weight`): the slot pointer over our castable slots, then the cast's unit target and its point cell, conditioned
  on the labelled slot (teacher forcing). Only labels whose slot can be cast count.
* **item**: cross-entropy of the item-use head (the used inventory slot or none) on steps with a usable item.

The validation `nll` is nll_type + nll_cell + nll_target + nll_gate, each a mean over its own steps. `nll_all` adds the
three cast terms. The metrics JSON also reports accuracies, the gate's AUC and log-loss against a click-hazard baseline,
the item terms, and the test metrics by POV hero.

### Attention kernels

The core's attention has two kernels (`dotapolicy/attention.py`) with the same mask: a query at step i attends to the present steps j with
i - band < j <= i, and always to itself. `--attn auto` picks `cudnn` when JAX runs on a GPU and `einsum` otherwise;
`--attn einsum` forces the einsum kernel on a GPU, and `--attn cudnn` asks for cuDNN.

* `einsum`: scores, mask and softmax as plain array ops (bf16 operands). This is the CPU path and the one the tests run.
* `cudnn`: `jax.nn.dot_product_attention(implementation="cudnn")`. If every crop's present steps form a prefix (crops
  are padded at the end, so this is the usual case), the mask is passed as causal + a sliding window of `band` + the
  present-step count as both the query and the key length; no [T, T] mask is built. Otherwise the exact boolean mask is
  passed. At padded steps the output is 0 instead of the einsum path's own value. Padded steps carry no loss, so the
  loss and its gradient are the same up to rounding. The fused kernel computes its softmax in float32, while the
  einsum path computes it in bf16.

`tests/test_attn.py` checks both cuDNN mask encodings against the einsum kernel on CPU. It runs the same
`dot_product_attention` arguments through the XLA implementation, which checks the masking and lengths but not the
cuDNN kernel's own numerics.

#### GPU parity (L40S, 2026-11-28 UTC)

Measured with the earlier token-stack entity encoder and 300-step crops; the temporal core and its kernels are the same.
One NVIDIA L40S, jax / jaxlib 0.12.0 (CUDA 12 plugin), the W64 recipe of the time, a 12-game sample (24
episodes, 311 crops of 300 steps; train 207 / val 78 / test 26 crops). Every crop's present steps are a prefix, so
`--attn cudnn` takes the padding-causal encoding.

**Kernels, one batch.** The run's first training batch (64 crops, 18289 present of 19200 steps) at the initial
parameters. Each kernel is compared with `einsum`. The core output and the head logits are compared at the present
steps; the loss and all 164 parameter gradients are compared everywhere. "f32" runs the entity encoder in float32 instead
of bf16. The core's matmuls are bf16 in both settings, and cuDNN takes only bf16 / fp16 operands, so the core has no
float32 cuDNN variant. `ref32` is the einsum kernel computed in float32 from the same bf16 q / k / v. It shows how much
of the difference comes from einsum's bf16 softmax alone.

| setting | kernel | loss diff (rel) | core out max abs / rel-norm | type, cell logits rel-norm | all grads rel-norm / max abs | grad tensors rel-norm median / p90 |
|---|---|---|---|---|---|---|
| bf16 | cudnn | 1.9e-6 (5.6e-7) | 1.9e-2 / 3.7e-3 | 3.7e-3, 4.0e-3 | 2.7e-4 / 7.8e-5 | 8.7e-4 / 1.8e-3 |
| bf16 | cudnn (boolean mask) | 1.9e-6 (5.6e-7) | 1.9e-2 / 3.7e-3 | 3.7e-3, 4.0e-3 | 1.8e-4 / 7.8e-5 | 9.0e-4 / 1.8e-3 |
| bf16 | ref32 | 2.4e-7 (6.9e-8) | 2.0e-2 / 3.7e-3 | 3.7e-3, 4.0e-3 | 1.4e-4 / 5.1e-5 | 6.4e-4 / 1.5e-3 |
| f32 | cudnn | 1.9e-6 (5.6e-7) | 2.0e-2 / 3.7e-3 | 3.8e-3, 4.0e-3 | 2.7e-4 / 7.0e-5 | 7.2e-4 / 1.7e-3 |
| f32 | cudnn (boolean mask) | 1.4e-6 (4.2e-7) | 2.0e-2 / 3.7e-3 | 3.8e-3, 4.0e-3 | 1.5e-4 / 4.7e-5 | 6.9e-4 / 1.6e-3 |
| f32 | ref32 | 9.5e-7 (2.8e-7) | 2.2e-2 / 3.7e-3 | 3.8e-3, 4.0e-3 | 1.6e-4 / 5.3e-5 | 8.5e-4 / 1.5e-3 |

The core output is RMS-normalised (RMS 1.0). Its largest elementwise relative errors (10-17, measured against
max(|x|, 1e-3 RMS)) fall on entries near zero. The target logits differ by at most 2.1e-3. Their rel-norm is not
informative because the masked logits sit at -1e9. The gate logit's rel-norm is 1.7e-3.

The cuDNN kernel is about as far from einsum as `ref32` is. The difference is the bf16-vs-float32 softmax, not a
masking error. Among the gradient tensors with the largest relative error, three are the biases `k.b`, `ks.b` and
`ku.b` (rel-norm 0.6-3.2). Their reference gradients are rounding noise around zero (RMS 1e-14 to 6e-12, max abs
diff < 3e-11), and `ref32` shows the same values. Among the real gradients, the worst is `q.w` under cuDNN
(rel-norm 1.3e-2). The core's own parameters are at most 1.6e-3. 30 tensors have an exactly zero gradient on this
batch with every kernel. No output, loss or gradient was NaN.

Kernel speed: one jitted loss + gradient step on this batch (median of 20) takes 22.5 ms with cuDNN and 26.6 ms with
einsum (bf16), or 33.2 / 36.4 ms (f32). The boolean-mask encoding takes 23.2 / 33.7 ms.

**Training, 300 updates.** `--steps 300 --seed 0` with `--attn cudnn` and with `--attn einsum` on the same data.
There are 24 evaluations (every 13 updates, plus the last).

| | cudnn | einsum |
|---|---|---|
| train loss at update 3 / 66 / 300 | 3.3940 / 1.9889 / 1.7012 | 3.3940 / 1.9885 / 1.6815 |
| val nll at update 3 / 66 / 300 | 8.8918 / 6.4383 / 6.9253 | 8.8917 / 6.4329 / 6.7478 |
| best val nll (update) | 6.4043 (54) | 6.4016 (54) |
| test nll at the best | 6.6467 | 6.6434 |
| wall ms / update (updates 27-300, incl. expansion and evaluation) | 33.7 | 37.4 |
| compile | 25.6 s | 29.9 s |

The two runs match to within 4e-4 train loss and 6e-3 val nll through update 66. After that the rounding differences
grow: the largest gaps are 0.021 train loss (update 222) and 0.25 val nll (update 210). Both runs pick update 54 as
their best checkpoint, and its val and test nll agree within 0.003. With 24 episodes the model overfits after about
50 updates, and the val curve is noisy. The runs show matching optimisation dynamics. They say nothing about model
quality.

### Not included

* **Auxiliary objectives**: no auxiliary prediction loss on the core state (such as the opponent's health change).
* **Direction (vector-cast) head**. `dotabc.data.dataset.direction_labels` bins the labels and
  `WholeStream.vec_labels(16)` loads them, but the model has no direction head and the loss has no term for it.
* `attacks.parquet` (who attacked whom) is loaded by `WholeStream.attacks()`. The shipped loss does not use it.

## Outputs

`--out out/model.txt` writes five files next to each other:

| file | contents |
|---|---|
| `model.txt` | the policy (text). Header `bot_net 3 W NF NG MAXU NTYPE NCELL` (W64: `bot_net 3 64 45 78 16 6 64`), then one line per tensor: `name n v1 .. vn` (matrices [in, out], row-major) |
| `model_inputs.txt` | `inputs 1`, `vocab <hash>`, the modifier kinds, the abilities (id, name, behavior bits), the KV rows of the export set, the kept modifiers (id, name, kind) |
| `model_items.txt` | the item head: header `bot_net_items 1 32 F W 5 3 9`, item names, effect modifiers, usable / mana cost / needs-charge per item, the static item rows, the head's tensors |
| `model_items.npz` | the item head's parameters (the source of `model_items.txt`) |
| `model_game.json` | version 1: the export KV set's game values a runtime needs and a replay does not network: `towers` (per tier hp, dmg, spa, apt, proj, rng, armor), `tower_t2`, `backdoor` (radius, activation_time), `clock` (wave, power, bounty periods), `creeps` (melee / ranged / siege apt, proj, armor x 10), `heroes` (per hero [apt ms, proj]), plus `kv_set` and `kv_md5`. `python -m dotabc.training.export game BUILD OUT.json` writes it for an older model |

The tensors in `model.txt`, in order:

1. `tok1`, `glob`; `fast10` = [hops, latents] and `mod_bag` (1: the modifier bag's ReLU, trained on unpacked inputs; 0:
   linear, trained on bit-packed inputs or a TPU); per hop `fast10.hop{i}.w_pool`, `fast10.hop{i}.lat.{mix_ln,mix_w,ff_ln}`,
   `fast10.hop{i}.lat.{ff1,ff2}`, `fast10.hop{i}.lat.out_ln`, `fast10.hop{i}.{u_ff1,u_cin,u_ff2,u_gc}`.
2. `pool`, `type`, `cell`, `q`, `k`, then `remb` (the rune-spot target keys).
3. `tattn` = [blocks, heads, band], then per block `tattn{i}.{qkv,o,ff1,ff2}.w` and `tattn{i}.{ln1,ln2}`, then `tln`.
   The core's linears have no bias and it uses rotary positions, so there are no `.b` or `rel` tensors; `qkv.w` is
   [W, 3W] in the file ([W, 3, heads, W / heads] in the parameter tree). `export.load` refuses a file with
   `tattn{i}.rel` or `tattn{i}.*.b` lines (the format before the explicit core metadata).
4. The ability encoder and cast heads `{ab1,ab1_kv,qs,ks,cs,qu,ku,ccell}.{w,b}`, `abemb`, `abmax.{o,t}.{w,b}`.
5. `mod.emb`, `mod.m1`. `hkv`, `hemb`, `ukv`.
6. The extras:

| extra | |
|---|---|
| `type_logprior` [6] | log of the training labels' type frequencies, floored at 0.1 |
| `trope` [1], `trms` [1] | rotary base 10000; RMSNorm in the core |
| `layout` [5] | layout version 5, world frame (0 lane), history steps (0), band 256 (equal to the `tattn` band), bounty period 240 |
| `crop` [1] | a training crop's loss steps (`dotabc.data.dataset.LOSS`, 256): a runtime resets the core context the way training crops it |
| `tower_t2` [1] | the export KV set's tower tier split (`game.json` `tower_t2_min_dmg`): a tower above this base damage is tier 2+ |
| `chg.{w,b}` | the act gate |
| `inv1.{w,b}`, `inv2.{w,b}` | the inventory slots' encoder into the global token |

`type.b` already includes the type mask, which is all zeros under the recipe.

`dotabc.training.export.load(path)` reads `model.txt` back into a parameter tree plus the remaining extras. Only fast10
models export and load; the token-stack encoder of earlier versions is gone.

### bf16 binary

```
uv run python scripts/export.py out/model.txt out/model.bin
```

The binary format is the text header with `bot_neth`, then per tensor a line `NAME N h` followed by N bf16 values
(uint16 little-endian, round to nearest even, NaN quieted). The meta tensors (`tattn`, `trope`, `trms`,
`type_logprior`, `layout`, `crop`, `tower_t2`, `fast10`, `mod_bag`) are written as `NAME N d` with float64 values. The file is about 6x smaller than
the text one.


## The host feed

### C++17 OpenMP Host Expander (`--expand host`, default on TPU)
On TPU (`--expand auto` -> `host`), `dotabc.data.expand_cpu` compiles `dotabc/data/_expand_cpu.cpp` once into `$DOTABC_CACHE_DIR` (keyed by source hash + CPU architecture fingerprint) using `g++` or `clang++` with `-O3 -march=native -fopenmp`.

- **Requirement**: `g++` or `clang++` in `PATH`. If missing or compilation fails, `get_lib()` emits a `RuntimeWarning` and falls back to XLA CPU expansion (~33x slower).
- **GIL-free gather**: `streams.gather()` uses `gather_runs_f` in the same `.so` with cached per-part pointers on `ChunkedArray` (non-contiguous unmounted lazy placeholders store `0` and safely return `-1` if ever hit).
- **Two-stage pipeline**: `Feed.segments()` runs `packed()` / `IT.batch()` / `small.batch()` concurrently in Stage 1 and overlaps OpenMP `expand_host()` in Stage 2.

### Modifier bit-packing

With the C++ expander active, `_expand_cpu.cpp` emits each unit's modifiers as `uint32[B, T, U, 15]` bit masks and
`bf16[B, T, U, 3]` summed modifier scalars (`expand=host-cpp(omp,bitpack)`), and the encoder's modifier bag runs linear
on them (the export's `mod_bag 0`). On a GPU with `--expand device` the bag takes the unpacked inputs and its ReLU
(`mod_bag 1`, the released model).

### Feed & Step Profiling Switches (`DOTABC_PROF*`, off by default)
- `DOTABC_PROF=1`: logs per-chunk `frames`, `pack`, `expand`, `h2d`, `body`, `get_wait`, `put_wait` timings and effective `upd/s`.
- `DOTABC_PROF_SYNC=1`: synchronizes H2D transfers to measure exact `device_put` latency.
- `DOTABC_PROF_BENCH=1`: runs an isolated one-shot microbenchmark (`packed`, `small.batch`, `IT.batch`, OpenMP thread sweep for `expand_host`, and `device_put` bandwidth).
- `DOTABC_PROF_STEP=1`: runs an isolated ablation of the compiled training step (forward vs fwd+bwd, temporal core, attention kernel, `fast10` spatial hops, item head, and modifier bitpack).
- `DOTABC_PROF_PACK=1`: profiles `stream.packed()` with `cProfile`.
- **Unified `dotapack` v1 data path (`docs/pack.md`)**: raw (`NNNN.tar`) and label (`NNNN.labels.tar`) packs are materialized to `--cache-dir` (`auto`: `/dev/shm` on Colab, `$TMPDIR` on HPC clusters, in-place mmap on local SSD) and decoded per-block on demand via C++ OpenMP `libzstd` (`BlockFrameStore`), enabling global shuffle with `get_wait = 0 ms` (~55 upd/s W64 on a TPU v5e-1, ~94 upd/s on an H200).
