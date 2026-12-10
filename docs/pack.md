# `dotapack` v1 Format Specification

`dotapack` v1 is the single lossless storage format for both raw observation packs (`NNNN.tar`, produced by `dota-parse`) and label packs (`NNNN.labels.tar`, produced by `dotabc.labels.relabel`).

Because it is a plain uncompressed USTAR `.tar` containing standard `.zst` (and optional `.dict`) members, any standard `tar` + `zstd` toolchain can inspect or restore it byte-for-byte with zero cross-repository code dependency.

## Names

A pack directory holds raw packs `NNNN.tar` and label packs `NNNN.labels.tar` (`NNNN`: a name without dots, e.g. `0007`); readers open only these two kinds, so other files beside them are ignored.

## Container Layout

Members appear in a plain USTAR tar (`format=tarfile.USTAR_FORMAT`) in this order:

1. **`pack.json`** (uncompressed UTF-8 JSON):
   ```json
   {
     "format": "dotapack",
     "version": 1,
     "blocks": 12948,
     "members": [
       {"name": "u.ev.bin", "size": 123456789, "codec": "zstb", "dict": true},
       {"name": "blocks.npy", "size": 16000, "codec": "zst"}
     ]
   }
   ```
   - `blocks`: total number of blocks `B` in the pack.
   - `members`: ordered list of store files. Each entry has:
     - `name`: original filename in the Track Store directory.
     - `size`: uncompressed byte length.
     - `codec`:
       - `"zstb"`: block-partitioned `.bin` stream stored as `<name>.zst`, consisting of concatenated independent zstd frames (one per non-empty block in block order; empty slices emit no frame).
       - `"zst"`: stored as `<name>.zst` in a single zstd frame (all `.npy`, `.json`, `.parquet`, and empty `.bin` files).
     - `dict` (optional bool, default `false`): when `true`, `<name>.dict` (a 64 KiB zstd dictionary trained on blocks of that member, for `"zstb"` members `>= 4 MiB`) is stored in the tar right before `<name>.zst`.
   - `subset_of` (optional object, present only on locally materialized training caches): records `{"bytes": <src_tar_size>, "dropped": [...]}` so `pack.materialize()` can reuse or invalidate cached subsets automatically.

2. **`pack.frames.zst`** (single zstd frame):
   - Uncompressed payload is a C-contiguous `uint32` array of shape `[2, n_zstb, B]`:
     - `[0, k, b]`: compressed byte size of block `b` in the `k`-th `"zstb"` member (`0` if empty).
     - `[1, k, b]`: uncompressed byte size of block `b` in the `k`-th `"zstb"` member (`0` if empty).
   - Cumulative sums of `[0, k, :]` give the exact byte offset of every block frame inside `<name>.zst`.

3. **Member payloads**:
   - For each `"zstb"` member (in `members` order): optional `<name>.dict`, then `<name>.zst`.
   - For each `"zst"` member: `<name>.zst`.

## Block Partition Rules

- **Table streams (`<t>.<s>.bin`)**: block `b` owns `cnt[b, per[s]] * row_bytes` bytes, where `cnt = load_npy("<t>.cnt.npy")` and `per = {"tk": 0, "tn": 0, "base": 0, "mode": 0, "rs": 1, "rl": 1, "ev": 3, "d8": 4}`.
- **Small label arrays (`sm_<frame>.<key>.bin`, shape `[G, Tg, ...]`)**: block `k` of game `g` owns steps `[lo, hi)` where `lo = 0` for the game's first block else `min(B[g][k], Tg)`, and `hi = Tg` for the game's last block else `min(B[g][k + 1], Tg)`.

## Restoring with Standard Tools

```bash
mkdir out && tar -xf 0000.tar -C out
cd out
for f in *.zst; do
  d="${f%.zst}.dict"
  if [ -f "$d" ]; then zstd -dq --rm -D "$d" "$f"; else zstd -dq --rm "$f"; fi
done
rm -f pack.json pack.frames *.dict
```

## Training Cache

Training copies each pack into a local cache without the members it never reads (stored bytes copied, nothing recompressed): of the `.parquet` tables only `train.TRAIN_PARQUETS` (items, item_labels, vecs) stay, and of the small labels only the training frame's `sm_<frame>.*`. A new upstream table therefore stays out of the cache until training reads it and it is added to `TRAIN_PARQUETS`.

## Training Usage

```bash
# packs on a local disk (read in place)
python -m dotabc.training.train --config configs/w64.json \
  --data MidDuel/pack_raw --labels MidDuel/pack_labels --steps 70000

# packs in a bucket (needs the gcs extra; cached into /dev/shm/dotabc/<key> on a TPU VM)
python -m dotabc.training.train --config configs/w64.json \
  --data gs://BUCKET/MidDuel/pack_raw --labels gs://BUCKET/MidDuel/pack_labels --steps 70000

# packs on a cluster's network file system (copied to the node-local $TMPDIR)
python -m dotabc.training.train --config configs/w64.json \
  --data /shared/MidDuel/pack_raw --labels /shared/MidDuel/pack_labels --cache-dir auto --steps 70000
```
