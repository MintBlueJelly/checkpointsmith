# ADR-0006: Output files, layout and lifecycle

**Status:** Accepted
**Date:** 2026-12-22

## Context

The base repository of both recipes (`sambit9238/Qwen4-35B-A3B-NVFP4` at `04880905…`) holds 156
files: 32 that serving reads or that ship with the model (configs, seven shards and their index,
tokenizer files, remote-code files, `LICENSE`, `.gitattributes`, its `README.md`, its two
quantization recipe files) and 124 evaluation, script and container files (112 MB) that serving
never reads. The base's `README.md` describes the base, not the variant; the variant's model card
(C-8) takes its place.

The grafts and the lm_head merge change 4 of the base's 7 shards (30.2 GB of 45.6 GB); 3 shards
(15.4 GB) and the small files stay as they are. The published variant also rewrites one of the four
without the fused MTP experts and adds a shard for their quantized tensors
([ADR-0009](0009-nvfp4-and-mtp-experts.md)). The base shards have no `__metadata__`, lay their
tensors out by dtype and then name, and write each entry's keys as `dtype`, `shape`,
`data_offsets`, as the `safetensors` library does. A shard rewritten in another layout has a
different hash although every tensor in it is the same, so it cannot be compared by hash with
another implementation's build from the same sources.

A site's job runs `build` in a container with a read-only root and only the output volume writable
(C-6), and that volume usually already holds the sources in a Hugging Face hub cache. Mount paths
may differ from those of the server that reads the output; the cache may be pruned; an upload to
the Hub needs real files. A job may be killed at any point, run again, or run twice at once.

## Options considered

**The file set:**

- **A declared set without the base README:** each recipe lists the files it carries per source,
  the 31 model files without the base's `README.md` and the 124 extras. C-1 compares every file
  the recipe writes.
- **Everything, byte for byte:** the variant ships a README describing another model and 124
  unused files, and the card has to live outside the output directory.
- **Everything, the card replacing README.md:** the unused files stay.

**Unchanged files:**

- **Hardlink, copy when that is not possible:** no extra space on one filesystem; every output file
  is a real file that outlives a pruned cache. Requires that nothing writes into a linked file.
- **Always copy:** simplest and independent of the cache; 15.4 GB more per build.
- **Symbolic links into the cache:** smallest; absolute paths break across containers and hosts,
  links dangle when the cache is pruned, and an upload needs real files.

## Decision

**File set.** A recipe declares every file it carries, per source: the `files` table of each source
marked `carry = true` ([ADR-0005](0005-recipes-and-cli.md)), each file under its own path. The
files of other sources are only read by steps. `build` writes exactly the carried files and the
files its steps produce, and `verify` treats any other file as extra. Both recipes carry the 31
model files of the base (`.gitattributes` included), without its `README.md` and without the
`eval/`, `scripts/` and `docker/` folders.

**Cache.** `--cache DIR` names a Hugging Face hub cache (`models--<org>--<name>/blobs` and
`snapshots/<revision>`) and is read as it is: a file present at the pinned revision is used once its
sha256 matches the recipe, and only missing files are fetched into it. Without `--cache`, the cache
is `<parent of out>/.checkpointsmith-cache`, on the output volume. `<out>` must lie below the output
volume's root, so that its parent is writable; otherwise `build` exits 2. A cached file whose hash
differs is fetched once more when the network is available; a second mismatch refuses the build.

**Files.**

- An unchanged source file is hardlinked from the cache (the blob, after the path checks of
  [ADR-0003](0003-reading-downloads.md)); on any error from the link it is copied instead. No
  symbolic links.
- A shard whose tensor set stays the same (graft, the lm_head merge) is the source shard with only
  the named tensors' bytes replaced: header, offsets and every other byte stay the source's. It is
  written as a new file, never into a linked one.
- A shard whose tensor set changes (the quantize step) is written by the streaming writer
  ([ADR-0009](0009-nvfp4-and-mtp-experts.md)).

**Lifecycle.**

- `build` takes an exclusive lock on `<out>.lock`; a run that finds it held exits 3 at once.
- Every check a step can make from headers, configs and source hashes (names, dtypes, shapes,
  counts, the MTP tensor hashes of [ADR-0007](0007-mtp-source.md)) runs for every step before
  `<out>.partial` is created.
- `build` writes into `<out>.partial` (removed first if a killed run left one), syncs every file and
  the directory, and renames it to `<out>`. A refusal after `<out>.partial` exists (an output hash,
  an error bound) removes it.
- When `<out>` exists, `build` verifies it against the recipe: exit 0 if it passes, exit 1 without
  touching it if not or if the recipe is not locked yet, naming the path; the operator removes
  `<out>` to rebuild or runs `lock`.
- **Companion files:** at the top of a checkpoint directory, `README.md` (the card) and the
  `.cache/huggingface/` folder that `hf download --local-dir` writes are reported by `verify` and
  by the existing-`<out>` check, unhashed, and never count as a mismatch. Any other file the recipe
  does not write is `extra`. A plain download of the published repository therefore verifies.

## Consequences

- The variant's directory has no README until `card` renders one
  ([ADR-0012](0012-model-card.md)); a card rendered into it, or a download with the card, still
  verifies.
- `LICENSE` and the base's quantization recipe files travel with the variant, so its license and
  the base's calibration settings stay with the weights.
- Because changed shards keep their source's layout, a build of `Qwen4-35B-A3B-NVFP4-LangFix`
  equals, in every file it carries, an independent implementation's build from the same sources: a
  byte graft and the reference merge of [ADR-0008](0008-lm-head-merge.md).
- A job that runs again after success costs one verification, not a build; a site's existing hub
  cache is not downloaded again.
- A hardlinked file and the cache's blob are the same inode: a tool that edited a cache file in
  place would change the output too, which `verify` would report.
