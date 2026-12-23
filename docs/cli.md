# CLI reference

`checkpointsmith` reads a recipe, pins its sources from the Hugging Face Hub, builds the checkpoint
it describes, locks the output's hashes into it, checks a checkpoint directory against it, and
renders a model card. Why it works this way: [ADR-0005](adr/0005-recipes-and-cli.md) (recipes,
commands and exit codes), [ADR-0006](adr/0006-output-files-and-layout.md) (the output and the
cache), [ADR-0003](adr/0003-reading-downloads.md) (what it refuses to read),
[ADR-0012](adr/0012-model-card.md) (the card), [ADR-0013](adr/0013-image-and-release.md) (the
image).

It runs on Python 3.12. From a clone, `uv sync` installs it, and `uv run checkpointsmith` runs it;
the [image](#image) runs it with its recipes on board. [workflow.md](workflow.md) shows the commands
in use, from writing a recipe to publishing its checkpoint.

```sh
checkpointsmith pin recipe.toml
checkpointsmith build recipe.toml /volume/variant
checkpointsmith lock recipe.toml /volume/variant
checkpointsmith verify recipe.toml /volume/variant --json
checkpointsmith card recipe.toml --results results --out README.md
```

The recipes of the variants are in [recipes/](../recipes/), pinned and locked:
`recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml` builds the published variant, and
`recipes/qwen4-35b-a3b-nvfp4-langfix.toml` the same checkpoint with the MTP experts left in BF16,
its comparison partner ([REQUIREMENTS.md](REQUIREMENTS.md) C-5).

## Commands

### `pin <recipe>`

Fills the missing file hashes of the recipe's sources from the Hub, at each source's pinned
revision, and rewrites the recipe in place, keeping its comments and layout. A missing hash is
written as `""`.

- The sha256 of a large (LFS) file comes from the Hub's metadata; a small file is downloaded to a
  temporary directory and hashed.
- Every file is checked, also the ones already pinned. A hash already in the recipe is never
  changed: if the Hub's differs, or a file does not exist at the revision, `pin` names it, exits 1
  and leaves the recipe as it was.
- A revision in neither the history of the default branch nor of a tag gets a warning, and the
  exit code stays as it is. On the Hub, a commit that exists only in a pull request, which anyone
  can open, resolves by its hash under the repository's name.

Review the diff of the recipe before committing it.

### `build <recipe> <out> [--cache DIR] [--offline]`

Builds the recipe's checkpoint into the directory `<out>`, which the build creates. In this order:

1. **The output.** `<out>`'s parent must be a writable directory, and `<out>` not the root of a
   volume (exit 2). `build` takes an exclusive lock on `<out>.lock` beside it; when another run
   holds it, `build` exits 3 at once. The lock file stays.
2. **An existing `<out>`** is verified against the recipe as `verify` does, which accepts its two
   companions, and never modified: exit 0 if it passes; exit 1 naming each mismatch if it does not,
   or if the recipe is not locked. Remove `<out>` to rebuild it.
3. **The sources.** `--cache DIR` is a Hugging Face hub cache (`models--<org>--<name>/snapshots/
   <revision>/`), read as it is; without it, the cache is `.checkpointsmith-cache` beside `<out>`.
   Every file of every source is hashed and must match its pin. A file the cache lacks is fetched at
   the pinned revision, one request per file; a cached or fetched file whose hash differs is
   downloaded once more, and refused if it differs again. With `--offline`, nothing is fetched, and
   a missing or differing file refuses the build.
4. **The steps** are checked from headers, configs and hashes: names, dtypes, shapes, counts, the
   adapter's settings, the recorded tensor hashes, the configs, index and shard a quantize step
   rewrites, and, in a locked recipe, the hash of every file no step changes against its pin. A
   mismatch exits 1; nothing is written yet.
5. **The output** is written to `<out>.partial` (a directory a killed run left there is removed
   first): every file a step does not change is hardlinked from the cache, or copied where linking
   fails; a shard a step changes is a copy of its source shard with only those tensors' bytes
   replaced, header included; a shard whose tensor set a quantize step changes, and the step's new
   shard, are written as the `safetensors` library writes them; the JSON files a quantize step
   changes are written in their source's format. No symbolic links. Then a quantize step reports
   its mean errors and checks its recipe's bound. If the recipe holds output hashes, every file must
   match its hash. Every source file must still be the one hashed in step 3: same file, size and
   modification time. Every file and directory is synced, and `<out>.partial` renamed to `<out>`.
   A refusal at this stage (an output hash, a merged or quantized value that is not finite, an
   error bound, a source file changed in the cache during the build) removes `<out>.partial`.

`build` reports each step, each written file with its sha256 (for a shard, how many of its replaced
tensors changed or which steps set its tensors), each NVFP4 tensor's relative error, each quantize
step's means, and, last, its peak resident memory (`ru_maxrss`). A shard is read and written in
pieces of at most 8 MiB, the lm_head merge in row chunks of about that size, and a quantize step one
expert's projection at a time, so memory follows the largest piece a step rewrites, not the model's
size; an NVFP4 step also keeps its block scale codes (1/16 of a byte per weight) until it writes the
weights.

A hardlinked output file is the cache's blob: a tool that edits a cache file in place changes the
output too, which `verify` then reports.

### `lock <recipe> <out> [--replace]`

Writes the sha256 of every file in `<out>`, a build of the recipe, into the recipe's `[outputs]`
table, keeping its comments and layout. It refuses (exit 1, the recipe unchanged) when `<out>` lacks
an output file or holds another file (a companion of [`verify`](#verify-recipe-dir---json) included)
or a symbolic link, when a file no step changes differs from its source's pin, or when `[outputs]`
already holds a different hash for a file, unless given `--replace`. Run on an unchanged build, it
changes nothing. A quantize step changes `config.json`, `hf_quant_config.json`, the index and its
`fused_shard`, the shard that held its fused tensors; `lock` takes these from the recipe, since the
output's index no longer names the fused tensors.

Review the diff of the recipe before committing it: the hashes become the reference that `build`
and `verify` hold every later build to.

### `verify <recipe> <dir> [--json]`

Checks the checkpoint in `<dir>` against a locked recipe and names each mismatch; every check runs,
none stops at the first finding. Files are hashed through symbolic links, so a Hugging Face snapshot
directory verifies like a plain copy. A symbolic link to a directory is not followed: it is `extra`,
or `unreadable` where the recipe expects a file.

| Kind | Mismatch |
| --- | --- |
| `unlocked` | An output file without a sha256 in `[outputs]`; nothing else is checked then |
| `missing` | An output file the directory does not hold |
| `extra` | A file or symbolic link in the directory that is neither an output of the recipe nor a companion (below) |
| `unreadable` | A dangling symbolic link, a link loop, or not a regular file |
| `sha256` | A file whose sha256 differs from the recipe's |
| `index` | In a `*.safetensors.index.json`: a tensor mapped to a shard that does not hold it, a shard tensor missing from the index or mapped to another shard, a shard that is not an output, a path outside the path rule, a malformed shard header, or `metadata.total_size` (where present) differing from the bytes the shards hold |
| `quantization` | A `quantized_layers` entry that a quantize step adds, missing or different in `config.json` (`quantization_config`) or `hf_quant_config.json` (`quantization`) |

Two **companions** at the top of `<dir>` are not the recipe's and no mismatch: `README.md`, the model
card, and the folder `.cache/huggingface/`, which `hf download --local-dir` writes. `verify` reports
each one found and hashes neither, so a plain download of a published variant passes. A `README.md`
that the recipe itself writes is checked like any other output; one that is a dangling link or a link
to a directory is `extra`.

With `--json`, the result also goes to stdout; `companions` lists those found:

```json
{
  "recipe": "example",
  "ok": false,
  "files_matched": 30,
  "companions": ["README.md"],
  "mismatches": [{"kind": "missing", "path": "tokenizer.json", "detail": "not in the directory"}]
}
```

### `card <recipe> --results DIR … --out README.md`

Renders the model card of a locked recipe as [ADR-0012](adr/0012-model-card.md) states and writes it
to `--out`. It is made from:

- **The recipe:** names, sources, steps, and every source and output file's sha256.
- **The results** of the [evaluation suites](../scripts/suite.py). Each `DIR` is a suite's output
  directory or a directory that holds some, at any depth. The card compares the recipe's checkpoint
  with each checkpoint it is built from in the lm-evaluation-harness, BFCL and Language Confusion
  Benchmark suites, one result each. A recipe with a quantize step is also compared in the MTP
  benchmark with the recipe beside it that has the same sources and steps but that one: per level two
  greedy passes of its checkpoint and one of the other, and per sampled level one of each. A missing, a
  second or an unrelated result refuses the card, and so do results that differ in tool, server
  version or settings, also between two levels of the MTP benchmark, that come from another vLLM version
  than the serving example's, or of which two name different bytes of one model. The card says which
  bytes were measured.
- **The [serving example](#the-serving-example)** beside the recipe.
- **The summary,** `summary/<recipe name>.md` in the recipe's folder: the Markdown that opens the card,
  below its title. It may start with `base_model` and `base_model_relation` (both or neither),
  `pipeline_tag`, `language` and `tags` between two lines `---`, which go into the card's metadata.
  Without a base model there, the metadata lists the recipe's sources as a `merge`. Without a summary,
  the card opens with the names of the recipe's sources only.

From each tool's files and each record the card takes only the fields ADR-0012 lists, so no URL, path,
served model name, prompt or generated text reaches it. Its intervals are resampled 10,000 times, which
takes minutes for full results. The recipe appears as `recipes/<its file name>`.

**The version.** The card names the checkpointsmith it was rendered with: the package's version, or in
a clone, where that is `0.0.0`, the release tag on the commit, else `git describe --tags`. A clone with
uncommitted changes refuses the card, and so does a recipe, serving example or summary that is no
file of the clone.

**A draft** says so, with the reasons, in its first line. The card is one when:

- the clone is not on a release tag (`vX.Y.Z`), or the card was rendered outside a clone, by an
  installed package;
- a result was not measured from the card's own release or an earlier release in its history, which the
  clone must hold with its tag;
- a commit that a result names is not in that history;
- a result has an item limit;
- the recipe's checkpoint was measured by commit instead of Hub revision.

#### The serving example

`serving/<recipe file name>` in the recipe's folder, a TOML file with these keys, the last one optional:

| Key | Holds |
| --- | --- |
| `image` | The image that was tested, in a public registry (`docker.io`, `ghcr.io`, `nvcr.io` or `quay.io`), with tag and digest |
| `vllm` | The version its server reports, a release (`0.32.0`) or a development build (`0.1.dev26393+gf247de72b`) |
| `gpu` | The GPU, its memory and how much of it the server has: letters, digits, spaces, commas and hyphens |
| `args` | Every argument after `vllm serve <model>` but the port and the served name, each as `--flag` or `--flag=value` |
| `evaluation_args` | Arguments that replace those of `args` with the same flag in every evaluation run, for every checkpoint, where one does not fit with the example's values |

A flag must be in `checkpointsmith.serving.FLAGS`, and a value a word (letters, digits, `-`, `_`), a
number or a JSON object of these. The card shows the values as they are, with placeholders for the
model and the port.

### `--version`

Prints `checkpointsmith <version>`. An image takes it from the first heading of its commit's
`CHANGELOG.md`: in a release's image that is the release's version (the tag `vX.Y.Z` without its
`v`), in any other image the latest release before its commit, and `0.0.0` before the first
release. From a clone it is `0.0.0`.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | A check failed: a malformed recipe, a hash or file that differs, a count, name, dtype or shape a step asserts, a refused adapter, a verify mismatch, an unlocked recipe given to `verify`, an existing `<out>` that does not verify, a repository, revision or file the Hub does not have, and for `card` a malformed serving example, results that do not belong on one card, an unlocked recipe or a clone with uncommitted changes |
| 2 | Usage error: an unknown command or argument, a recipe, serving example or directory that does not exist, a results directory without a result, an output whose parent is not a writable directory or that is the root of a volume |
| 3 | Environment error: the network or the Hub failed, a file or directory could not be read or written, another run holds the output's lock; a retry may fix it |

Progress, warnings, companions and mismatches are lines on stderr; a non-printable character in a mismatch line is
escaped as in Python (`\n`, `\x1b`).

## Recipe format

A recipe is one TOML file ([ADR-0005](adr/0005-recipes-and-cli.md)). Unknown keys are refused, and a
refusal names its field, such as `sources.base.revision` or `steps[2].count` (steps count from 1).

```toml
format = 1
name = "example-variant"

[sources.base]
repo = "example/base"
revision = "0123456789abcdef0123456789abcdef01234567"  # a full commit
carry = true                                            # its files go into the output

[sources.base.files]
"config.json" = ""  # pin writes the sha256
"model.safetensors" = ""

[sources.donor]
repo = "example/donor"
revision = "89abcdef0123456789abcdef0123456789abcdef"

[sources.donor.files]
"model.safetensors" = ""

[[steps]]
op = "graft"
into = "base"
donor = "donor"
pattern = 'model\.layers\.\d+\.mlp\.experts\..*'
count = 1024

[outputs]  # written by a lock after the first build
```

| Key | Holds |
| --- | --- |
| `format` | `1` |
| `name` | The variant's name |
| `[sources.<id>]` | `repo` (`org/name` on the Hub), `revision` (40 lowercase hexadecimal characters), `carry` (default `false`) and `files`, which maps each path the recipe uses to its sha256 |
| `[[steps]]` | Ordered; each has an `op` and its parameters |
| `[outputs]` | Each output file's path and its sha256 |

The output files are the files of every source with `carry = true`, under their own paths, and the
shards that quantize steps add; no output file may lie under another's path. A file of a source
without `carry`, such as a donor's shard or an adapter, is read by a step and not carried. A source's tensors are found through its
`*.safetensors.index.json`, or, without one, in the headers of its `.safetensors` files. A source
may be a partial download: its index may name shards the recipe does not declare, as long as no
step uses a tensor in them.

**Operations.** `checkpointsmith.recipe.OPERATIONS` holds them and their parameters; every one is
required unless marked optional.

| `op` | Parameters |
| --- | --- |
| `graft` | `into` (a carried source), `donor` (another source), `pattern` (a regular expression that must match a whole tensor name), `count`; optional together: `sha256` (a table of tensor names and their sha256) and `origin` (`repo`, `revision`) |
| `merge_lora` | `into`, `adapter` (a source), `config` (its `.json` file), `weights` (its `.safetensors` file), `tensor`, `dtype`, `shape`, `rank`, `alpha` |
| `quantize_nvfp4` | `into`, `gate_up`, `gate_up_shape`, `down`, `down_shape`, `fused_shard` (the `.safetensors` file of `into` that holds `gate_up` and `down`), `layer`, `shard` (the new `.safetensors` file), `count`, `scales` (`max` or `searched`); optional together, with `searched` only: `max_mean_error`, `min_margin` |

**`graft`** replaces the bytes of every tensor of `into` whose name `pattern` matches with the same
tensor's bytes in `donor`. Both sides must hold the same names, `count` of them, each with the same
dtype, shape and byte length. With `sha256`, it names exactly the grafted tensors, and each
donor tensor's bytes must have its sha256; `origin` records the repository and revision those
hashes come from, and a refusal names it.

**`merge_lora`** merges an lm_head-only LoRA into `tensor` (BF16, `shape` [rows, columns], neither
0): per element, a float32 sum over the rank of `B[row, k] * A[k, column]` in index order, then
`W + s * sum` in float32, where `s` is `alpha / rank` in float64 rounded to float32, then rounding to
BF16 with ties to even
([ADR-0008](adr/0008-lm-head-merge.md)). The adapter's `config` must have `peft_type` `LORA` (or
none), `target_modules` `["lm_head"]`, `r` equal to `rank` and `lora_alpha` equal to `alpha`; it
must not set `use_rslora`, `use_dora`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`,
`modules_to_save` or a `bias` other than `"none"`. `weights` must hold exactly one BF16 tensor
ending in `lora_A.weight` [rank, columns] and one ending in `lora_B.weight` [rows, rank]. A merged
value that is not finite refuses the build.

**`quantize_nvfp4`** quantizes a layer's fused BF16 experts to NVFP4 weight-only
([ADR-0009](adr/0009-nvfp4-and-mtp-experts.md)). `gate_up` [experts, rows, columns], gate in the
first half of the rows, and `down` [experts, rows, columns] are tensors of `into` with exactly these shapes; both are split per expert into `gate_proj`,
`up_proj` and `down_proj`, each quantized, and the tensors `<layer>.<expert>.<projection>.<name>`
go into `shard`, which lies beside the index. `count` is the number of those tensors: experts × 3
× 3. Both fused tensors must lie in `fused_shard`, which is written again without them; its
`__metadata__`, where it has one, is kept as the library writes it, and a
`__metadata__` of more than one key, whose order the library varies from run to run, is refused
before anything is written. The new shard has no `__metadata__`. `config.json`
(`quantization_config.quantized_layers`) and `hf_quant_config.json`
(`quantization.quantized_layers`) get the layer's entry at the end; the index's `weight_map` drops
the two fused tensors and gets the new ones at the end, in name order, and its
`metadata.total_size`, where present, follows. These three files keep their source's indentation,
key order and final newline; a source that Python's `json` would not write back byte for byte is
refused, as is a layer the configs already list. A value that is NaN or infinite refuses the build.

- **The tensors** are `weight` (U8 [rows, columns/2], the even element in the low nibble),
  `weight_scale` (F8_E4M3 [rows, columns/16]) and `weight_scale_2` (F32, a scalar), columns in
  multiples of 16. `weight_scale_2` is amax / (6 × 448), gate and up of an expert sharing the one
  from the larger of their maxima; an all-zero projection group is refused. Each block of 16
  values takes the E4M3 scale nearest to amax_block / 6 × m / `weight_scale_2`, and each value the
  nearest E2M1 code, a tie taking the even code. `max` uses m = 1; `searched` tries
  m = 0.800, 0.805 … 1.750 in that order and keeps, per block, the first with the smallest sum of
  squared errors. All of it is float32.
- **The error report**: per tensor, the relative error ‖W_q − W‖ / ‖W‖ against the BF16 weights,
  searched and with max scaling, in float64 with the squared errors added row by row, then over
  the columns, in index order; then the unweighted means over the tensors, summed by expert, then
  gate, up, down. With `max_mean_error` and `min_margin`, the build refuses when the searched mean
  exceeds `max_mean_error` or is less than `min_margin` below the max-scaling mean.

`verify` checks the `quantized_layers` entry that each quantize step adds for its `layer`:
`{"quant_algo": "W4A16_NVFP4", "group_size": 16}`
([ADR-0009](adr/0009-nvfp4-and-mtp-experts.md)).

## What it refuses

- **Paths** that a recipe, an index or a header names must be relative and normalised: `/`
  separators only, no `..`, `.` or empty component, no backslash, no control character.
- **Step inputs** other than `.safetensors` and `.json` files, a pickle (`.bin`, `.pt`) among
  them. checkpointsmith parses only safetensors, JSON and TOML; it never loads a pickle and never
  runs remote code.
- **Safetensors headers** longer than 100 MiB or the file, not a JSON object of tensor entries, with
  a tensor name twice, a name or metadata string that is not valid UTF-8, a dtype outside
  `checkpointsmith.shards.DTYPE_SIZES`, a shape or offset that is not a non-negative integer below
  2^63, a shape that describes more bytes than that, a byte length that does not match the shape,
  or data that overlaps, leaves gaps or does not end at the end of the file.
- **JSON** with a duplicate key or `NaN` and `Infinity`.
- **Cache files** whose path, with symbolic links resolved, leaves the cache's root; output files
  whose path leaves `<out>.partial`.

## Environment variables

checkpointsmith reads none of its own. `pin` and `build` reach the Hub through `huggingface_hub`,
which reads its own variables, among them `HF_TOKEN` (a gated or private repository),
`HF_ENDPOINT` and `HF_HUB_OFFLINE`. Files come over plain HTTP: the library's other way, `hf-xet`,
holds gigabytes of a large file in memory. `HF_HUB_DISABLE_XET=0` turns it back on. At start, these
two commands create the directories `HOME` and `TMPDIR` name if they are missing, readable only by
its user; if they cannot, they exit 3.

## Image

The image (`checkpointsmith.dockerfile`) has the CLI as its entry point and runs as user and group
1000, on linux/amd64. It runs on a read-only root filesystem with one writable volume, the output
volume, mounted at `/work`; it needs no writable `/tmp`. Releases are in the forge's private
container registry as `checkpointsmith:X.Y.Z`, each tagged only after its smoke test passed
([CONTRIBUTING.md § Commits](../CONTRIBUTING.md#commits)); a deployment pulls them with a machine
account's pull secret. The tags `X.Y.Z-candidate` and `0.0.0-ci.pr<number>` name builds under test.
`X.Y.Z` names the candidate's bytes, whose label `org.opencontainers.image.version` already reads `X.Y.Z`;
the label `org.opencontainers.image.source` names the repository on the forge.

| Path | Holds |
| --- | --- |
| `/work` | The output volume and the working directory, writable for user or group 1000. `HOME` is `/work/.home` and `TMPDIR` is `/work/.tmp`; a build's download cache defaults to `.checkpointsmith-cache` beside its output, so it lands on the volume too |
| `/usr/share/checkpointsmith/recipes/` | The recipes of [recipes/](../recipes/), byte for byte, without the serving examples |
| `/usr/share/checkpointsmith/test/` | The test recipe `recipe.toml` and the hub cache `hub/` it builds from offline ([tests/fixtures/](../tests/fixtures/)) |

A deployment names a recipe by its path in the image:

```sh
checkpointsmith build /usr/share/checkpointsmith/recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml /work/variant
checkpointsmith verify /usr/share/checkpointsmith/recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml /work/variant --json
```

The test recipe checks an image under this contract in seconds, without network; it exits 0 only
when every output file matches the recipe's hashes:

```sh
podman run --rm --read-only --read-only-tmpfs=false --user 1000:1000 --network none -v checkpointsmith-work:/work IMAGE build /usr/share/checkpointsmith/test/recipe.toml /work/test --cache /usr/share/checkpointsmith/test/hub --offline
```
