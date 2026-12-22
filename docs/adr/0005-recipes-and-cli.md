# ADR-0005: Recipe format, pins, lock and the command-line interface

**Status:** Accepted
**Date:** 2026-12-22

## Context

C-2 makes a recipe a data file that names every source by repository, full commit revision and
sha256 per file, lists the ordered steps with their parameters, and holds the expected sha256 of
every output file, which a lock step writes after a first build for review. People write and review
recipes; the tool writes the hashes. A download by include patterns can silently fetch too little,
such as only an index when the download tool reads a pattern as a file name; a recipe therefore
names exact files.

The CLI is what a site's build job calls (C-6), what an operator types, and what a model user runs
to rebuild or check a variant (C-4). It covers pinning and locking (C-2), building, verifying (C-4)
and rendering a card (C-8). A job retries on failure, so a failure that retrying can fix (the
network) must be told apart from one it cannot (wrong bytes).

## Options considered

**The recipe format:**

- **TOML, edited in place by the lock step:** comments, no implicit typing, and Python's standard
  library reads it. The lock step rewrites the outputs table with `tomlkit`, which keeps comments
  and layout. Nested step parameters are wordier than in YAML.
- **YAML, as mergekit uses:** familiar and compact. YAML 1.1's implicit typing turns some unquoted
  values into numbers (a hex string of digits and one `e` reads as a float), and keeping comments
  through the lock step needs a round-trip library.
- **JSON:** standard library only, exact round trip. No comments; harder to review by hand.
- **A recipe plus a separate lock file:** keeps machine-written hashes out of the human-written
  file, but splits what C-2 defines as one file.

**The commands:**

- **One command per job, with explicit `pin` and `lock`:** every hash is reviewed before it counts,
  as C-2 asks.
- **`build` pins and locks by itself:** fewer commands, but hashes nobody reviewed become the
  reference, which C-2's "for review" rules out.
- **One command per operation (`graft`, `quantize`, `merge`), recipe optional:** scriptable like
  mergekit, but a second path around the pins, and more interface to hold stable after the stable
  gate.

## Decision

**Recipe.** A recipe is one TOML file:

- `format = 1` and a `name`, the variant's name; unknown keys are refused. The name enters no
  output file; the model card and `verify --json` report it.
- `[sources.<id>]`: `repo`, `revision` (40 hexadecimal characters), `carry`, and a `files` table
  mapping each path the recipe uses to its sha256.
- `carry` (default `false`): every file in a carried source's `files` table goes into the output
  under its own path ([ADR-0006](0006-output-files-and-layout.md)). A source without it, such as a
  donor or an adapter, is only read by steps. A flag on the source keeps a source's files in one
  table; carrying every source would put a donor's shards into the output.
- A recipe is self-contained: one that builds on another repeats the other's sources and steps and
  adds its own, so a build never reads another recipe's output. The published variant's recipe
  repeats those of `Qwen4-35B-A3B-NVFP4-LangFix` and adds the quantize step.
- `[[steps]]`: ordered; each has an `op` and its parameters, including the names, dtypes, shapes
  and counts it asserts.
- `[outputs]`: each output path and its sha256.

Hashes enter a recipe through two commands, never through `build`:

- **`pin`** fills the `files` tables from the Hub at the pinned revision: large files from the
  Hub's sha256 metadata, small files by downloading and hashing them. It never changes a hash that
  is already there; a differing one is reported. It warns, without changing its exit code, when
  the revision is not in the history of the repository's default branch or a tag: on the Hub, a
  commit that exists only in a pull request, which anyone can open, resolves by its hash under the
  repository's name.
- **`lock`** writes `[outputs]` with tomlkit, after checking that every file the output carries
  unchanged from a source matches that source's pin. It refuses to replace hashes already in
  `[outputs]` unless given `--replace`.

The diff of either is reviewed before it is committed. `build` fetches exactly the listed files at
the pinned revision, one request per file, or reads them from a supplied cache, and hashes every
file before any step runs. It has no include patterns.

**Commands.** `checkpointsmith` has these:

| Command | Does |
| --- | --- |
| `pin <recipe>` | Fills the sources' file hashes from the Hub |
| `build <recipe> <out> [--cache DIR] [--offline]` | Fetches and checks the sources, runs the steps, writes `<out>` ([ADR-0006](0006-output-files-and-layout.md)) |
| `lock <recipe> <out> [--replace]` | Writes the outputs' hashes into the recipe |
| `verify <recipe> <dir> [--json]` | Checks a checkpoint against the recipe (C-4) |
| `card <recipe> …` | Renders the model card as [ADR-0012](0012-model-card.md) states |

**Exit codes:** 0 success; 1 a check failed or a build refused (a hash, a name, a count, an error
bound, a verify mismatch, an unlocked recipe given to `verify`); 2 a usage error; 3 an environment
error (network, disk, permissions, another run holding the lock), which a retry may fix.

**Output:** progress and findings as lines on stderr; `verify` writes a JSON document to stdout
with `--json`. `--version` prints the version.

## Consequences

- A recipe change shows in review as a TOML diff, hashes included.
- `tomlkit` is a runtime dependency ([ADR-0002](0002-dependencies-and-layout.md)).
- A build job retries exit 3 and stops on exit 1.
- The recipe format, the commands, their arguments, the exit codes and the JSON output are held
  stable from the stable gate ([ADR-0001](0001-build-checkpointsmith.md#decision)); `format` lets a
  later reader tell recipe versions apart.
