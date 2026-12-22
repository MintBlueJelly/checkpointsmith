# Working in this repository

checkpointsmith builds LLM checkpoint variants from parts of published checkpoints: pinned recipes,
reproducible builds, verification and a model card ([docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)).
**This repository holds the tool and its recipes.** Deployments that run it, and their
measurements of serving, load and capacity, stay outside it.

Developer documentation: [CONTRIBUTING.md](CONTRIBUTING.md) (setup, checks,
[code style](CONTRIBUTING.md#code-style) and [documentation](CONTRIBUTING.md#documentation)). Why
it is built the way it is: [docs/adr/](docs/adr/README.md).

## Invariants

These cause real harm if violated.

- **Builds are byte-reproducible** ([C-1](docs/REQUIREMENTS.md#core)). A step that writes output
  uses no clock, no random state, no unordered iteration and no arithmetic whose result depends on
  the host (CPU features, thread count, library build): element-wise NumPy arithmetic, sums in
  index order, no BLAS ([ADR-0004](docs/adr/0004-host-independent-arithmetic.md)). The same recipe
  gives the same bytes everywhere.
- **Downloaded files are parsed only as safetensors, JSON or TOML**
  ([ADR-0003](docs/adr/0003-reading-downloads.md)). Every other file is copied byte for byte; a
  pickle is never loaded and remote code never runs. The evaluation suites also read zip and CSV
  files, and hand their tools other formats in isolated environments, each file checked against a
  sha256 in the repository first ([ADR-0011](docs/adr/0011-standard-evaluation.md)). Every path
  that a recipe, an index or a header names is relative and stays under its source, cache or output
  root.
- **Sources are pinned and checked before anything is written**
  ([C-2](docs/REQUIREMENTS.md#core)). Every source is read at a full commit revision and matched
  against its sha256. The build refuses before the output exists when a hash differs, or when a
  tensor's name, dtype, shape or count differs from what a step asserts.
- **Memory is bounded by the largest tensor a step rewrites** ([C-3](docs/REQUIREMENTS.md#core)),
  never by the model's size: read and write tensor by tensor.
- **Nothing about a deployment enters the repository** ([C-9](docs/REQUIREMENTS.md#core)): no
  hosts, cluster names, paths, tuned values or usage figures, in code, fixtures, documents, commit
  messages or gate comments. The one place for tuned values is the tested serving example in
  `recipes/serving/`; nothing says where they were measured.
- **What reaches the public mirror was screened as it is pushed**
  ([ADR-0014](docs/adr/0014-contributions-and-mirror.md)): one commit by its hash, descending from the
  one public root, its whole history checked with the private list, never forced, a release tag only
  after its image passed the smoke test. The private list and the deploy key are never printed.

## Layout

| Path | Holds |
| --- | --- |
| `docs/REQUIREMENTS.md` | Core and refined requirements, each with its verification |
| `docs/adr/` | Decision records |
| `docs/cli.md` | The CLI, the recipe format, the serving example and the image |
| `docs/workflow.md` | From a recipe to a published checkpoint, and how to use one |
| `checkpointsmith.dockerfile` | The image ([ADR-0013](docs/adr/0013-image-and-release.md)); `requirements.txt` its hash-locked dependencies, exported from `uv.lock` by `scripts/export_requirements.sh` |
| `.gitea/workflows/ci.yml` | The forge's CI: the checks, the image check, the release and the mirror jobs; `.gitea/actions/stage-image/` builds and stages the image, `releasaurus.toml` keeps the release pull request, `renovate.json` the updates |
| `.github/workflows/ci.yml` | The public mirror's CI: lint, tests and the generic screen |
| `recipes/` | The variants' recipes, pinned and locked; `serving/` the tested serving example and `summary/` the card's opening text of the published one |
| `scripts/fetch_fixtures.py` | Fetches the golden-test fixtures and checks them (`--check`); `--mtp` hashes the MTP tensors again from Qwen's repository |
| `scripts/lm_eval_suite.py`, `bfcl_suite.py`, `lcb_suite.py`, `mtp_bench.py` | The evaluation suites, one per tool ([ADR-0011](docs/adr/0011-standard-evaluation.md)); `suite.py` holds what they share, its docstring the command line; `lm_eval_datasets.toml` pins lm-evaluation-harness's datasets; `isolated/` runs in the tools' own environments |
| `scripts/mirror.sh` | What the mirror jobs check and push ([ADR-0014](docs/adr/0014-contributions-and-mirror.md)) |
| `scripts/publication_screen.py` | The publication screen CI runs |
| `scripts/finish_renovate_pr.sh` | Finishes a Renovate pull request: lock, export, check, commit, push |
| `src/checkpointsmith/` | The package: `cli` (commands, exit codes), `recipe` (loader), `shards` (safetensors reader), `layout` (where a checkpoint's tensors are), `paths` (path rule), `strictjson`, `hub`, `cache` (sources from a hub cache), `build` (output lifecycle), `graft`, `lora` (lm_head merge), `quantizers` (NVFP4), `experts` (the quantize step), `writer` (shards in the library's layout), `documents` (JSON in its source's format), `lock`, `pin`, `verify`, `card` (the model card), `serving` (the serving example), `measurements` (the results a card compares, and their tables), `results` (reads what a suite left), `stats` (pairs results per item, bootstrap intervals) |
| `tests/` | pytest; `support.py` builds synthetic checkpoints, hub caches and recipes; `stub_endpoint.py` and `stub_vllm.py` stand in for a vLLM server and its bench client |
| `tests/fixtures/` | Golden-test fixtures, the hub cache the test recipe `recipe.toml` builds from offline, and in `results/` one hand-written result per evaluation suite |

## Phases and sessions

Work with requirements or records to settle runs in phases
([docs/how-this-was-built.md § Method](docs/how-this-was-built.md#method)). A phase has one branch
`phase/<n>-<slug>`, one pull request and one gate issue: label `gate`, from
`.gitea/ISSUE_TEMPLATE/gate.md`. The gate's body is the scope. A fix, a dependency bump or a
document change that raises no design question is an ordinary pull request.

- **A session may, without asking:** commit to its phase branch, push it, open or update its pull
  request, and comment on and tick its gate. Everything else needs the author's go every time:
  merges and releases, pushes to `main`, force-pushes, other repositories and issues, deployment
  changes, cluster writes, uploads to Hugging Face, the settings of any service.
- **The conductor** is the session the author starts with `/standards:build`. With that command the
  author agrees that it merges the pull requests of the implementation phases it runs, once the
  merge conditions hold, and closes their gates. This covers no other pull request: not a release,
  a design or a rollout. Orchestrators and steps never merge.
- **The core requirements** in [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md#core) change only after
  the author has approved the change. A step that finds one unclear or impossible asks.
- **A step ends** with one gate comment that starts with its header: `Requirements (<model>)`,
  `Design (<model>)`, `Revision (<model>)`, `Implement (<model>)`, `Self-review (<model>)`,
  `Independent review (<model>)`, `Fix round (<model>)`, `Decision round (<model>)`,
  `Orchestrator (<model>)`, `Conductor (<model>)` or `Rollout (<model>)`. The comment says what was
  done, the verification results (each number marked measured or estimated), deviations, open
  points, the head commit and the next step. The step ticks its box when it is done; a blocked
  step leaves it open. Screen every comment for publication hygiene before posting it
  (`scripts/publication_screen.py --stdin`).
- **A subagent's last message** starts `STATUS: done` or `STATUS: blocked` and lists what it was
  asked for and did not do. Whoever started it checks that list against the requirements, and
  closes the gap or asks the author.
- **Stop and comment on the gate** when a step is blocked, when a step's comment or tick is still
  missing after one retry of the check, when a record does not work (propose the change; never
  work around a record in code), or when the step needs anything outside its branch, its pull
  request and its gate. A subagent can't ask the author: its questions go to the
  conductor, which asks.
- **One line per command** the author copies. Anything longer is a script that takes arguments,
  refuses on unexpected state and prints what it did.
- **The next command is always printed.** Every end the author sees prints the command that comes
  next as its last line, written out in full.

## Before finishing

- `uv run ruff check . && uv run ruff format --check . && uv run pytest && uv run python scripts/publication_screen.py`
  passes.
- Docs: a change listed in the [triggers](CONTRIBUTING.md#documentation) updates the named
  documents in the same change, and every document statement you touch is re-verified against the
  code. Documents describe what the code on `main` does; planned work goes in an issue.
- The diff and the commit message hold no environment details
  ([publication hygiene](CONTRIBUTING.md#code-style)).

## Rules no tool checks

[Code style](CONTRIBUTING.md#code-style) lists them. Follow them in every change; Ruff does not
check them.
