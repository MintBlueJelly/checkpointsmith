# Contributing

## Before you start

Open an issue for anything larger than a fix, so the approach is agreed before the work. Read
[AGENTS.md](AGENTS.md) for the invariants and [docs/adr/](docs/adr/README.md) for why
checkpointsmith works the way it does.

The repository is developed on the author's own forge. `github.com/MintBlueJelly/checkpointsmith` is its
public mirror, and the place for issues and pull requests from outside
([From outside](#from-outside)).

[Code style](#code-style) and [Documentation](#documentation) below are the rules for changes, and
[docs/how-this-was-built.md § Method](docs/how-this-was-built.md#method) is how phases run. They
follow the author's documentation and workflow standards, version 1.9.0.

## Set up

[uv](https://docs.astral.sh/uv/) installs Python 3.12, the development environment and the
`checkpointsmith` command (`uv run checkpointsmith`).

```sh
uv sync
```

## Check

```sh
uv run ruff check . && uv run ruff format --check . && uv run pytest && uv run python scripts/publication_screen.py
```

CI (`.gitea/workflows/ci.yml`) runs the same on every push to `main` and every pull request to it,
and prints the CPU vendor and family it ran on: the tests build the test recipe
(`tests/fixtures/recipe.toml`) and refuse any byte that differs from its locked hashes, so a run on
another CPU is C-1's cross-host comparison. Among the tests, `scripts/fetch_fixtures.py --check`
verifies the committed fixtures without network. CI also fails when `requirements.txt` differs from
what `scripts/export_requirements.sh` exports from `uv.lock`, and when `uv.lock` no longer matches
`pyproject.toml`.

The publication screen (`scripts/publication_screen.py`, its docstring is the reference) checks
every file version in the history, the paths, every commit and tag object with its messages and
identities, and locally also uncommitted work. Of a binary file it screens only the paths: read such a
file's content in review. It skips the scheme and host of the forge's
`Reviewed-on: <pull request URL>` trailer in the last paragraph of a commit message, and only when
they are the forge's own: `GITHUB_SERVER_URL` in CI, otherwise the `origin` remote. The rest of that
line is screened. Before a push to the mirror it screens one commit's history without that exemption
(`--commit`), so a pull request is merged without the trailer. It reads its private patterns from
`PUBLICATION_SCREEN_PATTERNS`, one case-insensitive regular expression per line; CI takes them
from the repository secret of that name and fails without it. Only the mirror's own CI, which has no
such secret, runs `--generic-only`, a mode refused in any other CI. Run locally without the list, the screen
checks only the generic patterns. A line that must hold something a generic pattern flags (a
container user's home directory) carries the marker `publication-screen: allow`. Screen a gate
comment before posting it with `--stdin`.

**The evaluation suites.** `scripts/lm_eval_suite.py`, `scripts/bfcl_suite.py`,
`scripts/lcb_suite.py` and `scripts/mtp_bench.py` measure a checkpoint that a vLLM server serves;
each one's docstring is its reference, and `scripts/suite.py`'s holds the command line they share.
CI tests them with stand-ins for the server and the tools. After a change to one, also run the first
three with their real tools against the stand-in for the server, which needs no GPU but several
gigabytes of downloads, a C++ compiler and a Hub login with access to GPQA:

```sh
CHECKPOINTSMITH_REAL_TOOLS=1 uv run pytest tests/test_real_tools.py
```

Their fixtures in `tests/fixtures/results/` are written by hand and hold ids and scores only: never
copy a line of a real result into them.

**The image.** `requirements.txt` holds the image's runtime dependencies with their hashes. After a
change to `uv.lock`, run `scripts/export_requirements.sh` and commit both. For a Renovate pull
request, `scripts/finish_renovate_pr.sh [BRANCH]` does it all: it checks the branch out, locks and
exports with the uv CI uses, runs the checks above, then commits and pushes. On every pull
request, CI builds the image (`checkpointsmith.dockerfile`) with the action in
`.gitea/actions/stage-image/`, as a release does, stages it in the forge's registry as
`checkpointsmith:0.0.0-ci.pr<number>`, and runs it on the smoke runner. There the test recipe is
built in the image as a service, as a cluster runs a workload: a read-only root without a `/tmp`
mount, user 1000, no capabilities. The runner refuses volumes and container options, so the
output volume is the pod's `/dev/shm`, which the service shares with the job, and the service points
`HOME` and `TMPDIR` there in place of `/work`. The job then checks, inside the same image, that it
runs as 1000:1000, that `--version` prints the changelog's version, that its recipes and test recipe
are those of the commit byte for byte, that it carries no serving example, and that the build's
output verifies. A second service, the probe, keeps the image's own `TMPDIR` under `/work` and stops
there with exit 3; the job checks that it wrote nothing beyond its `HOME`, which shows that the root
was read-only. To check an image locally, build it and run the test recipe as
[docs/cli.md § Image](docs/cli.md#image) shows:

```sh
podman build --platform linux/amd64 -f checkpointsmith.dockerfile -t checkpointsmith:dev .
```

## Pull requests

### From outside

Open the pull request on `github.com/MintBlueJelly/checkpointsmith`. Its CI
(`.github/workflows/ci.yml`) runs lint, the tests and the publication screen's generic patterns.
Nothing is merged there: `main` on GitHub follows the forge. The maintainer reviews the whole diff,
workflows and scripts included, pushes it as a branch of the forge's repository, where the full CI and
the private screen run, and merges it there. The change then reaches GitHub with `main`.

### Every pull request

- Fill in the [pull request template](.github/pull_request_template.md).
- Update the documents in the same pull request ([Documentation](#documentation)).
- Call out user-facing changes: a command, argument or output of the CLI, the recipe format, the
  image's entry point, user or volumes.

Before asking for review, check:

- **Facts changed?** Their home is updated, and mentions elsewhere still only link to it.
- **Every touched statement** is re-verified against the code.
- **User-facing changes** are called out.
- **Relative links** resolve.
- **The publication screen** passes ([publication hygiene](#code-style)).

## Commits

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org): pull requests
are squash-merged, so their titles are the commits on `main` that releases are made from. Versions
follow [SemVer](https://semver.org) through [Releasaurus](https://releasaurus.rgon.io)
(`releasaurus.toml`).

- **On `main`**, after the checks pass, Releasaurus keeps a release pull request open with the next
  version and its notes on top of `CHANGELOG.md`. `pyproject.toml`'s version stays `0.0.0`; the tag
  is the version, and the image reads it from the changelog's first heading.
- **Merging the release pull request** tags `vX.Y.Z`. The same run builds the tagged commit, stages
  it in the forge's registry as `checkpointsmith:X.Y.Z-candidate`, runs the same check as a pull
  request does on it, with `--version` required to print `X.Y.Z`, and only then tags that digest
  `X.Y.Z`. An existing `X.Y.Z` on another digest is never moved. No copy leaves the forge's
  registry and nothing is signed ([ADR-0013](docs/adr/0013-image-and-release.md)).
- **A release tag made by hand** counts like Releasaurus's own. Pushing it starts no run: with the tag
  on `main`'s newest commit, dispatch `ci.yml` on `main`, which finds the tag and makes the release. If
  its smoke test fails, the fix lands as a pull request, and the tag is made again on the merge commit.
- **The mirror** gets `main` after each push or dispatch whose checks passed, and a release's tag once
  the image has its version tag. `scripts/mirror.sh` first refuses a commit that does not descend from
  the public root alone (the repository variable `MIRROR_ROOT`; without it the jobs are skipped) and
  screens its whole history with the private list; then it pushes that commit with the deploy key in the
  secret `MIRROR_DEPLOY_KEY`, never forced ([ADR-0014](docs/adr/0014-contributions-and-mirror.md)). When
  a job of a release or mirror run fails, repeat the failed jobs only: they are safe to repeat, while a
  second whole run on a tagged commit builds another digest, which `version` refuses.
- **Renovate** (`renovate.json`) proposes updates of the base image, uv and the actions. It leaves
  `requirements.txt` alone, so its pull requests fail CI until `scripts/finish_renovate_pr.sh` has
  run ([Check](#check)). Renovate does not run it itself, because its run holds a token that
  can push.

| Commit | Release |
| --- | --- |
| `docs`, `chore`, `test`, `refactor`, `style`, `build`, `ci`, and any type not listed here | none on its own |
| `fix`, `perf`, `revert` | patch |
| `feat` | minor |
| any type with `!`, or a `BREAKING CHANGE:` footer | major |

Runtime dependencies and the base image release a patch (`fix(deps)`). **Breaking** means anything a
deployment depends on: a command, argument, exit code or output it reads, the recipe format, a
recipe's path in the image, the image's entry point, user or volume.

## Code style

Ruff formats and lints (`pyproject.toml`: line length 120, rules `B E F I S UP`). These need
judgement:

- **Comments explain why, never what:** the failure avoided, the upstream behaviour worked around,
  the trade-off accepted. No section banners, no `TODO` without an issue.
- **Order is alphabetical unless it carries meaning** (a build's steps, the usage text).
- **Tests** for a module go in `tests/test_<module>.py`, named as a present-tense claim
  (`test_refuses_a_tampered_source`).
- **Publication hygiene:** nothing about the environments that run checkpointsmith goes into the
  repository: no hosts, cluster names, internal domains, IPs, local paths, tuned values or usage
  figures. The one place for tuned values is the tested serving example in `recipes/serving/`, which
  the model card shows; it does not say where they were measured. Fixtures use `example.test` and
  `127.0.0.1`. Hugging Face repositories of published checkpoints are public and may be named.

## Documentation

Each document has one job, and each fact one home; every other mention links to it.

| Document | Holds |
| --- | --- |
| [README.md](README.md) | What it is and for whom |
| [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | What checkpointsmith must do, each requirement with its check |
| [docs/workflow.md](docs/workflow.md) | The way from a recipe to a published checkpoint, and how to use one |
| [docs/cli.md](docs/cli.md) | The reference: commands, exit codes, recipe format, serving example, refusals |
| [docs/adr/](docs/adr/README.md) | Why: one record per design decision |
| [recipes/](recipes/) | The variants' recipes, each pinned and locked, with a comment that says what it builds; in `serving/` the tested serving example |
| [docs/how-this-was-built.md](docs/how-this-was-built.md) | How the work is done: AI assistance, phases and reviews |
| [SECURITY.md](SECURITY.md) | Supported versions and private reporting |

- **Describe what the code on `main` does.** Planned work is an issue, not a sentence in a
  document.
- **Lists that code holds** live in code; a document names the symbol and mirrors it at most once.
- **Decisions** are records in [docs/adr/](docs/adr/README.md), indexed in its README.

**Triggers.** A change on the left updates the documents on the right in the same pull request:

| Change | Update |
| --- | --- |
| A design choice or an upstream behaviour worked around | A record in [docs/adr/](docs/adr/README.md) and its index |
| A requirement added, changed or dropped | [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md); a core one only with the author's approval on a gate |
| A command, argument or output of the CLI added, renamed or removed, or the recipe format changed | The CLI reference ([docs/cli.md](docs/cli.md)), and [README.md](README.md) and [docs/workflow.md](docs/workflow.md) if their examples change |
| A flag or key of the serving example | `checkpointsmith.serving`, [ADR-0012](docs/adr/0012-model-card.md), the CLI reference |
| The published recipe or its serving example | The card's opening text in `recipes/summary/`: its claims and figures |
| An environment variable added, renamed or removed | The CLI reference |
| A supported upstream version added or dropped (Python, a library, a checkpoint layout, vLLM) | The CLI reference, [README.md](README.md) |
| A refusal, guarantee or limit changed | The CLI reference, [SECURITY.md § Scope](SECURITY.md#scope) if it bounds what a report covers |
| An invariant | [AGENTS.md § Invariants](AGENTS.md#invariants) and its record |
| An evaluation tool's version, a suite's settings, or a field read from a tool's files | [ADR-0011](docs/adr/0011-standard-evaluation.md) or [ADR-0012](docs/adr/0012-model-card.md), and the suite's docstring |
| A recipe added or changed | Its pins (`pin`) and its outputs (`lock`) in the same change |
| A dependency in `uv.lock` added, removed or moved | `requirements.txt` (`scripts/export_requirements.sh`) |
| A weight source (a recipe, a test fixture) added, removed or relicensed | [NOTICE](NOTICE) |
| CI, the release process or the mirror changed | [Check](#check), [From outside](#from-outside), [Commits](#commits) |
| How phases run | [docs/how-this-was-built.md § Method](docs/how-this-was-built.md#method), [AGENTS.md § Phases and sessions](AGENTS.md#phases-and-sessions) |
| What checkpointsmith does or does not do | [README.md](README.md) |
| A reader's question has no answer | The document that should hold it, per the table above |
