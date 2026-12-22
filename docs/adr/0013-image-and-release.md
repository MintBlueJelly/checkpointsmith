# ADR-0013: Image and release

**Status:** Accepted
**Date:** 2026-12-22

## Context

C-6 asks for a Containerfile in the repository whose image CI publishes under a version tag in the
forge's registry, with the CLI as entry point, running as a non-root user on a read-only root
filesystem with only the output volume writable, so that a site that builds a variant instead of
downloading it runs `build` and `verify` with it in a job of its own. A release pipeline that ends in
a public image has four stages: a release pull request kept by Releasaurus from Conventional Commits,
an image staged in the forge's private registry, a smoke test of the staged image, then a signed copy
to public registries. C-10 keeps a public image out of scope: the source is public, and anyone
rebuilds from a clone.

## Options considered

- **That pipeline, stopping at the forge's private registry:** a site pulls with a pull secret
  of a machine account; no public image to sign and keep.
- **The full pipeline to the public registries:** any site pulls without a secret; a signed public
  artefact to maintain, which C-10 excludes.

For the first public release, `v1.0.0`:

- **A tag the author makes by hand:** the pipeline finds it on `main`'s commit like any other release
  tag. One manual step.
- **A release pull request:** Releasaurus proposes a version from the commits since the last tag, and
  a history that begins with one root commit ([ADR-0015](0015-publication.md)) gives it none.

For pull-request images, which need a push to the forge's registry:

- **A runner label that holds only a push credential for that registry:** the release credentials
  leave pull-request jobs; needs a runner change outside the repository.
- **The release runner, with its risk recorded:** no change outside the repository; code a branch
  changes runs with the release credentials before review.
- **Build without staging:** no release credentials in pull-request jobs; the in-image check runs
  only at release time.

## Decision

- **Image:** `checkpointsmith.dockerfile` at the repository root. Base `python:3.12.x-slim` pinned
  by exact version tag; dependencies from a hash-locked `requirements.txt` that uv compiles from
  `uv.lock` (CI fails when it drifts), installed with uv from a build stage so uv is not in the
  image; `USER 1000:1000`; `PYTHONDONTWRITEBYTECODE=1`; entry point `checkpointsmith`; linux/amd64.
  The recipes (`recipes/*.toml`) are on board at `/usr/share/checkpointsmith/recipes/`, the test
  recipe and its hub cache at `/usr/share/checkpointsmith/test/`.
- **Runtime contract (C-6):** the root filesystem read-only and only the output volume writable,
  mounted at `/work`; no writable `/tmp`. The image sets `TMPDIR` and `HOME` to directories under
  `/work` (the CLI creates them at start), and the download cache defaults to the output volume
  ([ADR-0006](0006-output-files-and-layout.md)), so a library that writes a temporary file or a
  cache cannot fail on the read-only root.
- **The contract in CI:** the forge's runner refuses volumes and container options, so CI runs the
  image as a service on the smoke runner: a read-only root, no `/tmp` mount, user 1000, and the
  pod's `/dev/shm`, shared with the job, as the only writable path in place of `/work` (`HOME` and
  `TMPDIR` point there). The `/work` default is checked by a local podman run with a volume at
  `/work`, by `tests/test_image.py`, and by a second service, the probe, which keeps the image's own
  `TMPDIR` under `/work` and must stop there.
- **Pull-request images:** every pull request's image is staged as
  `checkpointsmith:0.0.0-ci.pr<number>` and checked the same way. The tag is the pull request's own,
  because the registry drops the image a moved tag named, which another run may still have to pull.
  Staging pushes to the forge's registry, so the pull request's job runs on the release runner and
  holds its credentials. Code a branch changes, an action a Renovate branch bumps included, runs
  with them before review and could push an `X.Y.Z` tag past the smoke test. This risk is accepted;
  its guard is that only trusted people push branches of the repository
  ([ADR-0014](0014-contributions-and-mirror.md)).
- **Release:** Releasaurus keeps a release pull request from Conventional Commits; merging it tags
  `vX.Y.Z`. `v1.0.0` is a tag the author makes by hand, and every later release comes from
  Releasaurus. CI releases whatever `vX.Y.Z` tag it finds on the commit of `main` it runs for, on a
  push and on a dispatch. Pushing a tag starts no run, so that Releasaurus's own tags do not start a
  second one beside the run that made them; a hand-made tag is therefore followed by a dispatch on
  `main`.
- **The version:** the tag is the version. The image reads it from `CHANGELOG.md`; a clone reports
  0.0.0 and names its checkout by `git describe` where a version is recorded
  ([ADR-0012](0012-model-card.md)).
- **The release's image:** CI builds it and stages it in the forge's private registry under a
  candidate tag, smoke-tests it (`--version` and the test recipe with a read-only root, no `/tmp`
  mount and user 1000), and only then tags it `X.Y.Z`. The candidate is built with the labels of the
  release: its version label states `X.Y.Z` and its source label names the repository on the forge.
  If the smoke test of a hand-made tag fails, the fix lands as a pull request, and the author makes
  the tag again on its merge commit.
- **Pull:** a site pulls with a machine account's pull secret, never a person's.
- **No public image** (C-10). The public repository carries the Containerfile, so anyone can build
  the image.

## Consequences

- The image holds Python, NumPy, huggingface_hub and tomlkit: no torch, no CUDA.
- A site that builds keeps a pull secret for the forge's registry; a site that downloads the
  published checkpoint needs neither the image nor a secret.
- The image's source label carries the forge's address, which the image never leaves.
- Base image updates arrive as Renovate pull requests.
- A second full run on a tagged commit builds another digest, which the version tag refuses; a failed
  release is repeated by its failed jobs alone.
