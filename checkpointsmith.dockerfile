# syntax=docker/dockerfile:1.29.0
# The checkpointsmith image (docs/adr/0013-image-and-release.md): the CLI as entry point, user 1000,
# a read-only root with only the output volume at /work writable. The release tag is the version.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

# The package as a wheel. uv builds it with its own build backend (pyproject.toml's uv_build), so
# nothing is downloaded. Releasaurus writes the release's entry on top of CHANGELOG.md in the commit
# it tags, so the first heading names the version; before the first release there is none, and the
# version stays pyproject.toml's 0.0.0.
FROM docker.io/library/python:3.12.16-slim AS wheel
WORKDIR /src
COPY CHANGELOG.md LICENSE NOTICE pyproject.toml ./
COPY src ./src
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    version=$(sed -n '1s/^## \([0-9][0-9A-Za-z.-]*\) .*/\1/p' CHANGELOG.md) \
    && sed -i "s/^version = \"0\.0\.0\"/version = \"${version:-0.0.0}\"/" pyproject.toml \
    && grep -q "^version = \"${version:-0.0.0}\"" pyproject.toml \
    && uv build --wheel --offline --no-cache --out-dir /dist

FROM docker.io/library/python:3.12.16-slim

# Every dependency by its hash, nothing resolved at build time. uv, requirements.txt and /tmp, where uv
# leaves a lock file, are mounted for this step only, so none of them stays in the image.
# User 1000 gets an entry with group 1000: a runtime that sets only the user, as Kubernetes does with
# runAsUser alone, takes the group from it, which would otherwise be root's group 0.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=from=wheel,source=/dist,target=/dist \
    --mount=type=bind,source=requirements.txt,target=/run/requirements.txt \
    --mount=type=tmpfs,target=/tmp \
    uv pip install --system --require-hashes --no-deps --no-cache -r /run/requirements.txt \
    && uv pip install --system --no-deps --no-cache --no-index /dist/*.whl \
    && groupadd --gid 1000 checkpointsmith \
    && useradd --uid 1000 --gid 1000 --home-dir /work/.home --no-create-home --shell /usr/sbin/nologin checkpointsmith \
    && mkdir /work \
    && chown 1000:1000 /work

# The recipes, so a deployment names one without a copy of its own; the test recipe and the hub cache
# it builds from offline, so the image can check itself on the read-only root (docs/cli.md § Image).
COPY recipes/*.toml /usr/share/checkpointsmith/recipes/
COPY tests/fixtures/recipe.toml /usr/share/checkpointsmith/test/recipe.toml
COPY tests/fixtures/hub /usr/share/checkpointsmith/test/hub

# Nothing outside /work is writable: `build` and `pin` create HOME and TMPDIR there at start, and a build's
# download cache defaults to a directory beside its output.
ENV HOME=/work/.home \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/work/.tmp

USER 1000:1000
WORKDIR /work
ENTRYPOINT ["checkpointsmith"]
