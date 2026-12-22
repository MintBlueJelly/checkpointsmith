"""The sources of a build, read from a Hugging Face hub cache and checked against their pins (R-7, ADR-0006).

The cache is read as it is: a file present at the pinned revision is used once its sha256 matches the
recipe, and only the files it lacks are fetched into it, one request per file. A cached file whose hash
differs is fetched once more when the network may be used; a second mismatch refuses the build. Every
path is resolved under the cache's root first (ADR-0003), so a snapshot link that points elsewhere is
refused, not read.

Each file's identity is taken when it is hashed, so that `build` can refuse a source that changed in
the cache between its hash and the last read of a step (`changed`).
"""

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

from checkpointsmith.errors import Failure
from checkpointsmith.hub import CHUNK, Hub
from checkpointsmith.paths import resolve_under
from checkpointsmith.recipe import Recipe, Source


def repo_folder(repo: str) -> str:
    """The cache folder of a model repository, as huggingface_hub names it."""
    return "models--" + repo.replace("/", "--")


# Device, inode, size and modification time in nanoseconds. A hardlink into the output changes a
# file's ctime but not these, and a write in place changes the modification time.
Identity = tuple[int, int, int, int]


def _identity(stat: os.stat_result) -> Identity:
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _hashed(path: Path) -> tuple[str, Identity]:
    """The file's sha256, and its identity taken before the first byte is read."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        identity = _identity(os.fstat(f.fileno()))
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest(), identity


def changed(identities: dict[Path, Identity]) -> list[Path]:
    """The files whose identity is no longer the one taken when they were hashed, or that are gone."""
    result = []
    for path, identity in sorted(identities.items()):
        try:
            if _identity(os.stat(path)) != identity:
                result.append(path)
        except FileNotFoundError:
            result.append(path)
    return result


def _located(cache: Path, source: Source, path: str, field: str) -> Path | None:
    """The cached file of `path` at the source's revision, with links resolved, or None if it is not there."""
    target = resolve_under(cache, f"{repo_folder(source.repo)}/snapshots/{source.revision}/{path}", field)
    return target if target.is_file() else None


def fetch_sources(
    recipe: Recipe, cache: Path, hub: Hub | None, log: Callable[[str], None]
) -> tuple[dict[tuple[str, str], Path], dict[Path, Identity]]:
    """Every source file of `recipe`, checked against its pin: (source id, path) -> the file in the cache,
    and each file's identity when it was hashed.

    `hub` is None for `--offline`: a file the cache lacks or holds with another hash then refuses.
    """
    found: dict[tuple[str, str], Path] = {}
    identities: dict[Path, Identity] = {}
    fetched = 0
    for source in recipe.sources.values():
        for path, pinned in source.files.items():
            field = f'sources.{source.id}.files."{path}"'
            located = _located(cache, source, path, field)
            digest, identity = _hashed(located) if located else (None, None)
            if located is not None and digest != pinned:
                if hub is None:
                    raise Failure(f"{field}: the cached file has sha256 {digest}, the recipe pins {pinned}")
                log(f"{field}: the cached file has sha256 {digest}, the recipe pins {pinned}; fetching it again")
            if digest != pinned:
                if hub is None:
                    raise Failure(f"{field}: not in the cache {cache}, and --offline fetches nothing")
                log(f"fetching {source.repo}@{source.revision} {path}")
                # without force, huggingface_hub links a blob it already holds without fetching it, and
                # that blob may be the damaged one: the one refetch of ADR-0006 then forces it
                for force in [True] if located is not None else [False, True]:
                    hub.download(source.repo, source.revision, path, cache, force=force)
                    fetched += 1
                    located = _located(cache, source, path, field)
                    if located is None:
                        raise Failure(f"{field}: not in the cache after fetching it")
                    digest, identity = _hashed(located)
                    if digest == pinned:
                        break
                    if force:
                        raise Failure(f"{field}: the fetched file has sha256 {digest}, the recipe pins {pinned}")
                    log(f"{field}: the cached blob has sha256 {digest}, the recipe pins {pinned}; fetching it again")
            found[(source.id, path)] = located
            identities[located] = identity
        log(f"sources.{source.id}: {len(source.files)} file(s) match their sha256")
    log(f"sources: {len(found)} file(s) checked, {fetched} fetched")
    return found, identities
