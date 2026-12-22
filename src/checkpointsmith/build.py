"""`build`: the sources fetched and checked, the steps planned, the output written (ADR-0006, R-4, R-7).

The order is what makes a refusal safe. Under an exclusive lock on `<out>.lock`: an existing `<out>`
is verified and never modified; every source is hashed and every step checked from headers, configs
and hashes before `<out>.partial` exists; the output is written there, synced and renamed. A refusal
after that point removes `<out>.partial`; a killed run leaves it for the next run to remove.
"""

import fcntl
import hashlib
import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from checkpointsmith import __version__, experts, graft, lora, writer
from checkpointsmith.cache import changed, fetch_sources
from checkpointsmith.errors import EnvironmentFailure, Failure, UsageError
from checkpointsmith.hub import Hub, file_sha256
from checkpointsmith.layout import CHUNK, Checkpoint, Provider, TensorBytes
from checkpointsmith.paths import resolve_under
from checkpointsmith.recipe import QUANT_ENTRIES, Recipe
from checkpointsmith.shards import Shard
from checkpointsmith.verify import log_findings, verify

Log = Callable[[str], None]


@dataclass
class Rewrite:
    """A shard written as its source with only the `replaced` tensors' bytes changed."""

    source: Shard
    replaced: dict[str, Provider]


@dataclass
class Plan:
    """Every output file: linked or copied unchanged from the cache, rewritten, streamed or a rewritten document.

    `checks` run once every file is written, before the rename: a refusal there leaves no output.
    """

    linked: dict[str, tuple[Path, str]] = field(default_factory=dict)  # path -> (cached file, its pin)
    rewritten: dict[str, Rewrite] = field(default_factory=dict)
    streamed: dict[str, list[writer.Entry]] = field(default_factory=dict)  # a shard whose tensor set changes
    metadata: dict[str, dict[str, str]] = field(default_factory=dict)  # a streamed shard's __metadata__, kept
    documents: dict[str, bytes] = field(default_factory=dict)
    checks: list[Callable[[Log], None]] = field(default_factory=list)


def checkpoints(recipe: Recipe, files: dict[tuple[str, str], Path], stack: ExitStack) -> dict[str, Checkpoint]:
    return {
        sid: Checkpoint(f"sources.{sid}", {path: files[(sid, path)] for path in source.files}, stack)
        for sid, source in recipe.sources.items()
    }


def plan_steps(
    recipe: Recipe, sources: dict[str, Checkpoint], log: Log
) -> tuple[dict[str, dict[str, Provider]], dict[str, experts.Changes]]:
    """Check every step against the sources; return, per source, the bytes each step replaces and what else changes."""
    replaced: dict[str, dict[str, Provider]] = {sid: {} for sid in recipe.sources}
    changes = {sid: experts.Changes() for sid in recipe.sources}
    for step in recipe.steps:
        into = step.params["into"]
        if step.op == "graft":
            graft.plan(step, sources[into], sources[step.params["donor"]], replaced[into], log)
        elif step.op == "merge_lora":
            lora.plan(step, sources[into], sources[step.params["adapter"]], replaced[into], log)
        elif step.op in QUANT_ENTRIES:
            experts.plan(step, sources[into], replaced[into], changes[into], log)
        else:
            raise Failure(f"{step.where}.op: {step.op} is not implemented in checkpointsmith {__version__}")
        for name, removed in changes[into].removed.items():
            provider = replaced[into].get(name)
            if provider is not None and provider.step > removed:
                raise Failure(f"steps[{provider.step}]: changes {name!r}, which steps[{removed}] removed")
    return replaced, changes


def make_plan(recipe: Recipe, files: dict[tuple[str, str], Path], stack: ExitStack, log: Log) -> Plan:
    sources = checkpoints(recipe, files, stack)
    replaced, changes = plan_steps(recipe, sources, log)
    result = Plan()
    for sid, source in recipe.sources.items():
        if not source.carry:
            continue
        removed = changes[sid].removed
        by_shard: dict[str, dict[str, Provider]] = {}
        for name, provider in sorted(replaced[sid].items()):
            if name not in removed:
                path, _ = sources[sid].locate(name)
                by_shard.setdefault(path, {})[name] = provider
        shrunk = {sources[sid].locate(name)[0] for name in removed}
        for path in sorted(source.files):
            if path in changes[sid].documents:
                result.documents[path] = changes[sid].documents[path].dumps()
            elif path in shrunk:
                shard = sources[sid].shard(path)
                metadata = shard.header.metadata
                if metadata is not None and len(metadata) > 1:
                    # the library writes several keys in an order that changes from run to run (ADR-0009)
                    raise Failure(
                        f"{shard.what}: its __metadata__ has {len(metadata)} keys; a rewritten shard keeps at most "
                        "one byte for byte"
                    )
                if metadata is not None:
                    result.metadata[path] = metadata
                kept = by_shard.get(path, {})
                result.streamed[path] = [
                    writer.Entry(t.name, t.dtype, t.shape, kept.get(t.name) or TensorBytes(shard, t.name))
                    for t in shard.tensors.values()
                    if t.name not in removed
                ]
            elif path in by_shard:
                result.rewritten[path] = Rewrite(sources[sid].shard(path), by_shard[path])
            else:
                pin = source.files[path] or ""
                locked = recipe.outputs.get(path)
                if locked and locked != pin:
                    # the linked file's bytes are its source's, so the lock is decided here, before any write
                    raise Failure(
                        f'outputs."{path}": the recipe locks {locked}, but no step changes the file '
                        f"and sources.{sid} pins {pin}"
                    )
                result.linked[path] = (files[(sid, path)], pin)
    for sid in recipe.sources:
        result.streamed.update(changes[sid].shards)
        result.checks += changes[sid].checks
    return result


def _check_out(out: Path) -> None:
    """Exit 2 unless `<out>` lies below the output volume's root, in a writable directory."""
    parent = out.parent
    if parent == out:
        raise UsageError(f"{out}: the output must lie below the output volume's root")
    if not parent.is_dir():
        raise UsageError(f"{out}: its parent {parent} is not a directory")
    if os.path.ismount(out):
        raise UsageError(f"{out}: is a mount point; the output must lie below the output volume's root")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise UsageError(f"{out}: its parent {parent} is not writable; the output must lie below the volume's root")


@contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `path`; exit 3 at once if another run holds it. The file stays."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise EnvironmentFailure(f"{path}: another run holds the lock") from None
        yield
    finally:
        os.close(fd)


def _remove(path: Path) -> None:
    """Remove what a killed run left at `path`: a directory tree, or a file or link, never what a link points to."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _existing(recipe: Recipe, out: Path, log: Log) -> int:
    if out.is_symlink() or not out.is_dir():
        raise Failure(f"{out}: exists and is not a directory; it is left as it is")
    mismatches, matched, companions = verify(recipe, out)
    log_findings(mismatches, companions, log)
    if recipe.unlocked():
        raise Failure(f"{out}: exists, and the recipe is not locked; it is left as it is (run checkpointsmith lock)")
    if mismatches:
        raise Failure(f"{out}: exists and does not match the recipe; it is left as it is (remove it to rebuild)")
    log(f"build: {out} exists and verifies, {matched} file(s) match the recipe")
    return 0


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _link(source: Path, dest: Path) -> bool:
    """Hardlink `source` to `dest`, or copy it on any error from the link; True if linked."""
    try:
        os.link(source, dest)
        return True
    except OSError:
        shutil.copyfile(source, dest)
        return False


def _write_shard(rewrite: Rewrite, dest: Path) -> tuple[str, int]:
    """Write the shard; return its sha256 and how many of the replaced tensors changed."""
    source, digest, changed = rewrite.source, hashlib.sha256(), 0
    with open(dest, "xb") as f:

        def put(data: bytes) -> None:
            f.write(data)
            digest.update(data)

        put(len(source.header.raw).to_bytes(8, "little") + source.header.raw)
        for tensor in sorted(source.tensors.values(), key=lambda t: (t.begin, t.end)):
            provider = rewrite.replaced.get(tensor.name)
            if provider is None:
                for chunk in source.chunks(tensor.name, CHUNK):
                    put(chunk)
                continue
            position, same = 0, True
            for chunk in provider.chunks():
                end = position + len(chunk)
                if end > tensor.nbytes:
                    raise Failure(f"{dest.name}: the bytes for {tensor.name!r} exceed its {tensor.nbytes} bytes")
                same = same and source.read(tensor.name, position, end) == chunk
                put(chunk)
                position = end
            if position != tensor.nbytes:
                raise Failure(f"{dest.name}: {position} bytes for {tensor.name!r}, which has {tensor.nbytes}")
            changed += not same
        f.flush()
        os.fsync(f.fileno())
    return digest.hexdigest(), changed


def _write_file(dest: Path, data: bytes) -> str:
    with open(dest, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(data).hexdigest()


def _stream_shard(entries: list[writer.Entry], dest: Path, path: str, metadata: dict[str, str] | None) -> str:
    with open(dest, "xb") as f:
        digest = writer.write(f, entries, path, metadata)
        f.flush()
        os.fsync(f.fileno())
    return digest


def write(plan: Plan, partial: Path, log: Log) -> dict[str, str]:
    """Write every output file under `partial`; return each one's sha256."""
    hashes: dict[str, str] = {}
    linked = 0
    paths = plan.linked.keys() | plan.rewritten.keys() | plan.streamed.keys() | plan.documents.keys()
    for path in sorted(paths):
        dest = resolve_under(partial, path, f"output {path!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path in plan.linked:
            source, pin = plan.linked[path]
            linked += _link(source, dest)
            _fsync(dest)
            hashes[path] = file_sha256(dest)
            if hashes[path] != pin:
                raise Failure(f"{path}: the cached file changed during the build; its sha256 is now {hashes[path]}")
        elif path in plan.rewritten:
            rewrite = plan.rewritten[path]
            hashes[path], changed = _write_shard(rewrite, dest)
            steps = sorted({f"steps[{p.step}]" for p in rewrite.replaced.values()})
            log(
                f"wrote {path}: {len(rewrite.replaced)} tensor(s) replaced by {', '.join(steps)}, {changed} changed; "
                f"sha256 {hashes[path]}"
            )
        elif path in plan.streamed:
            entries = plan.streamed[path]
            hashes[path] = _stream_shard(entries, dest, path, plan.metadata.get(path))
            steps = sorted({f"steps[{e.source.step}]" for e in entries if getattr(e.source, "step", 0)})
            log(
                f"wrote {path}: {len(entries)} tensor(s), set by {', '.join(steps) or 'no step'}; sha256 {hashes[path]}"
            )
        else:
            hashes[path] = _write_file(dest, plan.documents[path])
            log(f"wrote {path}: sha256 {hashes[path]}")
    log(f"build: {len(plan.linked)} file(s) unchanged, {linked} hardlinked and {len(plan.linked) - linked} copied")
    return hashes


def _sync_tree(root: Path) -> None:
    for dirpath, dirnames, _ in os.walk(root):
        dirnames.sort()
        _fsync(Path(dirpath))


def build(recipe: Recipe, out: Path, cache: Path | None, hub: Callable[[], Hub] | None, log: Log) -> int:
    """Build `recipe` into `out`; `hub` is None with `--offline`."""
    out = Path(os.path.abspath(out))
    _check_out(out)
    partial = out.with_name(out.name + ".partial")
    with _exclusive(out.with_name(out.name + ".lock")):
        if out.exists() or out.is_symlink():
            return _existing(recipe, out, log)
        _remove(partial)
        if cache is None:
            cache = out.parent / ".checkpointsmith-cache"
            cache.mkdir(exist_ok=True)
        files, identities = fetch_sources(recipe, cache, hub() if hub else None, log)
        with ExitStack() as stack:
            plan = make_plan(recipe, files, stack, log)
            partial.mkdir()
            try:
                hashes = write(plan, partial, log)
                for check in plan.checks:
                    check(log)
                # a step read these files after their hash; a change in between would be in the output
                moved = set(changed(identities))
                for (sid, path), cached in sorted(files.items()):
                    if cached in moved:
                        log(f'mismatch: sources.{sid}.files."{path}": the cached file changed during the build')
                if moved:
                    raise Failure(f"build: {len(moved)} source file(s) changed during the build; nothing is kept")
                wrong = [
                    f'outputs."{path}": built {digest}, the recipe locks {recipe.outputs[path]}'
                    for path, digest in sorted(hashes.items())
                    if recipe.outputs.get(path) and recipe.outputs[path] != digest
                ]
                for line in wrong:
                    log(f"mismatch: {line}")
                if wrong:
                    raise Failure(f"build: {len(wrong)} output file(s) differ from the locked recipe; nothing is kept")
                _sync_tree(partial)
                os.rename(partial, out)
                _fsync(out.parent)
            except BaseException:
                shutil.rmtree(partial, ignore_errors=True)
                raise
    if recipe.unlocked():
        log("build: the recipe holds no hash for some outputs; review the build, then run checkpointsmith lock")
    log(f"build: wrote {out}, {len(hashes)} file(s)")
    return 0
