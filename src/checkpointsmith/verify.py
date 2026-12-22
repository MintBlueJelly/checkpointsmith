"""`verify`: check a checkpoint directory against a locked recipe (C-4, R-18).

Every check runs and every mismatch is named; nothing stops at the first one. Files are hashed
through symbolic links, so a Hugging Face snapshot directory, whose files link into its blobs,
verifies like a plain copy. A link to a directory is not followed: it is an entry the recipe does
not write. The two companions a published checkpoint has beside its recipe's files, its card and
the folder a download leaves, are reported and never a mismatch (ADR-0006).
"""

import errno
import json
import os
import posixpath
import stat
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from checkpointsmith import strictjson
from checkpointsmith.errors import MalformedInput, UsageError
from checkpointsmith.hub import file_sha256
from checkpointsmith.layout import INDEX_SUFFIX
from checkpointsmith.paths import check_relative
from checkpointsmith.recipe import QUANT_CONFIGS, Recipe
from checkpointsmith.shards import Header, Shard

# At the top of the directory only (ADR-0006). A file the recipe writes at either place is hashed like any
# other output; the folder's other files stay a companion beside it.
CARD = "README.md"
DOWNLOAD_FOLDER = ".cache/huggingface/"  # `hf download --local-dir` keeps its metadata here


@dataclass(frozen=True)
class Mismatch:
    """One finding. `kind` is one of: unlocked, missing, extra, unreadable, sha256, index, quantization."""

    kind: str
    path: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind}: {_printable(self.path)}: {_printable(self.detail)}"


def _printable(text: str) -> str:
    """`text` with each non-printable character escaped, so a file name cannot start a line or hide one."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


def _raise(error: OSError) -> None:
    raise error


def list_files(root: Path) -> dict[str, Path]:
    """Every entry below `root` but a real directory, by its relative `/` path; directory links are not followed."""
    found: dict[str, Path] = {}
    # os.walk skips a directory it cannot list unless told otherwise, and an extra file in it
    # would then pass unseen; the error ends the run as an environment error (exit 3) instead.
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise):
        links = [name for name in dirnames if os.path.islink(os.path.join(dirpath, name))]
        dirnames[:] = sorted(set(dirnames) - set(links))
        for name in filenames + links:
            full = Path(dirpath, name)
            found[full.relative_to(root).as_posix()] = full
    return found


def _hash(path: Path) -> str | None:
    """The file's sha256, or None if it is a dangling link, a link loop or not a regular file."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
    except FileNotFoundError:
        return None
    except OSError as error:
        if error.errno == errno.ELOOP:
            return None
        raise
    return file_sha256(path)


def _json(path: Path, what: str) -> Any:
    return strictjson.loads(path.read_bytes(), what)


def _canonical(value: Any) -> str:
    # compares JSON by type as well as value: 16 and 16.0, 1 and true are different entries
    return json.dumps(value, sort_keys=True)


def _check_index(index: str, files: dict[str, Path], expected: set[str], out: list[Mismatch]) -> None:
    try:
        doc = _json(files[index], index)
        if not isinstance(doc, dict) or not isinstance(doc.get("weight_map"), dict):
            raise MalformedInput(f"{index}: no weight_map object")
        weight_map: dict[str, Any] = doc["weight_map"]
        metadata = doc.get("metadata", {})
        if not isinstance(metadata, dict):
            raise MalformedInput(f"{index}: metadata is not an object")
    except MalformedInput as error:
        out.append(Mismatch("index", index, str(error)))
        return

    folder = posixpath.dirname(index)
    named: dict[str, str] = {}  # tensor -> shard path relative to the root
    for tensor, shard in weight_map.items():
        try:
            check_relative(shard, f"weight_map[{tensor!r}]")
        except MalformedInput as error:
            out.append(Mismatch("index", index, str(error)))
            continue
        path = posixpath.join(folder, shard)
        if path not in expected:
            out.append(Mismatch("index", index, f"{tensor!r} is mapped to {shard!r}, a file the recipe does not write"))
            continue
        named[tensor] = path

    shards = {p for p in named.values()}
    shards |= {p for p in expected if p.endswith(".safetensors") and posixpath.dirname(p) == folder}
    headers: dict[str, Header] = {}
    for path in sorted(shards):
        if path not in files:
            continue  # reported as missing
        try:
            with Shard(files[path], path) as shard:
                headers[path] = shard.header
        except FileNotFoundError:
            continue  # a dangling link, reported as unreadable
        except MalformedInput as error:
            out.append(Mismatch("index", path, str(error)))

    for tensor, path in named.items():
        if path in headers and tensor not in headers[path].tensors:
            out.append(Mismatch("index", index, f"{tensor!r} is mapped to {path!r}, which does not hold it"))
    for path, header in sorted(headers.items()):
        for tensor in header.tensors:
            if tensor not in weight_map:
                out.append(Mismatch("index", path, f"tensor {tensor!r} is missing from {index}"))
            elif tensor in named and named[tensor] != path:
                out.append(Mismatch("index", path, f"tensor {tensor!r} is mapped to {named[tensor]!r} in {index}"))

    total = metadata.get("total_size")
    if total is not None:
        if not strictjson.is_int(total):
            out.append(Mismatch("index", index, "metadata.total_size is not an integer"))
        elif all(p in headers for p in set(named.values())):
            actual = sum(headers[p].data_size for p in set(named.values()))
            if total != actual:
                out.append(Mismatch("index", index, f"metadata.total_size is {total}, the shards hold {actual} bytes"))


def _check_quantization(recipe: Recipe, files: dict[str, Path], out: list[Mismatch]) -> None:
    layers = recipe.quantized_layers()
    if not layers:
        return
    for name, keys in QUANT_CONFIGS.items():
        if name not in files:
            out.append(Mismatch("quantization", name, "absent, so its quantized_layers cannot be checked"))
            continue
        try:
            table = _json(files[name], name)
            for key in keys:
                table = table.get(key) if isinstance(table, dict) else None
            if not isinstance(table, dict):
                raise MalformedInput(f"{name}: no {'.'.join(keys)} object")
        except MalformedInput as error:
            out.append(Mismatch("quantization", name, str(error)))
            continue
        for layer, entry in layers.items():
            if layer not in table:
                out.append(Mismatch("quantization", name, f"quantized_layers has no entry {layer!r}"))
            elif _canonical(table[layer]) != _canonical(entry):
                out.append(
                    Mismatch(
                        "quantization",
                        name,
                        f"quantized_layers[{layer!r}] is {_canonical(table[layer])}, "
                        f"the recipe's is {_canonical(entry)}",
                    )
                )


def _companion(path: str, full: Path) -> str | None:
    """The companion the entry `path` belongs to, or None."""
    if path == CARD and full.is_file():  # not a link to a directory, whose content would go unnamed
        return CARD
    return DOWNLOAD_FOLDER if path.startswith(DOWNLOAD_FOLDER) else None


def log_findings(mismatches: list[Mismatch], companions: list[str], log: Callable[[str], None]) -> None:
    for companion in companions:
        log(f"companion: {companion}: not the recipe's, not hashed")
    for mismatch in mismatches:
        log(f"mismatch: {mismatch}")


def verify(recipe: Recipe, root: Path) -> tuple[list[Mismatch], int, list[str]]:
    """Check `root` against `recipe`; return the mismatches, how many files' hashes matched, and the companions."""
    if not root.is_dir():
        raise UsageError(f"{root}: not a directory")
    unlocked = recipe.unlocked()
    if unlocked:
        return (
            [Mismatch("unlocked", path, "[outputs] holds no sha256 for it; lock the recipe") for path in unlocked],
            0,
            [],
        )

    expected = set(recipe.output_files())
    files = list_files(root)
    out: list[Mismatch] = []
    for path in sorted(expected - files.keys()):
        out.append(Mismatch("missing", path, "not in the directory"))
    companions: set[str] = set()
    for path in sorted(files.keys() - expected):
        if companion := _companion(path, files[path]):
            companions.add(companion)
            continue
        out.append(Mismatch("extra", path, "not a file the recipe writes"))

    matched = 0
    for path in sorted(expected & files.keys()):
        digest = _hash(files[path])
        if digest is None:
            out.append(Mismatch("unreadable", path, "a dangling link or not a regular file"))
            del files[path]
        elif digest != recipe.outputs[path]:
            out.append(Mismatch("sha256", path, f"is {digest}, the recipe's is {recipe.outputs[path]}"))
        else:
            matched += 1

    for path in sorted(p for p in expected & files.keys() if p.endswith(INDEX_SUFFIX)):
        _check_index(path, files, expected, out)
    _check_quantization(recipe, files, out)
    return out, matched, sorted(companions)


def report(recipe: Recipe, mismatches: list[Mismatch], matched: int, companions: list[str]) -> str:
    """The `--json` document."""
    return json.dumps(
        {
            "recipe": recipe.name,
            "ok": not mismatches,
            "files_matched": matched,
            "companions": companions,
            "mismatches": [asdict(m) for m in mismatches],
        },
        indent=2,
    )
