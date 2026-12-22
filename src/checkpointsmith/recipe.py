"""Recipe loader for `format = 1` (ADR-0005).

A recipe is untrusted input in the sense of ADR-0003: every path it names is checked by the path
rule, every key is known, every value has its type. A refusal names the field, such as
`sources.base.revision` or `steps[2].count` (steps count from 1).
"""

import math
import os
import posixpath
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from checkpointsmith.errors import EnvironmentFailure, MalformedInput, UsageError
from checkpointsmith.paths import check_relative
from checkpointsmith.shards import DTYPE_SIZES
from checkpointsmith.strictjson import is_int

FORMAT = 1
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
SOURCE_ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Source:
    """A pinned source. `files` maps each path the recipe uses to its sha256, `None` where not pinned yet.

    With `carry`, every file of the source goes into the output under its own path.
    """

    id: str
    repo: str
    revision: str
    carry: bool
    files: dict[str, str | None]


@dataclass(frozen=True)
class Step:
    """One step: `number` counts from 1; `params` holds the checked parameters without `op`."""

    number: int
    op: str
    params: dict[str, Any]

    @property
    def where(self) -> str:
        return f"steps[{self.number}]"


@dataclass(frozen=True)
class Recipe:
    name: str
    sources: dict[str, Source]
    steps: tuple[Step, ...]
    outputs: dict[str, str | None] = field(default_factory=dict)

    def output_files(self) -> list[str]:
        """Every file a build of this recipe writes: the carried sources' files and the shards steps add."""
        files = {path for source in self.sources.values() if source.carry for path in source.files}
        files.update(step.params["shard"] for step in self.steps if "shard" in step.params)
        return sorted(files)

    def unlocked(self) -> list[str]:
        """The output files that `[outputs]` holds no sha256 for; empty once the recipe is locked."""
        return [path for path in self.output_files() if not self.outputs.get(path)]

    def quantized_layers(self) -> dict[str, dict[str, Any]]:
        """The `quantized_layers` entries the steps add to `config.json` and `hf_quant_config.json`."""
        return {step.params["layer"]: dict(QUANT_ENTRIES[step.op]) for step in self.steps if step.op in QUANT_ENTRIES}


# A parameter check returns the checked value or raises MalformedInput naming `where`.
Check = Callable[[Any, str, dict[str, Source]], Any]


def _string(value: Any, where: str, _: dict[str, Source]) -> str:
    if not isinstance(value, str) or not value or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        raise MalformedInput(f"{where}: must be a non-empty string without control characters")
    return value


def _source(value: Any, where: str, sources: dict[str, Source]) -> str:
    if not isinstance(value, str) or value not in sources:
        raise MalformedInput(f"{where}: {value!r} is not a source of this recipe")
    return value


def _carried(value: Any, where: str, sources: dict[str, Source]) -> str:
    _source(value, where, sources)
    if not sources[value].carry:
        raise MalformedInput(f"{where}: source {value!r} is not carried (carry = true)")
    return value


def _positive_int(value: Any, where: str, _: dict[str, Source]) -> int:
    if not is_int(value) or value < 1:
        raise MalformedInput(f"{where}: must be a positive integer")
    return value


def _positive_number(value: Any, where: str, _: dict[str, Source]) -> float:
    try:
        # TOML integers are unbounded, and one too large for a float overflows here, not later
        number = float(value) if is_int(value) or isinstance(value, float) else math.nan
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or number <= 0:
        raise MalformedInput(f"{where}: must be a positive number")
    return value


def _fraction(value: Any, where: str, _: dict[str, Source]) -> float:
    if not isinstance(value, float) or not 0 < value < 1:
        raise MalformedInput(f"{where}: must be a decimal number between 0 and 1, such as 0.082")
    return value


def _pattern(value: Any, where: str, sources: dict[str, Source]) -> str:
    _string(value, where, sources)
    try:
        re.compile(value)
    except re.error as error:
        raise MalformedInput(f"{where}: not a regular expression ({error})") from None
    return value


def _dtype(value: Any, where: str, _: dict[str, Source]) -> str:
    if not isinstance(value, str) or value not in DTYPE_SIZES:
        raise MalformedInput(f"{where}: dtype {value!r} is not supported")
    return value


def _shape(value: Any, where: str, _: dict[str, Source]) -> tuple[int, ...]:
    if not isinstance(value, list) or not value or not all(is_int(v) and v >= 0 for v in value):
        raise MalformedInput(f"{where}: must be a list of non-negative integers")
    return tuple(value)


def _choice(*allowed: str) -> Check:
    def check(value: Any, where: str, _: dict[str, Source]) -> str:
        if value not in allowed:
            raise MalformedInput(f"{where}: must be one of {', '.join(allowed)}")
        return value

    return check


def _file(*suffixes: str) -> Check:
    # ADR-0003: a step parses only safetensors and JSON, so an input of any other kind, a pickle
    # among them, is refused here, before anything is fetched or written.
    def check(value: Any, where: str, _: dict[str, Source]) -> str:
        check_relative(value, where)
        if not value.endswith(suffixes):
            raise MalformedInput(f"{where}: {value!r} is not a {' or '.join(suffixes)} file")
        return value

    return check


def _sha256_table(value: Any, where: str, sources: dict[str, Source]) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise MalformedInput(f"{where}: must be a table of tensor names and sha256")
    for name, digest in value.items():
        _string(name, f"{where}.{name}", sources)
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise MalformedInput(f'{where}."{name}": must be 64 lowercase hexadecimal characters')
    return dict(value)


def _origin(value: Any, where: str, _: dict[str, Source]) -> dict[str, str]:
    if not isinstance(value, dict):
        raise MalformedInput(f"{where}: must be a table with repo and revision")
    _known_keys(value, {"repo", "revision"}, {"repo", "revision"}, where)
    return {
        "repo": _repo(value["repo"], f"{where}.repo"),
        "revision": _revision(value["revision"], f"{where}.revision"),
    }


@dataclass(frozen=True)
class Operation:
    required: dict[str, Check]
    optional: dict[str, Check] = field(default_factory=dict)
    check: Callable[[dict[str, Any], str, dict[str, Source]], None] | None = None


def _check_graft(params: dict[str, Any], where: str, _: dict[str, Source]) -> None:
    if params["donor"] == params["into"]:
        raise MalformedInput(f"{where}.donor: must differ from into")
    if ("sha256" in params) != ("origin" in params):
        raise MalformedInput(f"{where}: sha256 and origin go together")


def _check_merge(params: dict[str, Any], where: str, sources: dict[str, Source]) -> None:
    adapter = sources[params["adapter"]]
    for key in ("config", "weights"):
        if params[key] not in adapter.files:
            raise MalformedInput(f"{where}.{key}: {params[key]!r} is not a file of source {adapter.id!r}")
    if len(params["shape"]) != 2:
        raise MalformedInput(f"{where}.shape: must have two dimensions")
    if 0 in params["shape"]:
        raise MalformedInput(f"{where}.shape: an lm_head has no dimension of 0")


def _check_quantize(params: dict[str, Any], where: str, sources: dict[str, Source]) -> None:
    fused_shard, into = params["fused_shard"], params["into"]
    if fused_shard not in sources[into].files:
        raise MalformedInput(f"{where}.fused_shard: {fused_shard!r} is not a file of source {into!r}")
    for key in ("gate_up_shape", "down_shape"):
        if len(params[key]) != 3:
            raise MalformedInput(f"{where}.{key}: must have three dimensions [experts, rows, columns]")
    if ("max_mean_error" in params) != ("min_margin" in params):
        raise MalformedInput(f"{where}: max_mean_error and min_margin go together")
    if "max_mean_error" in params and params.get("scales") != "searched":
        raise MalformedInput(f"{where}.max_mean_error: bounds the searched scales' error; needs scales = searched")


# The operations a step may name, with their parameters, which are part of the recipe format
# (held stable from ADR-0001's stable gate).
OPERATIONS: dict[str, Operation] = {
    "graft": Operation(
        required={"count": _positive_int, "donor": _source, "into": _carried, "pattern": _pattern},
        optional={"origin": _origin, "sha256": _sha256_table},
        check=_check_graft,
    ),
    "merge_lora": Operation(
        required={
            "adapter": _source,
            "alpha": _positive_number,
            "config": _file(".json"),
            "dtype": _dtype,
            "into": _carried,
            "rank": _positive_int,
            "shape": _shape,
            "tensor": _string,
            "weights": _file(".safetensors"),
        },
        check=_check_merge,
    ),
    "quantize_nvfp4": Operation(
        required={
            "count": _positive_int,
            "down": _string,
            "down_shape": _shape,
            "fused_shard": _file(".safetensors"),
            "gate_up": _string,
            "gate_up_shape": _shape,
            "into": _carried,
            "layer": _string,
            "scales": _choice("max", "searched"),
            "shard": _file(".safetensors"),
        },
        optional={"max_mean_error": _fraction, "min_margin": _fraction},
        check=_check_quantize,
    ),
}

# The `quantized_layers` entry each quantize operation adds to both config files (ADR-0009).
QUANT_ENTRIES: dict[str, dict[str, Any]] = {
    "quantize_nvfp4": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
}
# Where each config file holds its `quantized_layers` table (ADR-0009).
QUANT_CONFIGS = {
    "config.json": ("quantization_config", "quantized_layers"),
    "hf_quant_config.json": ("quantization", "quantized_layers"),
}


def _known_keys(table: dict[str, Any], required: set[str], allowed: set[str], where: str) -> None:
    prefix = f"{where}." if where else ""
    for key in table:
        if key not in allowed:
            raise MalformedInput(f"{prefix}{key}: unknown key")
    missing = sorted(required - table.keys())
    if missing:
        raise MalformedInput(f"{prefix}{missing[0]}: missing")


def _repo(value: Any, where: str) -> str:
    if not isinstance(value, str) or not REPO.fullmatch(value):
        raise MalformedInput(f"{where}: must be a Hugging Face repository such as org/name")
    return value


def _revision(value: Any, where: str) -> str:
    if not isinstance(value, str) or not REVISION.fullmatch(value):
        raise MalformedInput(f"{where}: must be a full commit revision, 40 lowercase hexadecimal characters")
    return value


def _hash(value: Any, where: str) -> str | None:
    """A sha256, or None for `""`, which marks a hash `pin` or `lock` has yet to write."""
    if value == "":
        return None
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise MalformedInput(f"{where}: must be a sha256, 64 lowercase hexadecimal characters")
    return value


def _table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise MalformedInput(f"{where}: must be a table")
    return value


def _load_source(sid: str, value: Any) -> Source:
    where = f"sources.{sid}"
    if not SOURCE_ID.fullmatch(sid):
        raise MalformedInput(f"{where}: a source name holds only letters, digits, - and _")
    table = _table(value, where)
    _known_keys(table, {"files", "repo", "revision"}, {"carry", "files", "repo", "revision"}, where)
    carry = table.get("carry", False)
    if not isinstance(carry, bool):
        raise MalformedInput(f"{where}.carry: must be true or false")
    files = _table(table["files"], f"{where}.files")
    if not files:
        raise MalformedInput(f"{where}.files: names no file")
    checked: dict[str, str | None] = {}
    for path, digest in files.items():
        key = f'{where}.files."{path}"'
        check_relative(path, key)
        checked[path] = _hash(digest, key)
    return Source(
        sid, _repo(table["repo"], f"{where}.repo"), _revision(table["revision"], f"{where}.revision"), carry, checked
    )


def _load_step(number: int, value: Any, sources: dict[str, Source]) -> Step:
    where = f"steps[{number}]"
    table = _table(value, where)
    op = table.get("op")
    if op is None:
        raise MalformedInput(f"{where}.op: missing")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise MalformedInput(f"{where}.op: unknown operation {op!r}; known: {', '.join(sorted(OPERATIONS))}")
    operation = OPERATIONS[op]
    params = {key: v for key, v in table.items() if key != "op"}
    _known_keys(params, set(operation.required), set(operation.required) | set(operation.optional), where)
    checked = {}
    for key, v in params.items():
        check = operation.required.get(key) or operation.optional[key]
        checked[key] = check(v, f"{where}.{key}", sources)
    if operation.check:
        operation.check(checked, where, sources)
    return Step(number, op, checked)


def parse(text: str, *, pinned: bool = True) -> Recipe:
    """Parse and check a recipe. With `pinned`, every source file must have its sha256 (`pin` passes False)."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise MalformedInput(f"recipe: not valid TOML ({error})") from None
    except RecursionError:
        # tomllib parses nested arrays and inline tables recursively and sets no depth limit
        raise MalformedInput("recipe: arrays or tables nested too deeply") from None

    _known_keys(doc, {"format", "name", "sources"}, {"format", "name", "outputs", "sources", "steps"}, "")
    if not is_int(doc["format"]) or doc["format"] != FORMAT:
        raise MalformedInput(f"format: must be {FORMAT}; this checkpointsmith reads format {FORMAT}")
    name = _string(doc["name"], "name", {})

    raw_sources = _table(doc["sources"], "sources")
    if not raw_sources:
        raise MalformedInput("sources: names no source")
    sources = {sid: _load_source(sid, value) for sid, value in raw_sources.items()}
    if pinned:
        for source in sources.values():
            for path, digest in source.files.items():
                if digest is None:
                    raise MalformedInput(f'sources.{source.id}.files."{path}": no sha256; run checkpointsmith pin')

    raw_steps = doc.get("steps", [])
    if not isinstance(raw_steps, list):
        raise MalformedInput("steps: must be an array of tables ([[steps]])")
    steps = tuple(_load_step(number, value, sources) for number, value in enumerate(raw_steps, start=1))

    carried: dict[str, str] = {}
    for source in sources.values():
        if source.carry:
            for path in source.files:
                if path in carried:
                    raise MalformedInput(f'sources.{source.id}.files."{path}": also carried from {carried[path]}')
                carried[path] = f"sources.{source.id}"
    layers: dict[str, str] = {}
    for step in steps:
        shard = step.params.get("shard")
        if shard is not None and shard in carried:
            raise MalformedInput(f"{step.where}.shard: {shard!r} is also written by {carried[shard]}")
        if shard is not None:
            carried[shard] = step.where
        if step.op in QUANT_ENTRIES:
            layer = step.params["layer"]
            if layer in layers:
                raise MalformedInput(f"{step.where}.layer: {layer!r} is also quantized by {layers[layer]}")
            layers[layer] = step.where
    # a file cannot also be a directory of the output: refused here, not when the build writes it
    for path in sorted(carried):
        parent = posixpath.dirname(path)
        while parent:
            if parent in carried:
                owner = carried[path]
                key = f"{owner}.shard" if owner.startswith("steps[") else f'{owner}.files."{path}"'
                raise MalformedInput(f"{key}: lies under {parent!r}, an output file of {carried[parent]}")
            parent = posixpath.dirname(parent)

    recipe = Recipe(name, sources, steps)
    expected = set(recipe.output_files())
    if not expected:
        raise MalformedInput("sources: no source is carried and no step writes a file")
    outputs: dict[str, str | None] = {}
    for path, digest in _table(doc.get("outputs", {}), "outputs").items():
        key = f'outputs."{path}"'
        check_relative(path, key)
        if path not in expected:
            raise MalformedInput(f"{key}: not a file this recipe writes")
        outputs[path] = _hash(digest, key)
    return Recipe(name, sources, steps, outputs)


def load(path: Path, *, pinned: bool = True) -> Recipe:
    """Read and parse the recipe at `path`, a command-line argument."""
    return parse(read_text(path), pinned=pinned)


def read_text(path: Path) -> str:
    try:
        data = path.read_bytes()
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        raise UsageError(f"{path}: no such recipe file") from None
    except OSError as error:
        raise EnvironmentFailure(f"{path}: cannot read the recipe ({error.strerror})") from None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise MalformedInput("recipe: not UTF-8") from None


def replace_text(path: Path, text: str) -> None:
    """Write `text` to `path` through a temporary file beside it, so an interrupted run leaves the old recipe."""
    tmp = path.with_name(f".{path.name}.partial")
    try:
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, path)
    except OSError as error:
        raise EnvironmentFailure(f"{path}: cannot write the recipe ({error.strerror})") from None
    finally:
        tmp.unlink(missing_ok=True)
