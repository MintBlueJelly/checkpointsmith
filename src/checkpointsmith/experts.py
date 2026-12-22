"""The quantize step on fused experts (R-19, R-20; ADR-0009).

A step takes a layer's fused BF16 experts, `gate_up` [experts, rows, columns] with gate in the first
half of the rows and `down` [experts, rows, columns], splits them per expert into `gate_proj`,
`up_proj` and `down_proj`, and quantizes each to NVFP4 weight-only (`weight`, `weight_scale`,
`weight_scale_2`; gate and up of an expert share `weight_scale_2`). The new tensors go into the
step's shard; `fused_shard`, the shard that holds both fused tensors, is rewritten without them;
`config.json`, `hf_quant_config.json` and the index are rewritten with the layer's
`quantized_layers` entry and the new tensors.

Everything a header, a config or the index can tell is checked when the step is planned, before the
output exists. The quantization runs when the writer reaches each tensor. A searched NVFP4 scale is
computed with its `weight_scale` and kept until its `weight` is written, so a tensor is searched
once and memory holds one tensor and the scale codes.
"""

import posixpath
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

from checkpointsmith import quantizers
from checkpointsmith.documents import Document
from checkpointsmith.errors import Failure, MalformedInput
from checkpointsmith.layout import INDEX_SUFFIX, Checkpoint, Provider, TensorBytes
from checkpointsmith.lora import bf16_to_f32
from checkpointsmith.recipe import QUANT_CONFIGS, QUANT_ENTRIES, Step
from checkpointsmith.writer import Entry

Log = Callable[[str], None]
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


@dataclass
class Changes:
    """What the quantize steps change in one carried source, beyond the bytes of tensors it keeps."""

    removed: dict[str, int] = field(default_factory=dict)  # tensor -> the step that removed it
    shards: dict[str, list[Entry]] = field(default_factory=dict)  # a new shard -> its tensors
    documents: dict[str, Document] = field(default_factory=dict)  # a rewritten JSON file
    checks: list[Callable[[Log], None]] = field(default_factory=list)  # run after writing, before the rename

    def document(self, into: Checkpoint, path: str) -> Document:
        if path not in self.documents:
            if path not in into.files:
                raise Failure(f"{into.what}: declares no {path}, which a quantize step rewrites")
            self.documents[path] = Document(into.files[path], f"{into.what}: {path}")
        return self.documents[path]


class Computed:
    """A tensor's bytes, computed when the writer asks for them."""

    def __init__(self, nbytes: int, step: int, compute: Callable[[], bytes]) -> None:
        self.nbytes = nbytes
        self.step = step
        self._compute = compute

    def chunks(self) -> Iterator[bytes]:
        yield self._compute()

    def read(self, start: int, stop: int) -> bytes:
        return self._compute()[start:stop]


class Fused:
    """One fused BF16 tensor [experts, rows, columns], read one expert's rows at a time."""

    def __init__(self, name: str, provider: Provider, shape: tuple[int, ...]) -> None:
        self.name = name
        self.provider = provider
        self.experts, self.rows, self.columns = shape

    def matrix(self, expert: int, lo: int, hi: int) -> np.ndarray:
        row = self.columns * 2
        start = (expert * self.rows + lo) * row
        data = self.provider.read(start, start + (hi - lo) * row)
        w = bf16_to_f32(np.frombuffer(data, dtype="<u2")).reshape(hi - lo, self.columns)
        quantizers.check_finite(w, f"{self.name} expert {expert}")
        return w


@dataclass(frozen=True)
class Projection:
    """Rows `lo` to `hi` of one expert of a fused tensor."""

    expert: int
    name: str
    fused: Fused
    lo: int
    hi: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.hi - self.lo, self.fused.columns

    def matrix(self) -> np.ndarray:
        return self.fused.matrix(self.expert, self.lo, self.hi)


def _projections(gate_up: Fused, down: Fused) -> list[Projection]:
    """Every expert's projections, in the order the report lists them: by expert, then gate, up, down."""
    half = gate_up.rows // 2
    result = []
    for e in range(gate_up.experts):
        result.append(Projection(e, "gate_proj", gate_up, 0, half))
        result.append(Projection(e, "up_proj", gate_up, half, gate_up.rows))
        result.append(Projection(e, "down_proj", down, 0, down.rows))
    return result


def _f32_bytes(values: np.ndarray | np.float32) -> bytes:
    return values.astype("<f4").tobytes()


class Nvfp4:
    """The NVFP4 tensors of one step, and the errors it reports (ADR-0009, R-20)."""

    def __init__(self, step: Step, projections: list[Projection], log: Log) -> None:
        self.step = step
        self.projections = projections
        self.searched = step.params["scales"] == "searched"
        self.log = log
        self._global: dict[tuple[int, str], np.float32] = {}
        self._codes: dict[Projection, np.ndarray] = {}
        self.errors: dict[Projection, tuple[float, float]] = {}  # (searched or max, max)

    def global_scale(self, p: Projection) -> np.float32:
        """`weight_scale_2`: gate and up share the scale of the larger of their two maxima; down has its own."""
        key = (p.expert, "down_proj" if p.name == "down_proj" else "gate_up")
        if key not in self._global:
            group = [p] if p.name == "down_proj" else [q for q in self.projections if q.expert == p.expert][:2]
            amax = np.float32(0)
            for q in group:
                amax = np.maximum(amax, quantizers.abs_max(q.matrix()))
            try:
                self._global[key] = quantizers.nvfp4_global_scale(amax)
            except Failure as error:
                raise Failure(f"{self.step.where}: expert {p.expert} {key[1]}: {error}") from None
        return self._global[key]

    def scale_codes(self, p: Projection) -> np.ndarray:
        if p not in self._codes:
            w, g = p.matrix(), self.global_scale(p)
            most = quantizers.nvfp4_scales(w, g, quantizers.MAX_SCALING)
            max_error = quantizers.relative_error(quantizers.nvfp4_encode(w, g, most)[1], w)
            codes = most
            if self.searched:
                codes = quantizers.nvfp4_scales(w, g, quantizers.CANDIDATES)
            error = quantizers.relative_error(quantizers.nvfp4_encode(w, g, codes)[1], w)
            self._codes[p], self.errors[p] = codes, (error, max_error)
            name = f"{self.step.params['layer']}.{p.expert}.{p.name}"
            if self.searched:
                self.log(f"{self.step.where} {name}: searched {error * 100:.3f} %, max {max_error * 100:.3f} %")
            else:
                self.log(f"{self.step.where} {name}: max {max_error * 100:.3f} %")
        return self._codes[p]

    def weight(self, p: Projection) -> bytes:
        codes = self.scale_codes(p)
        del self._codes[p]
        packed, _ = quantizers.nvfp4_encode(p.matrix(), self.global_scale(p), codes)
        return packed.tobytes()

    def entries(self) -> list[Entry]:
        result = []
        number = self.step.number
        for p in self.projections:
            prefix = f"{self.step.params['layer']}.{p.expert}.{p.name}"
            rows, columns = p.shape
            result += [
                Entry(
                    f"{prefix}.weight",
                    "U8",
                    (rows, columns // 2),
                    Computed(rows * columns // 2, number, lambda p=p: self.weight(p)),
                ),
                Entry(
                    f"{prefix}.weight_scale",
                    "F8_E4M3",
                    (rows, columns // quantizers.GROUP),
                    Computed(rows * columns // quantizers.GROUP, number, lambda p=p: self.scale_codes(p).tobytes()),
                ),
                Entry(
                    f"{prefix}.weight_scale_2",
                    "F32",
                    (),
                    Computed(4, number, lambda p=p: _f32_bytes(self.global_scale(p))),
                ),
            ]
        return result

    def check(self, log: Log) -> None:
        """Report the means over every tensor and refuse when the recipe's bound does not hold (R-20)."""
        where, params = self.step.where, self.step.params
        if len(self.errors) != len(self.projections):
            raise Failure(f"internal: {where} has errors for {len(self.errors)} of {len(self.projections)} tensors")
        # unweighted means, summed in the report's order: by expert, then gate, up, down
        total, total_max = 0.0, 0.0
        for p in self.projections:
            total += self.errors[p][0]
            total_max += self.errors[p][1]
        mean, mean_max = total / len(self.projections), total_max / len(self.projections)
        count = len(self.projections)
        if not self.searched:
            log(f"{where} quantize_nvfp4: mean relative error {mean_max * 100:.3f} % (max scaling), {count} tensors")
            return
        log(
            f"{where} quantize_nvfp4: mean relative error {mean * 100:.3f} % searched, {mean_max * 100:.3f} % with max "
            f"scaling, over {count} tensors; margin {(mean_max - mean) * 100:.3f} points"
        )
        bound, margin = params.get("max_mean_error"), params.get("min_margin")
        if bound is None or margin is None:
            return
        if not mean <= bound:
            raise Failure(
                f"{where}.max_mean_error: the searched mean {mean * 100:.3f} % exceeds the bound of {bound * 100:g} %"
            )
        if not mean_max - mean >= margin:
            raise Failure(
                f"{where}.min_margin: the searched mean is {(mean_max - mean) * 100:.3f} points below max scaling, "
                f"the recipe asks for {margin * 100:g}"
            )
        points = f"{margin * 100:g} point" + ("" if margin * 100 == 1 else "s")
        log(f"{where} quantize_nvfp4: the bound holds (at most {bound * 100:g} %, at least {points} below max scaling)")


def _fused(step: Step, into: Checkpoint, key: str, replaced: dict[str, Provider], changes: Changes) -> Fused:
    name, shape = step.params[key], tuple(step.params[f"{key}_shape"])
    if name in changes.removed:
        raise Failure(f"{step.where}.{key}: {name!r} was removed by steps[{changes.removed[name]}]")
    path, tensor = into.locate(name)
    fused_shard = step.params["fused_shard"]
    if path != fused_shard:
        raise Failure(f"{step.where}.fused_shard: {name!r} lies in {path}, the step asserts {fused_shard}")
    if (tensor.dtype, tensor.shape) != ("BF16", shape):
        raise Failure(
            f"{step.where}.{key}_shape: {name!r} is {tensor.dtype} {list(tensor.shape)} in {into.what}, "
            f"the step asserts BF16 {list(shape)}"
        )
    return Fused(name, replaced.get(name) or TensorBytes(into.shard(path), name), shape)


def _index_path(into: Checkpoint, step: Step) -> str:
    indexes = sorted(p for p in into.files if p.endswith(INDEX_SUFFIX))
    if len(indexes) != 1:
        raise Failure(f"{step.where}: {into.what} must declare one *{INDEX_SUFFIX}, which the step rewrites")
    return indexes[0]


def plan(
    step: Step, into: Checkpoint, replaced: dict[str, Provider], changes: Changes, log: Callable[[str], None]
) -> None:
    """Check the step against `into` and record, in `changes`, the tensors, shard and documents it writes."""
    where, params = step.where, step.params
    gate_up = _fused(step, into, "gate_up", replaced, changes)
    down = _fused(step, into, "down", replaced, changes)
    if gate_up.experts != down.experts:
        raise Failure(f"{where}: gate_up has {gate_up.experts} experts, down has {down.experts}")
    if gate_up.rows % 2:
        raise Failure(f"{where}.gate_up_shape: {gate_up.rows} rows do not split into gate and up halves")
    for key, fused in (("gate_up_shape", gate_up), ("down_shape", down)):
        if fused.columns % quantizers.GROUP:
            raise Failure(f"{where}.{key}: NVFP4 needs columns in multiples of {quantizers.GROUP}, not {fused.columns}")
    projections = _projections(gate_up, down)
    quantizer = Nvfp4(step, projections, log)
    entries = quantizer.entries()
    if len(entries) != params["count"]:
        raise Failure(
            f"{where}.count: the step writes {len(entries)} tensors ({gate_up.experts} experts × 3 projections × "
            f"{len(entries) // max(len(projections), 1)}), the step asserts {params['count']}"
        )
    existing = set(into.names())
    clash = sorted(entry.name for entry in entries if entry.name in existing)
    if clash:
        raise Failure(f"{where}.layer: {into.what} already holds {clash[0]!r}")

    index_path = _index_path(into, step)
    folder = posixpath.dirname(index_path)
    if posixpath.dirname(params["shard"]) != folder:
        raise MalformedInput(f"{where}.shard: must lie beside {index_path}, which maps its tensors")
    for path, keys in QUANT_CONFIGS.items():
        table = changes.document(into, path).table(*keys)
        if params["layer"] in table:
            raise Failure(f"{where}.layer: {path} already has a quantized_layers entry {params['layer']!r}")
        table[params["layer"]] = dict(QUANT_ENTRIES[step.op])
    index = changes.document(into, index_path)
    weight_map = index.table("weight_map")
    removed_bytes = 0
    for fused in (gate_up, down):
        del weight_map[fused.name]
        changes.removed[fused.name] = step.number
        removed_bytes += fused.provider.nbytes
    shard = posixpath.relpath(params["shard"], folder) if folder else params["shard"]
    for entry in sorted(entries, key=lambda e: e.name):
        weight_map[entry.name] = shard
    metadata = index.doc.get("metadata")
    if isinstance(metadata, dict) and "total_size" in metadata:
        if not isinstance(metadata["total_size"], int) or isinstance(metadata["total_size"], bool):
            raise MalformedInput(f"{index.what}: metadata.total_size is not an integer")
        for entry in entries:
            metadata["total_size"] += entry.nbytes
        metadata["total_size"] -= removed_bytes

    changes.shards[params["shard"]] = entries
    changes.checks.append(quantizer.check)
    log(
        f"{where} {step.op}: {gate_up.experts} experts of {params['layer']} from {gate_up.name} and {down.name}, "
        f"{len(entries)} tensors into {params['shard']}, {params['scales']} scales"
    )
