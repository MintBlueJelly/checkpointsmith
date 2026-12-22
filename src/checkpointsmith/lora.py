"""The lm_head LoRA merge (R-2, R-14) in the arithmetic of ADR-0008.

Per row chunk: a float32 accumulator of zeros; for k = 0 … r-1 in order, the accumulator plus
`B[:, k] * A[k, :]`; then `W` (BF16 widened) plus `s` times the accumulator, `s` being `alpha / r` in
float64 rounded to float32; then rounding to BF16, nearest with ties to even. Every product of two
BF16 values is exact in float32, and NumPy computes each product and each sum as its own correctly
rounded operation, so the result is the same on every host (ADR-0004). The chunk size changes nothing.
"""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from checkpointsmith import strictjson
from checkpointsmith.errors import Failure, MalformedInput
from checkpointsmith.layout import CHUNK, Checkpoint, Provider, TensorBytes
from checkpointsmith.recipe import Step
from checkpointsmith.shards import Shard

EXPONENT_F32 = 0x7F800000
EXPONENT_BF16 = 0x7F80
# Adapter settings that change the formula above, each with the value that leaves it unchanged;
# an absent key means the unchanged value.
UNCHANGED = {
    "alpha_pattern": {},
    "bias": "none",
    "fan_in_fan_out": False,
    "modules_to_save": None,
    "rank_pattern": {},
    "use_dora": False,
    "use_rslora": False,
}


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """BF16 bit patterns (uint16) widened exactly to float32."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(values: np.ndarray) -> np.ndarray:
    """Finite float32 values rounded to BF16 bit patterns, nearest with ties to even, little-endian as written."""
    bits = values.view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _all_finite(bits: np.ndarray, exponent: int) -> bool:
    # A value is not finite when its exponent bits are all set. The maximum of these non-negative
    # integers is the one reduction ADR-0004 allows, and it does not depend on the order.
    return bool(np.max(bits & exponent) != exponent)


def merge_rows(w: np.ndarray, a: np.ndarray, b: np.ndarray, scale: np.float32) -> np.ndarray:
    """Merged BF16 rows: `w` uint16 [n, columns], `a` float32 [r, columns], `b` float32 [n, r]."""
    acc = np.zeros(w.shape, dtype=np.float32)
    # an overflow gives infinity, which the check below refuses; NumPy's warning would only repeat it
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(a.shape[0]):
            acc += b[:, k : k + 1] * a[k]
        merged = bf16_to_f32(w) + scale * acc
    if not _all_finite(merged.view(np.uint32), EXPONENT_F32):
        raise Failure("the merged lm_head holds a value that is not finite")
    out = f32_to_bf16(merged)
    if not _all_finite(out, EXPONENT_BF16):
        raise Failure("the merged lm_head holds a value that is not finite after rounding to BF16")
    return out


def scale_of(alpha: float, rank: int) -> np.float32:
    """`alpha / r` in float64, rounded to float32 (ADR-0008)."""
    return np.float32(alpha / rank)


class Merged:
    """The merged tensor's bytes, computed row chunk by row chunk from the bytes it replaces."""

    def __init__(self, previous: Provider, a: np.ndarray, b: np.ndarray, scale: np.float32, step: int) -> None:
        self.previous = previous
        self.a, self.b, self.scale = a, b, scale
        self.rows, self.columns = b.shape[0], a.shape[1]
        self.nbytes = self.rows * self.columns * 2
        self.step = step
        # the float32 accumulator of one chunk takes about CHUNK bytes
        self.chunk_rows = max(1, CHUNK // (self.columns * 4))

    def _rows(self, lo: int, hi: int) -> bytes:
        row = self.columns * 2
        w = np.frombuffer(self.previous.read(lo * row, hi * row), dtype="<u2").reshape(hi - lo, self.columns)
        return merge_rows(w, self.a, self.b[lo:hi], self.scale).tobytes()

    def chunks(self) -> Iterator[bytes]:
        for lo in range(0, self.rows, self.chunk_rows):
            yield self._rows(lo, min(lo + self.chunk_rows, self.rows))

    def read(self, start: int, stop: int) -> bytes:
        row = self.columns * 2
        lo, hi = start // row, -(-stop // row)
        data = b"".join(self._rows(i, min(i + self.chunk_rows, hi)) for i in range(lo, hi, self.chunk_rows))
        return data[start - lo * row : stop - lo * row]


def check_config(config: Any, step: Step, what: str) -> None:
    """Refuse an adapter configuration that is not a plain LoRA on the target alone with the step's rank and alpha."""
    where = step.where
    if not isinstance(config, dict):
        raise MalformedInput(f"{what}: not a JSON object")
    if config.get("peft_type", "LORA") != "LORA":
        raise Failure(f"{where}: {what} is a {config['peft_type']!r} adapter, not LORA")
    if config.get("target_modules") != ["lm_head"]:
        raise Failure(f'{where}: {what} targets {config.get("target_modules")!r}; only ["lm_head"] is merged')
    for key, unchanged in sorted(UNCHANGED.items()):
        value = config.get(key, unchanged)
        if value != unchanged or type(value) is not type(unchanged):
            raise Failure(f"{where}: {what} sets {key} = {value!r}, which this merge does not apply")
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if not strictjson.is_int(rank) or rank != step.params["rank"]:
        raise Failure(f"{where}.rank: {what} has r = {rank!r}, the step asserts {step.params['rank']}")
    if not (strictjson.is_int(alpha) or isinstance(alpha, float)) or alpha != step.params["alpha"]:
        raise Failure(f"{where}.alpha: {what} has lora_alpha = {alpha!r}, the step asserts {step.params['alpha']}")


def _factor(shard: Shard, suffix: str, shape: tuple[int, int], step: Step) -> np.ndarray:
    names = [name for name in shard.tensors if name.endswith(suffix)]
    if len(names) != 1:
        raise Failure(f"{step.where}: {shard.what} must hold one tensor ending in {suffix}, holds {len(names)}")
    tensor = shard.tensors[names[0]]
    if tensor.dtype != "BF16" or tensor.shape != shape:
        raise Failure(
            f"{step.where}: {shard.what}: {names[0]!r} is {tensor.dtype} {list(tensor.shape)}, "
            f"the merge needs BF16 {list(shape)}"
        )
    return bf16_to_f32(np.frombuffer(shard.read(names[0]), dtype="<u2")).reshape(shape)


def plan(
    step: Step, into: Checkpoint, adapter: Checkpoint, replaced: dict[str, Provider], log: Callable[[str], None]
) -> None:
    """Check the adapter and the target, and set, in `replaced`, the merged bytes of the target tensor."""
    params = step.params
    what = f"{adapter.what}: {params['config']}"
    check_config(strictjson.loads(adapter.files[params["config"]].read_bytes(), what), step, what)

    name, rows, columns, rank = params["tensor"], params["shape"][0], params["shape"][1], params["rank"]
    if params["dtype"] != "BF16":
        raise Failure(f"{step.where}.dtype: the merge supports BF16, not {params['dtype']}")
    path, target = into.locate(name)
    if (target.dtype, target.shape) != (params["dtype"], (rows, columns)):
        raise Failure(
            f"{step.where}: {name!r} is {target.dtype} {list(target.shape)} in {into.what}, "
            f"the step asserts {params['dtype']} {[rows, columns]}"
        )
    weights = adapter.shard(params["weights"])
    if len(weights.tensors) != 2:
        raise Failure(
            f"{step.where}: {weights.what} holds {len(weights.tensors)} tensor(s); a LoRA of one target holds A and B"
        )
    a = _factor(weights, "lora_A.weight", (rank, columns), step)
    b = _factor(weights, "lora_B.weight", (rows, rank), step)
    previous = replaced.get(name) or TensorBytes(into.shard(path), name)
    replaced[name] = Merged(previous, a, b, scale_of(params["alpha"], rank), step.number)
    log(f"{step.where} merge_lora: {name} of {into.what} with {adapter.what}, r = {rank}, alpha = {params['alpha']}")
