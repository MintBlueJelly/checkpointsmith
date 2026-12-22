"""R-11: the streaming writer gives the pinned `safetensors` library's bytes, one tensor at a time."""

import math
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from safetensors import TensorSpec, serialize
from support import run_for_peak_memory

from checkpointsmith import writer
from checkpointsmith.errors import Failure
from checkpointsmith.shards import DTYPE_SIZES

# the library's names for the dtypes of the safetensors format
LIBRARY = {
    "BF16": "bfloat16",
    "BOOL": "bool",
    "F16": "float16",
    "F32": "float32",
    "F64": "float64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "I8": "int8",
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "U8": "uint8",
}


class Data:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.nbytes = len(data)

    def chunks(self) -> Iterator[bytes]:
        for start in range(0, len(self.data), 5):
            yield self.data[start : start + 5]


def library(entries: list[tuple[str, str, tuple[int, ...], bytes]], metadata: dict[str, str] | None = None) -> bytes:
    buffers = [np.frombuffer(data, dtype=np.uint8).copy() for _, _, _, data in entries]
    specs = {
        name: TensorSpec(dtype=LIBRARY[dtype], shape=list(shape), data_ptr=buffer.ctypes.data, data_len=len(data))
        for (name, dtype, shape, data), buffer in zip(entries, buffers, strict=True)
    }
    return bytes(serialize(specs, metadata))


def ours(
    entries: list[tuple[str, str, tuple[int, ...], bytes]], tmp_path: Path, metadata: dict[str, str] | None = None
) -> bytes:
    path = tmp_path / "shard.safetensors"
    with open(path, "wb") as f:
        writer.write(f, [writer.Entry(n, d, s, Data(data)) for n, d, s, data in entries], "shard", metadata)
    return path.read_bytes()


def random_entries(seed: int) -> list[tuple[str, str, tuple[int, ...], bytes]]:
    rng = np.random.default_rng(seed)
    names = [
        "a",
        "b.weight",
        "mtp.layers.0.mlp.experts.10.up_proj.weight",
        "mtp.layers.0.mlp.experts.9.weight",
        "é",
        "Z",
    ]
    result = []
    for name in rng.permutation(names):
        dtype = str(rng.choice(sorted(DTYPE_SIZES)))
        shape = tuple(int(d) for d in rng.integers(0, 4, size=int(rng.integers(0, 3))))
        data = rng.integers(0, 256, size=math.prod(shape) * DTYPE_SIZES[dtype], dtype=np.uint8).tobytes()
        result.append((str(name), dtype, shape, data))
    return result


@pytest.mark.parametrize("seed", range(20))
def test_r11_a_written_shard_equals_the_librarys_bytes(seed: int, tmp_path: Path) -> None:
    entries = random_entries(seed)
    assert ours(entries, tmp_path) == library(entries)


@pytest.mark.parametrize(
    "metadata",
    [{}, {"format": "pt"}, {"": ""}, {'é"\\\x01\x1f\x7f\u2028': "x\ty\n\U0001f600 /"}],
    ids=["empty", "format", "empty-strings", "escapes"],
)
@pytest.mark.parametrize("seed", range(3))
def test_r11_a_single_key_metadata_equals_the_librarys_bytes(
    seed: int, metadata: dict[str, str], tmp_path: Path
) -> None:
    entries = random_entries(seed)
    assert ours(entries, tmp_path, metadata) == library(entries, metadata)


def test_r11_metadata_of_two_keys_is_refused() -> None:
    # the library writes them in an order that changes from run to run
    with pytest.raises(Failure, match="__metadata__ has 2 keys"):
        writer.header([writer.Entry("a", "U8", (1,), Data(b"a"))], {"a": "1", "b": "2"})


def test_r11_every_dtype_sorts_as_the_library_sorts_it(tmp_path: Path) -> None:
    entries = [
        (f"{side}_{dtype}", dtype, (2,), bytes(2 * DTYPE_SIZES[dtype])) for dtype in DTYPE_SIZES for side in "ba"
    ]
    assert ours(entries, tmp_path) == library(entries)
    assert sorted(writer.DTYPE_ORDER) == sorted(DTYPE_SIZES)


def test_r11_a_source_with_the_wrong_byte_count_is_refused(tmp_path: Path) -> None:
    with open(tmp_path / "shard", "wb") as f, pytest.raises(Failure, match="has 3 bytes, its shape and dtype 4"):
        writer.write(f, [writer.Entry("a", "F32", (1,), Data(b"abc"))], "shard")


def test_r11_a_tensor_named_twice_is_refused() -> None:
    with pytest.raises(Failure, match="names a tensor twice"):
        writer.header([writer.Entry("a", "U8", (1,), Data(b"a")), writer.Entry("a", "U8", (1,), Data(b"b"))])


MEMORY_SCRIPT = """
import resource, sys
from checkpointsmith import writer

TENSOR = 4 * 1024 * 1024

class Fill:
    nbytes = TENSOR
    def __init__(self, value):
        self.value = value
    def chunks(self):
        yield bytes([self.value]) * TENSOR

entries = [writer.Entry(f"t.{i:03d}", "U8", (TENSOR,), Fill(i)) for i in range(128)]
with open(sys.argv[1], "wb") as f:
    writer.write(f, entries, "shard")
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
"""


def test_r11_peak_memory_follows_the_largest_tensor_not_the_shard(tmp_path: Path) -> None:
    # 128 tensors of 4 MiB: a writer that held the shard would take 512 MiB
    path = tmp_path / "big.safetensors"
    result = run_for_peak_memory([sys.executable, "-c", MEMORY_SCRIPT, str(path)])
    assert result.returncode == 0, result.stderr
    assert path.stat().st_size > 512 * 1024 * 1024
    assert int(result.stdout) < 160, result.stdout  # as the build test bounds a 512 MiB graft
