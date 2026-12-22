"""Own safetensors reader: header checks and byte-range access (ADR-0002, ADR-0003 § Headers).

A shard is a little-endian u64 header length N, N bytes of JSON, then the tensor data. The header
is checked in full before any tensor byte is read, and tensor bytes are read with bounded reads,
never by mapping the file, so the memory a read takes is the size asked for.
"""

import math
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Self

from checkpointsmith import strictjson
from checkpointsmith.errors import MalformedInput

MAX_HEADER = 100 * 1024 * 1024
# Shape entries, offsets and byte lengths must fit a signed 64-bit integer, which NumPy needs to
# make an array of the shape; Python's own integers would take any size.
MAX_INT = 2**63 - 1

# Element size in bytes per dtype. Sub-byte dtypes are left out: their byte length is not a whole
# multiple of the element count, and no checkpoint a recipe uses stores one.
DTYPE_SIZES = {
    "BF16": 2,
    "BOOL": 1,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
    "I8": 1,
    "U16": 2,
    "U32": 4,
    "U64": 8,
    "U8": 1,
}

ENTRY_KEYS = {"data_offsets", "dtype", "shape"}


@dataclass(frozen=True)
class Tensor:
    """One header entry. `begin` and `end` count from the start of the data section."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


@dataclass(frozen=True)
class Header:
    """A checked header. `tensors` keeps the header's key order; `raw` is the header bytes as stored."""

    tensors: dict[str, Tensor]
    metadata: dict[str, str] | None
    data_start: int
    raw: bytes

    @property
    def data_size(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())


def _non_negative_ints(value: object, length: int | None) -> bool:
    return (
        isinstance(value, list)
        and (length is None or len(value) == length)
        and all(strictjson.is_int(v) and 0 <= v <= MAX_INT for v in value)
    )


def _encodes(text: str) -> bool:
    """False for a string holding a lone surrogate, which JSON's `\\ud800` escape allows and UTF-8 cannot hold."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def parse_header(raw: bytes, file_size: int, what: str) -> Header:
    """Check `raw` (the header bytes, without the length prefix) against a file of `file_size` bytes."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise MalformedInput(f"{what}: header is not UTF-8") from None
    obj = strictjson.loads(text, f"{what}: header")
    if not isinstance(obj, dict):
        raise MalformedInput(f"{what}: header is not a JSON object")

    metadata = None
    tensors: dict[str, Tensor] = {}
    for name, entry in obj.items():
        if not _encodes(name):
            raise MalformedInput(f"{what}: name {name!r} is not valid UTF-8")
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(isinstance(v, str) for v in entry.values()):
                raise MalformedInput(f"{what}: __metadata__ is not an object of strings")
            if not all(_encodes(k) and _encodes(v) for k, v in entry.items()):
                raise MalformedInput(f"{what}: __metadata__ holds a string that is not valid UTF-8")
            metadata = entry
            continue
        where = f"{what}: tensor {name!r}"
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            raise MalformedInput(f"{where}: entry must hold exactly dtype, shape and data_offsets")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
            raise MalformedInput(f"{where}: dtype {dtype!r} is not supported")
        if not _non_negative_ints(shape, None):
            raise MalformedInput(f"{where}: shape must be a list of non-negative integers below 2**63")
        # a zero-size tensor's other dimensions must still fit, or NumPy refuses the shape
        if math.prod(d for d in shape if d) * DTYPE_SIZES[dtype] > MAX_INT:
            raise MalformedInput(f"{where}: shape describes more than 2**63 - 1 bytes")
        if not _non_negative_ints(offsets, 2) or offsets[0] > offsets[1]:
            raise MalformedInput(f"{where}: data_offsets must be two non-negative integers below 2**63, begin <= end")
        if math.prod(shape) * DTYPE_SIZES[dtype] != offsets[1] - offsets[0]:
            raise MalformedInput(f"{where}: shape and dtype do not match the byte length of data_offsets")
        tensors[name] = Tensor(name, dtype, tuple(shape), offsets[0], offsets[1])

    data_size = file_size - 8 - len(raw)
    position = 0
    for tensor in sorted(tensors.values(), key=lambda t: (t.begin, t.end)):
        if tensor.begin < position:
            raise MalformedInput(f"{what}: tensor {tensor.name!r} overlaps the tensor before it")
        if tensor.begin > position:
            raise MalformedInput(f"{what}: gap before tensor {tensor.name!r}")
        position = tensor.end
    if position != data_size:
        raise MalformedInput(f"{what}: tensor data ends at byte {position} of a {data_size}-byte data section")
    return Header(tensors, metadata, 8 + len(raw), raw)


def read_header(f: BinaryIO, file_size: int, what: str) -> Header:
    """Read and check the header of the open shard `f`, which is `file_size` bytes long."""
    f.seek(0)
    prefix = f.read(8)
    if len(prefix) < 8:
        raise MalformedInput(f"{what}: shorter than a safetensors header length")
    length = int.from_bytes(prefix, "little")
    if length > MAX_HEADER:
        raise MalformedInput(f"{what}: header length {length} exceeds {MAX_HEADER} bytes")
    if length > file_size - 8:
        raise MalformedInput(f"{what}: header length {length} exceeds the file")
    raw = f.read(length)
    if len(raw) != length:
        raise MalformedInput(f"{what}: file ended inside the header")
    return parse_header(raw, file_size, what)


class Shard:
    """An open safetensors file whose header has been checked; use as a context manager."""

    def __init__(self, path: Path, what: str | None = None) -> None:
        self.path = path
        self.what = what or path.name
        self._file = open(path, "rb")  # closed by close() or __exit__
        try:
            self.size = os.fstat(self._file.fileno()).st_size
            self.header = read_header(self._file, self.size, self.what)
        except BaseException:
            self._file.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._file.close()

    @property
    def tensors(self) -> dict[str, Tensor]:
        return self.header.tensors

    def read(self, name: str, start: int = 0, stop: int | None = None) -> bytes:
        """Bytes `start` to `stop` of tensor `name`'s data (all of it by default)."""
        tensor = self.header.tensors[name]
        stop = tensor.nbytes if stop is None else stop
        if not 0 <= start <= stop <= tensor.nbytes:
            raise ValueError(f"range {start}:{stop} outside tensor {name!r} of {tensor.nbytes} bytes")
        self._file.seek(self.header.data_start + tensor.begin + start)
        data = self._file.read(stop - start)
        if len(data) != stop - start:
            raise MalformedInput(f"{self.what}: file ended inside tensor {name!r}")
        return data

    def chunks(self, name: str, size: int) -> Iterator[bytes]:
        """Tensor `name`'s data in pieces of at most `size` bytes, in order."""
        nbytes = self.header.tensors[name].nbytes
        for start in range(0, nbytes, size):
            yield self.read(name, start, min(start + size, nbytes))
