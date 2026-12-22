"""The streaming shard writer (R-11, ADR-0009): the `safetensors` library's bytes, one tensor at a time.

The library (`safetensors` 0.8.0, `serialize`) orders tensors by dtype, in the order of DTYPE_ORDER,
then by name; writes each header entry as compact JSON with the keys `dtype`, `shape`,
`data_offsets`; and pads the header with spaces to a multiple of 8 bytes. The header follows from
the tensors' names, dtypes and shapes alone, so it is written first and every tensor's bytes are
asked for, and written, one tensor after the other. A `__metadata__` object, where there is one,
comes first, written the same way. The library writes its keys in a hash map's order, which changes
from run to run, so this writer takes at most one key, whose bytes do not depend on that order.
"""

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO, Protocol

from checkpointsmith.errors import Failure
from checkpointsmith.shards import DTYPE_SIZES

# The library sorts by its dtype enumeration in descending order: wider types first.
DTYPE_ORDER = ["U64", "I64", "F64", "F32", "U32", "I32", "BF16", "F16", "U16", "I16", "F8_E4M3", "F8_E5M2"]
DTYPE_ORDER += ["I8", "U8", "BOOL"]


class Source(Protocol):
    """The bytes of one tensor, produced when the writer reaches it."""

    nbytes: int

    def chunks(self) -> Iterator[bytes]: ...


@dataclass(frozen=True)
class Entry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    source: Source

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * DTYPE_SIZES[self.dtype]


def order(entries: list[Entry]) -> list[Entry]:
    """The entries in the order the library writes them."""
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        raise Failure("a shard names a tensor twice")
    return sorted(entries, key=lambda e: (DTYPE_ORDER.index(e.dtype), e.name.encode("utf-8")))


def header(entries: list[Entry], metadata: dict[str, str] | None = None) -> bytes:
    """The length prefix and the header of a shard of `entries` and `metadata`, as the library writes them."""
    doc: dict[str, object] = {}
    if metadata is not None:
        if len(metadata) > 1:
            raise Failure(
                f"__metadata__ has {len(metadata)} keys, whose order the library varies from run to run; "
                "at most one is written"
            )
        doc["__metadata__"] = dict(metadata)
    position = 0
    for entry in order(entries):
        doc[entry.name] = {
            "dtype": entry.dtype,
            "shape": list(entry.shape),
            "data_offsets": [position, position + entry.nbytes],
        }
        position += entry.nbytes
    raw = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw


def write(f: BinaryIO, entries: list[Entry], what: str, metadata: dict[str, str] | None = None) -> str:
    """Write the shard to `f`; return its sha256. Each source must yield exactly its tensor's bytes."""
    digest = hashlib.sha256()

    def put(data: bytes) -> None:
        f.write(data)
        digest.update(data)

    put(header(entries, metadata))
    for entry in order(entries):
        if entry.source.nbytes != entry.nbytes:
            raise Failure(f"{what}: {entry.name!r} has {entry.source.nbytes} bytes, its shape and dtype {entry.nbytes}")
        written = 0
        for chunk in entry.source.chunks():
            written += len(chunk)
            if written > entry.nbytes:
                raise Failure(f"{what}: the bytes for {entry.name!r} exceed its {entry.nbytes} bytes")
            put(chunk)
        if written != entry.nbytes:
            raise Failure(f"{what}: {written} bytes for {entry.name!r}, which has {entry.nbytes}")
    return digest.hexdigest()
