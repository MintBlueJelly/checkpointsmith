"""Where the tensors of a checkpoint are: its index's `weight_map`, or the headers of its shards (ADR-0003).

A source may be a partial download, such as a donor of which a recipe declares only the shards it
grafts from. Its index then names shards the recipe does not declare; that is refused only for a
tensor a step uses. Every shard is opened, and its header checked, on first use.
"""

import posixpath
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol

from checkpointsmith import strictjson
from checkpointsmith.errors import MalformedInput
from checkpointsmith.paths import check_relative
from checkpointsmith.shards import Shard, Tensor

INDEX_SUFFIX = ".safetensors.index.json"
# The most bytes one read takes; reads stay this small so memory follows what a step rewrites (C-3).
CHUNK = 8 * 1024 * 1024


class Provider(Protocol):
    """The bytes a tensor will have in the output; `step` is the step that set them."""

    nbytes: int
    step: int

    def read(self, start: int, stop: int) -> bytes: ...

    def chunks(self) -> Iterator[bytes]: ...


class TensorBytes:
    """A tensor's bytes as they are in an open shard."""

    def __init__(self, shard: Shard, name: str, step: int = 0) -> None:
        self.shard = shard
        self.name = name
        self.nbytes = shard.tensors[name].nbytes
        self.step = step

    def read(self, start: int, stop: int) -> bytes:
        return self.shard.read(self.name, start, stop)

    def chunks(self) -> Iterator[bytes]:
        return self.shard.chunks(self.name, CHUNK)


class Checkpoint:
    """The safetensors tensors among `files` (relative path -> file); `what` names it in messages.

    Shards stay open until `stack` closes.
    """

    def __init__(self, what: str, files: dict[str, Path], stack: ExitStack) -> None:
        self.what = what
        self.files = files
        self._stack = stack
        self._shards: dict[str, Shard] = {}
        self._index: dict[str, str] | None = None
        self._index_path = ""

    def shard(self, path: str) -> Shard:
        """The open shard at `path`, which must be one of the files."""
        if path not in self._shards:
            if path not in self.files:
                raise MalformedInput(f"{self.what}: {path!r} is not a file the recipe declares")
            self._shards[path] = self._stack.enter_context(Shard(self.files[path], f"{self.what}: {path}"))
        return self._shards[path]

    def index(self) -> dict[str, str]:
        """Every tensor name -> the path of the shard that holds it, in the order the index or headers list them."""
        if self._index is None:
            indexes = sorted(p for p in self.files if p.endswith(INDEX_SUFFIX))
            if len(indexes) > 1:
                raise MalformedInput(f"{self.what}: declares more than one index ({', '.join(indexes)})")
            self._index = self._from_index(indexes[0]) if indexes else self._from_headers()
        return self._index

    def names(self) -> list[str]:
        return sorted(self.index())

    def locate(self, name: str) -> tuple[str, Tensor]:
        """The shard path and header entry of tensor `name`; refused if the index and the shard disagree."""
        path = self.index().get(name)
        if path is None:
            raise MalformedInput(f"{self.what}: holds no tensor {name!r}")
        if path not in self.files:
            raise MalformedInput(
                f"{self.what}: {self._index_path} maps {name!r} to {path!r}, not a file the recipe declares"
            )
        tensor = self.shard(path).tensors.get(name)
        if tensor is None:
            raise MalformedInput(f"{self.what}: {self._index_path} maps {name!r} to {path!r}, which does not hold it")
        return path, tensor

    def _from_index(self, index: str) -> dict[str, str]:
        self._index_path = index
        doc = strictjson.loads(self.files[index].read_bytes(), f"{self.what}: {index}")
        weight_map = doc.get("weight_map") if isinstance(doc, dict) else None
        if not isinstance(weight_map, dict):
            raise MalformedInput(f"{self.what}: {index} has no weight_map object")
        folder = posixpath.dirname(index)
        result = {}
        for name, shard in weight_map.items():
            check_relative(shard, f"{self.what}: {index}: weight_map[{name!r}]")
            result[name] = posixpath.join(folder, shard)
        return result

    def _from_headers(self) -> dict[str, str]:
        self._index_path = "its shards"
        result: dict[str, str] = {}
        for path in sorted(p for p in self.files if p.endswith(".safetensors")):
            for name in self.shard(path).tensors:
                if name in result:
                    raise MalformedInput(f"{self.what}: tensor {name!r} is in {result[name]!r} and {path!r}")
                result[name] = path
        return result
