"""JSON files rewritten in their source's format (ADR-0009 § JSON files).

The format is read from the source: the indentation of its first indented line, or none, and
whether it ends with a newline. Keys stay in their order, new keys go at the end of their object,
and non-ASCII characters are written as they are. A file that Python's `json` would not write back
byte for byte in that format, unchanged, is refused, so a rewrite changes only what a step adds or
removes.
"""

import json
from pathlib import Path
from typing import Any

from checkpointsmith import strictjson
from checkpointsmith.errors import MalformedInput


class Document:
    """A parsed JSON file and the format to write it back in; `doc` is changed in place by the steps."""

    def __init__(self, path: Path, what: str) -> None:
        raw = path.read_bytes()
        self.what = what
        self.doc: Any = strictjson.loads(raw, what)
        lines = raw.split(b"\n")
        indented = next((line for line in lines[1:] if line.startswith(b" ")), None)
        self.indent = None if indented is None else len(indented) - len(indented.lstrip(b" "))
        self.newline = raw.endswith(b"\n")
        if self.dumps() != raw:
            raise MalformedInput(
                f"{what}: not in a format checkpointsmith writes back byte for byte "
                f"(indentation {self.indent}, {'a' if self.newline else 'no'} final newline)"
            )

    def dumps(self) -> bytes:
        try:
            text = json.dumps(self.doc, indent=self.indent, ensure_ascii=False)
        except RecursionError:
            # with `indent`, json's encoder is pure Python and recurses per level, deeper than the parser
            raise MalformedInput(f"{self.what}: JSON nested too deeply") from None
        return (text + "\n" if self.newline else text).encode("utf-8")

    def table(self, *keys: str) -> dict[str, Any]:
        """The object at `keys`; refused if any level is missing or not an object."""
        value = self.doc
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if not isinstance(value, dict):
            raise MalformedInput(f"{self.what}: no {'.'.join(keys)} object")
        return value
