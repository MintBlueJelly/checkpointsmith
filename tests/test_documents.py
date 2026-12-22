"""R-19: JSON files rewritten in their source's format (ADR-0009 § JSON files)."""

import json
from pathlib import Path

import pytest

from checkpointsmith.documents import Document
from checkpointsmith.errors import MalformedInput


def test_r19_keeps_a_final_newline_and_writes_non_ascii_as_it_is(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    source = '{\n  "name": "Qwén",\n  "layers": {\n    "a": 1\n  }\n}\n'.encode()
    path.write_bytes(source)
    document = Document(path, "config.json")
    assert document.dumps() == source
    document.table("layers")["b"] = "ü"
    assert document.dumps() == '{\n  "name": "Qwén",\n  "layers": {\n    "a": 1,\n    "b": "ü"\n  }\n}\n'.encode()


def test_r19_a_source_with_escaped_non_ascii_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b'{\n  "name": "Qw\\u00e9n"\n}')
    with pytest.raises(MalformedInput, match="not in a format checkpointsmith writes back byte for byte"):
        Document(path, "config.json")


def test_r10_an_indented_file_nested_too_deeply_to_write_back_is_refused(tmp_path: Path) -> None:
    # json parses this depth, but its indenting encoder recurses deeper per level and would fail
    depth = 1500
    path = tmp_path / "config.json"
    path.write_bytes(('{\n  "a": ' * depth + "1" + "\n}" * depth).encode())
    json.loads(path.read_bytes())
    with pytest.raises(MalformedInput, match="config.json: JSON nested too deeply"):
        Document(path, "config.json")
