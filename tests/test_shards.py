"""R-10: the own safetensors reader refuses every malformed header ADR-0003 § Headers lists."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from checkpointsmith.errors import MalformedInput
from checkpointsmith.shards import MAX_HEADER, Shard


def write(path: Path, header: dict | str | bytes, data: bytes = b"", length: int | None = None) -> Path:
    raw = header if isinstance(header, bytes) else (header if isinstance(header, str) else json.dumps(header)).encode()
    path.write_bytes(struct.pack("<Q", len(raw) if length is None else length) + raw + data)
    return path


def entry(dtype: str = "F32", shape: list = (2,), offsets: list = (0, 8)) -> dict:
    return {"dtype": dtype, "shape": list(shape), "data_offsets": list(offsets)}


def refused(tmp_path: Path, header: dict | str | bytes, data: bytes = b"", length: int | None = None) -> str:
    with pytest.raises(MalformedInput) as error:
        Shard(write(tmp_path / "x.safetensors", header, data, length))
    return str(error.value)


def test_reads_what_the_safetensors_library_writes(tmp_path: Path) -> None:
    tensors = {
        "a": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b": np.array([1, 2, 3], dtype=np.uint8),
        "empty": np.zeros((0, 4), dtype=np.float16),
    }
    save_file(tensors, tmp_path / "x.safetensors", metadata={"format": "pt"})
    with Shard(tmp_path / "x.safetensors") as shard:
        assert shard.header.metadata == {"format": "pt"}
        assert set(shard.tensors) == set(tensors)
        assert shard.tensors["a"].shape == (2, 3) and shard.tensors["a"].dtype == "F32"
        assert shard.read("a") == tensors["a"].tobytes()
        assert shard.read("a", 4, 12) == tensors["a"].tobytes()[4:12]
        assert b"".join(shard.chunks("a", 5)) == tensors["a"].tobytes()
        assert shard.read("empty") == b""
        assert shard.header.data_size == 24 + 3


def test_refuses_a_file_shorter_than_the_length_prefix(tmp_path: Path) -> None:
    (tmp_path / "x.safetensors").write_bytes(b"\x01\x00")
    with pytest.raises(MalformedInput, match="shorter than"):
        Shard(tmp_path / "x.safetensors")


def test_refuses_a_header_length_beyond_the_file(tmp_path: Path) -> None:
    assert "exceeds the file" in refused(tmp_path, {}, length=1000)


def test_refuses_a_header_length_over_100_mib(tmp_path: Path) -> None:
    assert f"exceeds {MAX_HEADER} bytes" in refused(tmp_path, {}, length=MAX_HEADER + 1)


def test_refuses_a_header_that_is_not_json(tmp_path: Path) -> None:
    assert "not valid JSON" in refused(tmp_path, "{not json")


def test_refuses_a_header_that_is_not_utf8(tmp_path: Path) -> None:
    assert "not UTF-8" in refused(tmp_path, b'{"\xff": 1}')


def test_refuses_a_header_that_is_not_an_object(tmp_path: Path) -> None:
    assert "not a JSON object" in refused(tmp_path, "[]")


def test_refuses_metadata_that_is_not_an_object_of_strings(tmp_path: Path) -> None:
    assert "__metadata__" in refused(tmp_path, {"__metadata__": {"format": 1}})
    assert "__metadata__" in refused(tmp_path, {"__metadata__": ["pt"]})


def test_refuses_a_tensor_name_that_occurs_twice(tmp_path: Path) -> None:
    first, second = json.dumps(entry()), json.dumps(entry(offsets=[8, 16]))
    header = f'{{"a": {first}, "a": {second}}}'
    assert "duplicate key 'a'" in refused(tmp_path, header, b"\0" * 16)


def test_refuses_a_non_standard_json_constant(tmp_path: Path) -> None:
    header = '{"a": {"dtype": "F32", "shape": [NaN], "data_offsets": [0, 8]}}'
    assert "NaN" in refused(tmp_path, header, b"\0" * 8)


def test_refuses_an_unknown_dtype(tmp_path: Path) -> None:
    assert "dtype 'F4'" in refused(tmp_path, {"a": entry(dtype="F4")}, b"\0" * 8)
    assert "dtype ['F32']" in refused(tmp_path, {"a": entry(dtype=["F32"])}, b"\0" * 8)


def test_refuses_an_entry_with_a_missing_or_extra_key(tmp_path: Path) -> None:
    assert "exactly dtype" in refused(tmp_path, {"a": {"dtype": "F32", "shape": [2]}}, b"\0" * 8)
    assert "exactly dtype" in refused(tmp_path, {"a": {**entry(), "extra": 1}}, b"\0" * 8)
    assert "exactly dtype" in refused(tmp_path, {"a": [1, 2]}, b"\0" * 8)


@pytest.mark.parametrize("shape", [[True, 2], [2.0], [-2], ["2"], 2])
def test_refuses_a_shape_that_is_not_non_negative_integers(tmp_path: Path, shape: object) -> None:
    header = {"a": {"dtype": "F32", "shape": shape, "data_offsets": [0, 8]}}
    assert "shape must be" in refused(tmp_path, header, b"\0" * 8)


@pytest.mark.parametrize("offsets", [[0, 8.0], [False, 8], [-1, 7], [0], [0, 8, 8], [8, 0], "0-8"])
def test_refuses_offsets_that_are_not_two_ordered_non_negative_integers(tmp_path: Path, offsets: object) -> None:
    header = {"a": {"dtype": "F32", "shape": [2], "data_offsets": offsets}}
    assert "data_offsets must be" in refused(tmp_path, header, b"\0" * 8)


def test_refuses_a_shape_entry_beyond_a_signed_64_bit_integer(tmp_path: Path) -> None:
    assert "below 2**63" in refused(tmp_path, {"a": entry("U8", [0, 2**63], [0, 0])})


def test_refuses_a_zero_size_shape_whose_other_dimensions_overflow(tmp_path: Path) -> None:
    assert "more than 2**63 - 1 bytes" in refused(tmp_path, {"a": entry("F32", [0, 2**62, 2], [0, 0])})


def test_accepts_a_zero_size_shape_at_the_limit(tmp_path: Path) -> None:
    with Shard(write(tmp_path / "x.safetensors", {"a": entry("U8", [0, 2**63 - 1], [0, 0])})) as shard:
        assert np.frombuffer(shard.read("a"), dtype=np.uint8).reshape(shard.tensors["a"].shape).size == 0


def test_refuses_offsets_beyond_a_signed_64_bit_integer(tmp_path: Path) -> None:
    assert "data_offsets must be" in refused(tmp_path, {"a": entry("U8", [0], [2**63, 2**63])})


def test_refuses_a_tensor_name_that_is_not_valid_utf8(tmp_path: Path) -> None:
    assert "is not valid UTF-8" in refused(tmp_path, {"\ud800": entry()}, b"\0" * 8)


def test_refuses_metadata_that_is_not_valid_utf8(tmp_path: Path) -> None:
    header = {"__metadata__": {"format": "\udfff"}, "a": entry()}
    assert "__metadata__ holds a string that is not valid UTF-8" in refused(tmp_path, header, b"\0" * 8)


def test_refuses_a_shape_whose_size_differs_from_the_byte_length(tmp_path: Path) -> None:
    assert "do not match" in refused(tmp_path, {"a": entry(shape=[3])}, b"\0" * 8)


def test_refuses_overlapping_tensors(tmp_path: Path) -> None:
    header = {"a": entry(offsets=[0, 8]), "b": entry(offsets=[4, 12])}
    assert "overlaps" in refused(tmp_path, header, b"\0" * 12)


def test_refuses_a_gap_between_tensors(tmp_path: Path) -> None:
    header = {"a": entry(offsets=[0, 8]), "b": entry(offsets=[12, 20])}
    assert "gap before tensor 'b'" in refused(tmp_path, header, b"\0" * 20)


def test_refuses_a_gap_at_the_start(tmp_path: Path) -> None:
    assert "gap before tensor 'a'" in refused(tmp_path, {"a": entry(offsets=[4, 12])}, b"\0" * 12)


def test_refuses_data_that_ends_before_the_end_of_the_file(tmp_path: Path) -> None:
    assert "ends at byte 8 of a 9-byte" in refused(tmp_path, {"a": entry()}, b"\0" * 9)


def test_refuses_data_that_ends_beyond_the_end_of_the_file(tmp_path: Path) -> None:
    assert "ends at byte 8 of a 7-byte" in refused(tmp_path, {"a": entry()}, b"\0" * 7)


def test_accepts_entries_listed_out_of_offset_order(tmp_path: Path) -> None:
    header = {"b": entry(offsets=[8, 16]), "a": entry(offsets=[0, 8])}
    with Shard(write(tmp_path / "x.safetensors", header, bytes(range(16)))) as shard:
        assert list(shard.tensors) == ["b", "a"]
        assert shard.read("b") == bytes(range(8, 16))


def test_refuses_a_read_outside_the_tensor(tmp_path: Path) -> None:
    with Shard(write(tmp_path / "x.safetensors", {"a": entry()}, b"\0" * 8)) as shard:
        with pytest.raises(ValueError, match="outside tensor"):
            shard.read("a", 0, 9)
