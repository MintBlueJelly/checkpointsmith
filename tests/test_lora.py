"""R-2, R-14: the lm_head LoRA merge's arithmetic (ADR-0008) and the adapters it refuses."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from support import (
    COLUMNS,
    RANK,
    ROWS,
    Build,
    StubHub,
    bf16,
    make_build,
    pattern_bytes,
    safetensors_bytes,
    source_files,
    upstream,
)

from checkpointsmith import cli
from checkpointsmith.errors import Failure
from checkpointsmith.lora import Merged, bf16_to_f32, f32_to_bf16, merge_rows, scale_of
from checkpointsmith.shards import Shard


def run(build: Build, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(cli, "make_hub", lambda: StubHub(upstream(build.files)))
    return cli.main(build.argv())


def no_output(build: Build) -> bool:
    return not build.out.exists() and not build.out.with_name("out.partial").exists()


def bits(values: list[int]) -> np.ndarray:
    return np.array(values, dtype=np.uint32)


def test_rounds_to_the_nearest_bf16_with_ties_to_even() -> None:
    f32 = bits([0x3F800000, 0x3F808000, 0x3F818000, 0x3F808001, 0x3F807FFF, 0xBF808000, 0xBF818000, 0x00008000])
    assert f32_to_bf16(f32.view(np.float32)).tolist() == [
        0x3F80,  # exact
        0x3F80,  # a tie rounds to the even code below
        0x3F82,  # a tie rounds to the even code above
        0x3F81,  # just above the tie
        0x3F80,  # just below the tie
        0xBF80,  # negative ties as well
        0xBF82,
        0x0000,  # a subnormal tie to even
    ]


def test_the_rounded_bits_are_little_endian_whatever_the_host() -> None:
    rounded = f32_to_bf16(np.array([1.0], dtype=np.float32))
    assert rounded.dtype == np.dtype("<u2")
    assert rounded.tobytes() == b"\x80\x3f"


def test_widens_bf16_exactly() -> None:
    assert bf16_to_f32(np.array([0x3F80, 0xC040, 0x0001], dtype=np.uint16)).view(np.uint32).tolist() == [
        0x3F800000,
        0xC0400000,
        0x00010000,
    ]


def test_scale_is_alpha_over_rank_in_float64_rounded_to_float32() -> None:
    assert scale_of(37, 37) == np.float32(1.0)
    assert scale_of(1, 3) == np.float32(1 / 3)
    assert scale_of(1, 3).dtype == np.float32


def reference(w: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """ADR-0008 written out element by element in Python floats rounded to float32 after every operation."""
    out = np.empty(w.shape, dtype=np.uint16)
    s = np.float32(scale)
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            acc = np.float32(0)
            for k in range(a.shape[0]):
                acc = np.float32(acc + np.float32(b[i, k] * a[k, j]))
            value = np.float32(bf16_to_f32(w[i : i + 1, j : j + 1])[0, 0] + np.float32(s * acc))
            out[i, j] = f32_to_bf16(np.array([value], dtype=np.float32))[0]
    return out


def test_merges_in_float32_summing_the_rank_in_index_order() -> None:
    rng = np.random.default_rng(7)
    w = f32_to_bf16(rng.standard_normal((5, 9), dtype=np.float32))
    a = bf16_to_f32(f32_to_bf16(rng.standard_normal((4, 9), dtype=np.float32)))
    b = bf16_to_f32(f32_to_bf16(rng.standard_normal((5, 4), dtype=np.float32) / 7))
    assert merge_rows(w, a, b, scale_of(3, 4)).tolist() == reference(w, a, b, 0.75).tolist()


def test_the_chunk_size_changes_nothing() -> None:
    rng = np.random.default_rng(11)
    rows, columns, rank = 37, 6, 3
    w = f32_to_bf16(rng.standard_normal((rows, columns), dtype=np.float32))
    a = bf16_to_f32(f32_to_bf16(rng.standard_normal((rank, columns), dtype=np.float32)))
    b = bf16_to_f32(f32_to_bf16(rng.standard_normal((rows, rank), dtype=np.float32)))

    class Rows:
        nbytes, step = rows * columns * 2, 0

        def read(self, start: int, stop: int) -> bytes:
            return w.tobytes()[start:stop]

    whole = merge_rows(w, a, b, np.float32(0.5)).tobytes()
    for chunk_rows in (1, 5, 36, 37, 100):
        merged = Merged(Rows(), a, b, np.float32(0.5), 3)  # type: ignore[arg-type]
        merged.chunk_rows = chunk_rows
        assert b"".join(merged.chunks()) == whole
        assert merged.read(7, 401) == whole[7:401]


def test_merges_the_lm_head_and_keeps_every_other_byte(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch) == 0
    shard = "model-00001-of-00002.safetensors"
    with Shard(build.blob("base", shard)) as base, Shard(build.out / shard) as out:
        assert out.header.raw == base.header.raw
        assert out.read("model.norm.weight") == base.read("model.norm.weight")
        w = np.frombuffer(base.read("lm_head.weight"), dtype="<u2").reshape(ROWS, COLUMNS)
    with Shard(build.blob("adapter", "peft/adapter_model.safetensors")) as adapter:
        a = bf16_to_f32(np.frombuffer(adapter.read("base_model.model.lm_head.lora_A.weight"), dtype="<u2"))
        b = bf16_to_f32(np.frombuffer(adapter.read("base_model.model.lm_head.lora_B.weight"), dtype="<u2"))
    expected = reference(w, a.reshape(RANK, COLUMNS), b.reshape(ROWS, RANK), 4 / RANK)
    with Shard(build.out / shard) as out:
        assert out.read("lm_head.weight") == expected.tobytes()
    assert expected.tobytes() != w.tobytes()


def with_config(**changes: Any) -> dict[str, dict[str, bytes]]:
    files = source_files()
    config = json.loads(files["adapter"]["peft/adapter_config.json"])
    config.update(changes)
    files["adapter"]["peft/adapter_config.json"] = json.dumps(config).encode()
    return files


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("use_rslora", True),
        ("use_dora", True),
        ("rank_pattern", {"lm_head": 4}),
        ("alpha_pattern", {"lm_head": 8}),
        ("fan_in_fan_out", True),
        ("bias", "lora_only"),
        ("modules_to_save", ["embed_tokens"]),
    ],
)
def test_refuses_an_adapter_setting_that_changes_the_formula(
    key: str, value: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path, with_config(**{key: value}))
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert f"sets {key} = {value!r}, which this merge does not apply" in capsys.readouterr().err


@pytest.mark.parametrize("targets", [["q_proj"], ["lm_head", "embed_tokens"], "lm_head", None])
def test_refuses_an_adapter_of_other_targets(
    targets: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path, with_config(target_modules=targets))
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert 'only ["lm_head"] is merged' in capsys.readouterr().err


def test_refuses_another_adapter_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path, with_config(peft_type="LOHA"))
    assert run(build, monkeypatch) == 1
    assert no_output(build)


@pytest.mark.parametrize(("key", "value", "field"), [("r", 3, "rank"), ("lora_alpha", 8, "alpha")])
def test_refuses_an_adapter_whose_rank_or_alpha_differs_from_the_step(
    key: str,
    value: int,
    field: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    build = make_build(tmp_path, with_config(**{key: value}))
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert f"steps[3].{field}: " in capsys.readouterr().err


def adapter(tensors: dict[str, tuple[str, list[int], bytes]]) -> dict[str, dict[str, bytes]]:
    files = source_files()
    files["adapter"]["peft/adapter_model.safetensors"] = safetensors_bytes(tensors)
    return files


A = "base_model.model.lm_head.lora_A.weight"
B = "base_model.model.lm_head.lora_B.weight"


def test_refuses_factors_whose_shape_does_not_match_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = adapter(
        {
            A: ("BF16", [RANK, COLUMNS], bf16(np.zeros((RANK, COLUMNS)))),
            B: ("BF16", [ROWS + 1, RANK], bf16(np.zeros((ROWS + 1, RANK)))),
        }
    )
    build = make_build(tmp_path, files)
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert f"'{B}' is BF16 [{ROWS + 1}, {RANK}], the merge needs BF16 [{ROWS}, {RANK}]" in capsys.readouterr().err


def test_refuses_factors_of_another_dtype(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = adapter(
        {
            A: ("F32", [RANK, COLUMNS], np.zeros((RANK, COLUMNS), dtype=np.float32).tobytes()),
            B: ("BF16", [ROWS, RANK], bf16(np.zeros((ROWS, RANK)))),
        }
    )
    build = make_build(tmp_path, files)
    assert run(build, monkeypatch) == 1
    assert no_output(build)


def test_refuses_an_adapter_with_a_bias_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = adapter(
        {
            A: ("BF16", [RANK, COLUMNS], bf16(np.zeros((RANK, COLUMNS)))),
            B: ("BF16", [ROWS, RANK], bf16(np.zeros((ROWS, RANK)))),
            "base_model.model.lm_head.lora_B.bias": ("BF16", [ROWS], bf16(np.zeros(ROWS))),
        }
    )
    build = make_build(tmp_path, files)
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "holds 3 tensor(s); a LoRA of one target holds A and B" in capsys.readouterr().err


def test_refuses_a_target_of_another_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    build.recipe["steps"][2]["shape"] = [ROWS, COLUMNS * 2]
    build.write_recipe()
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert f"'lm_head.weight' is BF16 [{ROWS}, {COLUMNS}] in sources.base, the step asserts BF16" in (
        capsys.readouterr().err
    )


def test_refuses_a_pickle_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = source_files()
    files["adapter"]["peft/adapter_model.bin"] = pattern_bytes("a pickle", 64)
    build = make_build(tmp_path, files)
    build.recipe["steps"][2]["weights"] = "peft/adapter_model.bin"
    build.write_recipe()
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "steps[3].weights: 'peft/adapter_model.bin' is not a .safetensors file" in capsys.readouterr().err


def test_a_value_that_is_not_finite_after_the_merge_refuses_and_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = adapter(
        {
            A: ("BF16", [RANK, COLUMNS], bf16(np.full((RANK, COLUMNS), 2.0**100))),
            B: ("BF16", [ROWS, RANK], bf16(np.full((ROWS, RANK), 2.0**30))),
        }
    )
    build = make_build(tmp_path, files)
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "the merged lm_head holds a value that is not finite" in capsys.readouterr().err


LARGEST = 0x7F7F  # the largest finite BF16, an odd code


def one(value: float) -> np.ndarray:
    return np.array([[value]], dtype=np.float32)


def test_refuses_a_finite_float32_sum_that_rounds_to_infinity() -> None:
    # W + 2**119 is the tie between the largest BF16 and infinity, which ties to even: infinity
    w = np.array([[LARGEST]], dtype=np.uint16)
    with pytest.raises(Failure, match="not finite after rounding to BF16"):
        merge_rows(w, one(2.0**60), one(2.0**59), np.float32(1))
    assert merge_rows(w, one(2.0**60), one(2.0**58), np.float32(1)).tolist() == [[LARGEST]]


def test_a_negative_nan_is_not_rounded_to_a_finite_value() -> None:
    w = np.array([[0xFFFF]], dtype=np.uint16)  # a negative NaN in BF16
    with pytest.raises(Failure, match="not finite"):
        merge_rows(w, one(0), one(0), np.float32(1))


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture(path: str, name: str) -> np.ndarray:
    with Shard(FIXTURES / path) as shard:
        tensor = shard.tensors[name]
        return np.frombuffer(shard.read(name), dtype="<u2").reshape(tensor.shape)


def test_reproduces_the_merged_lm_head_rows() -> None:
    # 64 rows of the published lm_head and LoRA, and the same rows of the merged shard (ADR-0010)
    base = "hub/models--checkpointsmith-fixtures--base/snapshots/" + "1" * 40 + "/model-00001-of-00002.safetensors"
    lora = "hub/models--checkpointsmith-fixtures--adapter/snapshots/" + "3" * 40 + "/peft/adapter_model.safetensors"
    w = fixture(base, "lm_head.weight")
    a = bf16_to_f32(fixture(lora, "base_model.model.lm_head.lora_A.weight"))
    b = bf16_to_f32(fixture(lora, "base_model.model.lm_head.lora_B.weight"))
    expected = fixture("lm-head-merged.safetensors", "lm_head.weight")
    merged = merge_rows(w, a, b, scale_of(37, 37))
    assert merged.tobytes() == expected.tobytes()
    assert 0 < int((merged != w).any(axis=1).sum()) < w.shape[0]  # changed rows and unchanged ones
