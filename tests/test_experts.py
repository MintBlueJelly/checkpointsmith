"""R-19, R-20, R-9: the quantize step on fused experts, built from synthetic sources (ADR-0009)."""

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors import TensorSpec, serialize
from support import (
    DOWN_SHAPE,
    FUSED,
    GATE_UP_SHAPE,
    LAYER,
    Build,
    StubHub,
    bf16,
    fused_values,
    make_quantize_build,
    put_in_cache,
    quantize_step,
    safetensors_bytes,
    sha256,
    upstream,
)

from checkpointsmith import cli
from checkpointsmith import quantizers as q
from checkpointsmith.shards import Shard

GATE_UP, DOWN = FUSED


def run(build: Build, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(cli, "make_hub", lambda: StubHub(upstream(build.files)))
    return cli.main(build.argv())


def tensors(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    with Shard(path) as shard:
        return {name: (t.dtype, t.shape, shard.read(name)) for name, t in shard.tensors.items()}


def nothing_written(build: Build) -> bool:
    return not build.out.exists() and not build.out.with_name("out.partial").exists()


def replace_base_file(build: Build, path: str, data: bytes) -> None:
    """Put `data` into the base's cache as `path` and pin it."""
    build.files["base"][path] = data
    put_in_cache(build.cache, "example/base", build.recipe["sources"]["base"]["revision"], path, data)
    build.recipe["sources"]["base"]["files"][path] = sha256(data)


def test_r19_r9_builds_nvfp4_experts_that_lock_and_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_quantize_build(tmp_path)
    assert run(build, monkeypatch) == 0
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    assert cli.main(["verify", str(build.recipe_path), str(build.out)]) == 0

    new = tensors(build.out / "model-mtp-nvfp4.safetensors")
    assert len(new) == 2 * 3 * 3
    assert new[f"{LAYER}.1.gate_proj.weight"][:2] == ("U8", (130, 72))
    assert new[f"{LAYER}.1.gate_proj.weight_scale"][:2] == ("F8_E4M3", (130, 9))
    assert new[f"{LAYER}.1.gate_proj.weight_scale_2"][:2] == ("F32", ())
    assert new[f"{LAYER}.0.down_proj.weight"][:2] == ("U8", (130, 72))
    assert not [name for name in new if "input_scale" in name]
    old = tensors(build.out / "model-00002-of-00002.safetensors")
    assert not set(FUSED) & set(old)
    assert "mtp.fc.weight" in old


def test_r19_quantizes_the_grafted_donor_values_and_gate_and_up_share_one_global_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_quantize_build(tmp_path)
    assert run(build, monkeypatch) == 0
    new = tensors(build.out / "model-mtp-nvfp4.safetensors")
    donor = fused_values("donor", GATE_UP_SHAPE)
    for e in range(2):
        gate, up = donor[e, :130], donor[e, 130:]
        shared = q.nvfp4_global_scale(np.maximum(q.abs_max(gate), q.abs_max(up)))
        for proj, w in (("gate_proj", gate), ("up_proj", up)):
            assert new[f"{LAYER}.{e}.{proj}.weight_scale_2"][2] == shared.tobytes()
            codes = q.nvfp4_scales(w, shared, q.CANDIDATES)
            packed, _ = q.nvfp4_encode(w, shared, codes)
            assert new[f"{LAYER}.{e}.{proj}.weight_scale"][2] == codes.tobytes()
            assert new[f"{LAYER}.{e}.{proj}.weight"][2] == packed.tobytes()
    down = fused_values("donor", DOWN_SHAPE)[1]
    assert new[f"{LAYER}.1.down_proj.weight_scale_2"][2] == q.nvfp4_global_scale(q.abs_max(down)).tobytes()


def _patch_gate_up(build: Build, values: np.ndarray) -> None:
    path = "model-00001-of-00002.safetensors"
    donor = build.files["donor"][path]
    n = int.from_bytes(donor[:8], "little")
    begin, end = json.loads(donor[8 : 8 + n])[GATE_UP]["data_offsets"]
    patched = donor[: 8 + n + begin] + bf16(values) + donor[8 + n + end :]
    build.files["donor"][path] = patched
    _repin(build, patched, values)


def test_r19_gate_and_up_share_the_scale_of_gates_maximum_when_it_is_the_larger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_quantize_build(tmp_path)
    values = fused_values("donor", GATE_UP_SHAPE)
    values[0, 5, 7] = 0.25  # gate of expert 0, far above any value of its up
    _patch_gate_up(build, values)
    assert run(build, monkeypatch) == 0
    gate, up = values[0, :130], values[0, 130:]
    assert q.abs_max(gate) == np.float32(0.25) > q.abs_max(up)
    new = tensors(build.out / "model-mtp-nvfp4.safetensors")
    for proj in ("gate_proj", "up_proj"):
        assert new[f"{LAYER}.0.{proj}.weight_scale_2"][2] == q.nvfp4_global_scale(np.float32(0.25)).tobytes()


def test_r20_the_reported_means_are_unweighted_over_the_tensors_and_decide_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gate_up, down = fused_values("donor", GATE_UP_SHAPE), fused_values("donor", DOWN_SHAPE)
    searched, scaled = [], []
    for e in range(2):
        gate, up = gate_up[e, :130], gate_up[e, 130:]
        shared = q.nvfp4_global_scale(np.maximum(q.abs_max(gate), q.abs_max(up)))
        for w, g in ((gate, shared), (up, shared), (down[e], q.nvfp4_global_scale(q.abs_max(down[e])))):
            for errors, candidates in ((searched, q.CANDIDATES), (scaled, q.MAX_SCALING)):
                codes = q.nvfp4_scales(w, g, candidates)
                errors.append(q.relative_error(q.nvfp4_encode(w, g, codes)[1], w))
    mean, mean_max = sum(searched) / 6, sum(scaled) / 6
    # a bound between the right mean and one divided by a tensor too many: only the right mean breaks it
    bound = (mean + sum(searched) / 7) / 2
    build = make_quantize_build(tmp_path, quantize_step(max_mean_error=bound, min_margin=0.001))
    assert run(build, monkeypatch) == 1
    err = capsys.readouterr().err
    assert (
        f"mean relative error {mean * 100:.3f} % searched, {mean_max * 100:.3f} % with max scaling, over 6 tensors"
        in err
    )
    assert "steps[4].max_mean_error: the searched mean" in err
    assert nothing_written(build)


def library_bytes(
    entries: dict[str, tuple[str, tuple[int, ...], bytes]], metadata: dict[str, str] | None = None
) -> bytes:
    names = {"BF16": "bfloat16", "F32": "float32", "F8_E4M3": "float8_e4m3fn", "U8": "uint8"}
    buffers = {name: np.frombuffer(data, dtype=np.uint8).copy() for name, (_, _, data) in entries.items()}
    specs = {
        name: TensorSpec(dtype=names[dtype], shape=list(shape), data_ptr=buffers[name].ctypes.data, data_len=len(data))
        for name, (dtype, shape, data) in entries.items()
    }
    return bytes(serialize(specs, metadata))


@pytest.mark.parametrize("shard", ["model-mtp-nvfp4.safetensors", "model-00002-of-00002.safetensors"])
def test_r11_r19_the_new_and_the_rewritten_shard_are_the_librarys_bytes(
    shard: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_quantize_build(tmp_path)
    assert run(build, monkeypatch) == 0
    path = build.out / shard
    assert path.read_bytes() == library_bytes(tensors(path))


def test_r19_rewrites_the_json_files_in_their_sources_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_quantize_build(tmp_path, total_size=True)
    assert run(build, monkeypatch) == 0
    entry = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    for path, indent, keys in (
        ("config.json", 2, ("quantization_config", "quantized_layers")),
        ("hf_quant_config.json", 4, ("quantization", "quantized_layers")),
    ):
        source = json.loads(build.files["base"][path])
        written = (build.out / path).read_bytes()
        doc = json.loads(written)
        table = doc
        for key in keys:
            table = table[key]
        assert list(table)[-1] == LAYER and table[LAYER] == entry
        assert list(table.items())[:-1] == list(_get(source, keys).items())
        del table[LAYER]
        assert doc == source and list(doc) == list(source)
        assert written == json.dumps(json.loads(written), indent=indent, ensure_ascii=False).encode()
        assert not written.endswith(b"\n")
    index = json.loads((build.out / "model.safetensors.index.json").read_bytes())
    source = json.loads(build.files["base"]["model.safetensors.index.json"])
    kept = [name for name in source["weight_map"] if name not in FUSED]
    added = sorted(name for name in index["weight_map"] if name.startswith(f"{LAYER}."))
    assert list(index["weight_map"]) == kept + added
    assert {index["weight_map"][name] for name in added} == {"model-mtp-nvfp4.safetensors"}
    shards = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model-mtp-nvfp4.safetensors")
    total = 0
    for shard in shards:
        with Shard(build.out / shard) as opened:
            total += opened.header.data_size
    assert index["metadata"]["total_size"] == total


def _get(doc: dict, keys: tuple[str, ...]) -> dict:
    for key in keys:
        doc = doc[key]
    return doc


def test_r20_a_searched_mean_above_the_bound_refuses_with_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_quantize_build(tmp_path, quantize_step(max_mean_error=0.05))
    assert run(build, monkeypatch) == 1
    assert "steps[4].max_mean_error: the searched mean" in capsys.readouterr().err
    assert nothing_written(build)


def test_r20_a_margin_below_the_recipes_refuses_with_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_quantize_build(tmp_path, quantize_step(max_mean_error=0.5, min_margin=0.5))
    assert run(build, monkeypatch) == 1
    assert "steps[4].min_margin: the searched mean is" in capsys.readouterr().err
    assert nothing_written(build)


def test_r20_tensors_that_max_scaling_already_holds_exactly_break_the_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # every block holds ±6 and E2M1 values times one scale: both scalings are exact, no margin
    build = make_quantize_build(tmp_path)
    exact = np.resize(np.array([6, -4, 3, 2, 1.5, -1, 0.5, 0], dtype=np.float32), (2, 260, 144))
    path = "model-00001-of-00002.safetensors"
    donor = build.files["donor"][path]
    n = int.from_bytes(donor[:8], "little")
    header = json.loads(donor[8 : 8 + n])
    begin, end = header[GATE_UP]["data_offsets"]
    patched = donor[: 8 + n + begin] + bf16(exact) + donor[8 + n + end :]
    build.files["donor"][path] = patched
    _repin(build, patched, exact)
    assert run(build, monkeypatch) == 1
    err = capsys.readouterr().err
    assert "gate_proj: searched 0.000 %, max 0.000 %" in err
    assert "steps[4].min_margin" in err
    assert nothing_written(build)


def _repin(build: Build, donor: bytes, gate_up: np.ndarray) -> None:
    put_in_cache(
        build.cache,
        "example/donor",
        build.recipe["sources"]["donor"]["revision"],
        "model-00001-of-00002.safetensors",
        donor,
    )
    build.recipe["sources"]["donor"]["files"]["model-00001-of-00002.safetensors"] = sha256(donor)
    build.recipe["steps"][1]["sha256"][GATE_UP] = sha256(bf16(gate_up))
    build.write_recipe()


def test_r20_a_value_that_is_not_finite_refuses_with_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_quantize_build(tmp_path)
    values = fused_values("donor", GATE_UP_SHAPE)
    values[1, 7, 3] = np.inf
    _patch_gate_up(build, values)
    assert run(build, monkeypatch) == 1
    assert "expert 1: holds a value that is NaN or infinite" in capsys.readouterr().err
    assert nothing_written(build)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"count": 17}, "steps[4].count: the step writes 18 tensors"),
        (
            {"down_shape": [2, 130, 128]},
            "steps[4].down_shape: 'mtp.layers.0.mlp.experts.down_proj' is BF16 [2, 130, 144]",
        ),
        ({"gate_up": "mtp.missing"}, "sources.base: holds no tensor 'mtp.missing'"),
        ({"shard": "sub/model-mtp.safetensors"}, "steps[4].shard: must lie beside model.safetensors.index.json"),
        ({"layer": "model.layers.0.mlp.experts"}, "already holds 'model.layers.0.mlp.experts.0.down_proj.weight'"),
        (
            {"fused_shard": "model-00001-of-00002.safetensors"},
            f"steps[4].fused_shard: {GATE_UP!r} lies in model-00002-of-00002.safetensors, "
            "the step asserts model-00001-of-00002.safetensors",
        ),
    ],
)
def test_r19_a_step_that_does_not_fit_its_source_refuses_before_writing(
    params: dict, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_quantize_build(tmp_path, quantize_step(**params))
    assert run(build, monkeypatch) == 1
    assert message in capsys.readouterr().err
    assert nothing_written(build)


def test_r19_fused_tensors_in_two_shards_refuse_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # `down` moves to the first shard: the step's fused_shard names the second, which holds only gate_up
    build = make_quantize_build(tmp_path)
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    moved = {path: shard_tensors(build.files["base"][path]) for path in (first, second)}
    moved[first][DOWN] = moved[second].pop(DOWN)
    for path, entries in moved.items():
        replace_base_file(build, path, safetensors_bytes(entries))
    index = json.loads(build.files["base"]["model.safetensors.index.json"])
    index["weight_map"][DOWN] = first
    replace_base_file(build, "model.safetensors.index.json", json.dumps(index, indent=2).encode())
    build.write_recipe()
    assert run(build, monkeypatch) == 1
    assert f"steps[4].fused_shard: {DOWN!r} lies in {first}, the step asserts {second}" in capsys.readouterr().err
    assert nothing_written(build)


@pytest.mark.parametrize("kept", [[3], [1, 3]], ids=["quantize", "mtp-graft-and-quantize"])
def test_r8_lock_excuses_only_the_fused_shard_a_quantize_step_names(
    kept: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # the second shard holds the fused tensors and the MTP layer; with the MTP graft, a step explains
    # it twice, and a tampered first shard, which no step changes, must still be refused
    build = make_quantize_build(tmp_path)
    build.recipe["steps"] = [build.recipe["steps"][i] for i in kept]
    build.write_recipe()
    assert run(build, monkeypatch) == 0
    text = build.recipe_path.read_text()
    other = build.out / "model-00001-of-00002.safetensors"
    data = other.read_bytes()
    other.unlink()  # a hardlink: replace it, never write into the cache's blob
    other.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 1
    assert build.recipe_path.read_text() == text
    err = capsys.readouterr().err
    assert "model-00001-of-00002.safetensors: sha256" in err
    other.unlink()
    other.write_bytes(data)
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    assert cli.main(["verify", str(build.recipe_path), str(build.out)]) == 0


def shard_tensors(data: bytes) -> dict[str, tuple[str, list[int], bytes]]:
    n = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + n])
    header.pop("__metadata__", None)
    return {
        name: (
            entry["dtype"],
            entry["shape"],
            data[8 + n + entry["data_offsets"][0] : 8 + n + entry["data_offsets"][1]],
        )
        for name, entry in header.items()
    }


def with_metadata(build: Build, path: str, metadata: dict[str, str]) -> None:
    """Give the base's shard `path` a `__metadata__`, as the library writes it."""
    data = build.files["base"][path]
    n = int.from_bytes(data[:8], "little")
    header = {"__metadata__": metadata} | json.loads(data[8 : 8 + n])
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    replace_base_file(build, path, len(raw).to_bytes(8, "little") + raw + data[8 + n :])
    build.write_recipe()


@pytest.mark.parametrize("metadata", [{"format": "pt"}, {}], ids=["one-key", "empty"])
def test_r11_a_rewritten_shard_keeps_a_single_key_metadata_as_the_library_writes_it(
    metadata: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_quantize_build(tmp_path)
    path = "model-00002-of-00002.safetensors"
    with_metadata(build, path, metadata)
    assert run(build, monkeypatch) == 0
    written = build.out / path
    assert written.read_bytes() == library_bytes(tensors(written), metadata)
    with Shard(written) as shard:
        assert shard.header.metadata == metadata
    with Shard(build.out / "model-mtp-nvfp4.safetensors") as shard:
        assert shard.header.metadata is None
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    assert cli.main(["verify", str(build.recipe_path), str(build.out)]) == 0


def test_r11_a_rewritten_shard_with_metadata_of_two_keys_refuses_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_quantize_build(tmp_path)
    path = "model-00002-of-00002.safetensors"
    with_metadata(build, path, {"format": "pt", "producer": "example"})
    assert run(build, monkeypatch) == 1
    err = capsys.readouterr().err
    assert f"{path}: its __metadata__ has 2 keys; a rewritten shard keeps at most one byte for byte" in err
    assert nothing_written(build)


def test_r19_a_layer_the_configs_already_list_refuses_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_quantize_build(tmp_path)
    doc = json.loads(build.files["base"]["hf_quant_config.json"])
    doc["quantization"]["quantized_layers"][LAYER] = {"quant_algo": "NVFP4", "group_size": 16}
    data = json.dumps(doc, indent=4).encode()
    build.files["base"]["hf_quant_config.json"] = data
    put_in_cache(build.cache, "example/base", build.recipe["sources"]["base"]["revision"], "hf_quant_config.json", data)
    build.recipe["sources"]["base"]["files"]["hf_quant_config.json"] = sha256(data)
    build.write_recipe()
    assert run(build, monkeypatch) == 1
    assert (
        "hf_quant_config.json already has a quantized_layers entry 'mtp.layers.0.mlp.experts'"
        in capsys.readouterr().err
    )
    assert nothing_written(build)


def test_r19_a_json_file_in_another_format_refuses_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_quantize_build(tmp_path)
    data = json.dumps(json.loads(build.files["base"]["config.json"]), indent=2, sort_keys=True).encode() + b"  "
    put_in_cache(build.cache, "example/base", build.recipe["sources"]["base"]["revision"], "config.json", data)
    build.recipe["sources"]["base"]["files"]["config.json"] = sha256(data)
    build.write_recipe()
    assert run(build, monkeypatch) == 1
    assert "config.json: not in a format checkpointsmith writes back byte for byte" in capsys.readouterr().err
    assert nothing_written(build)
