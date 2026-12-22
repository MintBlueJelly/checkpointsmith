"""R-12, R-36: the graft replaces only the selected tensors' bytes, after checking both sides and the MTP origin."""

import json
from pathlib import Path

import pytest
from support import Build, StubHub, make_build, mtp_data, pattern_bytes, safetensors_bytes, source_files, upstream

from checkpointsmith import cli
from checkpointsmith.shards import Shard

SHARD = "model-00002-of-00002.safetensors"


def run(build: Build, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(cli, "make_hub", lambda: StubHub(upstream(build.files)))
    return cli.main(build.argv())


def no_output(build: Build) -> bool:
    return not build.out.exists() and not build.out.with_name("out.partial").exists()


def donor(tensors: dict[str, tuple[str, list[int], bytes]]) -> dict[str, dict[str, bytes]]:
    files = source_files()
    files["donor"]["model-00001-of-00002.safetensors"] = safetensors_bytes(tensors)
    return files


def donor_tensors() -> dict[str, tuple[str, list[int], bytes]]:
    return {
        "model.layers.0.mlp.experts.0.down_proj.weight": ("U8", [4, 8], pattern_bytes("donor 0", 32)),
        "model.layers.0.mlp.experts.1.down_proj.weight": ("U8", [4, 8], pattern_bytes("donor 1", 32)),
        "mtp.fc.weight": ("BF16", [4, 4], mtp_data("donor")),
    }


def test_replaces_the_selected_tensors_and_keeps_every_other_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch) == 0
    with Shard(build.blob("base", SHARD)) as base, Shard(build.out / SHARD) as out:
        assert out.header.raw == base.header.raw
        assert out.size == base.size
        for name in base.tensors:
            grafted = name.startswith(("mtp.", "model.layers.0.mlp.experts."))
            expected = donor_tensors()[name][2] if grafted else base.read(name)
            assert out.read(name) == expected, name
    err = capsys.readouterr().err
    assert "steps[1] graft: 2 tensor(s) from sources.donor into sources.base" in err
    assert "steps[2] graft: 1 tensor(s) from sources.donor into sources.base, 1 matching their recorded sha256" in err
    assert f"wrote {SHARD}: 3 tensor(s) replaced by steps[1], steps[2], 3 changed" in err


def test_counts_only_the_tensors_whose_bytes_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tensors = donor_tensors()
    tensors["model.layers.0.mlp.experts.0.down_proj.weight"] = ("U8", [4, 8], pattern_bytes("base 0", 32))
    build = make_build(tmp_path, donor(tensors))
    assert run(build, monkeypatch) == 0
    assert f"wrote {SHARD}: 3 tensor(s) replaced by steps[1], steps[2], 2 changed" in capsys.readouterr().err


def test_refuses_a_donor_tensor_of_another_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tensors = donor_tensors()
    tensors["model.layers.0.mlp.experts.1.down_proj.weight"] = ("U8", [8, 4], pattern_bytes("donor 1", 32))
    build = make_build(tmp_path, donor(tensors))
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "'model.layers.0.mlp.experts.1.down_proj.weight' is U8 [4, 8] in sources.base, U8 [8, 4]" in (
        capsys.readouterr().err
    )


def test_refuses_a_donor_tensor_of_another_dtype(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tensors = donor_tensors()
    tensors["model.layers.0.mlp.experts.1.down_proj.weight"] = ("I8", [4, 8], pattern_bytes("donor 1", 32))
    build = make_build(tmp_path, donor(tensors))
    assert run(build, monkeypatch) == 1
    assert no_output(build)


def test_refuses_a_donor_that_lacks_a_selected_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tensors = donor_tensors()
    del tensors["model.layers.0.mlp.experts.1.down_proj.weight"]
    files = donor(tensors)
    index = json.loads(files["donor"]["model.safetensors.index.json"])
    del index["weight_map"]["model.layers.0.mlp.experts.1.down_proj.weight"]
    files["donor"]["model.safetensors.index.json"] = json.dumps(index).encode()
    build = make_build(tmp_path, files)
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "steps[1].pattern: selects different tensors on the two sides: 1 missing from sources.donor" in (
        capsys.readouterr().err
    )


def test_refuses_an_altered_mtp_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tensors = donor_tensors()
    altered = bytearray(mtp_data("donor"))
    altered[0] ^= 1
    tensors["mtp.fc.weight"] = ("BF16", [4, 4], bytes(altered))
    build = make_build(tmp_path, donor(tensors))
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert 'steps[2].sha256."mtp.fc.weight": sources.donor holds sha256' in (err := capsys.readouterr().err)
    assert "the recorded example/origin@1111111111111111111111111111111111111111 tensor has" in err


def test_refuses_recorded_hashes_that_do_not_name_the_grafted_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    build.recipe["steps"][1]["sha256"]["mtp.other.weight"] = "0" * 64
    build.write_recipe()
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "steps[2].sha256: must name exactly the grafted tensors" in capsys.readouterr().err


def test_refuses_an_index_that_maps_a_grafted_tensor_to_an_undeclared_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = source_files()
    index = json.loads(files["donor"]["model.safetensors.index.json"])
    index["weight_map"]["mtp.fc.weight"] = "model-00002-of-00002.safetensors"
    files["donor"]["model.safetensors.index.json"] = json.dumps(index).encode()
    build = make_build(tmp_path, files)
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "maps 'mtp.fc.weight' to 'model-00002-of-00002.safetensors', not a file the recipe declares" in (
        capsys.readouterr().err
    )


def test_refuses_an_index_path_that_leaves_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = source_files()
    index = json.loads(files["donor"]["model.safetensors.index.json"])
    index["weight_map"]["model.embed_tokens.weight"] = "../model-00001-of-00002.safetensors"
    files["donor"]["model.safetensors.index.json"] = json.dumps(index).encode()
    build = make_build(tmp_path, files)
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "has a '..' component" in capsys.readouterr().err


def test_refuses_an_index_entry_whose_shard_lacks_the_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tensors = donor_tensors()
    del tensors["mtp.fc.weight"]
    build = make_build(tmp_path, donor(tensors))
    assert run(build, monkeypatch) == 1
    assert no_output(build)
    assert "maps 'mtp.fc.weight' to 'model-00001-of-00002.safetensors', which does not hold it" in (
        capsys.readouterr().err
    )
