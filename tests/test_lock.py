"""R-8: `lock` writes a build's output hashes into the recipe, and a locked recipe holds `build` to them."""

import tomllib
from pathlib import Path

import pytest
import tomlkit
from support import Build, StubHub, make_build, sha256, upstream

from checkpointsmith import cli


def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Build:
    build = make_build(tmp_path)
    monkeypatch.setattr(cli, "make_hub", lambda: StubHub(upstream(build.files)))
    assert cli.main(build.argv()) == 0
    return build


def lock(build: Build, *extra: str) -> int:
    return cli.main(["lock", str(build.recipe_path), str(build.out), *extra])


def outputs(build: Build) -> dict[str, str]:
    return tomllib.loads(build.recipe_path.read_text())["outputs"]


def test_a_lock_round_trip_keeps_comments_and_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = built(tmp_path, monkeypatch)
    text = "# reviewed by hand; lock keeps this\n" + build.recipe_path.read_text().replace(
        "[[steps]]", "[[steps]]  # step comment", 1
    )
    build.recipe_path.write_text(text)
    assert lock(build) == 0
    locked = build.recipe_path.read_text()
    assert locked.startswith(text)
    assert locked[len(text) :].startswith("\n[outputs]\n")
    assert set(outputs(build)) == {
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "tokenizer/tokenizer.json",
    }
    assert outputs(build)["config.json"] == sha256(build.files["base"]["config.json"])
    assert cli.main(["verify", str(build.recipe_path), str(build.out)]) == 0


def test_locking_twice_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = built(tmp_path, monkeypatch)
    assert lock(build) == 0
    text = build.recipe_path.read_text()
    assert lock(build) == 0
    assert build.recipe_path.read_text() == text


def test_refuses_a_carried_file_that_differs_from_its_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = built(tmp_path, monkeypatch)
    text = build.recipe_path.read_text()
    (build.out / "config.json").unlink()  # a hardlink: replace it, never write into the cache's blob
    (build.out / "config.json").write_text('{"model_type": "other"}')
    assert lock(build) == 1
    assert build.recipe_path.read_text() == text
    err = capsys.readouterr().err
    assert "config.json: sha256" in err
    assert "but no step changes it and sources.base pins" in err


def test_refuses_to_replace_existing_hashes_without_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = built(tmp_path, monkeypatch)
    doc = tomlkit.parse(build.recipe_path.read_text())
    doc["outputs"] = {"model-00002-of-00002.safetensors": "0" * 64}
    build.recipe_path.write_text(tomlkit.dumps(doc))
    text = build.recipe_path.read_text()
    assert lock(build) == 1
    assert build.recipe_path.read_text() == text
    assert 'mismatch: outputs."model-00002-of-00002.safetensors": the recipe has ' + "0" * 64 in (
        capsys.readouterr().err
    )
    assert lock(build, "--replace") == 0
    assert outputs(build)["model-00002-of-00002.safetensors"] == sha256(
        (build.out / "model-00002-of-00002.safetensors").read_bytes()
    )


def test_refuses_an_incomplete_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = built(tmp_path, monkeypatch)
    (build.out / "tokenizer" / "tokenizer.json").unlink()
    (build.out / "README.md").write_text("extra")
    assert lock(build) == 1
    err = capsys.readouterr().err
    assert "tokenizer/tokenizer.json: not in" in err
    assert "README.md: in" in err
    assert "outputs" not in tomllib.loads(build.recipe_path.read_text())


def test_a_changed_step_under_unchanged_outputs_exits_1_with_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = built(tmp_path, monkeypatch)
    assert lock(build) == 0
    doc = tomlkit.parse(build.recipe_path.read_text())
    del doc["steps"][2]  # the lm_head merge
    build.recipe_path.write_text(tomlkit.dumps(doc))
    for path in sorted(build.out.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    build.out.rmdir()
    assert cli.main(build.argv()) == 1
    assert not build.out.exists()
    assert not build.out.with_name("out.partial").exists()
    # the shard is now linked unchanged, so its locked hash is refused before anything is written
    err = capsys.readouterr().err
    assert 'outputs."model-00001-of-00002.safetensors": the recipe locks ' in err
    assert "but no step changes the file and sources.base pins" in err


def test_a_directory_that_does_not_exist_is_a_usage_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    assert lock(build) == 2
