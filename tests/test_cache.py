"""R-7, R-24: `build` reads a hub cache as it is, fetches only what it lacks and refuses what does not match."""

import os
from pathlib import Path

import pytest
from support import SOURCES, Build, StubHub, make_build, put_in_cache, upstream

from checkpointsmith import cli
from checkpointsmith.errors import EnvironmentFailure, Failure


def run(build: Build, hub: StubHub, monkeypatch: pytest.MonkeyPatch, *extra: str) -> int:
    monkeypatch.setattr(cli, "make_hub", lambda: hub)
    return cli.main(build.argv(*extra))


def no_output(build: Build) -> bool:
    return not build.out.exists() and not build.out.with_name("out.partial").exists()


def test_uses_an_existing_hub_cache_without_a_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    hub = StubHub(upstream(build.files))
    assert run(build, hub, monkeypatch) == 0
    assert hub.downloads == []


def test_fetches_only_the_missing_files_one_request_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    for path in ("config.json", "model-00002-of-00002.safetensors"):
        build.blob("base", path).unlink()
    hub = StubHub(upstream(build.files))
    assert run(build, hub, monkeypatch) == 0
    assert sorted(hub.downloads) == [
        ("example/base", "config.json", False),
        ("example/base", "model-00002-of-00002.safetensors", False),
    ]
    assert "sources: 9 file(s) checked, 2 fetched" in capsys.readouterr().err


def test_fetches_into_the_output_volume_without_a_cache_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_build(tmp_path, cached=False)
    hub = StubHub(upstream(build.files))
    monkeypatch.setattr(cli, "make_hub", lambda: hub)
    assert cli.main(["build", str(build.recipe_path), str(build.out)]) == 0
    assert len(hub.downloads) == 9
    assert (build.out.parent / ".checkpointsmith-cache" / "models--example--base" / "blobs").is_dir()


def test_a_tampered_cached_source_is_fetched_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    blob = build.blob("base", "config.json")
    blob.write_bytes(b'{"tampered": true}')
    hub = StubHub(upstream(build.files))
    assert run(build, hub, monkeypatch) == 0
    assert hub.downloads == [("example/base", "config.json", True)]
    assert (build.out / "config.json").read_bytes() == build.files["base"]["config.json"]
    assert "the cached file has sha256" in capsys.readouterr().err


class LinksTheBlobItHolds(StubHub):
    """A Hub that, without force, links the damaged blob the cache already holds, as huggingface_hub does."""

    def __init__(self, upstream: dict[str, dict[str, bytes]], damaged: bytes) -> None:
        super().__init__(upstream)
        self.damaged = damaged

    def download(self, repo: str, revision: str, path: str, cache: Path, force: bool) -> None:
        if force:
            return super().download(repo, revision, path, cache, force)
        self.downloads.append((repo, path, force))
        put_in_cache(cache, repo, revision, path, self.damaged)


def test_a_damaged_blob_linked_without_a_fetch_is_fetched_once_more_with_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    _, revision = SOURCES["base"]
    (build.cache / "models--example--base" / "snapshots" / revision / "config.json").unlink()
    hub = LinksTheBlobItHolds(upstream(build.files), damaged=b'{"damaged": true}')
    assert run(build, hub, monkeypatch) == 0
    assert hub.downloads == [("example/base", "config.json", False), ("example/base", "config.json", True)]
    assert (build.out / "config.json").read_bytes() == build.files["base"]["config.json"]
    assert "the cached blob has sha256" in capsys.readouterr().err


def test_a_missing_file_that_differs_after_its_refetch_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    build.blob("base", "config.json").unlink()
    tampered = upstream(build.files)
    tampered["example/base"]["config.json"] = b"tampered upstream"
    hub = StubHub(tampered)
    assert run(build, hub, monkeypatch) == 1
    assert hub.downloads == [("example/base", "config.json", False), ("example/base", "config.json", True)]
    assert no_output(build)
    assert 'sources.base.files."config.json": the fetched file has sha256' in capsys.readouterr().err


def test_a_tampered_source_exits_1_and_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    build.blob("donor", "model-00001-of-00002.safetensors").write_bytes(b"tampered")
    tampered = upstream(build.files)
    tampered["example/donor"]["model-00001-of-00002.safetensors"] = b"tampered upstream"
    hub = StubHub(tampered)
    assert run(build, hub, monkeypatch) == 1
    assert len(hub.downloads) == 1
    assert no_output(build)
    assert 'sources.donor.files."model-00001-of-00002.safetensors": the fetched file has sha256' in (
        capsys.readouterr().err
    )


def test_a_tampered_source_offline_exits_1_and_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_build(tmp_path)
    build.blob("adapter", "peft/adapter_config.json").write_bytes(b"{}")
    hub = StubHub(upstream(build.files))
    assert run(build, hub, monkeypatch, "--offline") == 1
    assert hub.downloads == []
    assert no_output(build)


def test_a_missing_file_exits_1_and_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    build.blob("base", "tokenizer/tokenizer.json").unlink()
    assert run(build, StubHub(upstream(build.files)), monkeypatch, "--offline") == 1
    assert no_output(build)
    assert "not in the cache" in capsys.readouterr().err


def test_a_file_the_hub_does_not_have_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    build.blob("base", "config.json").unlink()
    hub = StubHub(upstream(build.files), failure=Failure("example/base: file not found"))
    assert run(build, hub, monkeypatch) == 1
    assert no_output(build)


def test_a_fetch_whose_network_fails_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    build.blob("base", "config.json").unlink()
    hub = StubHub(upstream(build.files), failure=EnvironmentFailure("example/base: Hub request failed"))
    assert run(build, hub, monkeypatch) == 3
    assert no_output(build)


def test_a_wrong_count_exits_1_and_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    build.recipe["steps"][0]["count"] = 3
    build.write_recipe()
    assert run(build, StubHub(upstream(build.files)), monkeypatch) == 1
    assert no_output(build)
    assert "steps[1].count: the pattern selects 2 tensor(s) of sources.base, the step asserts 3" in (
        capsys.readouterr().err
    )


def test_a_cached_link_that_leaves_the_cache_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_bytes(build.files["base"]["config.json"])
    _, revision = SOURCES["base"]
    link = build.cache / "models--example--base" / "snapshots" / revision / "config.json"
    link.unlink()
    link.symlink_to(os.path.relpath(outside, link.parent))
    assert run(build, StubHub(upstream(build.files)), monkeypatch) == 1
    assert no_output(build)
    assert "resolves outside its root" in capsys.readouterr().err


def test_a_cache_file_at_another_revision_is_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    _, revision = SOURCES["base"]
    (build.cache / "models--example--base" / "snapshots" / revision / "config.json").unlink()
    put_in_cache(build.cache, "example/base", "2" * 40, "config.json", build.files["base"]["config.json"])
    hub = StubHub(upstream(build.files))
    assert run(build, hub, monkeypatch) == 0
    assert hub.downloads == [("example/base", "config.json", False)]
