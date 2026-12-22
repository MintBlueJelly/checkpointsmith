"""R-6: `pin` fills missing hashes from the Hub, never changes one, and warns about unpublished revisions."""

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from support import BASE_REVISION, sha256

from checkpointsmith import cli
from checkpointsmith.hub import RemoteFile

LFS_SHARD = sha256(b"shard")
CONFIG = b'{"model_type": "example"}'

RECIPE = f"""# a reviewed comment that pin keeps
format = 1
name = "example"

[sources.base]
repo = "example/base"
revision = "{BASE_REVISION}"  # pinned by hand
carry = true

[sources.base.files]
"config.json" = ""
"model.safetensors" = ""
"tokenizer.json" = "{sha256(b"tokenizer")}"
"""


@dataclass
class StubHub:
    """A Hub with one repository; `published` lists the revisions on the default branch or a tag."""

    files_at: dict[str, RemoteFile | bytes] = field(
        default_factory=lambda: {
            "config.json": CONFIG,
            "model.safetensors": RemoteFile("model.safetensors", 5, LFS_SHARD),
            "tokenizer.json": b"tokenizer",
        }
    )
    published_revisions: set[str] = field(default_factory=lambda: {BASE_REVISION})
    downloads: list[str] = field(default_factory=list)

    def files(self, repo: str, revision: str, paths: list[str]) -> dict[str, RemoteFile]:
        assert (repo, revision) == ("example/base", BASE_REVISION)
        result = {}
        for path in paths:
            value = self.files_at.get(path)
            if isinstance(value, bytes):
                result[path] = RemoteFile(path, len(value), None)
            elif value is not None:
                result[path] = value
        return result

    def sha256(self, repo: str, revision: str, path: str) -> str:
        self.downloads.append(path)
        value = self.files_at[path]
        assert isinstance(value, bytes), "pin downloads only files the Hub has no sha256 for"
        return sha256(value)

    def published(self, repo: str, revision: str) -> bool:
        return revision in self.published_revisions


def run_pin(tmp_path: Path, hub: StubHub, monkeypatch: pytest.MonkeyPatch, text: str = RECIPE) -> tuple[int, Path]:
    path = tmp_path / "recipe.toml"
    path.write_text(text)
    monkeypatch.setattr(cli, "make_hub", lambda: hub)
    return cli.main(["pin", str(path)]), path


def test_fills_missing_hashes_and_keeps_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = StubHub()
    code, path = run_pin(tmp_path, hub, monkeypatch)
    assert code == 0
    expected = RECIPE.replace('"config.json" = ""', f'"config.json" = "{sha256(CONFIG)}"').replace(
        '"model.safetensors" = ""', f'"model.safetensors" = "{LFS_SHARD}"'
    )
    assert path.read_text() == expected
    assert sorted(hub.downloads) == ["config.json", "tokenizer.json"]  # small files are hashed, LFS ones are not
    err = capsys.readouterr().err
    assert "pin: 3 file(s) checked, 2 hash(es) added" in err
    assert "warning" not in err


def test_a_fully_pinned_recipe_is_left_byte_for_byte(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = RECIPE.replace('"config.json" = ""', f'"config.json" = "{sha256(CONFIG)}"').replace(
        '"model.safetensors" = ""', f'"model.safetensors" = "{LFS_SHARD}"'
    )
    code, path = run_pin(tmp_path, StubHub(), monkeypatch, text)
    assert code == 0
    assert path.read_text() == text


def test_a_differing_hash_exits_1_and_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = StubHub()
    hub.files_at["tokenizer.json"] = b"tokenizer, changed upstream"
    code, path = run_pin(tmp_path, hub, monkeypatch)
    assert code == 1
    assert path.read_text() == RECIPE
    err = capsys.readouterr().err
    assert f'mismatch: sources.base.files."tokenizer.json": the recipe has {sha256(b"tokenizer")}' in err
    assert "the recipe is unchanged" in err


def test_a_file_missing_at_the_revision_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = StubHub()
    del hub.files_at["config.json"]
    code, path = run_pin(tmp_path, hub, monkeypatch)
    assert code == 1
    assert path.read_text() == RECIPE
    assert f'sources.base.files."config.json": not in example/base at {BASE_REVISION}' in capsys.readouterr().err


def test_a_revision_only_in_a_pull_request_warns_without_changing_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = StubHub(published_revisions=set())
    code, path = run_pin(tmp_path, hub, monkeypatch)
    assert code == 0
    assert sha256(CONFIG) in path.read_text()
    err = capsys.readouterr().err
    assert f"warning: sources.base.revision {BASE_REVISION} is in neither the history" in err
    assert "pull request" in err


def test_refuses_a_malformed_recipe_before_asking_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = run_pin(tmp_path, StubHub(), monkeypatch, RECIPE.replace(BASE_REVISION, BASE_REVISION[:7]))
    assert code == 1
    assert "sources.base.revision: must be a full commit revision" in capsys.readouterr().err


def test_a_recipe_that_does_not_exist_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "make_hub", StubHub)
    assert cli.main(["pin", str(tmp_path / "absent.toml")]) == 2
    assert "no such recipe file" in capsys.readouterr().err
