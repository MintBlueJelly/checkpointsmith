"""R-24: the CLI's commands, `--version` and its exit codes (ADR-0005); R-22: HOME and TMPDIR created at start."""

import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from support import Checkpoint

from checkpointsmith import __version__
from checkpointsmith.cli import main


def test_prints_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_:
        main(["--version"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out == f"checkpointsmith {__version__}\n"


def test_the_installed_command_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "checkpointsmith", "--version"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    assert result.stdout.startswith("checkpointsmith ")


def test_exits_0_on_success(checkpoint: Checkpoint) -> None:
    assert main(["verify", str(checkpoint.recipe_path), str(checkpoint.root)]) == 0


def test_exits_1_when_a_check_fails(checkpoint: Checkpoint) -> None:
    (checkpoint.root / "config.json").write_text("{}")
    assert main(["verify", str(checkpoint.recipe_path), str(checkpoint.root)]) == 1


@pytest.mark.parametrize("argv", [[], ["build"], ["verify"], ["verify", "r.toml"], ["pin", "r.toml", "--bogus"]])
def test_exits_2_on_a_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_:
        main(argv)
    assert exit_.value.code == 2


def test_exits_2_when_the_recipe_does_not_exist(checkpoint: Checkpoint) -> None:
    assert main(["verify", str(checkpoint.root / "absent.toml"), str(checkpoint.root)]) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_exits_3_when_a_file_cannot_be_read(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "tokenizer.json").chmod(0)
    try:
        assert main(["verify", str(checkpoint.recipe_path), str(checkpoint.root)]) == 3
    finally:
        (checkpoint.root / "tokenizer.json").chmod(0o644)
    assert "PermissionError" in capsys.readouterr().err


def test_creates_the_directories_home_and_tmpdir_name(
    checkpoint: Checkpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-22: the image points HOME and TMPDIR below the output volume, which starts empty."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(work / ".home"))
    monkeypatch.setenv("TMPDIR", str(work / ".tmp"))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert main(["build", str(checkpoint.recipe_path), str(checkpoint.root), "--offline"]) == 0
    assert stat.S_IMODE((work / ".home").stat().st_mode) == 0o700
    assert stat.S_IMODE((work / ".tmp").stat().st_mode) == 0o700
    assert tempfile.gettempdir() == str(work / ".tmp")


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_exits_3_when_tmpdir_cannot_be_created(
    checkpoint: Checkpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R-22: a read-only output volume is an environment error, named before any work starts."""
    work = tmp_path / "work"
    work.mkdir(mode=0o500)
    monkeypatch.setenv("TMPDIR", str(work / ".tmp"))
    monkeypatch.setattr(tempfile, "tempdir", None)
    try:
        assert main(["build", str(checkpoint.recipe_path), str(checkpoint.root), "--offline"]) == 3
    finally:
        work.chmod(0o700)
    assert "PermissionError" in capsys.readouterr().err


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_a_command_that_does_not_reach_the_hub_runs_without_home_and_tmpdir(
    checkpoint: Checkpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside the image, an account's HOME may be a path nobody can create, such as /nonexistent."""
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    monkeypatch.setenv("HOME", str(locked / "home"))
    monkeypatch.setenv("TMPDIR", str(locked / "tmp"))
    monkeypatch.setattr(tempfile, "tempdir", None)
    try:
        assert main(["verify", str(checkpoint.recipe_path), str(checkpoint.root)]) == 0
    finally:
        locked.chmod(0o700)
    assert not (locked / "home").exists()
