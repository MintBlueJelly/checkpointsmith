import hashlib
import shutil
from pathlib import Path

import pytest
import suite
from support import Checkpoint, git, make_checkpoint, make_released

from checkpointsmith import card

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkpoint(tmp_path: Path) -> Checkpoint:
    """A synthetic checkpoint with quantized MTP experts and its locked recipe."""
    return make_checkpoint(tmp_path)


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clean checkout with this repository's recipes at the tag v9.9.9, which the suites take for their own."""
    root = tmp_path / "checkout"
    shutil.copytree(ROOT / "recipes", root / "recipes")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "test: add recipes")
    git(root, "tag", "v9.9.9")
    monkeypatch.setattr(suite, "ROOT", root)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return root


@pytest.fixture
def released(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The checkout the card takes for its own, on the release tag v9.9.9."""
    root = make_released(tmp_path / "released")
    monkeypatch.setattr(card, "ROOT", root)
    return root


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """Stands in for the network: the files by the last part of their URL or path, empty when not set.

    A real download's sha256 is checked by the suites; here the check is skipped, as the files are made up.
    """
    files: dict[str, bytes] = {}

    def local(name: str) -> Path:
        content = files.get(name.rsplit("/", 1)[-1], b"")
        path = tmp_path / "downloads" / hashlib.sha256(content).hexdigest()
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
        return path

    monkeypatch.setattr(suite, "fetch", lambda url, sha256: local(url))
    monkeypatch.setattr(suite, "fetch_hub", lambda repo, revision, path, sha256, repo_type: local(path))
    return files
