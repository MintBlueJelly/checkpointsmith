"""R-4, R-15, R-24: `build`'s output lifecycle (ADR-0006), its exit codes and its peak-memory report."""

import errno
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import tomlkit
from support import (
    BASE_REVISION,
    DONOR_REVISION,
    Build,
    StubHub,
    dump,
    make_build,
    run_for_peak_memory,
    sha256,
    upstream,
)

from checkpointsmith import build as build_module
from checkpointsmith import cli


def run(build: Build, *extra: str, hub: StubHub | None = None, monkeypatch: pytest.MonkeyPatch) -> int:
    stub = hub or StubHub(upstream(build.files))
    monkeypatch.setattr(cli, "make_hub", lambda: stub)
    return cli.main(build.argv(*extra))


def locked(build: Build, monkeypatch: pytest.MonkeyPatch) -> None:
    """Build, lock and remove the output, leaving a locked recipe."""
    assert run(build, monkeypatch=monkeypatch) == 0
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    for path in sorted(build.out.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    build.out.rmdir()


def test_builds_a_recipe_that_verify_then_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch=monkeypatch) == 0
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    assert cli.main(["verify", str(build.recipe_path), str(build.out)]) == 0
    assert sorted(p.name for p in build.out.parent.iterdir()) == ["out", "out.lock"]


def test_hardlinks_unchanged_files_from_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch=monkeypatch) == 0
    for path in ("config.json", "tokenizer/tokenizer.json", "model.safetensors.index.json"):
        output = build.out / path
        assert not output.is_symlink()
        assert output.stat().st_nlink == 2
        assert output.samefile(build.blob("base", path))
    rewritten = build.out / "model-00001-of-00002.safetensors"
    assert rewritten.stat().st_nlink == 1
    assert not rewritten.samefile(build.blob("base", "model-00001-of-00002.safetensors"))


def test_copies_a_file_when_linking_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)

    def cross_device(*_: object, **__: object) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", cross_device)
    assert run(build, monkeypatch=monkeypatch) == 0
    output = build.out / "config.json"
    assert output.stat().st_nlink == 1
    assert output.read_bytes() == build.files["base"]["config.json"]
    assert "0 hardlinked and 3 copied" in capsys.readouterr().err


KILLED = """
import os, signal, sys
from checkpointsmith import build, cli

written = build._write_shard

def write_then_die(*args):
    result = written(*args)
    os.kill(os.getpid(), signal.SIGKILL)
    return result

build._write_shard = write_then_die
sys.exit(cli.main(sys.argv[1:]))
"""


def test_a_build_killed_midway_leaves_no_output_and_the_next_run_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_build(tmp_path)
    killed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(KILLED), *build.argv("--offline")], capture_output=True, check=False
    )
    assert killed.returncode == -9
    assert not build.out.exists()
    partial = build.out.with_name("out.partial")
    assert (partial / "model-00001-of-00002.safetensors").exists()
    assert run(build, "--offline", monkeypatch=monkeypatch) == 0
    assert not partial.exists()
    assert (build.out / "model-00002-of-00002.safetensors").exists()


def test_a_late_refusal_leaves_no_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    locked(build, monkeypatch)
    doc = tomlkit.parse(build.recipe_path.read_text())
    shard = "model-00002-of-00002.safetensors"  # rewritten by the grafts, so its hash is known only once written
    good = str(doc["outputs"][shard])
    doc["outputs"][shard] = "0" * 64
    build.recipe_path.write_text(tomlkit.dumps(doc))
    assert run(build, monkeypatch=monkeypatch) == 1
    assert not build.out.exists()
    assert not build.out.with_name("out.partial").exists()
    assert f'mismatch: outputs."{shard}": built {good}, the recipe locks {"0" * 64}' in capsys.readouterr().err


def test_a_locked_hash_that_differs_from_an_unchanged_files_pin_refuses_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    locked(build, monkeypatch)
    doc = tomlkit.parse(build.recipe_path.read_text())
    doc["outputs"]["config.json"] = "0" * 64
    build.recipe_path.write_text(tomlkit.dumps(doc))

    def no_write(*_: object) -> None:
        raise AssertionError("the build wrote its output")

    monkeypatch.setattr(build_module, "write", no_write)
    assert run(build, monkeypatch=monkeypatch) == 1
    assert not build.out.exists()
    assert not build.out.with_name("out.partial").exists()
    pin = sha256(build.files["base"]["config.json"])
    expected = f'outputs."config.json": the recipe locks {"0" * 64}, but no step changes the file'
    assert f"{expected} and sources.base pins {pin}" in capsys.readouterr().err


def test_a_source_that_changes_in_the_cache_during_the_build_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    donor = build.blob("donor", "model-00001-of-00002.safetensors")
    real_write = build_module.write

    def write_after_a_change(*args: Any) -> dict[str, str]:
        # one byte of a grafted donor tensor changes in place after the source was hashed
        with open(donor, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([last[0] ^ 0xFF]))
        # a fast test may change the file within one tick of a coarse file system clock
        stat = donor.stat()
        os.utime(donor, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        return real_write(*args)

    monkeypatch.setattr(build_module, "write", write_after_a_change)
    assert run(build, monkeypatch=monkeypatch) == 1
    assert not build.out.exists()
    assert not build.out.with_name("out.partial").exists()
    err = capsys.readouterr().err
    donor_field = 'sources.donor.files."model-00001-of-00002.safetensors"'
    assert f"mismatch: {donor_field}: the cached file changed during the build" in err
    assert "build: 1 source file(s) changed during the build; nothing is kept" in err


def test_a_second_concurrent_run_exits_3_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    hub = StubHub(upstream(build.files))
    with open(build.out.with_name("out.lock"), "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(build, hub=hub, monkeypatch=monkeypatch) == 3
    assert "another run holds the lock" in capsys.readouterr().err
    assert not build.out.exists()
    assert not build.out.with_name("out.partial").exists()


def test_an_existing_output_that_verifies_exits_0_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch=monkeypatch) == 0
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    before = {p: p.stat().st_mtime_ns for p in build.out.rglob("*")}
    hub = StubHub(upstream(build.files))
    assert run(build, hub=hub, monkeypatch=monkeypatch) == 0
    assert {p: p.stat().st_mtime_ns for p in build.out.rglob("*")} == before
    assert hub.downloads == []
    assert "exists and verifies, 5 file(s) match the recipe" in capsys.readouterr().err


def test_an_existing_output_with_a_card_and_a_download_folder_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch=monkeypatch) == 0
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    (build.out / "README.md").write_text("# The card")
    (build.out / ".cache" / "huggingface").mkdir(parents=True)
    (build.out / ".cache" / "huggingface" / ".gitignore").write_text("*")
    assert run(build, monkeypatch=monkeypatch) == 0
    err = capsys.readouterr().err
    assert "companion: README.md: " in err and "companion: .cache/huggingface/: " in err
    (build.out / "notes.txt").write_text("x")
    assert run(build, monkeypatch=monkeypatch) == 1
    assert "mismatch: extra: notes.txt" in capsys.readouterr().err


def test_a_tampered_existing_output_exits_1_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch=monkeypatch) == 0
    assert cli.main(["lock", str(build.recipe_path), str(build.out)]) == 0
    shard = build.out / "model-00002-of-00002.safetensors"
    tampered = bytearray(shard.read_bytes())
    tampered[-1] ^= 1
    shard.write_bytes(tampered)
    assert run(build, monkeypatch=monkeypatch) == 1
    assert shard.read_bytes() == tampered
    assert not build.out.with_name("out.partial").exists()
    err = capsys.readouterr().err
    assert "mismatch: sha256: model-00002-of-00002.safetensors" in err
    assert "exists and does not match the recipe; it is left as it is" in err


def test_an_existing_output_of_an_unlocked_recipe_exits_1_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build = make_build(tmp_path)
    assert run(build, monkeypatch=monkeypatch) == 0
    assert run(build, monkeypatch=monkeypatch) == 1
    assert "the recipe is not locked" in capsys.readouterr().err


def test_removes_what_a_killed_run_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    partial = build.out.with_name("out.partial")
    partial.mkdir()
    (partial / "config.json").write_text("half written")
    assert run(build, monkeypatch=monkeypatch) == 0
    assert not partial.exists()
    assert (build.out / "config.json").read_bytes() == build.files["base"]["config.json"]


def test_a_partial_output_that_is_a_link_is_removed_without_following_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_build(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep").write_text("kept")
    build.out.with_name("out.partial").symlink_to(elsewhere)
    assert run(build, monkeypatch=monkeypatch) == 0
    assert (elsewhere / "keep").read_text() == "kept"


def test_an_output_without_a_parent_below_the_volume_root_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = make_build(tmp_path)
    build.out = tmp_path / "absent" / "out"
    assert run(build, monkeypatch=monkeypatch) == 2
    build.out = Path("/")
    assert run(build, monkeypatch=monkeypatch) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes anywhere")
def test_an_output_in_a_read_only_directory_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build = make_build(tmp_path)
    build.out.parent.chmod(0o555)
    try:
        assert run(build, monkeypatch=monkeypatch) == 2
    finally:
        build.out.parent.chmod(0o755)


MEMORY = 512 * 1024 * 1024
TENSOR = 1024 * 1024


def _cache_big_shard(cache: Path, repo: str, revision: str, fill: int) -> str:
    """A 512 MiB shard of 1 MiB tensors in the hub cache, written block by block; returns its sha256."""
    count = MEMORY // TENSOR
    entries = {
        f"t.{i:04d}": {"dtype": "U8", "shape": [TENSOR], "data_offsets": [i * TENSOR, (i + 1) * TENSOR]}
        for i in range(count)
    }
    raw = json.dumps(entries, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    folder = cache / ("models--" + repo.replace("/", "--"))
    blob = folder / "blobs" / f"shard-{fill}"
    blob.parent.mkdir(parents=True)
    digest = hashlib.sha256()
    with open(blob, "wb") as f:
        for data in [len(raw).to_bytes(8, "little") + raw] + [bytes([fill]) * TENSOR] * count:
            f.write(data)
            digest.update(data)
    link = folder / "snapshots" / revision / "model.safetensors"
    link.parent.mkdir(parents=True)
    link.symlink_to(os.path.relpath(blob, link.parent))
    return digest.hexdigest()


def test_peak_memory_follows_the_largest_tensor_not_the_shard(tmp_path: Path) -> None:
    # every 1 MiB tensor of a 512 MiB shard is grafted: a build that read whole files would hold 512 MiB at once
    cache = tmp_path / "hub"
    sources = {}
    for sid, repo, revision, fill in (
        ("base", "example/base", BASE_REVISION, 0),
        ("donor", "example/donor", DONOR_REVISION, 1),
    ):
        digest = _cache_big_shard(cache, repo, revision, fill)
        sources[sid] = {"repo": repo, "revision": revision, "files": {"model.safetensors": digest}}
    sources["base"]["carry"] = True
    recipe = {
        "format": 1,
        "name": "memory",
        "sources": sources,
        "steps": [{"op": "graft", "into": "base", "donor": "donor", "pattern": r"t\.\d+", "count": MEMORY // TENSOR}],
    }
    path = tmp_path / "memory.toml"
    path.write_text(dump(recipe))
    (tmp_path / "volume").mkdir()
    out = tmp_path / "volume" / "out"
    result = run_for_peak_memory(
        [sys.executable, "-m", "checkpointsmith", "build", str(path), str(out), "--cache", str(cache), "--offline"]
    )
    assert result.returncode == 0, result.stderr
    assert (out / "model.safetensors").stat().st_size > MEMORY
    peak = int(result.stderr.split("peak resident memory ")[1].split(" MiB")[0])
    assert peak < 160, result.stderr
