import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "publication_screen.py"


FORGE = "https://pumpkin.example.test"


def run(
    repo: Path,
    patterns: str | None = None,
    ci: bool = False,
    args: tuple[str, ...] = (),
    stdin: str = "",
    forge: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("CI", "GITHUB_SERVER_URL", "PUBLICATION_SCREEN_PATTERNS")}
    if patterns is not None:
        env["PUBLICATION_SCREEN_PATTERNS"] = patterns
    if ci:
        env["CI"] = "true"
    if forge is not None:
        env["GITHUB_SERVER_URL"] = forge
    return subprocess.run(
        [sys.executable, "-I", SCRIPT, *args], cwd=repo, env=env, input=stdin, capture_output=True, text=True
    )


def commit(repo: Path, files: dict[str, str], message: str = "test: add files", email: str = "t@example.test") -> None:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    subprocess.run(["git", "add", *files], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-qm", message], cwd=repo, env=identity(email), check=True
    )


def identity(email: str = "t@example.test") -> dict[str, str]:
    """The environment with a test identity; GIT_AUTHOR_* and GIT_COMMITTER_* take precedence over git config."""
    return os.environ | {
        f"GIT_{role}_{field}": value
        for role in ("AUTHOR", "COMMITTER")
        for field, value in (("NAME", "t"), ("EMAIL", email))
    }


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    return tmp_path


def test_passes_a_clean_repository(repo: Path) -> None:
    commit(repo, {"README.md": "Serve on 127.0.0.1 or api.example.test.\n"})
    assert run(repo, ci=True, patterns="pumpkin").returncode == 0


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("data in /var/home/someone/models\n", "home directory"),
        ("see http://gpu1.internal/metrics\n", "internal host"),
        ("host gpu1.lan answers\n", "internal host"),
        ("connect to 192.168.4.20\n", "private IPv4"),
        ("tunnel to 100.71.3.9\n", "private IPv4"),
        ("route fd12:3456::1\n", "private IPv6"),
    ],
)
def test_finds_generic_patterns(repo: Path, text: str, label: str) -> None:
    commit(repo, {"notes.md": text})
    result = run(repo)
    assert result.returncode == 1
    assert "notes.md (blob " in result.stdout
    assert f":1: {label}" in result.stdout


@pytest.mark.parametrize(
    "text",
    [
        "state = threading.local()\n",
        "from pkg.internal import x\n",
        "https://example.test/home/page\n",
        "pip install pkg==1.10.2\n",
    ],
)
def test_passes_code_that_only_looks_internal(repo: Path, text: str) -> None:
    commit(repo, {"code.py": text})
    assert run(repo).returncode == 0


def test_allow_marker_exempts_a_line_from_generic_patterns_only(repo: Path) -> None:
    commit(repo, {"Containerfile": "WORKDIR /home/nonroot  # publication-screen: allow pumpkin\n"})
    assert run(repo).returncode == 0
    result = run(repo, patterns="pumpkin")
    assert result.returncode == 1
    assert "private pattern 1" in result.stdout


def test_names_a_private_pattern_by_number_only(repo: Path) -> None:
    commit(repo, {"notes.md": "built on Marmalade\n"})
    result = run(repo, patterns="pumpkin\nmarmalade\n")
    assert result.returncode == 1
    assert ":1: private pattern 2" in result.stdout
    assert "marmalade" not in result.stdout.lower()


def test_finds_a_detail_a_later_commit_removed(repo: Path) -> None:
    commit(repo, {"notes.md": "connect to 10.0.0.7\n"})
    commit(repo, {"notes.md": "clean\n"}, message="fix: remove the address")
    result = run(repo)
    assert result.returncode == 1
    assert "private IPv4" in result.stdout


def test_screens_commit_messages_and_identities(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"}, message="fix: measured on 10.0.0.7")
    commit(repo, {"b.md": "clean\n"}, email="t@pumpkin.example.test")
    result = run(repo, patterns="pumpkin")
    assert result.returncode == 1
    assert ": private IPv4" in result.stdout
    assert ": private pattern 1" in result.stdout


MERGE = (
    "feat: a phase (#2)\n\nBody.\n\n"
    "Reviewed-on: https://pumpkin.example.test/o/r/pulls/2\nCo-authored-by: t <t@example.test>"
)


def test_skips_the_forge_merge_trailer(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"}, message=MERGE)
    assert run(repo, patterns="pumpkin", forge=FORGE).returncode == 0
    assert run(repo, patterns="pumpkin", forge=FORGE.upper() + "/").returncode == 0


def test_takes_the_forge_from_the_origin_remote(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"}, message=MERGE)
    remote = "https://user:token@pumpkin.example.test/o/r.git"
    subprocess.run(["git", "remote", "add", "origin", remote], cwd=repo, check=True)
    assert run(repo, patterns="pumpkin").returncode == 0


def test_skips_nothing_when_the_forge_is_unknown(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"}, message=MERGE)
    assert run(repo, patterns="pumpkin").returncode == 1
    assert run(repo, patterns="pumpkin", forge="ssh://pumpkin.example.test").returncode == 1


@pytest.mark.parametrize(
    "message",
    [
        "fix: x\n\nReviewed-on: https://pumpkin.example.test/o/r/pulls/2\n\nlast paragraph",
        "fix: x\n\nSee https://pumpkin.example.test/o/r/pulls/2",
        "fix: x\n\nReviewed-on: https://example.test/ measured on pumpkin",
        "fix: x\n\nReviewed-by: pumpkin",
        "fix: x\n\nReviewed-on: https://pumpkin.example.test/o/r/issues/2",
        "fix: x\n\nReviewed-on: /home/pumpkin/notes",
        "fix: x\n\nReviewed-on: https://pumpkin.example.test.other.test/o/r/pulls/2",
        "fix: x\n\nReviewed-on: http://pumpkin.example.test/o/r/pulls/2",
        "fix: x\n\nReviewed-on: https://pumpkin.example.test:8443/o/r/pulls/2",
        "fix: x\n\nReviewed-on: https://user:pumpkin@pumpkin.example.test/o/r/pulls/2",
        "fix: x\n\nReviewed-on: https://pumpkin.example.test/pumpkin/r/pulls/2",
        "fix: x\n\nReviewed-on: https://pumpkin.example.test/o/pumpkin/pulls/2",
    ],
    ids=[
        "not the last paragraph",
        "not a trailer",
        "more than a URL",
        "another trailer",
        "not a pull request URL",
        "not a URL",
        "another host",
        "another scheme",
        "another port",
        "user-info",
        "a private owner",
        "a private repository",
    ],
)
def test_screens_everything_else_in_a_message(repo: Path, message: str) -> None:
    commit(repo, {"a.md": "clean\n"}, message=message)
    result = run(repo, patterns="pumpkin", forge=FORGE)
    assert result.returncode == 1
    assert ": private pattern 1" in result.stdout


@pytest.mark.parametrize(
    ("host", "label"),
    [("10.0.0.7", "private IPv4"), ("gpu1.lan", "internal host"), ("pumpkin.example.test", "private pattern 1")],
)
def test_screens_a_trailer_from_another_forge(repo: Path, host: str, label: str) -> None:
    commit(repo, {"a.md": "clean\n"}, message=f"fix: x\n\nReviewed-on: https://{host}/o/r/pulls/2")
    result = run(repo, patterns="pumpkin", forge="https://forge.example.test")
    assert result.returncode == 1
    assert f": {label}" in result.stdout


def object_commit(repo: Path, message: bytes) -> None:
    """A commit whose message git itself would not write, made from its raw object."""
    commit(repo, {"a.md": "clean\n"})
    tree = subprocess.run(["git", "rev-parse", "HEAD^{tree}"], cwd=repo, capture_output=True, text=True).stdout
    raw = f"tree {tree.strip()}\nauthor t <t@example.test> 1 +0000\ncommitter t <t@example.test> 1 +0000\n\n"
    made = subprocess.run(
        ["git", "hash-object", "-t", "commit", "-w", "--literally", "--stdin"],
        cwd=repo,
        input=raw.encode() + message,
        capture_output=True,
        check=True,
    )
    subprocess.run(["git", "update-ref", "refs/heads/raw", made.stdout.decode().strip()], cwd=repo, check=True)


@pytest.mark.parametrize("separator", [b"\0", b"\x01"], ids=["NUL", "SOH"])
def test_screens_a_message_past_a_control_byte(repo: Path, separator: bytes) -> None:
    object_commit(repo, b"fix: x\n\nbefore" + separator + b"after pumpkin 10.0.0.7\n")
    result = run(repo, patterns="pumpkin")
    assert result.returncode == 1
    assert ": private pattern 1" in result.stdout
    assert ": private IPv4" in result.stdout


def test_screens_annotated_tags(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    tag = ["git", "-c", "tag.gpgsign=false", "tag", "-a", "v1", "-m", "measured on pumpkin"]
    subprocess.run(tag, cwd=repo, env=identity(), check=True)
    result = run(repo, patterns="pumpkin")
    assert result.returncode == 1
    assert "tag v1:" in result.stdout


def test_screens_a_merge_trailer_in_a_file(repo: Path) -> None:
    commit(repo, {"a.md": "Reviewed-on: https://pumpkin.example.test/o/r/pulls/2\n"})
    assert run(repo, patterns="pumpkin").returncode == 1


def test_screens_paths(repo: Path) -> None:
    commit(repo, {"pumpkin/notes.md": "clean\n"})
    result = run(repo, patterns="pumpkin")
    assert result.returncode == 1
    assert "path pumpkin/notes.md:1: private pattern 1" in result.stdout


def test_screens_every_path_of_a_content(repo: Path) -> None:
    commit(repo, {"a/notes.md": "clean\n", "pumpkin/notes.md": "clean\n"})
    commit(repo, {"a/marmalade.md": "clean\n"})
    result = run(repo, patterns="pumpkin\nmarmalade")
    assert "path pumpkin/notes.md:1: private pattern 1" in result.stdout
    assert "path a/marmalade.md:1: private pattern 2" in result.stdout


def head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()


def test_a_named_commit_screens_its_own_history_only(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    clean = head(repo)
    commit(repo, {"b.md": "pumpkin\n"})
    commit(repo, {"b.md": "clean\n"})
    subprocess.run(["git", "tag", "v1"], cwd=repo, check=True)
    assert run(repo, ci=True, patterns="pumpkin", args=("--commit", clean)).returncode == 0
    result = run(repo, ci=True, patterns="pumpkin", args=("--commit", head(repo)))
    assert result.returncode == 1
    assert "b.md (blob " in result.stdout


def test_a_named_commit_has_no_exempt_trailer(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"}, message=MERGE)
    assert run(repo, ci=True, patterns="pumpkin", forge=FORGE).returncode == 0
    result = run(repo, ci=True, patterns="pumpkin", forge=FORGE, args=("--commit", head(repo)))
    assert result.returncode == 1
    assert ": private pattern 1" in result.stdout


def test_a_named_commit_needs_the_private_list_in_ci(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    assert run(repo, ci=True, args=("--commit", head(repo))).returncode == 2


@pytest.mark.parametrize("name", ["HEAD", "main", "--all", "", "0" * 40])
def test_refuses_a_name_that_is_no_commit_hash(repo: Path, name: str) -> None:
    commit(repo, {"a.md": "clean\n"})
    assert run(repo, ci=True, patterns="pumpkin", args=(f"--commit={name}",)).returncode == 2


def test_the_generic_only_mode_screens_the_generic_patterns(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    mirror = {"ci": True, "forge": "https://github.com", "args": ("--generic-only",)}
    assert run(repo, **mirror).returncode == 0
    commit(repo, {"b.md": "connect to 10.0.0.7\n"})
    result = run(repo, **mirror)
    assert result.returncode == 1
    assert "b.md (blob " in result.stdout


def test_the_generic_only_mode_is_refused_on_the_forge_and_beside_a_private_list(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    for forge in (FORGE, None):
        assert run(repo, ci=True, forge=forge, args=("--generic-only",)).returncode == 2
    assert run(repo, ci=True, forge="https://github.com", patterns="pumpkin", args=("--generic-only",)).returncode == 2


def test_screens_uncommitted_work_outside_ci(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    (repo / "a.md").write_text("connect to 192.168.4.20\n")
    (repo / "new.md").write_text("connect to 10.1.2.3\n")
    subprocess.run(["git", "add", "new.md"], cwd=repo, check=True)
    result = run(repo)
    assert result.returncode == 1
    assert "a.md (working tree):1: private IPv4" in result.stdout
    assert "new.md (working tree):1: private IPv4" in result.stdout


def test_exempts_its_own_files_from_generic_patterns_only(repo: Path) -> None:
    commit(repo, {"scripts/publication_screen.py": "# 192.168.4.20 pumpkin\n"})
    assert run(repo).returncode == 0
    assert run(repo, patterns="pumpkin").returncode == 1


def test_screens_standard_input(repo: Path) -> None:
    result = run(repo, patterns="pumpkin", args=("--stdin",), stdin="Measured on Pumpkin.\n")
    assert result.returncode == 1
    assert "stdin:1: private pattern 1" in result.stdout


def test_refuses_in_ci_without_private_patterns(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    assert run(repo, ci=True).returncode == 2


def test_every_workflow_that_runs_the_screen_passes_it_the_secret() -> None:
    """R-37: a screen step without the secret would fail closed; none reads the patterns another way."""
    import yaml

    steps = [
        step
        for workflow in sorted((SCRIPT.parents[1] / ".gitea" / "workflows").glob("*.y*ml"))
        for job in yaml.safe_load(workflow.read_text())["jobs"].values()
        for step in job.get("steps", [])
    ]
    screens = [step for step in steps if re.search("publication_screen.py|mirror.sh check", step.get("run", ""))]
    assert len(screens) == 3  # every push and pull request, and before each push to the mirror
    assert not [step for step in screens if "--generic-only" in step["run"]]
    for step in screens:
        assert step["env"]["PUBLICATION_SCREEN_PATTERNS"] == "${{ secrets.PUBLICATION_SCREEN_PATTERNS }}"
    assert not [step for step in steps if "PUBLICATION_SCREEN_PATTERNS" in step.get("run", "")]
    assert not [step for step in steps if step not in screens and "PUBLICATION_SCREEN_PATTERNS" in str(step)]


def test_refuses_an_invalid_private_pattern(repo: Path) -> None:
    commit(repo, {"a.md": "clean\n"})
    result = run(repo, patterns="pump(kin")
    assert result.returncode == 2
    assert "pump(kin" not in result.stderr
