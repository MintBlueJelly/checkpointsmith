"""R-39: what the mirror jobs check, what they push and when they run.

`scripts/mirror.sh` runs on scratch repositories, with the system's own git, ssh and python3 as on the runner. A
stand-in for ssh leads its fixed address to a local repository and keeps what it was called with.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from support import git

ROOT = Path(__file__).resolve().parents[1]
JOBS = yaml.safe_load((ROOT / ".gitea" / "workflows" / "ci.yml").read_text())["jobs"]
SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"
FORGE = "https://forge.example.test"
KEY = "-----BEGIN EXAMPLE KEY-----\nnot a key\n-----END EXAMPLE KEY-----"

SSH = """#!/usr/bin/env bash
echo "$*" >>"$SSH_LOG/calls"
while getopts F:i:o:p: option; do
  case $option in
    i) cat "$OPTARG" >"$SSH_LOG/key"; stat -c %a "$OPTARG" >"$SSH_LOG/mode" ;;
    o) case $OPTARG in UserKnownHostsFile=*) cat "${OPTARG#*=}" >"$SSH_LOG/known_hosts" ;; esac ;;
  esac
done
cd "$MIRROR_AT"
eval "$(sed "s#'/#'#" <<<"${@: -1}")"
"""


class Forge:
    """A clone of the forge with its scripts, and an empty mirror behind the stand-in for ssh."""

    def __init__(self, tmp_path: Path) -> None:
        self.at, self.log, self.bin = tmp_path / "forge", tmp_path / "ssh", tmp_path / "bin"
        self.mirror = tmp_path / "mirror" / "MintBlueJelly" / "checkpointsmith.git"
        for path in (self.at / "scripts", self.log, self.bin, self.mirror):
            path.mkdir(parents=True)
        git(self.mirror, "init", "-q", "--bare")
        (self.bin / "ssh").write_text(SSH)
        (self.bin / "ssh").chmod(0o755)
        for script in ("mirror.sh", "publication_screen.py"):
            shutil.copy(ROOT / "scripts" / script, self.at / "scripts")
        git(self.at, "init", "-q", "-b", "main")
        git(self.at, "add", ".")
        self.root = self.commit("chore: first public release")
        self.env = {
            "CI": "true",
            "GITHUB_SERVER_URL": FORGE,
            "HOME": str(tmp_path),
            "MIRROR_AT": str(tmp_path / "mirror"),
            "MIRROR_DEPLOY_KEY": KEY,
            "MIRROR_ROOT": self.root,
            "PATH": f"{self.bin}:{SYSTEM_PATH}",
            "PUBLICATION_SCREEN_PATTERNS": "pumpkin\nforge\\.example",
            "SSH_LOG": str(self.log),
        }

    def commit(self, message: str, *options: str) -> str:
        git(self.at, "commit", "-q", "--allow-empty", *options, "-m", message)
        return self.head()

    def head(self) -> str:
        return git(self.at, "rev-parse", "HEAD").strip()

    def orphan(self, message: str) -> str:
        """A commit on a branch `old` with a root of its own."""
        git(self.at, "checkout", "-q", "--orphan", "old")
        sha = self.commit(message)
        git(self.at, "checkout", "-q", "main")
        return sha

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        script = str(self.at / "scripts" / "mirror.sh")
        return subprocess.run([script, *args], env=self.env | env, capture_output=True, text=True, check=False)

    def refs(self) -> dict[str, str]:
        lines = git(self.mirror, "for-each-ref", "--format=%(refname) %(objectname)").splitlines()
        return dict(line.split() for line in lines)


@pytest.fixture
def forge(tmp_path: Path) -> Forge:
    return Forge(tmp_path)


def refused(result: subprocess.CompletedProcess[str], problem: str) -> bool:
    return result.returncode == 1 and problem in result.stdout


def test_passes_a_clean_commit_beside_tags_of_another_history(forge: Forge) -> None:
    old = forge.orphan("fix: measured on pumpkin")
    git(forge.at, "tag", "v0.1.0", old)
    git(forge.at, "tag", "-a", "v0.1.1", "-m", "pumpkin", old)
    sha = forge.commit("fix: a public change")
    result = forge.run("check", sha)
    assert result.returncode == 0, result.stdout + result.stderr
    assert refused(forge.run("check", old), "does not descend from MIRROR_ROOT alone")


def test_refuses_a_commit_with_two_roots(forge: Forge) -> None:
    old = forge.orphan("chore: another history")
    git(forge.at, "merge", "-q", "--allow-unrelated-histories", "-s", "ours", "-m", "chore: merge", old)
    assert refused(forge.run("check", forge.head()), "does not descend from MIRROR_ROOT alone")


def test_checks_the_history_that_is_pushed_and_not_a_replacement_of_it(forge: Forge) -> None:
    old = forge.orphan("chore: another history")
    parent = forge.head()
    git(forge.at, "merge", "-q", "--allow-unrelated-histories", "-s", "ours", "-m", "chore: merge", old)
    sha = forge.head()
    git(forge.at, "replace", "--graft", sha, parent)
    assert git(forge.at, "rev-list", "--max-parents=0", sha).split() == [forge.root]
    assert refused(forge.run("check", sha), "does not descend from MIRROR_ROOT alone")


@pytest.mark.parametrize("root", ["", " ", "HEAD", "0" * 40, "ROOT short", "ROOT\nROOT"])
def test_refuses_a_missing_malformed_or_unknown_root(forge: Forge, root: str) -> None:
    root = root.replace("ROOT short", forge.root[:12]).replace("ROOT", forge.root)
    result = forge.run("check", forge.root, MIRROR_ROOT=root)
    assert refused(result, "MIRROR_ROOT")


def test_refuses_a_merge_trailer_that_names_the_forge(forge: Forge) -> None:
    sha = forge.commit(f"fix: a change (#2)\n\nReviewed-on: {FORGE}/o/r/pulls/2")
    result = forge.run("check", sha)
    assert refused(result, "does not pass the publication screen")
    assert "private pattern 2" in result.stdout


def test_refuses_a_detail_that_a_later_commit_removed(forge: Forge) -> None:
    (forge.at / "notes.md").write_text("measured on Pumpkin\n")
    git(forge.at, "add", ".")
    forge.commit("docs: add notes")
    git(forge.at, "rm", "-q", "notes.md")
    result = forge.run("check", forge.commit("docs: remove notes"))
    assert refused(result, "does not pass the publication screen")
    assert "pumpkin" not in (result.stdout + result.stderr).lower()


def test_refuses_to_check_without_the_private_list(forge: Forge) -> None:
    for ci in ("true", ""):
        result = forge.run("check", forge.root, PUBLICATION_SCREEN_PATTERNS="", CI=ci)
        assert refused(result, "PUBLICATION_SCREEN_PATTERNS is empty")


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("check",),
        ("check", "HEAD"),
        ("check", "0" * 40),
        ("check", "ROOT", "main"),
        ("push", "ROOT"),
        ("push", "ROOT", "v1.0"),
        ("push", "ROOT", "v1.0.0-rc1"),
        ("push", "ROOT", "refs/heads/x"),
        ("push", "ROOT", "main", "elsewhere"),
        ("other", "ROOT"),
    ],
)
def test_refuses_another_command_line(forge: Forge, args: tuple[str, ...]) -> None:
    assert forge.run(*(forge.root if arg == "ROOT" else arg for arg in args)).returncode == 1
    assert forge.refs() == {}


def test_pushes_exactly_the_commit_to_main_with_the_key_and_the_pinned_host(forge: Forge) -> None:
    git(forge.at, "tag", "-a", "v0.9.0", "-m", "a tag on the way", forge.root)
    git(forge.at, "config", "push.followTags", "true")
    sha = forge.commit("fix: one")
    forge.commit("fix: two, not checked yet")
    result = forge.run("push", sha, "main")
    assert result.returncode == 0, result.stdout + result.stderr
    assert forge.refs() == {"refs/heads/main": sha}
    assert (forge.log / "key").read_text() == KEY + "\n" and (forge.log / "mode").read_text() == "600\n"
    assert "not a key" not in result.stdout + result.stderr
    for call in (forge.log / "calls").read_text().splitlines():
        assert "StrictHostKeyChecking=yes" in call and " -p 443 git@ssh.github.com git-" in call
    # a temporary directory holds the key only while the script runs
    key = re.search(r"-i (\S+)", (forge.log / "calls").read_text())
    assert key and not Path(key[1]).parent.exists()


@pytest.mark.skipif(shutil.which("ssh", path=SYSTEM_PATH) is None, reason="no OpenSSH client here")
def test_openssh_takes_the_options_and_the_host_key(forge: Forge) -> None:
    assert forge.run("push", forge.root, "main").returncode == 0
    options = (forge.log / "calls").read_text().splitlines()[0].split(" git@ssh.github.com ")[0].split()
    ssh = subprocess.run(["ssh", "-G", *options, "ssh.github.com"], capture_output=True, text=True, check=True).stdout
    assert "stricthostkeychecking true" in ssh and "identitiesonly yes" in ssh
    listed = ["ssh-keygen", "-lf", str(forge.log / "known_hosts")]
    fingerprint = subprocess.run(listed, capture_output=True, text=True, check=True).stdout
    # https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints
    assert "SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU [ssh.github.com]:443 (ED25519)" in fingerprint


def test_ci_has_an_openssh_client_for_the_mirror() -> None:
    if os.environ.get("CI"):
        assert shutil.which("ssh", path=SYSTEM_PATH) and shutil.which("python3", path=SYSTEM_PATH)


def test_a_repeated_push_to_main_changes_nothing(forge: Forge) -> None:
    older, newer = forge.commit("fix: one"), forge.commit("fix: two")
    for sha in (newer, newer, older):
        result = forge.run("push", sha, "main")
        assert result.returncode == 0, result.stdout + result.stderr
        assert forge.refs() == {"refs/heads/main": newer}
    assert "already" in result.stdout


def test_a_rewritten_main_does_not_reach_the_mirror(forge: Forge) -> None:
    sha = forge.commit("fix: one")
    assert forge.run("push", sha, "main").returncode == 0
    rewritten = forge.commit("fix: one, rewritten", "--amend")
    assert refused(forge.run("push", rewritten, "main"), "did not take")
    assert forge.refs() == {"refs/heads/main": sha}


@pytest.mark.parametrize("above", [False, True], ids=["on the root", "above the root"])
def test_pushes_a_tag_as_a_name_on_the_commit(forge: Forge, above: bool) -> None:
    sha = forge.commit("ci: a fix") if above else forge.root
    git(forge.at, "tag", "-a", "v1.0.0", "-m", "made by hand", sha)
    assert forge.run("check", sha).returncode == 0
    for _ in range(2):
        result = forge.run("push", sha, "v1.0.0")
        assert result.returncode == 0, result.stdout + result.stderr
        assert forge.refs() == {"refs/tags/v1.0.0": sha}


def test_never_moves_a_tag(forge: Forge) -> None:
    assert forge.run("push", forge.root, "v1.0.0").returncode == 0
    sha = forge.commit("fix: one")
    assert refused(forge.run("push", sha, "v1.0.0"), "the mirror's tag v1.0.0 is on")
    assert forge.refs() == {"refs/tags/v1.0.0": forge.root}


def test_refuses_to_push_without_the_key(forge: Forge) -> None:
    assert refused(forge.run("push", forge.root, "main", MIRROR_DEPLOY_KEY=""), "MIRROR_DEPLOY_KEY is empty")
    assert not (forge.log / "calls").exists()


# --- when the jobs run, and what they hand to the script


def conditions(job: str) -> list[str]:
    return JOBS[job]["if"].split(" && ")


def test_the_main_job_runs_after_check_on_main_only_and_with_a_root() -> None:
    assert JOBS["mirror"]["needs"] == "check"
    assert conditions("mirror") == [
        "needs.check.result == 'success'",
        "github.ref == 'refs/heads/main'",
        "(github.event_name == 'push' || github.event_name == 'workflow_dispatch')",
        "vars.MIRROR_ROOT != ''",
    ]


def test_the_tag_job_runs_only_once_the_image_has_its_version_tag() -> None:
    assert set(JOBS["mirror-tag"]["needs"]) == {"tag", "version"}
    # `version` succeeds only after `smoke`, which needs `stage`, which needs a tag that `tag` found on main's commit
    assert conditions("mirror-tag") == ["needs.version.result == 'success'", "vars.MIRROR_ROOT != ''"]
    assert "refs/heads/main" in JOBS["release"]["if"] and JOBS["tag"]["needs"] == "release"


@pytest.mark.parametrize(
    ("job", "sha", "name"),
    [
        ("mirror", "${{ github.sha }}", "main"),
        ("mirror-tag", "${{ needs.tag.outputs.sha }}", "v${{ needs.tag.outputs.version }}"),
    ],
)
def test_each_job_checks_and_then_pushes_one_commit(job: str, sha: str, name: str) -> None:
    steps: list[dict[str, Any]] = JOBS[job]["steps"]
    checkout, check, push = steps
    assert JOBS[job]["env"] == {"NAME": name, "SHA": sha}
    assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False, "ref": sha}
    assert check["run"] == 'scripts/mirror.sh check "$SHA"'
    assert push["run"] == 'scripts/mirror.sh push "$SHA" "$NAME"'
    # neither step holds the other's secret, and nothing lets the push run after a failed check
    assert set(check["env"]) == {"MIRROR_ROOT", "PUBLICATION_SCREEN_PATTERNS"}
    assert push["env"] == {"MIRROR_DEPLOY_KEY": "${{ secrets.MIRROR_DEPLOY_KEY }}"}
    assert not {"if", "continue-on-error"} & {key for step in steps for key in step}


def test_a_newer_run_may_replace_a_waiting_push_of_main_but_not_of_a_tag() -> None:
    assert JOBS["mirror"]["concurrency"] == {"group": "mirror", "cancel-in-progress": False}
    assert "concurrency" not in JOBS["mirror-tag"]


def test_no_other_job_holds_the_deploy_key() -> None:
    assert {name for name, job in JOBS.items() if "MIRROR_DEPLOY_KEY" in str(job)} == {"mirror", "mirror-tag"}


def test_no_tag_starts_a_run() -> None:
    # `on` is YAML's true. Releasaurus's own tags would start a second run beside the one that made them
    text = yaml.safe_load((ROOT / ".gitea" / "workflows" / "ci.yml").read_text())
    assert text[True]["push"] == {"branches": ["main"]}


# --- the mirror's own workflow


def test_the_mirrors_workflow_runs_lint_tests_and_the_generic_screen_without_a_secret() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    workflow = yaml.safe_load(text)
    assert workflow["permissions"] == {"contents": "read"} and "secrets." not in text
    assert set(workflow[True]) == {"push", "pull_request"}  # `on` is YAML's true
    (job,) = workflow["jobs"].values()
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    for command in ("ruff check .", "ruff format --check .", "pytest", "scripts/publication_screen.py --generic-only"):
        assert f"uv run {command}" in runs or f"uv run python {command}" in runs


def test_both_workflows_pin_the_same_actions_and_uv() -> None:
    def pins(path: str) -> set[str]:
        text = (ROOT / path).read_text()
        found = re.findall(r"(actions/checkout|astral-sh/setup-uv)@(\w+)", text)
        return {"@".join(pin) for pin in found} | set(re.findall(r'version: "[0-9.]+"', text))

    assert pins(".github/workflows/ci.yml") == pins(".gitea/workflows/ci.yml")
