"""R-22, R-23, R-34: the image's Containerfile, its hash-locked requirements and the release jobs, as written.

CI builds the image and runs the test recipe in it (`.gitea/workflows/ci.yml`, image-test); these tests
read the files that job and a release depend on, and run the version job's script against a stand-in
registry.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "checkpointsmith.dockerfile").read_text()
WORKFLOW = yaml.safe_load((ROOT / ".gitea" / "workflows" / "ci.yml").read_text())
JOBS = WORKFLOW["jobs"]
STAGE_IMAGE = yaml.safe_load((ROOT / ".gitea" / "actions" / "stage-image" / "action.yml").read_text())


def instructions(name: str) -> list[str]:
    """The arguments of every instruction of that name, continuation lines joined."""
    joined = re.sub(r"\\\n\s*", " ", DOCKERFILE)
    return [line.split(None, 1)[1] for line in joined.splitlines() if line.split(None, 1)[:1] == [name]]


def test_the_base_is_python_3_12_slim_by_exact_version_tag() -> None:
    bases = [ref.split()[0] for ref in instructions("FROM") if "python" in ref]
    assert bases
    assert all(re.fullmatch(r"docker\.io/library/python:3\.12\.\d+-slim", base) for base in bases)
    assert len(set(bases)) == 1


def test_every_image_is_pinned_by_version_tag() -> None:
    syntax = re.match(r"# syntax=(\S+)\n", DOCKERFILE)
    assert syntax
    for image in [syntax[1]] + [ref.split()[0] for ref in instructions("FROM")]:
        assert re.search(r":\d+\.\d+\.\d+(-slim)?$", image), image


def test_runs_as_1000_with_the_cli_as_entry_point() -> None:
    assert instructions("USER") == ["1000:1000"]
    assert instructions("ENTRYPOINT") == ['["checkpointsmith"]']
    assert instructions("WORKDIR")[-1] == "/work"


def test_only_work_is_meant_to_be_written() -> None:
    env = dict(re.findall(r"(\w+)=(\S+)", " ".join(instructions("ENV"))))
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["HOME"].startswith("/work/")
    assert env["TMPDIR"].startswith("/work/")


def test_dependencies_install_by_hash_and_uv_stays_out_of_the_image() -> None:
    runs = " ".join(instructions("RUN"))
    assert "--require-hashes --no-deps" in runs
    assert "--mount=type=bind,source=requirements.txt,target=/run/requirements.txt" in runs
    assert "-r /run/requirements.txt" in runs
    assert "--mount=type=tmpfs,target=/tmp" in runs
    assert not any("requirements.txt" in copy for copy in instructions("COPY"))
    assert "COPY --from=uv" not in DOCKERFILE
    assert all("uv" not in copy for copy in instructions("COPY") if "--from" in copy)


def test_every_requirement_is_pinned_with_its_hashes() -> None:
    text = (ROOT / "requirements.txt").read_text()
    entries = re.split(r"\n(?=\S)", re.sub(r"(?m)^#.*\n", "", text).strip())
    names = set()
    for entry in entries:
        assert re.match(r"[\w.-]+==[\w.]+", entry), entry
        assert "--hash=sha256:" in entry, entry
        names.add(entry.split("==")[0])
    assert {"huggingface-hub", "numpy", "tomlkit"} <= names
    assert "checkpointsmith" not in names


def test_requirements_are_exported_only_from_a_lock_that_matches_pyproject() -> None:
    script = (ROOT / "scripts" / "export_requirements.sh").read_text()
    assert "uv export --locked " in script
    assert "--frozen" not in script.split("set -euo pipefail", 1)[1]


def test_the_image_carries_the_recipes_and_the_test_recipe() -> None:
    copies = instructions("COPY")
    assert "recipes/*.toml /usr/share/checkpointsmith/recipes/" in copies
    assert "tests/fixtures/recipe.toml /usr/share/checkpointsmith/test/recipe.toml" in copies
    assert "tests/fixtures/hub /usr/share/checkpointsmith/test/hub" in copies


def test_pull_requests_and_releases_run_the_same_in_image_check() -> None:
    for job in ("image-test", "smoke"):
        assert JOBS[job]["runs-on"] == "smoke"
        service = JOBS[job]["services"]["build"]
        assert service["image"] == JOBS[job]["container"]["image"]
        assert service["cmd"][:3] == ["build", "/usr/share/checkpointsmith/test/recipe.toml", "/dev/shm/work/test"]
        assert "--offline" in service["cmd"]
    assert JOBS["image-test"]["steps"][0]["run"] == JOBS["smoke"]["steps"][0]["run"]
    for name in ("build", "probe"):
        assert JOBS["image-test"]["services"][name] == {
            **JOBS["smoke"]["services"][name],
            "image": JOBS["image-test"]["container"]["image"],
        }


def test_the_in_image_check_sees_the_read_only_root() -> None:
    for job in ("image-test", "smoke"):
        probe = JOBS[job]["services"]["probe"]
        assert probe["image"] == JOBS[job]["container"]["image"]
        assert probe["env"] == {"HOME": "/dev/shm/probe/.home"}
        assert probe["cmd"][:3] == ["build", "/usr/share/checkpointsmith/test/recipe.toml", "/dev/shm/probe/test"]
        assert '[ "$(ls -A "$probe")" = ".home" ]' in JOBS[job]["steps"][0]["run"]


def test_the_release_jobs_run_only_for_a_pushed_release_tag() -> None:
    assert "push" in JOBS["release"]["if"] and "refs/heads/main" in JOBS["release"]["if"]
    assert JOBS["tag"]["needs"] == "release"
    assert JOBS["stage"]["needs"] == "tag"
    assert JOBS["stage"]["if"] == "needs.tag.outputs.created == 'true'"
    assert JOBS["image"]["if"] == "github.event_name == 'pull_request'"


def test_the_image_carries_no_serving_example() -> None:
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert ignored[0] == "*" and [line for line in ignored if "recipes" in line] == ["!recipes/*.toml"]
    for job in ("image-test", "smoke"):
        assert "-path '*/recipes/serving*'" in JOBS[job]["steps"][0]["run"]


def staging_step(job: str) -> dict:
    return next(step for step in JOBS[job]["steps"] if step.get("id") == "stage")


def test_pull_requests_and_releases_stage_the_image_the_same_way() -> None:
    assert staging_step("image")["uses"] == staging_step("stage")["uses"] == "./.gitea/actions/stage-image"
    # A tag shared by all pull requests would let one drop the image another is about to test
    assert staging_step("image")["with"] == {
        "tag": "0.0.0-ci.pr${{ github.event.pull_request.number }}",
        "version": "0.0.0-ci",
    }


def test_the_released_image_is_labelled_with_its_version_and_the_forge_repository() -> None:
    # The candidate's bytes become X.Y.Z, so its label states X.Y.Z while its tag still says candidate
    assert staging_step("stage")["with"] == {
        "tag": "${{ needs.tag.outputs.version }}-candidate",
        "version": "${{ needs.tag.outputs.version }}",
    }
    build = next(step for step in STAGE_IMAGE["runs"]["steps"] if step.get("id") == "build")
    labels = dict(line.split("=", 1) for line in build["with"]["labels"].splitlines())
    assert labels == {
        "org.opencontainers.image.revision": "${{ github.sha }}",
        "org.opencontainers.image.source": "${{ github.server_url }}/${{ github.repository }}",
        "org.opencontainers.image.title": "checkpointsmith",
        "org.opencontainers.image.version": "${{ inputs.version }}",
    }
    assert build["with"]["file"] == "checkpointsmith.dockerfile"
    assert build["with"]["platforms"] == "linux/amd64"
    assert build["with"]["tags"] == "${{ steps.ref.outputs.ref }}"
    ref = next(step for step in STAGE_IMAGE["runs"]["steps"] if step.get("id") == "ref")
    assert ref["env"]["TAG"] == "${{ inputs.tag }}"
    assert '/checkpointsmith:$TAG" >>"$GITHUB_OUTPUT"' in ref["run"]


def test_the_version_tag_follows_the_smoke_test_of_the_candidate() -> None:
    assert {"stage", "tag"} <= set(JOBS["smoke"]["needs"])
    assert JOBS["smoke"]["container"]["image"] == "${{ needs.stage.outputs.image }}"
    assert set(JOBS["version"]["needs"]) == {"tag", "stage", "smoke"}
    # An `if` (`always()` among them) would let a job run after a need failed or was skipped
    assert "if" not in JOBS["smoke"] and "if" not in JOBS["version"]
    script = JOBS["version"]["steps"][0]["run"]
    assert 'imagetools create --tag "$target" "$IMAGE"' in script
    assert JOBS["version"]["steps"][0]["env"]["IMAGE"] == "${{ needs.stage.outputs.image }}"


STAGED = "forge.example.test/owner/checkpointsmith@sha256:" + "b" * 64

# A stand-in for `docker buildx imagetools`: `inspect` answers from $STATE (a digest, or an error on
# stderr), `create` records itself in $CALLS and makes the tag name the staged digest.
FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >>"$CALLS"
case "$3" in
  inspect)
    state=$(cat "$STATE")
    case "$state" in
      sha256:*) printf '{"digest":"%s"}\n' "$state" ;;
      *) echo "ERROR: $state" >&2; exit 1 ;;
    esac ;;
  create) echo "${STAGED#*@}" >"$STATE" ;;
esac
"""


def run_version_step(tmp_path: Path, state: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """The version job's script with a stand-in registry whose X.Y.Z lookup gives `state`."""
    step = JOBS["version"]["steps"][0]
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "docker").write_text(FAKE_DOCKER)
    (bin_ / "docker").chmod(0o755)
    creds = tmp_path / "registries" / "forge.example.test"
    creds.mkdir(parents=True)
    (creds / "username").write_text("ci")
    (creds / "password").write_text("secret")
    (tmp_path / "state").write_text(state)
    (tmp_path / "calls").touch()
    (tmp_path / "home").mkdir()
    env = {
        "CALLS": str(tmp_path / "calls"),
        "GITHUB_SERVER_URL": "https://forge.example.test",
        "HOME": str(tmp_path / "home"),
        "IMAGE": STAGED,
        "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}",
        "REGISTRIES": str(tmp_path / "registries"),
        "STAGED": STAGED,
        "STATE": str(tmp_path / "state"),
        "VERSION": "1.2.3",
    }
    assert set(step["env"]) <= set(env)
    result = subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True, check=False)
    return result, (tmp_path / "calls").read_text().splitlines()


needs_jq = pytest.mark.skipif(shutil.which("jq") is None, reason="the version job's script uses jq")


@needs_jq
def test_the_version_tag_is_created_when_the_registry_reports_it_not_found(tmp_path: Path) -> None:
    result, calls = run_version_step(tmp_path, "forge.example.test/owner/checkpointsmith:1.2.3: not found")
    assert result.returncode == 0, result.stderr
    assert sum(" create " in call for call in calls) == 1


@needs_jq
def test_a_failed_lookup_never_moves_the_version_tag(tmp_path: Path) -> None:
    result, calls = run_version_step(tmp_path, "failed to do request: Head: connection reset by peer")
    assert result.returncode == 1
    assert "cannot tell whether" in result.stdout
    assert not any(" create " in call for call in calls)


@needs_jq
def test_an_existing_version_tag_on_another_digest_stays(tmp_path: Path) -> None:
    result, calls = run_version_step(tmp_path, "sha256:" + "a" * 64)
    assert result.returncode == 1
    assert not any(" create " in call for call in calls)


@needs_jq
def test_an_existing_version_tag_on_the_same_digest_is_kept(tmp_path: Path) -> None:
    result, calls = run_version_step(tmp_path, "sha256:" + "b" * 64)
    assert result.returncode == 0, result.stderr
    assert not any(" create " in call for call in calls)


def test_nothing_is_published_or_signed() -> None:
    text = (ROOT / ".gitea" / "workflows" / "ci.yml").read_text()
    text += (ROOT / ".gitea" / "actions" / "stage-image" / "action.yml").read_text()
    assert "image-publish" not in text
    assert "cosign" not in text
    assert "docker.io/mintbluejelly" not in text.lower() and "quay.io" not in text
