"""R-25, R-41: the commands of docs/workflow.md, run in order on the test recipe."""

import re
import shlex
import shutil
from pathlib import Path

import mtp_bench
import pytest
import suite
import yaml
from support import SERVER, git, put_result

from checkpointsmith import card, cli, recipe, serving
from checkpointsmith.hub import RemoteFile, file_sha256

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = (ROOT / "docs" / "workflow.md").read_text()
FIXTURES = ROOT / "tests" / "fixtures"
PUBLISHED = "qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4"
IMAGE_RECIPES = "/usr/share/checkpointsmith/recipes/"


def commands() -> list[str]:
    blocks = re.findall(r"```sh\n(.*?)```", DOCUMENT, re.DOTALL)
    return [line for block in blocks for line in block.splitlines()]


class Hub:
    """Knows the test recipe's sources, whose files lie in the fixtures' hub cache."""

    def _path(self, repo: str, revision: str, path: str) -> Path:
        return FIXTURES / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / path

    def files(self, repo: str, revision: str, paths: list[str]) -> dict[str, RemoteFile]:
        return {path: RemoteFile(path, self._path(repo, revision, path).stat().st_size, None) for path in paths}

    def sha256(self, repo: str, revision: str, path: str) -> str:
        return file_sha256(self._path(repo, revision, path))

    def published(self, repo: str, revision: str) -> bool:
        return True

    def download(self, repo: str, revision: str, path: str, cache: Path, force: bool) -> None:
        target = cache / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._path(repo, revision, path), target)


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clone whose recipe `my-variant` is the test recipe as its author writes it: no hash filled in."""
    root = tmp_path / "clone"
    (root / "recipes" / "serving").mkdir(parents=True)
    text = (FIXTURES / "recipe.toml").read_text().split("[outputs]")[0]
    head, steps = text.split("[[steps]]", 1)
    head = re.sub(r'(?m)^(".*" = )"[0-9a-f]{64}"$', r'\1""', head).replace("checkpointsmith-test", "my-variant")
    (root / "recipes" / "my-variant.toml").write_text(f"{head}[[steps]]{steps}")
    example = (ROOT / "recipes" / "serving" / f"{PUBLISHED}.toml").read_text()
    version = serving.load(ROOT / "recipes" / "serving" / f"{PUBLISHED}.toml").vllm
    (root / "recipes" / "serving" / "my-variant.toml").write_text(example.replace(version, SERVER))
    git(root, "init", "-q")
    monkeypatch.setattr(card, "ROOT", root)
    monkeypatch.setattr(cli, "make_hub", Hub)
    monkeypatch.chdir(root)
    (tmp_path / "volume").mkdir()
    return root


def test_the_documents_commands_take_the_test_recipe_from_pin_to_a_verified_download(
    clone: Path, tmp_path: Path
) -> None:
    ran = []
    for command in commands():
        argv = shlex.split(command.replace("path/to/", f"{tmp_path}/").replace(PUBLISHED, "my-variant"))
        if argv[:3] == ["uv", "run", "checkpointsmith"]:
            if argv[3] == "card":
                measure(clone, tmp_path / "results")
            assert cli.main(argv[3:]) == 0, command
            ran.append(argv[3])
        elif argv[:3] == ["uv", "run", "hf"] and argv[3] == "download":
            # what the Hub gives back: the build, the card and the download's own folder
            shutil.copytree(tmp_path / "volume" / "my-variant", tmp_path / "download", dirs_exist_ok=True)
            shutil.copy(tmp_path / "README.md", tmp_path / "download")
            (tmp_path / "download" / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
    assert ran == ["pin", "build", "lock", "verify", "card", "verify", "verify"]
    written = recipe.load(clone / "recipes" / "my-variant.toml")
    assert written.outputs == recipe.load(FIXTURES / "recipe.toml").outputs
    assert not (tmp_path / "README.md").read_text().startswith("> **Draft")


def measure(clone: Path, results: Path) -> None:
    """Commits the recipe under a release tag, and leaves the results the document's suites would."""
    git(clone, "add", ".")
    git(clone, "commit", "-qm", "feat: add my variant")
    git(clone, "tag", "v9.9.9")
    loaded = recipe.load(clone / "recipes" / "my-variant.toml")
    models = [{"id": loaded.name, "revision": "a" * 40}]
    models += [{"id": s.repo, "revision": s.revision} for s in loaded.sources.values() if s.id != "lora"]
    for number, model in enumerate(models):
        for name in ("bfcl", "lcb", "lm_eval"):
            put_result(results / str(number) / name, name, model, checkpointsmith="v9.9.9")


def test_the_documents_suite_commands_parse() -> None:
    seen = set()
    for command in commands():
        argv = shlex.split(command)
        if argv[:3] == ["uv", "run", "python"]:
            name = Path(argv[3]).stem
            assert (ROOT / argv[3]).is_file()
            parser = mtp_bench.parser() if name == "mtp_bench" else suite.parser("")
            assert parser.parse_args(argv[4:]).model == "my-variant"
            seen.add(name)
    assert seen == {"bfcl_suite", "lcb_suite", "lm_eval_suite", "mtp_bench"}


def test_the_documents_image_commands_build_and_verify_below_the_volume(clone: Path, tmp_path: Path) -> None:
    ran = []
    for command in commands():
        argv = shlex.split(command)
        if argv[:2] != ["podman", "run"]:
            continue
        image = argv.index("checkpointsmith:local")
        options, arguments = argv[2:image], argv[image + 1 :]
        assert {"--read-only", "--read-only-tmpfs=false", "1000:1000", "checkpointsmith-work:/work"} <= set(options)
        assert arguments[1].startswith(IMAGE_RECIPES) and (ROOT / "recipes" / Path(arguments[1]).name).is_file()
        # the image's recipes are those of the repository; the test recipe stands in for the published one
        arguments[1] = str(FIXTURES / "recipe.toml")
        arguments[2] = arguments[2].replace("/work", str(tmp_path / "volume"))
        assert cli.main(arguments) == 0, command
        ran.append(arguments[0])
    assert ran == ["build", "verify"]


def test_the_readme_links_the_document() -> None:
    assert "(docs/workflow.md)" in (ROOT / "README.md").read_text()


def test_the_documents_links_resolve() -> None:
    for target in re.findall(r"\]\((?!https?:)([^)#]*)(?:#[^)]*)?\)", DOCUMENT):
        assert (ROOT / "docs" / target).exists(), target
    headings = {
        re.sub(r"[^\w\- ]", "", line.lstrip("# ").lower()).strip().replace(" ", "-")
        for line in (ROOT / "docs" / "cli.md").read_text().splitlines()
        if line.startswith("#")
    }
    assert set(re.findall(r"\(cli\.md#([^)]*)\)", DOCUMENT)) <= headings


def test_the_document_names_the_image_ci_builds() -> None:
    assert "-f checkpointsmith.dockerfile" in DOCUMENT
    action = yaml.safe_load((ROOT / ".gitea" / "actions" / "stage-image" / "action.yml").read_text())
    build = next(step for step in action["runs"]["steps"] if step.get("id") == "build")
    assert build["with"]["file"] == "checkpointsmith.dockerfile"
