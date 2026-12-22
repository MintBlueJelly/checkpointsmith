"""R-10, R-17, R-38: the package's dependencies and license files, and no pickle, torch or remote code in it."""

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "checkpointsmith"
FORBIDDEN_IMPORTS = {"cloudpickle", "dill", "joblib", "marshal", "pickle", "shelve", "torch", "transformers"}
FORBIDDEN_TEXT = ("allow_pickle", "torch.load", "trust_remote_code")


def test_the_runtime_dependencies_are_numpy_huggingface_hub_and_tomlkit() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    names = {spec.split("==")[0].split(">")[0].split("<")[0].strip() for spec in project["dependencies"]}
    assert names == {"huggingface-hub", "numpy", "tomlkit"}


def test_the_command_is_installed_as_checkpointsmith() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["scripts"] == {"checkpointsmith": "checkpointsmith.cli:main"}


def test_the_package_carries_its_license_and_notice() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license-files"] == ["LICENSE", "NOTICE"]


def test_no_module_imports_a_pickle_loader_or_torch() -> None:
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            found += [f"{path.name}: {name}" for name in names if name.split(".")[0] in FORBIDDEN_IMPORTS]
    assert found == []


def test_no_module_enables_remote_code_or_pickles() -> None:
    found = [
        f"{path.name}: {text}"
        for path in sorted(PACKAGE.rglob("*.py"))
        for text in FORBIDDEN_TEXT
        if text in path.read_text()
    ]
    assert found == []
