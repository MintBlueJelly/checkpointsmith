"""R-16, R-38, R-1, R-36: the committed fixtures, NOTICE, and the test recipe CI and a workstation both build.

The test recipe (tests/fixtures/recipe.toml) grafts and merges as those in recipes/ do, on the lm_head rows
and LoRA rows of the fixtures, offline from the hub cache in tests/fixtures/hub. Its locked output
hashes were written on one host; `build` refuses any other bytes, so this test passing on another
CPU is C-1's cross-host comparison.
"""

import importlib.util
import io
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
from support import safetensors_bytes, sha256

from checkpointsmith import cli
from checkpointsmith.errors import MalformedInput

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def fetch_fixtures() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_fixtures", ROOT / "scripts" / "fetch_fixtures.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_fixtures_match_their_listed_sources() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fetch_fixtures.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "0 problem(s)" in result.stdout


def recipe_repos(path: Path) -> set[str]:
    recipe = tomllib.loads(path.read_text())
    repos = {source["repo"] for source in recipe["sources"].values()}
    return repos | {step["origin"]["repo"] for step in recipe.get("steps", []) if "origin" in step}


def test_notice_names_every_weight_source_of_the_recipes_and_fixtures() -> None:
    section = (ROOT / "NOTICE").read_text().split("\nWeight sources\n", 1)[1]
    notice = {line.split()[1] for line in section.splitlines() if line.startswith("- ")}
    recipes = set().union(*(recipe_repos(path) for path in sorted((ROOT / "recipes").glob("*.toml"))))
    module = fetch_fixtures()
    fixtures = {r.source[0] for r in module.RANGES if r.source != module.MERGED}
    assert notice == recipes | fixtures


def test_the_test_recipe_builds_offline_to_its_locked_hashes(tmp_path: Path) -> None:
    recipe = str(FIXTURES / "recipe.toml")
    out = tmp_path / "out"
    assert cli.main(["build", recipe, str(out), "--cache", str(FIXTURES / "hub"), "--offline"]) == 0
    assert cli.main(["verify", recipe, str(out)]) == 0


def test_r36_hashes_every_mtp_tensor_of_a_sharded_checkpoint() -> None:
    norm, fused, other = b"\1" * 4, b"\2" * 12, b"\3" * 8
    weight_map = {"mtp.fused": "a.safetensors", "mtp.norm": "b.safetensors", "lm_head.weight": "a.safetensors"}
    weight_map["embed.weight"] = "c.safetensors"  # a shard without MTP tensors, which is not opened
    files = {
        "model.safetensors.index.json": json.dumps({"weight_map": weight_map}).encode(),
        "a.safetensors": safetensors_bytes(
            {"lm_head.weight": ("U8", [8], other), "mtp.fused": ("BF16", [2, 3], fused)}
        ),
        "b.safetensors": safetensors_bytes({"mtp.norm": ("BF16", [2], norm)}),
    }
    assert fetch_fixtures().mtp_tensors(lambda path: io.BytesIO(files[path])) == {
        "mtp.fused": {"dtype": "BF16", "shape": [2, 3], "sha256": sha256(fused)},
        "mtp.norm": {"dtype": "BF16", "shape": [2], "sha256": sha256(norm)},
    }


@pytest.mark.parametrize(
    ("index", "message"),
    [
        ({"weight_map": {"mtp.norm": "../x.safetensors"}}, "'..' component"),
        ({"weight_map": {"mtp.norm": 1}}, "non-empty string"),
        ({"weight_map": ["mtp.norm"]}, "no weight_map object"),
        (["mtp.norm"], "no weight_map object"),
    ],
)
def test_r36_refuses_a_malformed_index_before_opening_a_shard(
    index: object, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = fetch_fixtures()
    files = {"model.safetensors.index.json": json.dumps(index).encode()}  # opening a shard is a KeyError
    with pytest.raises(MalformedInput, match=message) as refused:
        module.mtp_tensors(lambda path: io.BytesIO(files[path]))

    def refuse(_: object) -> None:
        raise refused.value

    monkeypatch.setattr(module, "mtp_tensors", refuse)
    [problem] = module.check_mtp()
    assert message in problem


def test_r36_names_each_mtp_tensor_that_differs_from_the_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    module = fetch_fixtures()
    listed = json.loads((FIXTURES / module.MTP_FIXTURE).read_text())["tensors"]
    monkeypatch.setattr(module, "mtp_tensors", lambda _: listed)
    assert module.check_mtp() == []
    altered, absent, *_ = sorted(listed)
    found = {name: entry for name, entry in listed.items() if name != absent}
    found |= {altered: listed[altered] | {"sha256": "0" * 64}, "mtp.zz_new": listed[altered]}
    monkeypatch.setattr(module, "mtp_tensors", lambda _: found)
    assert [problem.split(":")[0] for problem in module.check_mtp()] == [altered, absent, "mtp.zz_new"]
