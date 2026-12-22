"""R-3, R-9, R-19, R-20, R-21, R-36: the shipped recipes are pinned and locked, carry the files ADR-0006 names and
check the MTP tensors as ADR-0007 states; the published variant repeats the other recipe and adds its quantize step."""

import json
import re
import subprocess
from pathlib import Path

import pytest
from support import COMPARISON_NAME, NVIDIA, PUBLISHED_NAME, SAMBIT, put_results

from checkpointsmith import card
from checkpointsmith.recipe import Recipe, load

ROOT = Path(__file__).resolve().parents[1]
RECIPES = sorted((ROOT / "recipes").glob("*.toml"))
PUBLISHED = ROOT / "recipes" / "qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml"
COMPARISON = ROOT / "recipes" / "qwen4-35b-a3b-nvfp4-langfix.toml"
INTERNAL_NAME = re.compile(r"stage[\s_-]*[12]", re.IGNORECASE)


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.name)
def test_a_shipped_recipe_is_pinned_and_locked(path: Path) -> None:
    recipe = load(path)
    assert recipe.unlocked() == []


def test_r21_two_recipes_ship_each_named_like_its_file() -> None:
    assert RECIPES == sorted([PUBLISHED, COMPARISON])
    assert load(PUBLISHED).name == "Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4"
    assert load(COMPARISON).name == "Qwen4-35B-A3B-NVFP4-LangFix"
    assert [path.stem for path in RECIPES] == [load(path).name.lower() for path in RECIPES]


def test_r21_no_file_or_rendered_card_holds_an_internal_name(released: Path, tmp_path: Path) -> None:
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    texts = {}
    for name in filter(None, tracked.split("\0")):
        # the changelog's entries are the titles of commits, which nobody rewrites
        if name != "CHANGELOG.md" and (ROOT / name).is_file():
            texts[name] = f"{name}\n" + (ROOT / name).read_bytes().decode("utf-8", errors="replace")
    this, partner = {"id": PUBLISHED_NAME, "revision": "a" * 40}, {"id": COMPARISON_NAME, "commit": "b" * 40}
    parents = [{"id": repo, "revision": revision} for repo, revision in (SAMBIT, NVIDIA)]
    results = put_results(tmp_path / "results", this, parents, partner)
    texts["the card"], _ = card.make(released / "recipes" / PUBLISHED.name, [results])
    assert {name for name, text in texts.items() if INTERNAL_NAME.search(text)} == set()


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.name)
def test_r3_a_recipe_carries_the_base_model_files_without_its_readme(path: Path) -> None:
    files = [f for source in load(path).sources.values() if source.carry for f in source.files]
    assert len(files) == 31
    assert ".gitattributes" in files
    assert "README.md" not in files
    assert not [f for f in files if f.startswith(("eval/", "scripts/", "docker/"))]


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.name)
def test_r36_a_recipe_checks_the_mtp_tensors_against_qwens_hashes(path: Path) -> None:
    qwen = json.loads((ROOT / "tests" / "fixtures" / "mtp-tensor-sha256.json").read_text())
    (mtp,) = [step for step in load(path).steps if step.params.get("origin")]
    assert mtp.params["origin"] == {"repo": qwen["repo"], "revision": qwen["revision"]}
    assert mtp.params["sha256"] == {name: entry["sha256"] for name, entry in qwen["tensors"].items()}
    assert mtp.params["count"] == 31


def steps(recipe: Recipe) -> list[tuple[str, dict]]:
    return [(step.op, step.params) for step in recipe.steps]


def test_r9_the_published_variant_repeats_the_comparison_recipe_and_adds_one_quantize_step() -> None:
    published, comparison = load(PUBLISHED), load(COMPARISON)
    assert published.sources == comparison.sources
    assert steps(published)[:-1] == steps(comparison)
    quantize = published.steps[-1]
    assert quantize.op == "quantize_nvfp4"
    assert quantize.params["layer"] == "mtp.layers.0.mlp.experts"
    assert quantize.params["count"] == 256 * 3 * 3
    assert (len(published.output_files()), len(comparison.output_files())) == (32, 31)


def test_r20_the_published_variant_holds_c5s_bound() -> None:
    step = load(PUBLISHED).steps[-1]
    assert (step.params["scales"], step.params["max_mean_error"], step.params["min_margin"]) == (
        "searched",
        0.082,
        0.01,
    )
