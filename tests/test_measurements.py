"""R-32, R-33: which results a card takes: the ones it compares, once each, from one server and of the same bytes."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from support import COMPARISON_NAME, NVIDIA, PUBLISHED_NAME, SAMBIT, SERVER, put_pass, put_result, put_results

from checkpointsmith import measurements, recipe
from checkpointsmith.errors import Failure, UsageError
from checkpointsmith.stats import Ratio

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
PUBLISHED = recipe.load(RECIPES / "qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml")
COMPARISON = recipe.load(RECIPES / "qwen4-35b-a3b-nvfp4-langfix.toml")
THIS = {"id": PUBLISHED_NAME, "revision": "a" * 40}
PARENTS = [{"id": repo, "revision": revision} for repo, revision in (SAMBIT, NVIDIA)]
PARTNER = {"id": COMPARISON_NAME, "commit": "b" * 40}


@pytest.fixture
def measured(tmp_path: Path) -> Path:
    return put_results(tmp_path / "results", THIS, PARENTS, PARTNER)


def collect(*directories: Path, server: str = SERVER) -> measurements.Measurements:
    return measurements.collect(PUBLISHED, RECIPES, directories, server)


def rewrite(record: Path, **changes: Any) -> None:
    record.write_text(json.dumps(json.loads(record.read_text()) | changes))


def test_the_parents_are_the_checkpoints_and_not_the_adapter() -> None:
    assert measurements.parents(PUBLISHED) == [SAMBIT[0], NVIDIA[0]]


def test_the_partner_is_the_same_build_without_the_quantize_step(tmp_path: Path) -> None:
    assert measurements.partner(PUBLISHED, RECIPES) == COMPARISON.name
    assert measurements.partner(COMPARISON, RECIPES) is None
    with pytest.raises(Failure, match="the same build without its quantize step"):
        measurements.partner(PUBLISHED, tmp_path)


def test_orders_the_results_by_the_recipe_whatever_their_directories(measured: Path) -> None:
    made = collect(measured)
    for compared in (made.quality, made.tools, made.confusion):
        assert [result.model for result in compared] == [THIS, *PARENTS]
    assert [(one.level, one.sampled, len(one.this), len(one.partner)) for one in made.mtp] == [
        (3, False, 2, 1),
        (3, True, 1, 1),
    ]
    assert made.partner == PARTNER
    assert collect(measured, measured / "0").every() == made.every()  # a result named twice counts once


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda d: shutil.rmtree(d / "1" / "bfcl"), rf"0 bfcl results of {SAMBIT[0]}, not 1"),
        (lambda d: put_result(d / "again", "lcb", THIS), rf"2 lcb results of {PUBLISHED_NAME}, not 1"),
        (lambda d: put_result(d / "more", "lm_eval", PARTNER), rf"compares no lm_eval result of {COMPARISON_NAME}"),
        (lambda d: put_pass(d / "more", PARENTS[0], 3), rf"compares no mtp result of {SAMBIT[0]}"),
        (lambda d: shutil.rmtree(d / "mtp"), "no result of the mtp suite"),
        (lambda d: shutil.rmtree(d / "mtp" / "3-this-2"), "greedy passes at MTP level 3: 1 of .* and 1 of .*, not 2"),
        (lambda d: shutil.rmtree(d / "mtp" / "sampled-partner"), "sampled passes at MTP level 3: 1 of .* and 0 of"),
        (lambda d: put_pass(d / "mtp" / "4", THIS, 4), "greedy passes at MTP level 4: 1 of .* and 0 of .*, not 2"),
        (lambda d: rewrite(d / "1" / "lcb" / "record.json", server="0.33.0"), "from vLLM 0.33.0, the serving example"),
        (lambda d: rewrite(d / "1" / "lcb" / "record.json", limit=2), "do not pair: they differ in limit"),
    ],
)
def test_refuses_missing_second_and_unrelated_results(
    measured: Path, change: Callable[[Path], Any], problem: str
) -> None:
    collect(measured)
    change(measured)
    with pytest.raises(Failure, match=problem):
        collect(measured)


@pytest.mark.parametrize(
    ("passes", "tool", "settings", "problem"),
    [
        ("4-*", {}, {"max_tokens": 4096}, r"MTP level 4 .* differ in settings\.max_tokens \(256 and 4096\)"),
        ("4-*", {}, {"thinking": {"enable_thinking": True}}, r"differ in settings\.thinking\.enable_thinking"),
        (
            "4-*",
            {},
            {"prompts": {"mt-bench": "0" * 64, "mt-bench-german": "0" * 64}},
            r"differ in settings\.prompts\.mt-bench",
        ),
        ("4-*", {"vllm": "0.99.0"}, {}, r"MTP level 4 .* differ in tool\.vllm"),
        ("sampled-*", {}, {"max_tokens": 4096}, "MTP level 4, sampled .* differ in settings.max_tokens"),
        ("3-*", {}, {"sampling": {"temperature": 0.9}}, "greedy passes at MTP level 3 record temperature 0.9, not 0"),
        ("4-*", {}, {"sampling": {"temperature": 0, "seed": 1}}, r"differ in settings\.sampling\.seed"),
    ],
)
def test_refuses_mtp_levels_measured_differently(
    tmp_path: Path, passes: str, tool: dict[str, str], settings: dict[str, Any], problem: str
) -> None:
    results = put_results(tmp_path / "results", THIS, PARENTS, PARTNER, levels=(3, 4))
    collect(results)
    for path in (results / "mtp").glob(f"{passes}/record.json"):
        record = json.loads(path.read_text())
        rewrite(path, tool=record["tool"] | tool, settings=record["settings"] | settings)
    with pytest.raises(Failure, match=problem):
        collect(results)


def test_refuses_sampled_levels_with_another_sampling(measured: Path) -> None:
    for name, model in (("this", THIS), ("partner", PARTNER)):
        out = put_pass(measured / "mtp" / f"sampled-1-{name}", model, 1, sampled=True)
        settings = json.loads((out / "record.json").read_text())["settings"]
        rewrite(out / "record.json", settings=settings | {"sampling": {"temperature": 0.9, "top_p": 0.95}})
    with pytest.raises(Failure, match=r"differ in settings\.sampling\.temperature"):
        collect(measured)


@pytest.mark.parametrize("model", [{"revision": "c" * 40}, {"commit": "a" * 40}])
@pytest.mark.parametrize("where", ["0/lcb", "mtp/3-this-2"])
def test_refuses_results_of_one_model_that_name_different_bytes(
    measured: Path, where: str, model: dict[str, str]
) -> None:
    rewrite(measured / where / "record.json", model={"id": PUBLISHED_NAME, **model})
    with pytest.raises(Failure, match=f"the results of {PUBLISHED_NAME} name different bytes"):
        collect(measured)


def test_takes_no_record_from_below_a_tools_files(measured: Path) -> None:
    before = collect(measured)
    shutil.copy(measured / "1" / "lcb" / "record.json", measured / "0" / "lcb" / "tool" / "record.json")
    assert collect(measured) == before


def test_refuses_a_directory_without_a_result(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="no such directory"):
        collect(tmp_path / "absent")
    with pytest.raises(UsageError, match="holds no result"):
        collect(tmp_path)


def test_a_small_negative_number_shows_no_direction() -> None:
    assert [measurements.signed(value) for value in (-0.004, 0.004, -0.006, 1.5)] == [
        "+0.00",
        "+0.00",
        "-0.01",
        "+1.50",
    ]


def test_a_difference_is_the_second_minus_the_first() -> None:
    low, high = Ratio([1.0, 1.0], [2.0, 2.0]), Ratio([3.0, 3.0], [4.0, 4.0])
    assert measurements.change(low, high) == "+25.00 [+25.00, +25.00]"
    assert measurements.change(high, low) == "-25.00 [-25.00, -25.00]"
    assert measurements.change(low, high, relative=True) == "+50.00 [+50.00, +50.00]"
