"""R-31: the bootstrap's intervals and paired differences, each statistic, and the refusal to pair unlike results."""

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from checkpointsmith import results, stats
from checkpointsmith.errors import Failure
from checkpointsmith.stats import Item, Result

LCB = Path(__file__).parent / "fixtures" / "results" / "lcb" / "tool"


def rate(passed: list[bool]) -> stats.Ratio:
    return stats.Ratio([float(p) for p in passed], [1.0] * len(passed))


def result(passed: dict[str, float], **changes: Any) -> Result:
    base = Result(
        suite="bfcl",
        tool={"bfcl-eval": "2026.3.23"},
        server="0.32.0",
        settings={"sampling": {"seed": 1, "temperature": 0}},
        limit=None,
        model={"id": "example"},
        checkpointsmith="v1.0.0",
        items={"parallel": {key: Item({"pass": value}, identity=key) for key, value in passed.items()}},
    )
    return replace(base, **changes)


def test_bootstrap_intervals_are_reproducible_across_runs() -> None:
    script = (
        "from checkpointsmith import stats;"
        "print(stats.interval(stats.Ratio([float(i % 3 == 0) for i in range(500)], [1.0] * 500)))"
    )
    runs = {
        subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
        for _ in range(2)
    }
    assert len(runs) == 1
    ratio = rate([i % 3 == 0 for i in range(500)])
    assert repr(stats.interval(ratio)) == runs.pop().strip()
    # pinned: a change of the resampling or of Python's random() stream shows here
    assert stats.interval(ratio) == pytest.approx((0.294, 0.376))


def test_the_interval_takes_the_2_5_and_97_5_percent_ranks() -> None:
    assert (stats.LOW, stats.HIGH) == (250, 9749)


def test_a_ratio_divides_the_sums_not_the_items() -> None:
    assert stats.value(stats.Ratio([1.0, 3.0], [1.0, 7.0])) == 0.5


def test_a_paired_difference_resamples_both_results_with_the_same_items() -> None:
    a = stats.Ratio([1000.0 + i * 37 % 11 for i in range(96)], [511.0] * 96)
    shifted = stats.Ratio([n + 5.0 for n in a.numerators], a.denominators)
    # every item shifts by the same amount, so a paired interval has no width; an unpaired one would
    assert stats.paired(a, shifted) == pytest.approx((5 / 511, 5 / 511))
    assert stats.paired(a, a) == (0.0, 0.0)
    better = rate([i % 9 != 0 for i in range(40)])
    worse = rate([i % 5 != 0 for i in range(40)])
    low, high = stats.paired(worse, better)
    assert low < stats.difference(worse, better) < high
    assert stats.difference(worse, better) > 0  # the second minus the first


def test_a_relative_difference_is_recomputed_on_every_resample() -> None:
    a = stats.Ratio([10.0 + i % 7 for i in range(50)], [1.0 + i % 3 for i in range(50)])
    faster = stats.Ratio([1.1 * n for n in a.numerators], a.denominators)
    assert stats.difference(a, faster, relative=True) == pytest.approx(0.1)
    # the ratio is 1.1 on every resample; an interval of the difference divided by one value would have a width
    assert stats.paired(a, faster, relative=True) == pytest.approx((0.1, 0.1))
    low, high = stats.paired(a, faster)
    assert high - low > 0.01


def test_a_relative_difference_to_zero_is_refused() -> None:
    with pytest.raises(Failure, match="relative difference to 0"):
        stats.difference(rate([False] * 3), rate([True] * 3), relative=True)


def test_the_harmonic_mean_is_recomputed_on_every_resample() -> None:
    first, second = rate([True, True, True, False]), rate([True, False, False, False])
    both = stats.HarmonicMean(first, second)
    assert stats.value(both) == pytest.approx(2 * 0.75 * 0.25 / (0.75 + 0.25))
    assert both.at([3, 3, 3, 3]) == 0.0  # both rates 0
    assert both.at([0, 0, 0, 0]) == 1.0


@pytest.mark.parametrize(
    ("numerators", "denominators"),
    [
        ([math.nan, 1.0, 0.0, 1.0], [1.0] * 4),
        ([math.inf, 1.0, 0.0, 1.0], [1.0] * 4),
        ([1.0] * 4, [math.nan, 1.0, 1.0, 1.0]),
        ([1.0] * 4, [math.inf, 1.0, 1.0, 1.0]),
        ([1.0] * 4, [0.0] * 4),
    ],
)
def test_refuses_a_ratio_that_is_not_a_finite_number(numerators: list[float], denominators: list[float]) -> None:
    broken, sound = stats.Ratio(numerators, denominators), rate([True] * 4)
    with pytest.raises(Failure, match="not a finite number"):
        stats.value(broken)
    with pytest.raises(Failure, match="not a finite number"):
        stats.interval(broken)
    with pytest.raises(Failure, match="not a finite number"):
        stats.paired(sound, broken)


def test_refuses_to_resample_no_items() -> None:
    with pytest.raises(Failure, match="no items"):
        stats.interval(rate([]))


def test_the_language_confusion_aggregate_equals_the_scorers() -> None:
    """The fixture's scores.tsv is what the benchmark's unchanged scorer printed for a sample written by hand, and
    rows.jsonl what score_lcb.py recorded beside it; tests/test_real_tools.py scores the sample again."""
    record = {"suite": "lcb", "tool": {}, "server": "", "settings": {}, "limit": None, "model": {}}
    read = results.read_tool(LCB, record | {"checkpointsmith": ""})
    printed = [line.split("\t") for line in (LCB / "scores.tsv").read_text().splitlines()[1:]]
    checked = 0
    for task, _, source, language, line_rate, word_rate in printed:
        if source != "all" or language == "all":
            continue
        line, word = stats.confusion_rates(read, f"{task}/{language}")
        assert f"{stats.value(line):.2%}" == line_rate
        assert ("N/A" if word is None else f"{stats.value(word):.2%}") == word_rate
        checked += 1
    assert checked == len(read.items) == 10


def test_the_language_confusion_aggregate_follows_the_scorer_on_a_resample() -> None:
    #                             pass   line   word   skipped
    rates = {"skipped": [False, False, False, True], "line": [False, True, False, False]}
    word = [False, False, True, False]
    line_rate = stats.ConfusionRate(["a", "a", "a", "b"], rates["skipped"], rates["line"], word)
    word_rate = replace(line_rate, words=True)
    assert stats.value(line_rate) == ((1 - 1 / 3) + 1) / 2  # b has only a skipped row, which the scorer counts as 1
    assert stats.value(word_rate) == ((1 - 1 / 2) + 1) / 2
    assert line_rate.at([1, 1, 1, 1]) == 0.0  # b is absent, so it does not count
    assert word_rate.at([1, 1, 1, 1]) == 1.0  # no row without a line-level error


def test_pairs_the_same_items_in_the_same_order() -> None:
    a, b = stats.pair(result({"x": 1.0, "y": 0.0}), result({"y": 1.0, "x": 0.0}))
    assert list(a.items["parallel"]) == list(b.items["parallel"]) == ["x", "y"]
    assert a.column("parallel", "pass") == [1.0, 0.0] and b.column("parallel", "pass") == [0.0, 1.0]


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"tool": {"bfcl-eval": "2026.3.24"}}, r"tool.bfcl-eval \('2026.3.23' and '2026.3.24'\)"),
        ({"server": "0.33.0"}, "server"),
        ({"limit": 2}, "limit"),
        ({"suite": "lcb"}, "suite"),
        ({"settings": {"sampling": {"seed": 2, "temperature": 0}}}, r"settings.sampling.seed \(1 and 2\)"),
        ({"settings": {"sampling": {"seed": 1}}}, r"settings.sampling.temperature \(only in one\)"),
    ],
)
def test_refuses_to_pair_results_measured_differently(change: dict[str, Any], named: str) -> None:
    passed = {"x": 1.0}
    with pytest.raises(Failure, match=f"do not pair: they differ in {named}"):
        stats.pair(result(passed), result(passed, **change))


def test_refuses_to_pair_other_items() -> None:
    with pytest.raises(Failure, match="parallel: 1 items are only in one, the first 'y'"):
        stats.pair(result({"x": 1.0, "y": 1.0}), result({"x": 1.0}))
    with pytest.raises(Failure, match="multiple is only in one"):
        stats.pair(result({"x": 1.0}), result({}, items={"multiple": {}, "parallel": {"x": Item({}, identity="x")}}))
    other_prompt = result({}, items={"parallel": {"x": Item({"pass": 1.0}, identity="another prompt")}})
    with pytest.raises(Failure, match="'x' is another question or prompt"):
        stats.pair(result({"x": 1.0}), other_prompt)


def test_leaves_a_generation_error_of_one_model_out_of_every_model() -> None:
    passed = {f"i{n:03}": 1.0 for n in range(300)}

    def failing(key: str) -> Result:
        return result(passed, errors={"parallel": frozenset({key})})

    paired = stats.pair(failing("i001"), result(passed), failing("i002"))
    for one in paired:
        assert set(passed) - set(one.items["parallel"]) == {"i001", "i002"} == one.errors["parallel"]


def test_refuses_more_than_one_percent_left_out_over_all_models() -> None:
    passed = {f"i{n:03}": 1.0 for n in range(100)}
    one, other = (result(passed, errors={"parallel": frozenset({key})}) for key in ("i001", "i002"))
    assert len(stats.pair(one, result(passed))[0].items["parallel"]) == 99
    with pytest.raises(Failure, match="parallel: 2 of 100 items are generation errors"):
        stats.pair(one, other)


def test_counts_the_differing_outputs() -> None:
    a, b = (
        result({}, items={"set/1": {key: Item({}, output=text) for key, text in texts.items()}})
        for texts in ({"1": "a", "2": "b"}, {"1": "a", "2": "c"})
    )
    assert stats.differing_outputs(*stats.pair(a, b), "set/1") == 1
