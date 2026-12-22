"""Results paired per item, and the statistics on them with 95 % bootstrap intervals (ADR-0011 § Statistics, R-31).

A statistic is a function of a list of item indices: over all items it is the reported value, over a
resample one draw of its distribution. Its interval resamples the items with replacement: RESAMPLES
times, n indices drawn as `int(r.random() * n)` from `random.Random(SEED)`, whose `random()` stream
Python keeps stable across versions; the bounds are the resampled values at ranks RESAMPLES × 2.5 %
and RESAMPLES × 97.5 % − 1 in ascending order. A paired difference draws one set of indices for both
results, so `pair` first puts both on the same items in the same order, or refuses.
"""

import math
import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from checkpointsmith.errors import Failure

RESAMPLES = 10_000
SEED = 0
LOW = RESAMPLES * 25 // 1000
HIGH = RESAMPLES * 975 // 1000 - 1
MAX_LEFT_OUT_PERCENT = 1
# The languages the Language Confusion Benchmark has a word-level rate for: it finds English words by a list,
# which says nothing in a language that shares the Latin script.
WORD_LANGUAGES = {"ar", "hi", "ja", "ko", "ru", "zh"}


class Statistic(Protocol):
    @property
    def size(self) -> int: ...

    def at(self, indices: Sequence[int]) -> float: ...


@dataclass(frozen=True)
class Ratio:
    """A ratio of sums: an accuracy, a pass rate, tokens per second, an acceptance."""

    numerators: Sequence[float]
    denominators: Sequence[float]

    @property
    def size(self) -> int:
        return len(self.numerators)

    def at(self, indices: Sequence[int]) -> float:
        numerator = sum(map(self.numerators.__getitem__, indices))
        denominator = sum(map(self.denominators.__getitem__, indices))
        ratio = numerator / denominator if denominator else math.nan
        # sorting NaN among the resampled values would give a plausible interval; an infinite denominator gives 0
        if not (math.isfinite(ratio) and math.isfinite(denominator)):
            raise Failure(f"the ratio of the sums {numerator} and {denominator} is not a finite number")
        return ratio


@dataclass(frozen=True)
class HarmonicMean:
    """The harmonic mean of two rates over the same items; 0 when both are 0, which is its limit there."""

    first: Statistic
    second: Statistic

    @property
    def size(self) -> int:
        return self.first.size

    def at(self, indices: Sequence[int]) -> float:
        a, b = self.first.at(indices), self.second.at(indices)
        return 2 * a * b / (a + b) if a + b else 0.0


@dataclass(frozen=True)
class ConfusionRate:
    """A pass rate of the Language Confusion Benchmark for one language, as its scorer aggregates it.

    Per source, the line-level rate is over the rows not skipped, and the word-level rate over those
    of them without a line-level error; a source without such a row counts as 1. The language's rate
    is the mean over the sources present, added in the scorer's order.
    """

    sources: Sequence[str]
    skipped: Sequence[bool]
    line_failed: Sequence[bool]
    word_failed: Sequence[bool]
    words: bool = False

    @property
    def size(self) -> int:
        return len(self.sources)

    def at(self, indices: Sequence[int]) -> float:
        counts: dict[str, list[int]] = {}
        for i in indices:
            count = counts.setdefault(self.sources[i], [0, 0, 0])
            if not self.skipped[i]:
                count[0] += 1
                count[1] += self.line_failed[i]
                count[2] += self.word_failed[i]
        rates = []
        for source in sorted(counts):
            scored, line, word = counts[source]
            rates.append(1 - word / max(1, scored - line) if self.words else 1 - line / max(1, scored))
        return sum(rates) / len(rates)


def value(statistic: Statistic) -> float:
    return statistic.at(range(statistic.size))


def _compare(a: float, b: float, relative: bool) -> float:
    if not relative:
        return b - a
    if a == 0:
        raise Failure("a relative difference to 0 is not a number")
    return b / a - 1


def difference(a: Statistic, b: Statistic, relative: bool = False) -> float:
    """b − a, or b / a − 1 with `relative`."""
    return _compare(value(a), value(b), relative)


def resamples(n: int) -> Iterator[list[int]]:
    if n < 1:
        raise Failure("there are no items to resample")
    r = random.Random(SEED)  # noqa: S311 - resampling, not secrecy; its stream must be reproducible
    for _ in range(RESAMPLES):
        yield [int(r.random() * n) for _ in range(n)]


def interval(statistic: Statistic) -> tuple[float, float]:
    values = sorted(statistic.at(indices) for indices in resamples(statistic.size))
    return values[LOW], values[HIGH]


def paired(a: Statistic, b: Statistic, relative: bool = False) -> tuple[float, float]:
    """The interval of `difference(a, b, relative)`, a and b holding the same items in the same order."""
    assert a.size == b.size
    values = sorted(_compare(a.at(indices), b.at(indices), relative) for indices in resamples(a.size))
    return values[LOW], values[HIGH]


@dataclass(frozen=True)
class Item:
    """One item of a benchmark: its scores, and in `identity` what must be equal for two items to be the same.

    `output` is a hash of the generated text, where a suite compares outputs.
    """

    values: Mapping[str, float]
    identity: str = ""
    output: str = ""


@dataclass(frozen=True)
class Result:
    """One suite's run against one model.

    `items` maps each group (a task, a category, a language, a prompt set at a concurrency) to its items
    by id. `errors` holds the ids of generation errors per group: in a result as read, its own; in one
    that `pair` returned, those left out of every result. `points` holds the values a tool reports only
    for a whole group.
    """

    suite: str
    tool: Mapping[str, str]
    server: str
    settings: Mapping[str, Any]
    limit: int | None
    model: Mapping[str, str]
    checkpointsmith: str
    items: Mapping[str, Mapping[str, Item]]
    errors: Mapping[str, frozenset[str]] = field(default_factory=dict)
    points: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def column(self, group: str, name: str) -> list[float]:
        return [item.values[name] for item in self.items[group].values()]

    def ratio(self, group: str, numerator: str, denominator: str | None = None) -> Ratio:
        """The sum of one value over the sum of another, or over the number of items."""
        above = self.column(group, numerator)
        return Ratio(above, self.column(group, denominator) if denominator else [1.0] * len(above))


def first_difference(a: Any, b: Any, where: str) -> str:
    """The path of the first entry that differs, such as `settings.groups.chat.temperature`, with both values."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        for key in sorted({*a, *b}):
            if key not in a or key not in b:
                return f"{where}.{key} (only in one)"
            if a[key] != b[key]:
                return first_difference(a[key], b[key], f"{where}.{key}")
    return f"{where} ({a!r} and {b!r})"


def _refuse_other_items(a: Mapping[str, Item], b: Mapping[str, Item], group: str) -> None:
    alone = sorted(set(a) ^ set(b))
    if alone:
        raise Failure(f"the results do not pair: {group}: {len(alone)} items are only in one, the first {alone[0]!r}")
    for key in sorted(a):
        if a[key].identity != b[key].identity:
            raise Failure(f"the results do not pair: {group}: item {key!r} is another question or prompt")


def pair(*results: Result) -> list[Result]:
    """The results on the same items in the same order, without any item that is a generation error in one of them.

    Refuses results whose tool version, server version, settings, limit or item set differ, and a group
    that would lose more than MAX_LEFT_OUT_PERCENT of its items.
    """
    first = results[0]
    for other in results[1:]:
        for what in ("suite", "tool", "server", "limit", "settings"):
            a, b = getattr(first, what), getattr(other, what)
            if a != b:
                raise Failure(f"the results do not pair: they differ in {first_difference(a, b, what)}")
        alone = set(first.items) ^ set(other.items)
        if alone:
            raise Failure(f"the results do not pair: {min(alone)} is only in one")
        for group in first.items:
            _refuse_other_items(first.items[group], other.items[group], group)
    left_out: dict[str, frozenset[str]] = {}
    for group, items in first.items.items():
        left_out[group] = frozenset[str]().union(*(result.errors.get(group, ()) for result in results))
        refuse_left_out(group, len(left_out[group]), len(items))
    return [
        replace(
            result,
            items={
                group: {key: items[key] for key in sorted(items) if key not in left_out[group]}
                for group, items in sorted(result.items.items())
            },
            errors=left_out,
        )
        for result in results
    ]


def refuse_left_out(group: str, left_out: int, total: int) -> None:
    if left_out * 100 > MAX_LEFT_OUT_PERCENT * total:
        raise Failure(f"{group}: {left_out} of {total} items are generation errors, over {MAX_LEFT_OUT_PERCENT} %")


def confusion_rates(result: Result, group: str) -> tuple[ConfusionRate, ConfusionRate | None]:
    """The line-level and the word-level rate of `<task>/<language>`, whose items are named `<source>/<row>`.

    None for a word-level rate the scorer does not report.
    """
    sources = [key.split("/")[0] for key in result.items[group]]
    skipped, line, word = ([bool(v) for v in result.column(group, name)] for name in ("skipped", "line", "word"))
    words = ConfusionRate(sources, skipped, line, word, words=True)
    return ConfusionRate(sources, skipped, line, word), words if group.split("/")[1] in WORD_LANGUAGES else None


def differing_outputs(a: Result, b: Result, group: str) -> int:
    """How many items of `group` have another generated text in `b` than in `a`; both come from `pair`."""
    return sum(item.output != b.items[group][key].output for key, item in a.items[group].items())
