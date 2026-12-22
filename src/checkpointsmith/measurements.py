"""The model card's measurements: which results belong to a recipe, and the tables made from them (ADR-0012, R-33).

`collect` reads the evaluation suites' results through `checkpointsmith.results`, which takes only what its allow-lists
name, and refuses unless they are those the card compares: the recipe's checkpoint against each parent in three
suites, and for a quantized MTP layer against the partner recipe, the same build without that step, in the MTP
benchmark. The tables show numbers, versions and commits from the results; every other word in them is written here.
Of a record's settings, only numbers and the switches of `_thinking` are shown.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from checkpointsmith import recipe as recipes
from checkpointsmith import results, stats
from checkpointsmith.errors import Failure, MalformedInput, UsageError
from checkpointsmith.recipe import Recipe
from checkpointsmith.stats import Ratio, Result, Statistic
from checkpointsmith.strictjson import is_int

MTP_LEVELS = (1, 2, 3, 4)
THIS = "This checkpoint"

# How the card names each lm-evaluation-harness task and its metric (results.LM_EVAL_SCORES)
LM_EVAL_TASKS = {
    "arc_challenge": ("ARC-Challenge", "accuracy, normalised by length"),
    "belebele_deu_Latn": ("Belebele, German", "accuracy"),
    "gpqa_diamond_cot_zeroshot": ("GPQA Diamond", "exact match"),
    "gsm8k": ("GSM8K", "exact match"),
    "hellaswag": ("HellaSwag", "accuracy, normalised by length"),
    "ifeval": ("IFEval", "prompt-level strict accuracy"),
    "mgsm_native_cot_de": ("MGSM, German", "exact match"),
    "mmlu": ("MMLU", "accuracy"),
    "mmlu_pro": ("MMLU-Pro", "exact match"),
    "winogrande": ("WinoGrande", "accuracy"),
}
# The languages the card reports, the controls Chinese and English last (ADR-0011)
LANGUAGES = {
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "de": "German",
    "zh": "Chinese",
    "en": "English",
}
CONFUSION_TASKS = {"monolingual": "Monolingual", "crosslingual": "Cross-lingual"}
PROMPTS = {"mt-bench": "English", "mt-bench-german": "German"}
CONCURRENCY = (1, 16)


@dataclass(frozen=True)
class Passes:
    """The MTP benchmark's passes at one level, on the same prompts in the same order."""

    level: int
    sampled: bool
    this: tuple[Result, ...]
    partner: tuple[Result, ...]

    @property
    def name(self) -> str:
        return f"{self.level}, sampled" if self.sampled else str(self.level)


@dataclass(frozen=True)
class Measurements:
    """The results a card shows. Each list starts with the recipe's checkpoint, then its parents."""

    quality: list[Result]
    tools: list[Result]
    confusion: list[Result]
    mtp: list[Passes]

    @property
    def this(self) -> Mapping[str, str]:
        return self.quality[0].model

    @property
    def partner(self) -> Mapping[str, str] | None:
        return self.mtp[0].partner[0].model if self.mtp else None

    def every(self) -> list[Result]:
        passes = [result for one in self.mtp for result in (*one.this, *one.partner)]
        return [*self.quality, *self.tools, *self.confusion, *passes]


def parents(recipe: Recipe) -> list[str]:
    """The repositories of the checkpoints the recipe builds from: every source but the adapters."""
    adapters = {step.params["adapter"] for step in recipe.steps if step.op == "merge_lora"}
    return [source.repo for source in recipe.sources.values() if source.id not in adapters]


def partner(recipe: Recipe, folder: Path) -> str | None:
    """The name of the recipe in `folder` that is this one without its quantize steps; None if this one has none."""
    kept = [(step.op, step.params) for step in recipe.steps if not step.op.startswith("quantize")]
    if len(kept) == len(recipe.steps):
        return None
    for path in sorted(folder.glob("*.toml")):
        other = recipes.load(path)
        if other.sources == recipe.sources and [(step.op, step.params) for step in other.steps] == kept:
            return other.name
    raise Failure(f"no recipe beside {recipe.name}'s is the same build without its quantize step")


def _found(directories: Iterable[Path]) -> list[Path]:
    """Every result directory in or below `directories`; a suite that did not finish left no record there."""
    found = set()
    for directory in directories:
        if not directory.is_dir():
            raise UsageError(f"{directory}: no such directory")
        records = [path.parent for path in directory.rglob(results.RECORD)]
        below = {path.resolve() for path in records if results.TOOL not in path.relative_to(directory).parts}
        if not below:
            raise UsageError(f"{directory}: holds no result (a {results.RECORD})")
        found |= below
    return sorted(found)


def _same_origin(read: list[Result]) -> None:
    """Refuses results of one model that name different bytes: another revision, another commit, or one of each."""
    models: dict[str, Mapping[str, str]] = {}
    for result in read:
        first = models.setdefault(result.model["id"], result.model)
        if first != result.model:
            names = [f"{kind} {pin}" for model in (first, result.model) for kind, pin in model.items() if kind != "id"]
            raise Failure(f"the results of {result.model['id']} name different bytes: {' and '.join(names)}")


def _measured_alike(passes: list[Passes]) -> None:
    """Refuses levels measured differently: the card states the client and the settings once for all of them."""
    firsts: dict[bool, Result] = {}
    for one in passes:
        result = one.this[0]
        temperature = setting(result, "sampling", "temperature", kind=float)
        if not one.sampled and temperature != 0:
            raise Failure(f"the greedy passes at MTP level {one.level} record temperature {temperature}, not 0")
        alike = firsts.setdefault(one.sampled, result)
        for first, own in ((passes[0].this[0], {"level", "sampled", "sampling"}), (alike, {"level"})):
            a, b = ({k: v for k, v in r.settings.items() if k not in own} for r in (first, result))
            for what, x, y in (("tool", first.tool, result.tool), ("settings", a, b)):
                if x != y:
                    raise Failure(
                        f"the passes at MTP level {one.name} were measured differently from those at another level: "
                        f"they differ in {stats.first_difference(x, y, what)}"
                    )


def _mtp_passes(read: list[Result], this: str, other: str) -> list[Passes]:
    groups: dict[tuple[bool, int], list[Result]] = {}
    for result in read:
        key = (setting(result, "sampled", kind=bool), setting(result, "level", kind=int))
        groups.setdefault(key, []).append(result)
    if not groups:
        raise Failure("no result of the mtp suite")
    passes = []
    for (sampled, level), found in sorted(groups.items()):
        ours, theirs = ([r for r in found if r.model["id"] == name] for name in (this, other))
        # a greedy level runs this checkpoint before and after the other one, a sampled one each once
        wanted = 1 if sampled else 2
        if (len(ours), len(theirs)) != (wanted, 1):
            kind = "sampled" if sampled else "greedy"
            raise Failure(
                f"{kind} passes at MTP level {level}: {len(ours)} of {this} and {len(theirs)} of {other}, "
                f"not {wanted} and 1"
            )
        paired = stats.pair(*ours, *theirs)
        for name in PROMPTS:
            for concurrency in CONCURRENCY:
                if f"{name}/{concurrency}" not in paired[0].items:
                    raise Failure(f"MTP level {level}: no run of {name} at {concurrency} concurrent requests")
        passes.append(Passes(level, sampled, tuple(paired[:wanted]), tuple(paired[wanted:])))
    _measured_alike(passes)
    return passes


def collect(recipe: Recipe, folder: Path, directories: Iterable[Path], server: str) -> Measurements:
    """The results in `directories` that the card of `recipe`, a file in `folder`, compares.

    Refuses a missing, a second and an unrelated result, results of one model that name different bytes, MTP
    levels measured differently, and a server other than the serving example's.
    """
    known = results.known_models(folder)
    other = partner(recipe, folder)
    compared = [recipe.name, *parents(recipe)]
    read = [results.read(path, known) for path in _found(directories)]
    _same_origin(read)
    for result in read:
        wanted = compared if result.suite != "mtp" else [recipe.name, other] if other else []
        if result.model["id"] not in wanted:
            raise Failure(f"the card compares no {result.suite} result of {result.model['id']}")
        if result.server != server:
            raise Failure(
                f"a {result.suite} result comes from vLLM {result.server}, the serving example names {server}"
            )

    def of(suite: str) -> list[Result]:
        ordered = []
        for name in compared:
            found = [result for result in read if result.suite == suite and result.model["id"] == name]
            if len(found) != 1:
                raise Failure(f"{len(found)} {suite} results of {name}, not 1")
            ordered += found
        return stats.pair(*ordered)

    return Measurements(
        quality=of("lm_eval"),
        tools=of("bfcl"),
        confusion=of("lcb"),
        mtp=_mtp_passes([result for result in read if result.suite == "mtp"], recipe.name, other) if other else [],
    )


def setting(result: Result, *path: str, kind: type) -> Any:
    """One value of a record's settings, refused unless it is of `kind`: a bool, an int, a float (or int) or a dict."""
    value: Any = result.settings
    for key in path:
        value = value.get(key) if isinstance(value, Mapping) else None
    if kind is float:
        sound = is_int(value) or isinstance(value, float)
    else:
        sound = is_int(value) if kind is int else isinstance(value, kind)
    if not sound:
        raise MalformedInput(f"the {result.suite} record: settings.{'.'.join(path)} is not of the form expected")
    return value


def _tool(result: Result, name: str) -> str:
    if name not in result.tool:
        raise MalformedInput(f"the {result.suite} record names no version of {name}")
    return result.tool[name]


def table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def signed(value: float, digits: int = 2) -> str:
    text = f"{value:+.{digits}f}"
    # a small negative number rounds to -0.00, which reads as a direction
    return text.replace("-", "+") if float(text) == 0 else text


def percent(statistic: Statistic) -> str:
    return f"{100 * stats.value(statistic):.2f}"


def change(before: Statistic, after: Statistic, scale: float = 100, relative: bool = False, digits: int = 2) -> str:
    """The paired difference `after` − `before` with its interval."""
    low, high = stats.paired(before, after, relative)
    middle, low, high = (signed(scale * v, digits) for v in (stats.difference(before, after, relative), low, high))
    return f"{middle} [{low}, {high}]"


def _against_parents(made: list[Result]) -> list[str]:
    head = [THIS]
    for result in made[1:]:
        head += [result.model["id"], "Difference"]
    return head


def _row(made: list[Result], statistic: Callable[[Result], Statistic]) -> list[str]:
    """This checkpoint's rate, then each parent's with the difference of this checkpoint to it."""
    this, *others = (statistic(result) for result in made)
    row = [percent(this)]
    for parent in others:
        row += [percent(parent), change(parent, this)]
    return row


def _sampling(result: Result, *path: str) -> str:
    """The numbers that shape a generation: temperature, top-p, the token limit and the seed, as far as they are set."""
    values = setting(result, *path, kind=dict)
    words = []
    for keys, form in (
        (("temperature",), "temperature {}"),
        (("top_p",), "top-p {}"),
        (("max_gen_toks", "max_tokens"), "at most {:,} tokens"),
        (("seed",), "seed {}"),
    ):
        words += [form.format(setting(result, *path, key, kind=float)) for key in keys if key in values]
    return ", ".join(words)


def _thinking(result: Result, *path: str) -> str:
    value = setting(result, *path, kind=dict)
    if value == {"enable_thinking": False}:
        return "thinking off"
    for effort in ("low", "medium", "high"):
        if value == {"reasoning_effort": effort}:
            return f"thinking on with {effort} effort"
    raise MalformedInput(f"the {result.suite} record: settings.{'.'.join(path)} is not of the form expected")


def quality_section(made: list[Result]) -> list[str]:
    this = made[0]
    measured = setting(this, "measured", kind=dict)
    seeds = ", ".join(map(str, next(iter(measured.values()))["seeds"]))
    lines = [
        "### Answer quality",
        "",
        f"lm-evaluation-harness {_tool(this, 'lm-eval')} with transformers {_tool(this, 'transformers')}, "
        f"seeds {seeds}:",
        "",
    ]
    for name, group in setting(this, "groups", kind=dict).items():
        tasks = group.get("tasks") if isinstance(group, dict) else None
        if not isinstance(tasks, list) or not all(isinstance(t, str) and t in LM_EVAL_TASKS for t in tasks):
            raise MalformedInput(f"the {this.suite} record: settings.groups.{name}.tasks is not of the form expected")
        if group.get("thinking") is None:
            how = "log-likelihood of the answers, without a chat template"
        else:
            how = f"chat, {_thinking(this, 'groups', name, 'thinking')}, {_sampling(this, 'groups', name, 'sampling')}"
        if group.get("limit") is not None:
            how += f", the first {setting(this, 'groups', name, 'limit', kind=int):,} questions of each subject or task"
        lines.append(f"- {'; '.join(LM_EVAL_TASKS[task][0] for task in tasks)}: {how}.")
    rows = []
    for task, (label, metric) in LM_EVAL_TASKS.items():
        shots = sorted({fact["n-shot"] for name, fact in measured.items() if results.lm_eval_task(name, name) == task})
        row = [label, metric, " or ".join(map(str, shots)), f"{len(this.items[task]):,}"]
        rows.append([*row, *_row(made, lambda result, task=task: result.ratio(task, "score"))])
    return [*lines, "", *table(["Benchmark", "Metric", "Shots", "Items", *_against_parents(made)], rows)]


def tools_section(made: list[Result]) -> list[str]:
    this = made[0]
    lines = [
        "### Tool calls",
        "",
        f"Berkeley Function Calling Leaderboard (bfcl-eval {_tool(this, 'bfcl-eval')}), its non-live, live and "
        f"multi-turn categories; {_thinking(this, 'thinking')}, {_sampling(this, 'sampling')}. An item whose "
        "request failed for one of the checkpoints is left out for all of them and counted.",
        "",
    ]
    rows = []
    for category in results.BFCL_CATEGORIES:
        row = [f"`{category}`", f"{len(this.items[category]):,}", str(len(this.errors[category]))]
        rows.append([*row, *_row(made, lambda result, category=category: result.ratio(category, "pass"))])
    return [*lines, *table(["Category", "Items", "Left out", *_against_parents(made)], rows)]


def _confusion_rate(result: Result, group: str, rate: str) -> Statistic:
    line, word = stats.confusion_rates(result, group)
    if word is None or rate == "line":
        return line
    return word if rate == "word" else stats.HarmonicMean(line, word)


def confusion_section(made: list[Result]) -> list[str]:
    this = made[0]
    lines = [
        "### Language confusion",
        "",
        f"Language Confusion Benchmark at commit `{_tool(this, 'language-confusion')}`, aggregated as its scorer "
        f"does; {_thinking(this, 'thinking')}, {_sampling(this, 'sampling')}. Line: the share of answers whose "
        "every line is in the language asked for. Word: of these, the share without a stray English word, which the "
        "benchmark checks only in languages with another script. Both: the harmonic mean of the two. An answer the "
        "scorer cannot judge counts in no rate.",
        "",
    ]
    rows = []
    for language, label in LANGUAGES.items():
        tasks = [task for task in CONFUSION_TASKS if f"{task}/{language}" in this.items]
        if not tasks:
            raise Failure(f"the lcb results hold no answer in {label}")
        for task in tasks:
            group = f"{task}/{language}"
            for rate in ("line", "word", "both") if language in stats.WORD_LANGUAGES else ("line",):
                row = [label, CONFUSION_TASKS[task], rate.capitalize(), f"{len(this.items[group]):,}"]
                rows.append([*row, *_row(made, lambda r, group=group, rate=rate: _confusion_rate(r, group, rate))])
    return [*lines, *table(["Language", "Task", "Rate", "Prompts", *_against_parents(made)], rows)]


def pooled(passes: Sequence[Result], group: str, above: Sequence[str], below: str) -> Ratio:
    """A ratio of sums over the prompts, each prompt's values summed over the passes."""

    def summed(names: Sequence[str]) -> list[float]:
        columns = [result.column(group, name) for result in passes for name in names]
        return [sum(values) for values in zip(*columns, strict=True)]

    return Ratio(summed(above), summed([below]))


def _spread(values: Iterable[float], digits: int) -> str:
    """The values of the passes: one, or the lowest and the highest."""
    texts = [f"{value:.{digits}f}" for value in sorted(values)]
    return " to ".join(dict.fromkeys((texts[0], texts[-1])))


def _positions(passes: Sequence[Result], group: str) -> str:
    rates = zip(*(result.points[group]["per_position"] for result in passes), strict=True)
    return ", ".join(_spread((100 * rate for rate in position), 1) for position in rates)


def _differing(passes: Passes, group: str) -> list[str]:
    prompts = len(passes.this[0].items[group])
    counts = sorted(stats.differing_outputs(one, passes.partner[0], group) for one in passes.this)
    between = stats.differing_outputs(*passes.this, group)
    return [f"{' and '.join(map(str, counts))} of {prompts}", f"{between} of {prompts}"]


def _mtp_tables(mtp: Sequence[Passes], other: str) -> list[str]:
    """The tables of the speculative-decoding section for the levels in `mtp`."""
    acceptance, speed, points, outputs = [], [], [], []
    for one in mtp:
        for prompts, language in PROMPTS.items():
            for concurrency in CONCURRENCY:
                group = f"{prompts}/{concurrency}"
                where = [one.name, language, str(concurrency), str(len(one.this[0].items[group]))]
                length = [_length(side, group) for side in (one.this, one.partner)]
                rate = [pooled(side, group, ("accepted",), "drafted") for side in (one.this, one.partner)]
                acceptance.append(
                    [
                        *where,
                        *(f"{stats.value(statistic):.3f}" for statistic in length),
                        change(length[1], length[0], scale=1, digits=3),
                        *map(percent, rate),
                        change(rate[1], rate[0]),
                    ]
                )
                points.append([*where, _positions(one.this, group), _positions(one.partner, group)])
                if not one.sampled:
                    outputs.append([*where[:3], *_differing(one, group)])
            busy = [
                _spread((result.points[f"{prompts}/16"]["output_throughput"] for result in side), 1)
                for side in (one.this, one.partner)
            ]
            speed.append([one.name, language, *_speed(one, prompts), *busy])
    where = ["MTP level", "Prompts", "Concurrent requests", "Number of prompts"]
    lines = [
        "Acceptance, paired per prompt. Length: tokens per step, the main model's own included. Rate: accepted of "
        "drafted tokens, in %.",
        "",
        *table([*where, "Length", other, "Difference", "Rate", other, "Difference"], acceptance),
        "Output tokens per second: per request at 1 concurrent request, paired per prompt, the difference in % of "
        f"{other}'s; and the server's throughput at 16, a point value.",
        "",
        *table(["MTP level", "Prompts", "At 1", f"{other} at 1", "Difference", "At 16", f"{other} at 16"], speed),
        "Acceptance rate per draft position in %, first position first, point values.",
        "",
        *table([*where, THIS, other], points),
    ]
    if outputs:
        lines += [
            f"Prompts whose output at temperature 0 differs: between {other} and each pass of this checkpoint, and for "
            "comparison between this checkpoint's own two passes.",
            "",
            *table([*where[:3], f"Against {other}", "Between own passes"], outputs),
        ]
    return lines


def _length(passes: Sequence[Result], group: str) -> Ratio:
    # every step yields the accepted tokens and one of the main model's own
    return pooled(passes, group, ("accepted", "steps"), "steps")


def _speed(one: Passes, prompts: str) -> list[str]:
    """Output tokens per second at 1 concurrent request: this checkpoint's, the partner's and the difference in %."""
    this, other = (pooled(side, f"{prompts}/1", ("tokens",), "seconds") for side in (one.this, one.partner))
    return [f"{stats.value(this):.1f}", f"{stats.value(other):.1f}", change(other, this, relative=True)]


def folded(title: str, lines: Sequence[str]) -> list[str]:
    """`lines` behind a line that the reader opens; the blank lines let the Hub render the Markdown inside."""
    return ["<details>", f"<summary>{title}</summary>", "", *lines, "</details>", ""]


def mtp_section(mtp: list[Passes], level: int | None) -> list[str]:
    """Speculative decoding at `level`, the serving example's; the other levels are folded."""
    first = mtp[0].this[0]
    other = mtp[0].partner[0].model["id"]
    settings = f"{_thinking(first, 'thinking')}, at most {setting(first, 'max_tokens', kind=int):,} tokens"
    sampled = [_sampling(one.this[0], "sampling") for one in mtp if one.sampled]
    settings += ", temperature 0" + (f" or, where the level says sampled, {sampled[0]}" if sampled else "")
    shown = [one for one in mtp if one.level == level] or mtp
    rest = [one for one in mtp if one not in shown]
    lines = [
        "### Speculative decoding",
        "",
        f"`vllm bench serve` of vLLM {_tool(first, 'vllm')} with the first turns of MT-Bench in English and in German; "
        f"chat, {settings}. This checkpoint is compared with {other}, "
        "the same build with the MTP layer's experts in BF16. The MTP level is the number of tokens drafted per step. "
        "At temperature 0, this checkpoint ran twice per level: paired values sum both passes per prompt, and point "
        "values show the lowest and the highest.",
        "",
        *_mtp_tables(shown, other),
    ]
    if rest:
        names = ", ".join(dict.fromkeys(str(one.level) for one in rest))
        lines += folded(f"The same tables for MTP level {names}", _mtp_tables(rest, other))
    return lines


def glance(made: Measurements, level: int | None) -> list[str]:
    """The few rows a reader sees first. Which rows is fixed here, whatever the results say (ADR-0012)."""
    rows = [
        [LM_EVAL_TASKS[task][0], *_row(made.quality, lambda result, task=task: result.ratio(task, "score"))]
        for task in ("mmlu_pro", "gpqa_diamond_cot_zeroshot", "gsm8k", "ifeval", "mgsm_native_cot_de")
    ]
    rows.append(["Tool calls, multi-turn", *_row(made.tools, lambda result: result.ratio("multi_turn_base", "pass"))])
    for language in ("de", "ja"):
        group = f"monolingual/{language}"
        rows.append(
            [
                f"{LANGUAGES[language]} answers wholly in {LANGUAGES[language]}",
                *_row(made.confusion, lambda result, group=group: _confusion_rate(result, group, "line")),
            ]
        )
    lines = [
        "At a glance: higher is better, all values in %, differences in percentage points with their 95 % interval. "
        "Every result, and how it was measured, is under Measurements.",
        "",
        *table(["", *_against_parents(made.quality)], rows),
    ]
    one = next((one for one in made.mtp if one.level == level and not one.sampled), None)
    if one is None:
        return lines
    rows = []
    for prompts, language in PROMPTS.items():
        this, base = (_length(side, f"{prompts}/1") for side in (one.this, one.partner))
        length = [f"{stats.value(this):.2f}", f"{stats.value(base):.2f}", change(base, this, scale=1)]
        rows.append([f"Tokens per step, {language}", *length])
        *speeds, difference = _speed(one, prompts)
        rows.append([f"Output tokens per second, {language}", *speeds, f"{difference} %"])
    return [
        *lines,
        f"Speculative decoding at MTP level {level}, as in the example under Serving with vLLM, one request at a time, "
        f"against {one.partner[0].model['id']}, the same build with the MTP layer's experts in BF16:",
        "",
        *table(["", THIS, "With BF16 experts", "Difference"], rows),
    ]


def tables(made: Measurements, level: int | None) -> list[str]:
    lines = [*quality_section(made.quality), *tools_section(made.tools), *confusion_section(made.confusion)]
    return [*lines, *mtp_section(made.mtp, level)] if made.mtp else lines
