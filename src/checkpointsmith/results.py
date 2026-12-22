"""Reads what an evaluation suite left in its output directory (ADR-0011, ADR-0012 § Results).

A suite (scripts/*_suite.py, scripts/mtp_bench.py) writes `record.json`, in the fixed schema `check_record`
states, and under `tool/` its tool's own files, unchanged. `read` checks the record and takes from the tool's
files only ids, hashes, scores, counts and times: no text, path, URL or served name. A file that lacks an
expected field, holds one of another type, or misses items refuses, so a changed tool format never gives a
wrong number. Each suite reads its own output this way before it writes the record.

The tools' files are parsed with Python's own `json` rather than `strictjson`: they hold logs with NaN and
infinite values beside the fields taken here, and each of these is checked by itself.
"""

import json
import math
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from checkpointsmith import recipe, strictjson
from checkpointsmith.errors import Failure, MalformedInput
from checkpointsmith.recipe import REVISION, SHA256
from checkpointsmith.stats import Item, Result
from checkpointsmith.strictjson import is_int

RECORD_FORMAT = 1
RECORD = "record.json"
TOOL = "tool"
RECORD_KEYS = {"format", "suite", "tool", "settings", "limit", "model", "server", "checkpointsmith"}
# A release (0.32.0) or a development build (0.1.dev26393+gf247de72b), and no host name or IPv4 address: the model
# card shows it.
VERSION = re.compile(
    r"[0-9]+(\.[0-9]+){1,2}((a|b|rc|\.post|\.dev)[0-9]+)*(\+(g[0-9a-f]{7,40}|cu[0-9]+)(\.(d[0-9]{8}|cu[0-9]+))*)?"
)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# `git describe --tags --always`: a release tag, the commits since one, or a bare commit
DESCRIBE = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+(-[0-9]+-g[0-9a-f]{7,40})?|[0-9a-f]{7,40}")

# The metric and the filter that score each reported lm-evaluation-harness task; a group's subtasks are
# named after it (`mmlu_anatomy`).
LM_EVAL_SCORES = {
    "arc_challenge": ("acc_norm", "none"),
    "belebele_deu_Latn": ("acc", "none"),
    "gpqa_diamond_cot_zeroshot": ("exact_match", "flexible-extract"),
    "gsm8k": ("exact_match", "strict-match"),
    "hellaswag": ("acc_norm", "none"),
    "ifeval": ("prompt_level_strict_acc", "none"),
    "mgsm_native_cot_de": ("exact_match", "flexible-extract"),
    "mmlu": ("acc", "none"),
    "mmlu_pro": ("exact_match", "custom-extract"),
    "winogrande": ("acc", "none"),
}
LM_EVAL_SAMPLES = re.compile(r"samples_([A-Za-z0-9_]+)_\d{4}-\d{2}-\d{2}T[\d.-]+\.jsonl")
LM_EVAL_SEEDS = ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed")

BFCL_CATEGORIES = {
    "irrelevance": "non_live",
    "live_irrelevance": "live",
    "live_multiple": "live",
    "live_parallel": "live",
    "live_parallel_multiple": "live",
    "live_relevance": "live",
    "live_simple": "live",
    "multi_turn_base": "multi_turn",
    "multi_turn_long_context": "multi_turn",
    "multi_turn_miss_func": "multi_turn",
    "multi_turn_miss_param": "multi_turn",
    "multiple": "non_live",
    "parallel": "non_live",
    "parallel_multiple": "non_live",
    "simple_java": "non_live",
    "simple_javascript": "non_live",
    "simple_python": "non_live",
}
BFCL_ID = re.compile(r"([a-z_]+)_[0-9]+(-[0-9]+-[0-9]+)?")
# What bfcl-eval writes as an item's result when its request failed; its checker then scores the item like any
# answer without a call, which is a pass in the irrelevance categories.
BFCL_ERROR = "Error during inference:"


def _malformed(where: str, problem: str) -> MalformedInput:
    return MalformedInput(f"{where}: {problem}")


def _get(document: Any, key: str | int, where: str) -> Any:
    """An entry of a JSON object by its name, or of a list by its index."""
    if isinstance(key, int):
        present = isinstance(document, list) and key < len(document)
    else:
        present = isinstance(document, dict) and key in document
    if not present:
        raise _malformed(where, f"no field {key!r}")
    return document[key]


def _table(document: Any, key: str, where: str) -> dict[str, Any]:
    value = _get(document, key, where)
    if not isinstance(value, dict):
        raise _malformed(where, f"{key!r} is not a table")
    return value


def _list(document: Any, key: str, where: str) -> list[Any]:
    value = _get(document, key, where)
    if not isinstance(value, list):
        raise _malformed(where, f"{key!r} is not a list")
    return value


def _count(document: Any, key: str | int, where: str) -> int:
    value = _get(document, key, where)
    if not is_int(value) or not 0 <= value <= sys.maxsize:
        raise _malformed(where, f"{key!r} is not a count")
    return value


def _number(document: Any, key: str | int, where: str) -> float:
    value = _get(document, key, where)
    # false for NaN too; JSON's integers have no bound, and `math.isfinite` raises on one beyond a float's range
    if not isinstance(value, bool | int | float) or not abs(value) <= sys.float_info.max:
        raise _malformed(where, f"{key!r} is not a finite number")
    return float(value)


def _matching(document: Any, key: str, pattern: re.Pattern[str], where: str) -> str:
    value = _get(document, key, where)
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise _malformed(where, f"{key!r} is not of the form expected")
    return value


def _json(data: bytes, where: str) -> Any:
    try:
        return json.loads(data)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _malformed(where, "not valid JSON") from None


def _file(path: Path) -> Any:
    if not path.is_file():
        raise _malformed(path.name, "missing")
    return _json(path.read_bytes(), path.name)


def _lines(path: Path) -> Iterator[tuple[str, Any]]:
    """Each line's place, for messages, and its JSON value."""
    if not path.is_file():
        raise _malformed(path.name, "missing")
    with open(path, "rb") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                yield f"{path.name}:{number}", _json(line, f"{path.name}:{number}")


def _plain(value: Any, where: str) -> None:
    """A setting: a number, a flag, null, one line that is no path and no URL, or a list or table of these."""
    if isinstance(value, Mapping):
        for key, entry in value.items():
            _plain(key, where)
            _plain(entry, f"{where}.{key}")
    elif isinstance(value, list):
        for entry in value:
            _plain(entry, where)
    elif isinstance(value, str):
        if not value.isprintable() or "://" in value or "\\" in value or value.startswith(("/", "~")):
            raise _malformed(RECORD, f"{where} is not one line without a path or URL")
    elif isinstance(value, float) and not math.isfinite(value):
        raise _malformed(RECORD, f"{where} is not a finite number")
    elif value is not None and not isinstance(value, bool | int | float):
        raise _malformed(RECORD, f"{where} has an unknown type")


def check_record(record: Any, known: Mapping[str, str | None]) -> None:
    """Refuses a record that differs from the schema, or whose model is not among `known`.

    `known` maps each public model id to the revision its recipe pins, or to None for a recipe's own name.
    A result of a recipe's checkpoint names either its Hub revision or, as `commit`, the commit of this
    repository whose locked recipe the served files match; `model` holds exactly one of the two.
    """
    suite = _matching(record, "suite", NAME, RECORD)
    if suite not in READERS:
        raise _malformed(RECORD, f"unknown suite {suite!r}")
    keys = RECORD_KEYS | ({"generation_errors"} if suite == "bfcl" else set())
    if set(record) != keys:
        raise _malformed(RECORD, f"unknown or missing field {min(set(record) ^ keys)!r}")
    if record["format"] != RECORD_FORMAT or not is_int(record["format"]):
        raise _malformed(RECORD, f"format is not {RECORD_FORMAT}")
    tool = record["tool"]
    if not isinstance(tool, dict) or not tool:
        raise _malformed(RECORD, "'tool' does not name a tool")
    for name, version in tool.items():
        if not NAME.fullmatch(name) or not isinstance(version, str):
            raise _malformed(RECORD, "'tool' does not map names to versions")
        if not VERSION.fullmatch(version) and not REVISION.fullmatch(version):
            raise _malformed(RECORD, f"the version of {name} is not of the form expected")
    if not isinstance(record["settings"], dict):
        raise _malformed(RECORD, "'settings' is not a table")
    _plain(record["settings"], "settings")
    if record["limit"] is not None and _count(record, "limit", RECORD) < 1:
        raise _malformed(RECORD, "'limit' is not a positive count")
    _matching(record, "server", VERSION, RECORD)
    _matching(record, "checkpointsmith", DESCRIBE, RECORD)
    _check_model(record["model"], known)
    if suite == "bfcl":
        _check_errors(record["generation_errors"])


def _check_model(model: Any, known: Mapping[str, str | None]) -> None:
    if not isinstance(model, dict) or set(model) not in ({"id", "revision"}, {"id", "commit"}):
        raise _malformed(RECORD, "'model' does not hold an id and either a revision or a commit")
    name = model["id"]
    if not isinstance(name, str) or name not in known:
        raise _malformed(RECORD, "the model is neither a recipe's source nor a recipe's name")
    pin = _matching(model, "commit" if "commit" in model else "revision", REVISION, RECORD)
    if known[name] is not None:
        if "commit" in model:
            raise _malformed(RECORD, "a recipe's source is named by its Hub revision, not by a commit")
        if pin != known[name]:
            raise _malformed(RECORD, "the model's revision is not the one the recipe pins")


def _check_errors(errors: Any) -> None:
    if not isinstance(errors, dict):
        raise _malformed(RECORD, "'generation_errors' is not a table")
    for category, ids in errors.items():
        if category not in BFCL_CATEGORIES or not isinstance(ids, list) or len(set(map(str, ids))) != len(ids):
            raise _malformed(RECORD, "'generation_errors' does not map categories to ids")
        for key in ids:
            _bfcl_id({"id": key}, category, RECORD)


def lm_eval_task(name: str, where: str) -> str:
    """The reported task a sample file belongs to: `mmlu_pro_law` counts for `mmlu_pro`, not for `mmlu`."""
    tasks = [task for task in LM_EVAL_SCORES if name == task or name.startswith(f"{task}_")]
    if not tasks:
        raise _malformed(where, "a task outside the suite")
    return max(tasks, key=len)


def known_models(recipes: Path) -> dict[str, str | None]:
    """The public ids a result may name: the sources of each recipe in `recipes` with their pinned revision, and each
    recipe's name with None."""
    known: dict[str, str | None] = {}
    for path in sorted(recipes.glob("*.toml")):
        loaded = recipe.load(path)
        known[loaded.name] = None
        for source in loaded.sources.values():
            if known.setdefault(source.repo, source.revision) != source.revision:
                raise Failure(f"the recipes pin two revisions of {source.repo}")
    return known


def _lm_eval_facts(directory: Path, tool: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Per task that has samples: its version, shots, seeds, sample hash and number of items."""
    facts: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.rglob("results_*.json")):
        document, where = _file(path), path.name
        for package, key in (("lm-eval", "lm_eval_version"), ("transformers", "transformers_version")):
            if _matching(document, key, VERSION, where) != tool.get(package):
                raise _malformed(where, f"{key!r} is not the version the record names")
        config = _get(document, "config", where)
        seeds = [_count(config, key, where) for key in LM_EVAL_SEEDS]
        for name, samples in _table(document, "n-samples", where).items():
            lm_eval_task(name, where)
            if name in facts:
                raise _malformed(where, f"a second run of {name}")
            facts[name] = {
                "version": str(_number(_get(document, "versions", where), name, where)),
                "n-shot": _count(_get(document, "n-shot", where), name, where),
                "seeds": seeds,
                "hash": _matching(_get(document, "task_hashes", where), name, SHA256, where),
                "items": _count(samples, "effective", where),
            }
    return facts


def _lm_eval(directory: Path, record: Mapping[str, Any]) -> Result:
    facts = _lm_eval_facts(directory, record["tool"])
    items: dict[str, dict[str, Item]] = {task: {} for task in LM_EVAL_SCORES}
    read = set()
    for path in sorted(directory.rglob("samples_*.jsonl")):
        match = LM_EVAL_SAMPLES.fullmatch(path.name)
        if not match or match[1] not in facts or match[1] in read:
            raise _malformed(path.name, "a sample file no results file accounts for")
        name = match[1]
        read.add(name)
        task = lm_eval_task(name, path.name)
        metric, scored = LM_EVAL_SCORES[task]
        found = 0
        for where, sample in _lines(path):
            if _get(sample, "filter", where) != scored:
                continue
            key = f"{name}/{_count(sample, 'doc_id', where)}"
            if key in items[task]:
                raise _malformed(where, "an item twice")
            hashes = [_matching(sample, field, SHA256, where) for field in ("doc_hash", "prompt_hash")]
            items[task][key] = Item({"score": _number(sample, metric, where)}, identity=" ".join(hashes))
            found += 1
        if found != facts[name]["items"]:
            raise _malformed(path.name, f"{found} items, not the {facts[name]['items']} the results file counts")
    missing = sorted({*facts} - read) + [task for task, found in items.items() if not found]
    if missing:
        raise _malformed(TOOL, f"no samples of {missing[0]}")
    return _result(record, items, settings={**record["settings"], "measured": facts})


def _bfcl_id(entry: Any, category: str, where: str) -> str:
    key = _matching(entry, "id", BFCL_ID, where)
    if BFCL_ID.fullmatch(key)[1] != category:  # type: ignore[index]
        raise _malformed(where, "an id of another category")
    return key


def _bfcl_file(directory: Path, kind: str, category: str) -> Path:
    """The one result or score file of `category`; the folder between is named after the model."""
    name = f"BFCL_v4_{category}_{kind}.json"
    found = sorted((directory / kind).glob(f"*/{BFCL_CATEGORIES[category]}/{name}"))
    if len(found) != 1:
        raise _malformed(name, f"{len(found)} files, not one")
    return found[0]


def bfcl_results(directory: Path, category: str) -> tuple[list[str], list[str]]:
    """The ids of a category's items, and those of them that are generation errors."""
    ids, errors = [], []
    for where, entry in _lines(_bfcl_file(directory, "result", category)):
        ids.append(_bfcl_id(entry, category, where))
        answer = _get(entry, "result", where)
        if isinstance(answer, str) and answer.startswith(BFCL_ERROR):
            errors.append(ids[-1])
    if len(set(ids)) != len(ids):
        raise _malformed(category, "an item twice in the result file")
    return ids, errors


def _bfcl(directory: Path, record: Mapping[str, Any]) -> Result:
    items: dict[str, dict[str, Item]] = {}
    errors: dict[str, frozenset[str]] = {}
    for category in BFCL_CATEGORIES:
        ids, failed_requests = bfcl_results(directory, category)
        if sorted(failed_requests) != sorted(record["generation_errors"].get(category, [])):
            raise _malformed(category, "the record names other generation errors than the result file holds")
        path = _bfcl_file(directory, "score", category)
        header, failures = None, set()
        for where, entry in _lines(path):
            if header is None:
                header = entry
                continue
            if _get(entry, "test_category", where) != category:
                raise _malformed(where, "an item of another category")
            failures.add(_bfcl_id(entry, category, where))
        total, correct = _count(header, "total_count", path.name), _count(header, "correct_count", path.name)
        if total != len(ids) or correct != total - len(failures) or not failures <= set(ids):
            raise _malformed(path.name, "its counts do not match the result file")
        # the checker passes a failed request in the irrelevance categories, so it is no failure in the score file
        failures.update(failed_requests)
        items[category] = {key: Item({"pass": float(key not in failures)}) for key in ids}
        errors[category] = frozenset(failed_requests)
    return _result(record, items, errors=errors)


def _lcb(directory: Path, record: Mapping[str, Any]) -> Result:
    items: dict[str, dict[str, Item]] = {}
    for where, row in _lines(directory / "rows.jsonl"):
        task, source, language = (_matching(row, key, NAME, where) for key in ("task", "source", "language"))
        flags = {key: _get(row, key, where) for key in ("skipped", "line", "word")}
        if not all(isinstance(flag, bool) for flag in flags.values()) or sum(flags.values()) > 1:
            raise _malformed(where, "the row is not one of passed, skipped, failed at line level or at word level")
        group = items.setdefault(f"{task}/{language}", {})
        key = f"{source}/{_count(row, 'row', where)}"
        if key in group:
            raise _malformed(where, "a row twice")
        group[key] = Item({name: float(flag) for name, flag in flags.items()})
    if not items:
        raise _malformed("rows.jsonl", "no rows")
    return _result(record, items)


def _mtp_run(path: Path, level: int) -> tuple[dict[str, Item], dict[str, Any]]:
    """One bench run and the counts its proxy recorded: the items by prompt id, and the run's own values."""
    bench, where = _file(path), path.name
    prompts = list(_lines(path.with_name(path.name.replace(".bench.json", ".prompts.jsonl"))))
    lengths, latencies = _list(bench, "output_lens", where), _list(bench, "latencies", where)
    completed, failed = _count(bench, "completed", where), _count(bench, "failed", where)
    if failed or not completed or not completed == len(prompts) == len(lengths) == len(latencies):
        raise _malformed(where, f"{completed} requests completed and {failed} failed of {len(prompts)} prompts")
    items: dict[str, Item] = {}
    for index, (place, prompt) in enumerate(prompts):
        counts = {key: _count(prompt, key, place) for key in ("steps", "drafted", "accepted")}
        if _count(prompt, "level", place) != level or counts["drafted"] > level * counts["steps"]:
            raise _malformed(place, f"the server did not draft at MTP level {level}")
        key = _matching(prompt, "id", NAME, place)
        if key in items:
            raise _malformed(place, "a prompt twice")
        values = {
            **counts,
            "tokens": _count(lengths, index, where),
            "seconds": _number(latencies, index, where),
        }
        if not values["tokens"] or values["seconds"] <= 0:
            raise _malformed(where, f"prompt {key} has no output or no latency")
        items[key] = Item(values, output=_matching(prompt, "output_sha256", SHA256, place))
    for field, counter in (("steps", "num_drafts"), ("drafted", "draft_tokens"), ("accepted", "accepted_tokens")):
        summed = sum(item.values[field] for item in items.values())
        counted = _count(bench, f"spec_decode_{counter}", where)
        if summed != counted:
            raise _malformed(
                where, f"the server counted {counted} {field}, its answers {summed:.0f}; did it serve anything else?"
            )
    positions = _list(bench, "spec_decode_per_position_acceptance_rates", where)
    if len(positions) != level:
        raise _malformed(where, f"not {level} rates per draft position")
    points = {
        "duration": _number(bench, "duration", where),
        "output_throughput": _number(bench, "output_throughput", where),
        "per_position": [_number(positions, index, where) for index in range(level)],
    }
    return items, points


def _mtp(directory: Path, record: Mapping[str, Any]) -> Result:
    settings = record["settings"]
    level, names = _count(settings, "level", RECORD), _table(settings, "prompts", RECORD)
    listed = _list(settings, "concurrency", RECORD)
    concurrencies = [_count(listed, index, RECORD) for index in range(len(listed))]
    # both become part of a file's name, which must stay under `directory`
    if not all(map(NAME.fullmatch, names)) or 0 in concurrencies:
        raise _malformed(RECORD, "'prompts' or 'concurrency' is not of the form expected")
    items, points = {}, {}
    for name in names:
        for concurrency in concurrencies:
            group = f"{name}/{concurrency}"
            path = directory / f"{name}-{concurrency}.bench.json"
            items[group], points[group] = _mtp_run(path, level)
    return _result(record, items, points=points)


READERS: dict[str, Callable[[Path, Mapping[str, Any]], Result]] = {
    "bfcl": _bfcl,
    "lcb": _lcb,
    "lm_eval": _lm_eval,
    "mtp": _mtp,
}


def _result(
    record: Mapping[str, Any],
    items: dict[str, dict[str, Item]],
    settings: Mapping[str, Any] | None = None,
    errors: dict[str, frozenset[str]] | None = None,
    points: dict[str, dict[str, Any]] | None = None,
) -> Result:
    return Result(
        suite=record["suite"],
        tool=record["tool"],
        server=record["server"],
        settings=record["settings"] if settings is None else settings,
        limit=record["limit"],
        model=record["model"],
        checkpointsmith=record["checkpointsmith"],
        items=items,
        errors=errors or {},
        points=points or {},
    )


def read_tool(directory: Path, record: Mapping[str, Any]) -> Result:
    """The result in the tool's files, `record` being checked already."""
    return READERS[record["suite"]](directory, record)


def read(out: Path, known: Mapping[str, str | None]) -> Result:
    """The result a suite left in `out`; see `check_record` for `known`."""
    path = out / RECORD
    if not path.is_file():
        raise _malformed(RECORD, "missing; the suite did not finish")
    record = strictjson.loads(path.read_bytes(), RECORD)
    check_record(record, known)
    return read_tool(out / TOOL, record)
