"""R-30, R-42, R-26 to R-29: the record's schema, the readers of the tools' files, and the fixtures they read.

The fixtures under tests/fixtures/results/ are written by hand in each tool's format, reduced to the fields the
readers take: ids, hashes, scores, counts and times.
"""

import json
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import suite

from checkpointsmith import results, stats
from checkpointsmith.errors import MalformedInput

FIXTURES = Path(__file__).parent / "fixtures" / "results"
SUITES = sorted(path.name for path in FIXTURES.iterdir())
KNOWN = suite.known_models()
PUBLISHED = "Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4"
SAMBIT = "sambit9238/Qwen4-35B-A3B-NVFP4"
STAMP = "2026-12-22T01-02-03.456789"


def record(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name / "record.json").read_text())


@pytest.fixture
def copy(tmp_path: Path) -> Callable[[str], Path]:
    def make(name: str) -> Path:
        shutil.copytree(FIXTURES / name, tmp_path / name)
        return tmp_path / name

    return make


def edit(path: Path, change: Callable[[list[Any]], Any]) -> None:
    """Changes a JSON Lines file, or a JSON file taken as one line."""
    lines = path.suffix == ".jsonl" or path.name.startswith("BFCL")
    documents = (
        [json.loads(line) for line in path.read_text().splitlines()] if lines else [json.loads(path.read_text())]
    )
    change(documents)
    path.write_text("".join(json.dumps(document) + "\n" for document in documents))


def test_has_a_fixture_for_every_suite() -> None:
    assert SUITES == sorted(results.READERS)


@pytest.mark.parametrize("name", SUITES)
def test_reads_every_suites_result(name: str) -> None:
    read = results.read(FIXTURES / name, KNOWN)
    assert read.suite == name and all(read.items.values())


def strings(value: Any, key: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for name, entry in value.items():
            yield from strings(entry, name)
    elif isinstance(value, list):
        for entry in value:
            yield from strings(entry, key)
    elif isinstance(value, str):
        yield key, value


def test_the_fixtures_hold_ids_and_scores_and_no_text() -> None:
    """Every string in a tool's fixture stands under a known key and has the form of an id, a hash or a version."""
    allowed = {
        "doc_hash": results.SHA256,
        "filter": re.compile("none|strict-match|flexible-extract|custom-extract"),
        "id": re.compile(rf"\d+|{results.BFCL_ID.pattern}"),
        "language": re.compile("[a-z]{2}"),
        "lm_eval_version": results.VERSION,
        "output_sha256": results.SHA256,
        "prompt_hash": results.SHA256,
        "result": re.compile(re.escape(results.BFCL_ERROR)),
        "source": re.compile("aya|dolly|native|okapi|sharegpt"),
        "task": re.compile("monolingual|crosslingual"),
        "test_category": re.compile("|".join(results.BFCL_CATEGORIES)),
        "transformers_version": results.VERSION,
    }
    files = [path for path in FIXTURES.rglob("*") if path.is_file() and path.name not in ("record.json", "scores.tsv")]
    assert len(files) > 50
    for path in files:
        text = path.read_text()
        documents = (
            [json.loads(text)] if path.name.endswith(("bench.json",)) or path.name.startswith("results_") else None
        )
        for document in documents or [json.loads(line) for line in text.splitlines()]:
            for key, value in strings(document):
                pattern = allowed.get(key, results.SHA256)  # a task hash stands under its task's name
                assert pattern.fullmatch(value), f"{path.name}: {key}"
    scores = (FIXTURES / "lcb" / "tool" / "scores.tsv").read_text().splitlines()[1:]
    assert all(re.fullmatch(rf"[a-z]+\t{SAMBIT}\t[a-z]+\t[a-z]+(\t(\d+\.\d\d%|N/A)){{2}}", line) for line in scores)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda r: r.update(endpoint="http://127.0.0.1:1"), "unknown or missing field 'endpoint'"),
        (lambda r: r.pop("limit"), "unknown or missing field 'limit'"),
        (lambda r: r.update(generation_errors={}), "unknown or missing field 'generation_errors'"),
        (lambda r: r.update(format=2), "format"),
        (lambda r: r.update(suite="other"), "unknown suite"),
        (lambda r: r.update(limit=0), "limit"),
        (lambda r: r.update(limit=True), "limit"),
        (lambda r: r.update(server="latest"), "'server'"),
        (lambda r: r.update(checkpointsmith="v1.0.0 (dirty)"), "'checkpointsmith'"),
        (lambda r: r.update(tool={}), "'tool'"),
        (lambda r: r.update(tool={"x": "new"}), "version of x"),
        (lambda r: r["settings"].update(base="http://127.0.0.1:1"), "settings.base"),
        (lambda r: r["settings"].update(cache="/srv/cache"), "settings.cache"),
        (lambda r: r["settings"].update(text="two\nlines"), "settings.text"),
        (lambda r: r["settings"].update({"~/x": 1}), "settings"),
        (lambda r: r["settings"].update(x=float("inf")), "settings.x is not a finite number"),
        (lambda r: r["settings"].update(x=b"bytes"), "settings.x has an unknown type"),
        (lambda r: r.update(settings=[]), "'settings' is not a table"),
        (lambda r: r.update(tool={"x": 1}), "does not map names to versions"),
        (lambda r: r.update(limit=10**400), "'limit' is not a count"),
    ],
)
def test_refuses_a_record_outside_the_schema(change: Callable[[dict[str, Any]], Any], problem: str) -> None:
    changed = record("lcb")
    results.check_record(changed, KNOWN)
    change(changed)
    with pytest.raises(MalformedInput, match=problem):
        results.check_record(changed, KNOWN)


@pytest.mark.parametrize(
    ("model", "problem"),
    [
        ({"id": SAMBIT}, "either a revision or a commit"),
        ({"id": SAMBIT, "revision": KNOWN[SAMBIT], "commit": "0" * 40}, "either a revision or a commit"),
        ({"id": SAMBIT, "revision": "main"}, "'revision'"),
        ({"id": SAMBIT, "revision": "0" * 40}, "not the one the recipe pins"),
        ({"id": SAMBIT, "commit": "0" * 40}, "not by a commit"),
        ({"id": "example/other", "revision": "0" * 40}, "neither a recipe's source nor a recipe's name"),
    ],
)
def test_refuses_a_model_without_one_clear_origin(model: dict[str, str], problem: str) -> None:
    with pytest.raises(MalformedInput, match=problem):
        results.check_record(record("lcb") | {"model": model}, KNOWN)


@pytest.mark.parametrize("kind", ["revision", "commit"])
def test_a_recipes_name_goes_with_a_hub_revision_or_a_commit_and_says_which(kind: str) -> None:
    results.check_record(record("lcb") | {"model": {"id": PUBLISHED, kind: "0" * 40}}, KNOWN)


@pytest.mark.parametrize("errors", [[], {"other": []}, {"parallel": ["parallel_1"] * 2}, {"parallel": ["multiple_1"]}])
def test_refuses_generation_errors_that_are_no_ids_of_their_category(errors: Any) -> None:
    results.check_record(record("bfcl"), KNOWN)
    with pytest.raises(MalformedInput, match="generation_errors|an id of another category"):
        results.check_record(record("bfcl") | {"generation_errors": errors}, KNOWN)


def test_refuses_a_record_that_is_no_table(copy: Callable[[str], Path]) -> None:
    out = copy("lcb")
    (out / "record.json").write_text("[]")
    with pytest.raises(MalformedInput, match=r"record\.json: no field 'suite'"):
        results.read(out, KNOWN)


def test_refuses_an_output_directory_without_a_record(copy: Callable[[str], Path]) -> None:
    out = copy("lcb")
    (out / "record.json").unlink()
    with pytest.raises(MalformedInput, match="did not finish"):
        results.read(out, KNOWN)


def test_scores_each_task_by_its_metric_and_filter() -> None:
    read = results.read(FIXTURES / "lm_eval", KNOWN)
    accuracy = {task: stats.value(read.ratio(task, "score")) for task in read.items}
    assert accuracy == {
        "arc_challenge": 2 / 3,
        "belebele_deu_Latn": 2 / 3,
        "gpqa_diamond_cot_zeroshot": 1 / 2,
        "gsm8k": 2 / 3,  # the other filter's scores are the opposite
        "hellaswag": 3 / 4,
        "ifeval": 1 / 2,
        "mgsm_native_cot_de": 1 / 2,
        "mmlu": 3 / 5,  # both subjects, and none of mmlu_pro's
        "mmlu_pro": 3 / 4,
        "winogrande": 1 / 2,
    }


def lm_eval_edit(out: Path, group: str, name: str, change: Callable[[list[Any]], Any]) -> None:
    edit(next((out / "tool" / group).rglob(name)), change)


@pytest.mark.parametrize(
    ("group", "file", "change", "problem"),
    [
        ("chat", f"samples_gsm8k_{STAMP}.jsonl", lambda d: d.pop(), "2 items, not the 3"),
        ("chat", f"samples_gsm8k_{STAMP}.jsonl", lambda d: d[-1].update(doc_id=0), "an item twice"),
        ("chat", f"samples_gsm8k_{STAMP}.jsonl", lambda d: d[-1].pop("prompt_hash"), "no field 'prompt_hash'"),
        ("chat", f"samples_gsm8k_{STAMP}.jsonl", lambda d: d[-1].update(exact_match="yes"), "not a finite number"),
        ("chat", f"samples_gsm8k_{STAMP}.jsonl", lambda d: d[-1].update(exact_match=float("nan")), "finite number"),
        ("chat", f"samples_gsm8k_{STAMP}.jsonl", lambda d: d[-1].update(exact_match=10**400), "not a finite number"),
        ("chat", f"samples_gsm8k_{STAMP}.jsonl", lambda d: d.append([1, 2]), "jsonl:7: no field 'filter'"),
        ("chat", f"results_{STAMP}.json", lambda d: d[0].update(lm_eval_version="0.4.14"), "not the version"),
        ("chat", f"results_{STAMP}.json", lambda d: d[0].update({"n-samples": []}), "'n-samples' is not a table"),
        ("chat", f"results_{STAMP}.json", lambda d: d[0].update(versions=[3]), "no field 'gsm8k'"),
        ("chat", f"results_{STAMP}.json", lambda d: d[0]["n-samples"].pop("gsm8k"), "no results file accounts for"),
        ("chat", f"results_{STAMP}.json", lambda d: d[0]["n-samples"].update(other={}), "a task outside the suite"),
    ],
)
def test_refuses_lm_eval_files_that_changed_or_miss_items(
    copy: Callable[[str], Path], group: str, file: str, change: Callable[[list[Any]], Any], problem: str
) -> None:
    out = copy("lm_eval")
    lm_eval_edit(out, group, file, change)
    with pytest.raises(MalformedInput, match=problem):
        results.read(out, KNOWN)


def test_refuses_lm_eval_results_without_a_task(copy: Callable[[str], Path]) -> None:
    out = copy("lm_eval")
    shutil.rmtree(out / "tool" / "gpqa")
    with pytest.raises(MalformedInput, match="no samples of gpqa_diamond_cot_zeroshot"):
        results.read(out, KNOWN)


def test_refuses_lm_eval_results_of_a_second_run(copy: Callable[[str], Path]) -> None:
    out = copy("lm_eval")
    folder = out / "tool" / "chat" / "served"
    shutil.copy(folder / f"results_{STAMP}.json", folder / "results_2026-12-23T01-02-03.456789.json")
    with pytest.raises(MalformedInput, match="a second run of gsm8k"):
        results.read(out, KNOWN)


def test_lm_eval_results_with_another_prompt_or_task_version_do_not_pair(copy: Callable[[str], Path]) -> None:
    one, out = results.read(FIXTURES / "lm_eval", KNOWN), copy("lm_eval")
    samples = f"samples_gsm8k_{STAMP}.jsonl"
    lm_eval_edit(out, "chat", samples, lambda d: d[-1].update(prompt_hash="f" * 64))
    with pytest.raises(stats.Failure, match="gsm8k: item 'gsm8k/2' is another question or prompt"):
        stats.pair(one, results.read(out, KNOWN))
    lm_eval_edit(out, "chat", f"results_{STAMP}.json", lambda d: d[0]["versions"].update(gsm8k=4))
    with pytest.raises(stats.Failure, match="settings.measured.gsm8k.version"):
        stats.pair(one, results.read(out, KNOWN))


def test_refuses_a_missing_and_a_second_bfcl_file(copy: Callable[[str], Path]) -> None:
    out = copy("bfcl")
    shutil.copytree(out / "tool" / "result" / "model", out / "tool" / "result" / "another")
    with pytest.raises(MalformedInput, match="2 files, not one"):
        results.read(out, KNOWN)
    shutil.rmtree(out / "tool" / "result")
    with pytest.raises(MalformedInput, match="0 files, not one"):
        results.read(out, KNOWN)


def test_a_bfcl_item_passes_unless_it_failed_or_was_not_generated() -> None:
    read = results.read(FIXTURES / "bfcl", KNOWN)
    assert [item.values["pass"] for item in read.items["multi_turn_base"].values()] == [1.0, 0.0, 1.0]
    # irrelevance_7 is an error string, which the score file counts as a pass
    assert read.items["irrelevance"]["irrelevance_7"].values["pass"] == 0.0
    assert read.errors["irrelevance"] == {"irrelevance_7"}
    paired, _ = stats.pair(read, read)
    assert len(paired.items["irrelevance"]) == 119 and "irrelevance_7" not in paired.items["irrelevance"]


def bfcl_file(out: Path, kind: str, group: str, category: str) -> Path:
    return out / "tool" / kind / "model" / group / f"BFCL_v4_{category}_{kind}.json"


@pytest.mark.parametrize(
    ("kind", "change", "problem"),
    [
        ("result", lambda d: d[0].update(result="Error during inference: made up"), "names other generation errors"),
        ("result", lambda d: d.pop(), "counts do not match"),
        ("result", lambda d: d.append(d[0]), "an item twice"),
        ("result", lambda d: d[0].update(id="parallel_multiple_0"), "an id of another category"),
        ("score", lambda d: d.pop(), "counts do not match"),
        ("score", lambda d: d[1].update(test_category="parallel_multiple"), "an item of another category"),
        ("score", lambda d: d[1].update(id="multiple_9"), "counts do not match"),
    ],
)
def test_refuses_bfcl_files_that_do_not_fit_together(
    copy: Callable[[str], Path], kind: str, change: Callable[[list[Any]], Any], problem: str
) -> None:
    out = copy("bfcl")
    edit(bfcl_file(out, kind, "non_live", "multiple"), change)
    with pytest.raises(MalformedInput, match=problem):
        results.read(out, KNOWN)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda d: d.append(d[0]), "a row twice"),
        (lambda d: d[0].update(skipped=True, line=True), "not one of"),
        (lambda d: d[0].update(word=0), "not one of"),
        (lambda d: d.clear(), "no rows"),
        (lambda d: d.insert(0, [1, 2]), "rows.jsonl:1: no field 'task'"),
    ],
)
def test_refuses_malformed_confusion_rows(
    copy: Callable[[str], Path], change: Callable[[list[Any]], Any], problem: str
) -> None:
    out = copy("lcb")
    edit(out / "tool" / "rows.jsonl", change)
    with pytest.raises(MalformedInput, match=problem):
        results.read(out, KNOWN)


def test_refuses_a_missing_and_a_damaged_bench_file(copy: Callable[[str], Path]) -> None:
    out = copy("mtp")
    (out / "tool" / "mt-bench-1.bench.json").write_text("{")
    with pytest.raises(MalformedInput, match=r"mt-bench-1\.bench\.json: not valid JSON"):
        results.read(out, KNOWN)
    (out / "tool" / "mt-bench-1.bench.json").unlink()
    with pytest.raises(MalformedInput, match=r"mt-bench-1\.bench\.json: missing"):
        results.read(out, KNOWN)


def test_reads_per_prompt_acceptance_and_speed() -> None:
    read = results.read(FIXTURES / "mtp", KNOWN)
    assert stats.value(read.ratio("mt-bench/1", "accepted", "drafted")) == 215 / 360
    assert 1 + stats.value(read.ratio("mt-bench/1", "accepted", "steps")) == 1 + 215 / 120
    assert stats.value(read.ratio("mt-bench/1", "tokens", "seconds")) == pytest.approx(335 / 5.3)
    assert read.points["mt-bench/1"]["per_position"] == [100 / 120, 70 / 120, 45 / 120]


@pytest.mark.parametrize(
    ("file", "change", "problem"),
    [
        ("prompts.jsonl", lambda d: d[0].update(accepted=71), "the server counted 215 accepted, its answers 216"),
        (
            "prompts.jsonl",
            lambda d: d[0].update(steps=39, drafted=117),
            "the server counted 120 steps, its answers 119",
        ),
        ("prompts.jsonl", lambda d: d[0].update(level=2), "did not draft at MTP level 3"),
        ("prompts.jsonl", lambda d: d[0].update(drafted=121), "did not draft at MTP level 3"),
        ("prompts.jsonl", lambda d: d.pop(), "3 requests completed and 0 failed of 2 prompts"),
        ("prompts.jsonl", lambda d: d[0].update(id="82"), "a prompt twice"),
        ("bench.json", lambda d: d[0].update(completed=2, failed=1), "2 requests completed and 1 failed"),
        ("bench.json", lambda d: d[0]["output_lens"].__setitem__(0, 0), "no output"),
        ("bench.json", lambda d: d[0]["spec_decode_per_position_acceptance_rates"].pop(), "not 3 rates"),
        ("bench.json", lambda d: d[0].pop("spec_decode_num_drafts"), "no field 'spec_decode_num_drafts'"),
        ("bench.json", lambda d: d[0].update(output_lens=3), "'output_lens' is not a list"),
        ("bench.json", lambda d: d[0].update(latencies=None), "'latencies' is not a list"),
    ],
)
def test_refuses_bench_files_that_do_not_fit_together(
    copy: Callable[[str], Path], file: str, change: Callable[[list[Any]], Any], problem: str
) -> None:
    out = copy("mtp")
    edit(out / "tool" / f"mt-bench-1.{file}", change)
    with pytest.raises(MalformedInput, match=problem):
        results.read(out, KNOWN)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"prompts": {"../../other/tool/mt-bench": "0" * 64}}, "'prompts' or 'concurrency' is not of the form"),
        ({"concurrency": [0]}, "'prompts' or 'concurrency' is not of the form"),
        ({"concurrency": ["../1"]}, "0 is not a count"),
        ({"concurrency": 1}, "'concurrency' is not a list"),
        ({"prompts": ["mt-bench"]}, "'prompts' is not a table"),
    ],
)
def test_builds_no_path_from_a_record_that_leaves_its_directory(
    copy: Callable[[str], Path], tmp_path: Path, change: dict[str, Any], problem: str
) -> None:
    out = copy("mtp")
    shutil.copytree(out, tmp_path / "other")  # what the first change would read
    edit(out / "record.json", lambda d: d[0]["settings"].update(change))
    with pytest.raises(MalformedInput, match=problem):
        results.read(out, KNOWN)
