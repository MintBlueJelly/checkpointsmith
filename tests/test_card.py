"""R-32, R-33, R-35, R-36: the model card's sections, sources and changes, its numbers against values worked out by
hand from the fixtures, the version it names, when it is a draft, and what it never shows."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from support import (
    COMPARISON_NAME,
    NVIDIA,
    PUBLISHED_NAME,
    SAMBIT,
    SERVER,
    edit_lines,
    git,
    make_released,
    put_pass,
    put_result,
    put_results,
)

from checkpointsmith import card, cli, measurements, recipe, serving

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = "qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml"
COMPARISON = "qwen4-35b-a3b-nvfp4-langfix.toml"
REVISION = "a" * 40
THIS = {"id": PUBLISHED_NAME, "revision": REVISION}
PARENTS = [{"id": repo, "revision": revision} for repo, revision in (SAMBIT, NVIDIA)]


def built_at(released: Path, name: str) -> dict[str, str]:
    """The model `name` as a result names a build of the checkout's own commit."""
    return {"id": name, "commit": git(released, "rev-parse", "HEAD").strip()}


@pytest.fixture
def partner(released: Path) -> dict[str, str]:
    return built_at(released, COMPARISON_NAME)


@pytest.fixture
def measured(tmp_path: Path, partner: dict[str, str]) -> Path:
    """Results for the published variant's card, every checkpoint scoring alike."""
    return put_results(tmp_path / "results", THIS, PARENTS, partner)


def make(released: Path, results: Path, name: str = PUBLISHED) -> str:
    return card.make(released / "recipes" / name, [results])[0]


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The published variant's card, every checkpoint scoring alike; rendering it takes seconds."""
    at = tmp_path_factory.mktemp("plain")
    released = make_released(at / "released")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(card, "ROOT", released)
        return make(released, put_results(at / "results", THIS, PARENTS, built_at(released, COMPARISON_NAME)))


def section(text: str, title: str, level: str = "##") -> str:
    return re.split(r"\n##+ ", text.split(f"\n{level} {title}\n", 1)[1])[0]


def row(text: str, *first: str) -> list[str]:
    """The cells after `first` in the one table row that starts with them."""
    start = "| " + " | ".join(first) + " | "
    (line,) = [line for line in text.splitlines() if line.startswith(start)]
    return line.removeprefix(start).removesuffix(" |").split(" | ")


def test_has_every_section_in_reading_order(plain: str) -> None:
    assert plain.splitlines()[0] == "---"
    titles = [f"\n# {PUBLISHED_NAME}\n", *(f"\n## {title}\n" for title in card.SECTIONS)]
    positions = [plain.index(title) for title in titles]
    assert positions == sorted(positions)
    assert re.findall(r"(?m)^## (.*)$", plain) == list(card.SECTIONS)
    assert re.findall(r"(?m)^### ([A-Z].*)$", plain) == [
        "Answer quality",
        "Tool calls",
        "Language confusion",
        "Speculative decoding",
    ]


def test_front_matter_lists_the_published_variant_as_a_quantized_version_of_qwens_model(plain: str) -> None:
    front = plain.split("---\n")[1]
    assert front.count("base_model:") == front.count("base_model_relation:") == 1
    loaded = yaml.safe_load(front)
    assert loaded["base_model"] == "Qwen/Qwen4-35B-A3B" and loaded["base_model_relation"] == "quantized"


def test_front_matter_lists_the_sources_as_merge_parents_when_the_summary_names_no_base_model() -> None:
    loaded = recipe.load(ROOT / "recipes" / PUBLISHED)
    for metadata in ("", "pipeline_tag: text-generation"):
        front = yaml.safe_load("\n".join(card.front_matter(loaded, metadata)).split("---\n")[1])
        assert front["base_model"] == [source.repo for source in loaded.sources.values()]
        assert front["base_model_relation"] == "merge" and front["license"] == "apache-2.0"


def test_the_front_matter_holds_the_metadata_written_for_the_recipe(plain: str) -> None:
    front = yaml.safe_load(plain.split("---\n")[1])
    assert front["pipeline_tag"] == "image-text-to-text" and front["license"] == "apache-2.0"
    assert {"nvfp4", "vllm", "speculative-decoding"} <= set(front["tags"])
    # the languages the card reports, and the rest of what the LoRA covers
    assert set(front["language"]) == {*measurements.LANGUAGES, "multilingual"}


@pytest.mark.parametrize("text", ["---\nlicense: mit\n---\nWords", "---\ntags:\n- a\nWords"])
def test_refuses_other_or_unfinished_metadata(text: str) -> None:
    with pytest.raises(card.MalformedInput, match="its metadata may hold"):
        card.written(text)


@pytest.mark.parametrize("line", ["base_model: example/base", "base_model_relation: quantized"])
def test_refuses_a_base_model_without_its_relation_and_the_reverse(line: str) -> None:
    with pytest.raises(card.MalformedInput, match="together or neither"):
        card.written(f"---\n{line}\n---\nWords")


def test_the_example_request_is_valid_json(plain: str) -> None:
    body = section(plain, "Serving with vLLM").split(" -d '", 1)[1].split("'\n```", 1)[0]
    assert set(json.loads(body)) == {"model", "messages", "chat_template_kwargs", "max_tokens"}


def test_the_summary_is_the_text_written_for_the_recipe(plain: str) -> None:
    text = plain.split(f"\n# {PUBLISHED_NAME}\n")[1].split("\n## ")[0]
    metadata, words = card.written(card.summary_beside(ROOT / "recipes" / PUBLISHED).read_text())
    assert "pipeline_tag" in metadata and not words.startswith("---")
    assert text.startswith(f"\n{words}\n")
    assert "It is not an official release of any of its sources." in text


def test_the_summarys_figures_are_those_of_the_serving_example_and_the_recipe() -> None:
    path = ROOT / "recipes" / PUBLISHED
    words = card.summary_beside(path).read_text()
    (window,) = [arg.partition("=")[2] for arg in serving.load(serving.beside(path)).args if "--max-model-len" in arg]
    assert f"a context of {int(window):,} tokens on a single 32 GB GPU" in words
    (step,) = [step for step in recipe.load(path).steps if step.op == "quantize_nvfp4"]
    sizes = re.findall(r"[0-9.]+ GB", card.expert_sizes(step))
    assert "{} instead of {}.".format(*sizes) in words


def test_a_glance_shows_fixed_rows_that_agree_with_the_tables(released: Path, measured: Path) -> None:
    for number, value in (("1", 0.0), ("2", 1.0)):
        (samples,) = (measured / number / "lm_eval").rglob("samples_gsm8k_*.jsonl")
        edit_lines(samples, flip(value))
    text = make(released, measured)
    top = text.split("\n## ")[0]
    assert row(top, "GSM8K") == row(section(text, "Answer quality", "###"), "GSM8K", "exact match", "5", "3")
    tools = row(section(text, "Tool calls", "###"), "`multi_turn_base`", "3", "0")
    assert row(top, "Tool calls, multi-turn") == tools
    confusion = section(text, "Language confusion", "###")
    assert row(top, "German answers wholly in German") == row(confusion, "German", "Monolingual", "Line", "3")
    first = [line.split(" | ")[0][2:] for line in top.splitlines() if line.startswith("| ") and "---" not in line]
    assert [name for name in first if name.strip()] == [
        "MMLU-Pro",
        "GPQA Diamond",
        "GSM8K",
        "IFEval",
        "MGSM, German",
        "Tool calls, multi-turn",
        "German answers wholly in German",
        "Japanese answers wholly in Japanese",
        "Tokens per step, English",
        "Output tokens per second, English",
        "Tokens per step, German",
        "Output tokens per second, German",
    ]
    assert "Speculative decoding at MTP level 3, as in the example under Serving with vLLM" in top


def test_only_the_serving_examples_level_is_unfolded(released: Path, tmp_path: Path, partner: dict[str, str]) -> None:
    text = make(released, put_results(tmp_path / "results", THIS, PARENTS, partner, levels=(1, 4, 3)))
    shown, rest = section(text, "Speculative decoding", "###").split("<details>")
    levels = re.compile(r"(?m)^\| ([1-4](?:, sampled)?) \|")
    assert set(levels.findall(shown)) == {"3", "3, sampled"} and set(levels.findall(rest)) == {"1", "4"}
    assert "<summary>The same tables for MTP level 1, 4</summary>\n\n" in rest and "\n\n</details>" in rest


def test_without_the_serving_examples_level_every_level_is_shown(
    released: Path, tmp_path: Path, partner: dict[str, str]
) -> None:
    text = make(released, put_results(tmp_path / "results", THIS, PARENTS, partner, levels=(1, 2)))
    assert "<details>" not in section(text, "Speculative decoding", "###")
    assert "Tokens per step" not in text.split("\n## ")[0]


def test_every_hash_table_is_folded(plain: str) -> None:
    unfolded = re.sub(r"(?s)<details>.*?</details>", "", plain)
    assert not re.search(r"\| `[0-9a-f]{64}` \|", unfolded) and plain.count("<details>") == plain.count("</details>")


def test_every_source_file_and_hash_appears_in_the_provenance(plain: str) -> None:
    provenance = plain.split("\n## Provenance\n")[1].split("\n## ")[0]
    for source in recipe.load(ROOT / "recipes" / PUBLISHED).sources.values():
        assert source.repo in provenance and source.revision in provenance
        for file, digest in source.files.items():
            assert f"| `{file}` | `{digest}` |" in provenance


def test_every_step_appears_as_one_change(plain: str) -> None:
    changes = [line for line in section(plain, "Changes").splitlines() if line]
    loaded = recipe.load(ROOT / "recipes" / PUBLISHED)
    assert len(changes) == len(loaded.steps)
    for line, step in zip(changes, loaded.steps, strict=True):
        assert line.startswith(f"{step.number}. ")
        named = {"graft": "pattern", "merge_lora": "tensor", "quantize_nvfp4": "layer"}[step.op]
        assert str(step.params[named]) in line
        assert f"{step.params.get('count', step.params.get('rank')):,}" in line
        for role in {"into", "donor"} if step.op == "graft" else {"adapter"} & step.params.keys():
            assert card.hub(loaded.sources[step.params[role]].repo) in line


def test_states_the_mtp_layers_origin_in_qwens_repository(plain: str) -> None:
    step = next(s for s in recipe.load(ROOT / "recipes" / PUBLISHED).steps if "origin" in s.params)
    origin = "[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)"
    assert f"originate in {origin} at revision `{step.params['origin']['revision']}`" in plain
    assert "Qwen/Qwen4-35B-A3B" in section(plain, "License and NOTICE")


def test_the_build_section_names_the_commands_and_every_output_hash(plain: str) -> None:
    build = section(plain, "Build")
    assert "Built with checkpointsmith v9.9.9." in build and "git checkout v9.9.9\n" in build
    for command in ("build", "verify"):
        assert f"uv run checkpointsmith {command} recipes/{PUBLISHED} path/to/variant" in build
    for file, digest in recipe.load(ROOT / "recipes" / PUBLISHED).outputs.items():
        assert f"| `{file}` | `{digest}` |" in build


def test_says_which_bytes_were_measured(plain: str) -> None:
    text = section(plain, "Measurements")
    assert f"measured as revision `{REVISION}` of its Hub repository. This card was added after that revision" in text
    assert "every checkpoint file has the sha256 listed under Build" in text
    assert f"{COMPARISON_NAME} is not published" in text and re.search(r"checkpointsmith commit `[0-9a-f]{40}`", text)
    assert f"vLLM {SERVER}" in text and "checkpointsmith v0.1.1" in text
    assert "but with `--kv-cache-memory=3110000000` and `--max-model-len=393216` for every checkpoint alike" in text
    assert "use the MTP level each row names and `--per-request-spec-decode-metrics summary`." in text


def flip(value: float) -> Callable[[list[Any]], None]:
    """Sets the reported GSM8K score of the item that decides the fixture's rate: 1 of 3 right, or 3 of 3."""

    def change(samples: list[Any]) -> None:
        scored = [sample for sample in samples if sample["filter"] == "strict-match"]
        scored[1 if value == 0 else 2]["exact_match"] = value

    return change


def test_quality_differences_are_this_checkpoint_minus_the_parent(released: Path, measured: Path) -> None:
    for number, value in (("1", 0.0), ("2", 1.0)):
        (samples,) = (measured / number / "lm_eval").rglob("samples_gsm8k_*.jsonl")
        edit_lines(samples, flip(value))
    text = section(make(released, measured), "Answer quality", "###")
    # 2 of 3 right here, 1 of 3 and 3 of 3 there. Of three items, a resample misses the one that differs with
    # probability 8/27 and holds nothing else with 1/27, both above 2.5 %, so the interval spans 0 to 100
    assert row(text, "GSM8K", "exact match", "5", "3") == [
        "66.67",
        "33.33",
        "+33.33 [+0.00, +100.00]",
        "100.00",
        "-33.33 [-100.00, +0.00]",
    ]
    assert row(text, "MMLU", "accuracy", "0", "5")[0] == "60.00"
    assert "GSM8K; IFEval; MGSM, German: chat, thinking off, temperature 0, at most 1,280 tokens." in text
    assert "MMLU-Pro: chat, thinking on with high effort, temperature 0.6, top-p 0.95, at most 16,384 tokens" in text
    assert "lm-evaluation-harness 0.4.13 with transformers 5.27.1, seeds 0, 1234, 1234, 1234:" in text


def test_tool_calls_count_the_items_left_out(released: Path, measured: Path) -> None:
    (scores,) = (measured / "1" / "bfcl").rglob("BFCL_v4_multi_turn_base_score.json")
    scores.write_text('{"accuracy": 1.0, "correct_count": 3, "total_count": 3}\n')
    text = section(make(released, measured), "Tool calls", "###")
    cells = row(text, "`multi_turn_base`", "3", "0")
    assert cells == ["66.67", "100.00", "-33.33 [-100.00, +0.00]", "66.67", "+0.00 [+0.00, +0.00]"]
    # 120 items, of which one is a generation error
    assert row(text, "`irrelevance`", "119", "1")
    assert "bfcl-eval 2026.3.23" in text and "at most 4,096 tokens, seed 1234" in text


def test_language_confusion_reports_the_scorers_aggregates(released: Path, measured: Path) -> None:
    def pass_german(rows: list[Any]) -> None:
        for entry in rows:
            if entry["language"] == "de":
                entry["line"] = False

    edit_lines(measured / "2" / "lcb" / "tool" / "rows.jsonl", pass_german)
    text = section(make(released, measured), "Language confusion", "###")
    # rows 0 and 1 count, row 2 is skipped; row 1 fails here and passes at the second parent. A resample of three
    # rows holds no row 0 or no row 1 often enough for both ends
    cells = row(text, "German", "Monolingual", "Line", "3")
    assert cells[:4] == ["50.00", "50.00", "+0.00 [+0.00, +0.00]", "100.00"]
    assert cells[4] == "-50.00 [-100.00, +0.00]"
    # the scorer's own rates in scores.tsv, and 2 x 83.33 x 75 / (83.33 + 75)
    rates = [row(text, "Japanese", "Monolingual", rate, "5")[0] for rate in ("Line", "Word", "Both")]
    assert rates == ["83.33", "75.00", "78.95"]
    assert "| German | Monolingual | Word |" not in text


def test_speculative_decoding_compares_with_the_bf16_build(
    released: Path, tmp_path: Path, partner: dict[str, str]
) -> None:
    results = tmp_path / "results"
    put_results(results, THIS, PARENTS, partner, levels=())
    put_pass(results / "one", THIS, 3, tokens=10)
    put_pass(results / "partner", partner, 3, accepted=-12)
    put_pass(results / "two", THIS, 3, tokens=20)
    for name, throughput in (("one", 95.0), ("two", 90.0)):
        bench = results / name / "tool" / "mt-bench-16.bench.json"
        bench.write_text(json.dumps(json.loads(bench.read_text()) | {"output_throughput": throughput}))
    edit_lines(results / "two" / "tool" / "mt-bench-1.prompts.jsonl", lambda d: d[1].update(output_sha256="f" * 64))
    edit_lines(results / "partner" / "tool" / "mt-bench-1.prompts.jsonl", lambda d: d[0].update(output_sha256="f" * 64))
    text = section(make(released, results), "Speculative decoding", "###")
    lines = [line for line in text.splitlines() if line.startswith("| 3 | English | 1 |")]
    acceptance, positions, outputs = ([cell.strip() for cell in line.split("|")[4:-1]] for line in lines)
    # 215 of 360 drafted tokens accepted in 120 steps here; 12 fewer for each of the three prompts there
    assert acceptance[:3] == ["3", "2.792", "2.492"]  # 1 + 215 / 120, 1 + 179 / 120
    assert acceptance[3].startswith("+0.300 [+0.") and acceptance[4:6] == ["59.72", "49.72"]
    assert acceptance[6].startswith("+10.00 [+")
    assert positions == ["3", "80.0, 70.0, 60.0", "80.0, 70.0, 60.0"]
    # the partner differs from pass one in one prompt and from pass two in two; the passes differ in one
    assert outputs == ["1 and 2 of 3", "1 of 3"]
    # (365 + 395) tokens in 2 x 5.3 s against 335 in 5.3 s, and at 16 the passes' own throughputs
    speed = row(text, "3", "English", "71.7", "63.2")
    assert speed[0].startswith("+13.43 [+") and speed[1:] == ["90.0 to 95.0", "83.8"]


def test_states_the_experts_size_in_both_formats(plain: str) -> None:
    # 256 x (1024 x 2048 + 2048 x 512) = 805,306,368 values: 1,610,612,736 bytes at 2 each in BF16; in NVFP4 half a
    # byte each, a scale byte per 16 of them and a float32 per expert and projection, 452,987,904
    text = section(plain, "Speculative decoding", "###")
    assert "take 0.45 GB in NVFP4 and 1.61 GB in BF16" in text


def test_the_known_limits_name_what_the_record_lists(plain: str) -> None:
    limits = section(plain, "Known limits")
    for said in (
        "Not measured: MTP level 1, 2, 4.",
        "changes speed, not answers",
        f"Only vLLM {SERVER} was tested.",
        "sized for one NVIDIA RTX PRO 4500 Blackwell, 32 GB, with nothing else on it",
        "does not see stray Chinese characters",
        "No table below isolates the LoRA",
        "No bias or safety evaluation was done.",
        "MMLU-Pro is a subset: the first 100 questions of each of its 2 subjects.",
        "`tokenization_qwen4.py`), which `--trust-remote-code` runs",
    ):
        assert said in limits


def test_the_license_section_agrees_with_notice(plain: str) -> None:
    notice = (ROOT / "NOTICE").read_text()
    assert "Each is licensed under the Apache License, Version 2.0." in " ".join(notice.split())
    assert set(card.LICENSES) == set(re.findall(r"(?m)^- (\S+/\S+)", notice))
    text = section(plain, "License and NOTICE")
    for source in recipe.load(ROOT / "recipes" / PUBLISHED).sources.values():
        assert f"[{source.repo}](https://huggingface.co/{source.repo}): Apache-2.0" in text
    for name, (url, license) in (card.BENCHMARKS | card.MTP_BENCHMARKS).items():
        assert f"- [{name}]({url}): {license}" in text
    assert "MT-Bench-TrueGerman): none declared" in text
    assert "Built with [checkpointsmith](https://github.com/MintBlueJelly/checkpointsmith) v9.9.9" in text


SECRETS = (
    "http://gpu1.example.test:8000/v1",
    "/srv/variant",
    "served-by-us",
    "Traceback (most recent call last)",
    "What is the capital of France",
)


def seed(path: Path) -> None:
    """Adds fields that a tool writes beside those the card takes, carrying what must stay off it."""
    extra = {
        "model_args": f"base_url={SECRETS[0]},tokenizer={SECRETS[1]}",
        "model_id": SECRETS[2],
        "error": f'{SECRETS[3]}: File "{SECRETS[1]}/x.py"',
        "arguments": {"prompt": SECRETS[4], "url": SECRETS[0]},
        "generated_texts": [SECRETS[4]],
    }
    if path.name.startswith("results_") or path.name.endswith(".bench.json"):
        path.write_text(json.dumps(json.loads(path.read_text()) | extra))
    else:
        edit_lines(path, lambda rows: [entry.update(extra) for entry in rows])


def test_no_url_path_served_name_traceback_or_prompt_reaches_the_card(released: Path, measured: Path) -> None:
    before = make(released, measured)
    seeded = 0
    for path in measured.rglob("*"):
        if path.name == "record.json":
            record = json.loads(path.read_text())
            # what a record may hold and the card does not show: another tool, a setting, a prompt file's name
            record["tool"][SECRETS[2]] = "1.0"
            record["settings"][SECRETS[2]] = SECRETS[4]
            path.write_text(json.dumps(record))
        elif path.suffix in (".json", ".jsonl"):
            seed(path)
            seeded += 1
        elif path.name == "tool":
            (path / "run.log").write_text("\n".join(SECRETS))
    assert seeded > 100
    after = make(released, measured)
    assert after == before
    assert not [secret for secret in SECRETS if secret in after]


@pytest.mark.parametrize(
    ("suite", "keys", "value"),
    [
        ("lm_eval", ("groups", "chat", "sampling", "temperature"), "served-by-us"),
        ("lm_eval", ("groups", "chat", "thinking"), {"reasoning_effort": "served-by-us"}),
        ("lm_eval", ("groups", "chat", "tasks"), ["served-by-us"]),
        ("lm_eval", ("groups", "mmlu_pro", "limit"), "served-by-us"),
        ("lm_eval", ("groups", "chat"), "served-by-us"),
        ("lm_eval", ("groups",), "served-by-us"),
        ("bfcl", ("sampling", "max_tokens"), "served-by-us"),
        ("lcb", ("thinking",), {"served-by-us": True}),
        ("mtp", ("max_tokens",), "served-by-us"),
    ],
)
def test_refuses_a_setting_that_is_no_number_or_known_switch(
    released: Path,
    measured: Path,
    capsys: pytest.CaptureFixture[str],
    suite: str,
    keys: tuple[str, ...],
    value: Any,
) -> None:
    for path in measured.rglob("record.json"):
        record = json.loads(path.read_text())
        if record["suite"] == suite:
            table = record["settings"]
            for key in keys[:-1]:
                table = table[key]
            table[keys[-1]] = value
            path.write_text(json.dumps(record))
    out = measured.parent / "README.md"
    argv = ["card", str(released / "recipes" / PUBLISHED), "--results", str(measured), "--out", str(out)]
    assert cli.main(argv) == 1
    assert not out.exists()
    assert f"the {suite} record: settings." in capsys.readouterr().err


@pytest.mark.parametrize("change", ["untagged", "limit", "commit"])
def test_a_draft_says_so_in_its_first_line(
    released: Path, tmp_path: Path, partner: dict[str, str], change: str
) -> None:
    this = built_at(released, PUBLISHED_NAME) if change == "commit" else THIS
    results = put_results(tmp_path / "results", this, PARENTS, partner)
    if change == "untagged":
        git(released, "commit", "--allow-empty", "-qm", "test: more work")
    if change == "limit":
        for path in results.rglob("record.json"):
            path.write_text(json.dumps(json.loads(path.read_text()) | {"limit": 2}))
    text = make(released, results)
    reason = {
        "untagged": "checkpointsmith v9.9.9-1-g",
        "limit": "results stop at 2 items per task",
        "commit": "this checkpoint was measured before it had a Hub revision",
    }[change]
    first = text.splitlines()[0]
    assert first.startswith("> **Draft, not for publication:** ") and reason in first
    if change == "commit":
        assert f"build whose files match the recipe at checkpointsmith commit `{this['commit']}`" in text
        assert "This card was added after" not in text


def measure_with(version: str, results: Path, suites: tuple[str, ...] = ("bfcl", "lcb", "lm_eval", "mtp")) -> None:
    """Lets the records of `suites` name another version of checkpointsmith."""
    for path in results.rglob("record.json"):
        record = json.loads(path.read_text())
        if record["suite"] in suites:
            path.write_text(json.dumps(record | {"checkpointsmith": version}))


@pytest.mark.parametrize("version", ["v9.9.9", "v0.1.1"])
def test_results_of_the_cards_own_or_an_earlier_release_make_no_draft(
    released: Path, measured: Path, partner: dict[str, str], version: str
) -> None:
    measure_with(version, measured)
    text, reasons = card.make(released / "recipes" / PUBLISHED, [measured])
    assert reasons == [] and text.startswith("---\n")
    assert f"The evaluation scripts are those of checkpointsmith {version}." in text
    assert f"at checkpointsmith commit `{partner['commit']}`" in text


@pytest.mark.parametrize(
    "version",
    [
        "v9.9.8",  # a tag beside the history of the card's release
        "v9.9.10",  # a tag on a later commit
        "v9.9.7",  # no tag of this clone
        "v0.1.1-3-gabcdef0",
        "abcdef0",
    ],
)
def test_one_result_of_no_release_in_the_history_makes_a_draft(released: Path, measured: Path, version: str) -> None:
    for name, parent in (("v9.9.8", "HEAD~1"), ("v9.9.10", "HEAD")):
        git(released, "tag", name, git(released, "commit-tree", "HEAD^{tree}", "-p", parent, "-m", name).strip())
    measure_with(version, measured, ("lcb",))
    text, reasons = card.make(released / "recipes" / PUBLISHED, [measured])
    assert reasons == [
        f"results were measured with checkpointsmith {version}, which is no release in the history of v9.9.9"
    ]
    assert text.splitlines()[0] == f"> **Draft, not for publication:** {reasons[0]}."


@pytest.mark.parametrize("held", [False, True])
def test_a_commit_outside_the_history_makes_a_draft(released: Path, tmp_path: Path, held: bool) -> None:
    """Also when the clone still holds the commit without its release descending from it."""
    commit = git(released, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "beside").strip() if held else "b" * 40
    results = put_results(tmp_path / "results", THIS, PARENTS, {"id": COMPARISON_NAME, "commit": commit})
    text, reasons = card.make(released / "recipes" / PUBLISHED, [results])
    assert reasons == [f"results name commit {commit}, which is not in the history of v9.9.9"]
    assert text.splitlines()[0] == f"> **Draft, not for publication:** {reasons[0]}."


def test_a_card_rendered_outside_a_clone_is_a_draft(
    released: Path, measured: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(card, "__version__", "9.9.9")
    text, (reason,) = card.make(released / "recipes" / PUBLISHED, [measured])
    assert "rendered outside a clone" in reason
    assert text.splitlines()[0] == f"> **Draft, not for publication:** {reason}."


def test_renders_a_rehearsal(released: Path, tmp_path: Path, partner: dict[str, str]) -> None:
    """Item limits, only MTP levels 3 and 4, and the published variant named by commit: a draft with every section."""
    this = built_at(released, PUBLISHED_NAME)
    results = put_results(tmp_path / "results", this, PARENTS, partner, levels=(3, 4))
    for path in results.rglob("record.json"):
        path.write_text(json.dumps(json.loads(path.read_text()) | {"limit": 2}))
    text, reasons = card.make(released / "recipes" / PUBLISHED, [results])
    assert len(reasons) == 2
    assert re.findall(r"(?m)^## (.*)$", text) == list(card.SECTIONS)
    assert "Not measured: MTP level 1, 2." in text


def test_a_recipe_without_a_quantize_step_has_no_speculative_decoding(
    released: Path, tmp_path: Path, partner: dict[str, str]
) -> None:
    for number, model in enumerate([partner, *PARENTS]):
        for suite in ("bfcl", "lcb", "lm_eval"):
            put_result(tmp_path / "results" / f"{number}-{suite}", suite, model)
    path = released / "recipes" / COMPARISON
    serving.beside(path).write_bytes(serving.beside(released / "recipes" / PUBLISHED).read_bytes())
    git(released, "add", ".")
    git(released, "commit", "-qm", "test: add a serving example")
    text = make(released, tmp_path / "results", COMPARISON)
    assert text.startswith("> **Draft") and "### Speculative decoding" not in text and "MT-Bench" not in text
    assert f"{COMPARISON_NAME} is built from [sambit9238/Qwen4-35B-A3B-NVFP4](" in text  # it has no text of its own
    assert (
        "speculative-decoding" not in text and "runs out of GPU memory.\n\nThe evaluation scripts are those of" in text
    )


def test_the_version_is_the_packages_where_it_has_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card, "__version__", "1.2.3")
    assert card.version([]) == card.Version("v1.2.3", True, False)


def test_the_version_is_the_release_tag_of_the_checkout(released: Path) -> None:
    git(released, "tag", "another")
    files = [released / "recipes" / PUBLISHED, serving.beside(released / "recipes" / PUBLISHED)]
    assert card.version(files) == card.Version("v9.9.9", True, True)
    git(released, "commit", "--allow-empty", "-qm", "test: more work")
    built = card.version(files)
    assert not built.released and re.fullmatch(r"(v9\.9\.9|another)-1-g[0-9a-f]+", built.name)


@pytest.mark.parametrize("change", ["edited", "untracked"])
def test_refuses_a_checkout_with_uncommitted_changes(released: Path, change: str) -> None:
    path = released / "recipes" / (COMPARISON if change == "edited" else "new.toml")
    with open(path, "a") as f:
        f.write("\n# more\n")
    with pytest.raises(card.Failure, match="uncommitted changes"):
        card.version([])


def test_refuses_a_recipe_outside_the_checkout(released: Path, tmp_path: Path) -> None:
    outside = tmp_path / PUBLISHED
    outside.write_bytes((released / "recipes" / PUBLISHED).read_bytes())
    with pytest.raises(card.Failure, match="is no file of the checkout"):
        card.version([outside])


def test_refuses_to_take_another_projects_checkout_for_its_own(released: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card, "ROOT", released / "recipes")
    with pytest.raises(card.Failure, match="runs from no git checkout"):
        card.version([])


def test_the_card_command_writes_the_card(
    released: Path, measured: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "README.md"
    # each result by itself, in any order, gives the card that the directory above them gives
    directories = [str(path.parent) for path in sorted(measured.rglob("record.json"), reverse=True)]
    argv = ["card", str(released / "recipes" / PUBLISHED), "--results", *directories, "--out", str(out)]
    assert cli.main(argv) == 0
    assert out.read_text() == make(released, measured)
    assert str(tmp_path) not in out.read_text()
    assert "draft" not in capsys.readouterr().err
    assert (
        "vllm serve <model> --port <port> \\\n  --trust-remote-code \\\n  --kv-cache-memory=5589000000 \\\n"
        in out.read_text()
    )


@pytest.mark.parametrize(("change", "code"), [("no serving", 2), ("no results", 2), ("no out", 2), ("unlocked", 1)])
def test_the_card_command_refuses(released: Path, measured: Path, tmp_path: Path, change: str, code: int) -> None:
    path, out = released / "recipes" / PUBLISHED, tmp_path / "README.md"
    results = measured
    if change == "no serving":
        serving.beside(path).unlink()
    elif change == "no results":
        results = tmp_path / "absent"
    elif change == "no out":
        out = tmp_path / "absent" / "README.md"
    else:
        path.write_text(path.read_text().split("[outputs]")[0])
    assert cli.main(["card", str(path), "--results", str(results), "--out", str(out)]) == code
    assert not out.exists()
