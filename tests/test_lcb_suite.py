"""R-28: the language-confusion suite against a stub endpoint, and score_lcb.py with a stand-in for the scorer."""

import csv
import io
import json
import subprocess
import sys
import time
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import lcb_suite
import pytest
import suite
from stub_endpoint import StubEndpoint
from support import suite_arguments

from checkpointsmith import results
from checkpointsmith.errors import Failure
from checkpointsmith.recipe import SHA256

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "isolated" / "score_lcb.py"
FILES = {
    "test_sets/monolingual/native/ja.csv": ["one", "one", "two"],  # a repeated prompt: only its row tells them apart
    "test_sets/crosslingual/okapi/de.csv": ["three", "four", "five"],
}

# The scorer's own names, over a made-up rule: a line of digits is another language, "x" an English word.
SCORER = """
import csv, sys
en_words = {line.strip() for line in open("words")}
assert open("lid.176.bin").read() == "made up"
def normalize(text): return text.strip()
def tokenize(line, lang): return line.split()
def langid(line): return "zz" if line[0].isdigit() else LANG
LANG = None
if __name__ == "__main__":
    print("task", "model", "source", "language", "lpr", "wpr", sep="\\t")
    LANG = "ja"
    with open(sys.argv[1]) as f:
        print(len(list(csv.DictReader(f))))
"""


def zipped(files: Mapping[str, str]) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return data.getvalue()


def table(prompts: Sequence[str]) -> str:
    text = io.StringIO()
    csv.writer(text).writerows([["prompt", "source"], *([prompt, "x"] for prompt in prompts)])
    return text.getvalue()


@pytest.fixture
def scorer(checkout: Path, downloads: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> list[list[dict[str, str]]]:
    """Every row passes; returns the completions each run was given."""
    downloads["test_sets.zip"] = zipped({name: table(prompts) for name, prompts in FILES.items()})
    downloads["unidic-3.1.0.zip"] = zipped({"unidic/dicrc": ""})
    scored = []

    def execute(argv: Sequence[str], logfile: Path, cwd: Path, env: Mapping[str, str]) -> None:
        assert {path.name for path in cwd.iterdir()} == {"compute_metrics.py", "lid.176.bin", "unidic", "words"}
        assert (cwd / "unidic" / "mecabrc").is_file()
        completions, scores, rows = argv[-3:]
        with open(completions, newline="", encoding="utf-8") as f:
            scored.append(list(csv.DictReader(f)))
        numbers: dict[str, int] = {}
        with open(rows, "w") as out:
            for row in scored[-1]:
                number = numbers[row["language"]] = numbers.get(row["language"], -1) + 1
                key = {name: row[name] for name in ("task", "source", "language")}
                out.write(json.dumps(key | {"row": number, "skipped": False, "line": False, "word": False}) + "\n")
        lines = ["header", "crosslingual\tm\tall\tde\t100.00%\tN/A", "monolingual\tm\tall\tja\t100.00%\t100.00%"]
        Path(scores).write_text("\n".join([*lines, "monolingual\tm\tall\tall\t100.00%\t100.00%"]))

    monkeypatch.setattr(suite, "execute", execute)
    return scored


def test_answers_every_prompt_once_with_the_papers_settings(scorer: list[list[dict[str, str]]], tmp_path: Path) -> None:
    with StubEndpoint() as endpoint:
        assert suite.main(lcb_suite.main, suite.parser(None), suite_arguments(endpoint.base, tmp_path / "out")) == 0
    asked = [body["messages"][0]["content"] for _, _, body in endpoint.requests]
    assert sorted(asked) == sorted(prompt for prompts in FILES.values() for prompt in prompts)
    for _, _, body in endpoint.requests:
        settings = {name: body[name] for name in ("max_tokens", "temperature", "top_p", "seed")}
        assert settings == {"max_tokens": 100, "temperature": 0.3, "top_p": 0.75, "seed": 1234}
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert [(row["task"], row["source"], row["language"]) for row in scorer[0]] == [
        *[("crosslingual", "okapi", "de")] * 3,
        *[("monolingual", "native", "ja")] * 3,
    ]
    read = results.read(tmp_path / "out", suite.known_models())
    assert {group: list(items) for group, items in read.items.items()} == {
        "crosslingual/de": ["okapi/0", "okapi/1", "okapi/2"],
        "monolingual/ja": ["native/0", "native/1", "native/2"],
    }


def test_a_limit_counts_per_language_file(scorer: list[list[dict[str, str]]], tmp_path: Path) -> None:
    with StubEndpoint() as endpoint:
        argv = suite_arguments(endpoint.base, tmp_path / "out", "--limit", "2")
        assert suite.main(lcb_suite.main, suite.parser(None), argv) == 0
    assert [row["language"] for row in scorer[0]] == ["de", "de", "ja", "ja"]


def test_a_prompt_is_tried_three_times_and_then_ends_the_run(
    scorer: list[list[dict[str, str]]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    failures = iter([True, True])
    with StubEndpoint(fail=lambda body: body["messages"][0]["content"] == "four" and next(failures, False)) as endpoint:
        assert suite.main(lcb_suite.main, suite.parser(None), suite_arguments(endpoint.base, tmp_path / "a")) == 0
    assert len(endpoint.requests) == 8
    with StubEndpoint(fail=lambda body: body["messages"][0]["content"] == "four") as endpoint:
        assert suite.main(lcb_suite.main, suite.parser(None), suite_arguments(endpoint.base, tmp_path / "b")) == 3
    assert "a prompt failed 3 times (status 500)" in capsys.readouterr().err
    assert not (tmp_path / "b" / "record.json").exists()


@pytest.mark.parametrize("answer", [{}, {"choices": []}, {"choices": [{"message": None}]}])
def test_an_answer_without_a_message_counts_as_a_failed_try(
    scorer: list[list[dict[str, str]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: dict[str, object],
) -> None:
    with StubEndpoint() as endpoint:
        monkeypatch.setattr(endpoint, "chat", lambda _: answer)
        assert suite.main(lcb_suite.main, suite.parser(None), suite_arguments(endpoint.base, tmp_path / "out")) == 3
    assert "a prompt failed 3 times (an answer without a message)" in capsys.readouterr().err
    asked = [body["messages"][0]["content"] for _, _, body in endpoint.requests]
    assert asked.count("three") == 3  # the first prompt, so the one that ends the run
    assert not scorer and not (tmp_path / "out" / "record.json").exists()


def test_an_interrupt_does_not_wait_for_the_prompts_still_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []

    def complete(run: object, prompt: lcb_suite.Prompt) -> str:
        asked.append(prompt)
        time.sleep(0.02)
        if prompt.text == "0":
            raise KeyboardInterrupt
        return "made up"

    monkeypatch.setattr(lcb_suite, "complete", complete)
    run = SimpleNamespace(model={"id": "m"})
    wanted = [lcb_suite.Prompt("t", "s", "de", str(n)) for n in range(1000)]
    with pytest.raises(KeyboardInterrupt):
        lcb_suite.answer(run, wanted, tmp_path / "completions.csv")
    assert len(asked) < 200


def test_every_download_has_a_sha256() -> None:
    assert {url.rsplit("/", 1)[1] for url in lcb_suite.SHA256} == {
        "compute_metrics.py",
        "lid.176.bin",
        "test_sets.zip",
        "unidic-3.1.0.zip",
        "words",
    }
    assert all(SHA256.fullmatch(digest) for digest in lcb_suite.SHA256.values())


def test_refuses_rows_whose_rates_are_not_the_scorers(tmp_path: Path) -> None:
    fixture = ROOT / "tests" / "fixtures" / "results" / "lcb"
    read = results.read(fixture, suite.known_models())
    lcb_suite.check_scores(fixture / "tool" / "scores.tsv", read)
    text = (fixture / "tool" / "scores.tsv").read_text()
    line = next(line for line in text.splitlines() if "\tall\tko\t" in line)
    for changed in (text.replace(line, line.replace("66.67%", "66.66%")), text.replace(line + "\n", "")):
        assert changed != text
        (tmp_path / "scores.tsv").write_text(changed)
        with pytest.raises(Failure, match="are not those the scorer printed"):
            lcb_suite.check_scores(tmp_path / "scores.tsv", read)


def test_judges_each_row_with_the_scorers_functions(tmp_path: Path) -> None:
    (tmp_path / "compute_metrics.py").write_text(SCORER.replace("LANG = None", "LANG = 'ja'"))
    (tmp_path / "words").write_text("x\n")
    (tmp_path / "lid.176.bin").write_text("made up")
    (tmp_path / "unidic").mkdir()
    (tmp_path / "unidic.py").write_text("DICDIR = None\n")
    completions = [
        "a b c d e",
        "a b c d e\n1 b c d e",
        "a b x d e",
        "1 x c d e",
        "a b c d",
        "a b c d e\r1 b c d e",
        "x",
    ]
    with open(tmp_path / "in.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "model", "source", "language", "completion"])
        writer.writerows([["t", "m", "s", "ja", completion] for completion in completions])
    command = [sys.executable, str(SCRIPT), "in.csv", "scores.tsv", "rows.jsonl"]
    subprocess.run(command, cwd=tmp_path, env={"PYTHONPATH": str(tmp_path)}, check=True)
    assert (tmp_path / "scores.tsv").read_text() == f"task\tmodel\tsource\tlanguage\tlpr\twpr\n{len(completions)}\n"
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert [row["row"] for row in rows] == list(range(len(completions)))
    verdicts = [next((name for name in ("skipped", "line", "word") if row[name]), "pass") for row in rows]
    # the scorer opens the file with universal newlines, so a carriage return starts a line; a line-level error hides
    # a word-level one, and a line under five tokens does not count
    assert verdicts == ["pass", "line", "word", "line", "skipped", "line", "skipped"]
