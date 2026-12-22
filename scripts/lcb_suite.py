"""Measures language confusion with the Language Confusion Benchmark (ADR-0011, R-28).

    uv run python scripts/lcb_suite.py ENDPOINT --served-name NAME --model ID (--revision SHA | --commit SHA)
        --out DIR [--limit N]

scripts/suite.py states the arguments, what lands in DIR and the exit codes. The benchmark's 6,586 prompts are
answered once each with the paper's settings (at most 100 tokens, temperature 0.3, top-p 0.75), thinking off, and
scored by its own unchanged scorer. Under tool/:

    completions.csv  the completions, in the scorer's input format
    scores.tsv       what the scorer prints: line-level and word-level pass rate per task, source and language
    rows.jsonl       per completion its key (task, source, language, row) and whether the scorer skipped it, failed
                     it at line level or at word level; the rates computed from these rows equal the scorer's, or
                     the run is refused

fasttext is compiled on the first run, which needs a C++ compiler.
"""

import argparse
import csv
import functools
import http.client
import io
import json
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import suite

from checkpointsmith import stats
from checkpointsmith.errors import EnvironmentFailure, Failure
from checkpointsmith.stats import Result

COMMIT = "0cfdbb4a64502648938c456b2fa9689968f22298"
REPOSITORY = f"https://raw.githubusercontent.com/for-ai/language-confusion/{COMMIT}"
TEST_SETS = f"{REPOSITORY}/test_sets.zip"
SCORER = f"{REPOSITORY}/compute_metrics.py"
WORDS = f"{REPOSITORY}/words"
LANGUAGE_ID = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
UNIDIC = "https://cotonoha-dic.s3-ap-northeast-1.amazonaws.com/unidic-3.1.0.zip"
SHA256 = {
    TEST_SETS: "3425337489fa65ff15d977e981e9748c86ce8e88ef0f4457ecdb4a65d8702712",
    SCORER: "eac723cdb483fbb3bfaa7eb1caf79f59006fbcb8e45491170bb9d9937e1e6998",
    WORDS: "1ec8230beef2a7c955742b089fc3cea2833866cf5482bf018d7c4124eef104bd",
    LANGUAGE_ID: "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e",
    UNIDIC: "638718c4c63625ab300de4c92c67925d54c0e9e3830009eaa992f29819d59c43",
}
# the scorer's requirements.txt at COMMIT
PACKAGES = {"fasttext": "0.9.3", "fugashi": "1.3.2", "jieba": "0.42.1", "numpy": "1.26.4", "unidic": "1.1.0"}
SAMPLING = {"max_tokens": 100, "seed": suite.SEED, "temperature": 0.3, "top_p": 0.75}
ATTEMPTS = 3


@dataclass(frozen=True)
class Prompt:
    task: str
    source: str
    language: str
    text: str


def prompts(archive: Path, limit: int | None) -> Iterator[Prompt]:
    """Every row of the test sets in file order, at most `limit` per file; a row's number there is its key."""
    with zipfile.ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
            _, task, source, file = name.split("/")
            with z.open(name) as f:
                rows = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
                for _, row in zip(range(limit or sys.maxsize), rows, strict=False):
                    yield Prompt(task, source, file.removesuffix(".csv"), row["prompt"])


def complete(run: suite.Run, prompt: Prompt) -> str:
    body = {
        "model": run.served,
        "messages": [{"role": "user", "content": prompt.text}],
        "chat_template_kwargs": suite.THINKING_OFF,
        **SAMPLING,
    }
    request = urllib.request.Request(  # noqa: S310 - http(s), checked by suite.start
        f"{run.endpoint}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    problem = ""
    for _ in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=suite.REQUEST_TIMEOUT) as response:  # noqa: S310
                return json.loads(response.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as error:
            problem = f"status {error.code}"
        except (OSError, http.client.HTTPException) as error:
            problem = error.__class__.__name__
        except (LookupError, TypeError, ValueError):
            problem = "an answer without a message"
    raise EnvironmentFailure(f"a prompt failed {ATTEMPTS} times ({problem})")


def answer(run: suite.Run, wanted: list[Prompt], out: Path) -> None:
    """Writes completions.csv, in the order of `wanted`."""
    with ThreadPoolExecutor(suite.CONCURRENCY) as pool, open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "model", "source", "language", "completion"])
        pending = [pool.submit(complete, run, prompt) for prompt in wanted]
        try:
            for number, (prompt, future) in enumerate(zip(wanted, pending, strict=True), 1):
                writer.writerow([prompt.task, run.model["id"], prompt.source, prompt.language, future.result()])
                if number % 500 == 0:
                    suite.log(f"{number} of {len(wanted)} prompts answered")
        except BaseException:  # an interrupt too: leaving the block would first answer every prompt still queued
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def score(run: suite.Run, files: dict[str, Path]) -> None:
    """Runs the scorer in a directory of its own that holds every file it opens or would download."""
    with tempfile.TemporaryDirectory(dir=suite.cache()) as tmp:
        work = Path(tmp)
        shutil.copyfile(files[SCORER], work / "compute_metrics.py")
        (work / "words").symlink_to(files[WORDS])
        (work / "lid.176.bin").symlink_to(files[LANGUAGE_ID])
        with zipfile.ZipFile(files[UNIDIC]) as z:
            z.extractall(work)
        (work / "unidic" / "mecabrc").touch()  # its own download makes this file too; the tagger wants one
        paths = [str(run.tool / name) for name in ("completions.csv", "scores.tsv", "rows.jsonl")]
        argv = suite.isolated(PACKAGES, "python", str(suite.ISOLATED / "score_lcb.py"), *paths)
        suite.execute(argv, run.tool / "scorer.log", work, {"PYTHONUTF8": "1", "TMPDIR": tmp})


def check_scores(scores: Path, result: Result) -> None:
    """Refuses unless the rates computed from the rows are those the scorer printed for each task and language."""
    printed = {}
    for line in scores.read_text(encoding="utf-8").splitlines()[1:]:
        task, _, source, language, line_rate, word_rate = line.split("\t")
        if source == "all" and language != "all":
            printed[f"{task}/{language}"] = (line_rate, word_rate)
    computed = {}
    for group in result.items:
        rates = stats.confusion_rates(result, group)
        computed[group] = tuple("N/A" if rate is None else f"{stats.value(rate):.2%}" for rate in rates)
    if computed != printed:
        raise Failure("the rates computed from rows.jsonl are not those the scorer printed in scores.tsv")


def main(args: argparse.Namespace) -> None:
    run = suite.start(args)
    files = {url: suite.fetch(url, sha256) for url, sha256 in SHA256.items()}
    wanted = list(prompts(files[TEST_SETS], run.limit))
    suite.log(f"answering {len(wanted)} prompts")
    answer(run, wanted, run.tool / "completions.csv")
    suite.log("scoring")
    score(run, files)
    check = functools.partial(check_scores, run.tool / "scores.tsv")
    settings = {
        "files": {url.rsplit("/", 1)[1]: sha256 for url, sha256 in SHA256.items()},
        "packages_as_of": suite.PACKAGES_AS_OF,
        "sampling": SAMPLING,
        "thinking": suite.THINKING_OFF,
    }
    suite.finish(run, "lcb", {"language-confusion": COMMIT, **PACKAGES}, settings, check=check)


if __name__ == "__main__":
    sys.exit(suite.main(main, suite.parser(__doc__)))
