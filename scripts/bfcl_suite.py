"""Measures tool calling with the Berkeley Function Calling Leaderboard, bfcl-eval (ADR-0011, R-27).

    uv run python scripts/bfcl_suite.py ENDPOINT --served-name NAME --model ID (--revision SHA | --commit SHA)
        --out DIR [--limit N]

scripts/suite.py states the arguments, what lands in DIR and the exit codes. bfcl-eval's non-live, live and
multi-turn categories run through its handler for the OpenAI API, so the server's own tool parser reads the calls:
thinking off, temperature 0, a fixed seed and token limit. Its data is part of its package. Under tool/, result/
and score/ are bfcl-eval's own folders.

An item whose request failed is detected by its result string, because the irrelevance categories score it as a
pass. It is generated again, up to three times, each time in a new process: bfcl-eval keeps the state of a
multi-turn item for the life of one. An item that still fails is a generation error in the record, to be left
out of every model's set; a category with more than 1 % of them refuses.

**bfcl-eval executes what the model writes.** Its multi-turn categories pass each call to Python's `eval` in the
isolated environment, which separates packages and is no sandbox. Run it only against a checkpoint you trust; the
suite leaves out environment variables that are named like a credential.
"""

import argparse
import json
import sys
from pathlib import Path

import suite

from checkpointsmith import results, stats

# bfcl-eval imports qwen-agent, which imports soundfile; neither declares it
PACKAGES = {"bfcl-eval": "2026.3.23", "soundfile": "0.14.0"}
MAX_TOKENS = 4096
REGENERATIONS = 3


def bfcl(run: suite.Run, *argv: str) -> None:
    command = ["python", str(suite.ISOLATED / "run_bfcl.py"), run.model["id"], run.served]
    command += [str(suite.SEED), str(MAX_TOKENS), *argv]
    env = {"BFCL_PROJECT_ROOT": str(run.tool), "OPENAI_API_KEY": "none", "OPENAI_BASE_URL": f"{run.endpoint}/v1"}
    suite.execute(suite.isolated(PACKAGES, *command), run.tool / "bfcl.log", run.tool, env)


def generation_errors(tool: Path) -> dict[str, list[str]]:
    """Per category with any, the ids whose request failed."""
    found = {category: results.bfcl_results(tool, category)[1] for category in results.BFCL_CATEGORIES}
    return {category: errors for category, errors in found.items() if errors}


def generate(run: suite.Run) -> dict[str, list[str]]:
    """Generates every item, then the failed ones again; returns those that still fail."""
    options = ["--model", run.model["id"], "--temperature", "0", "--num-threads", str(suite.CONCURRENCY)]
    if run.limit:
        bfcl(run, "first", str(run.limit), *results.BFCL_CATEGORIES)
        bfcl(run, "generate", *options, "--run-ids")
    else:
        bfcl(run, "generate", *options, "--test-category", ",".join(results.BFCL_CATEGORIES))
    for _ in range(REGENERATIONS):
        errors = generation_errors(run.tool)
        if not errors:
            return {}
        suite.log(f"generating {sum(map(len, errors.values()))} failed items again")
        (run.tool / "test_case_ids_to_generate.json").write_text(json.dumps(errors))
        bfcl(run, "generate", *options, "--run-ids", "--allow-overwrite")
    return generation_errors(run.tool)


def refuse_errors(tool: Path, errors: dict[str, list[str]]) -> None:
    for category, ids in errors.items():
        stats.refuse_left_out(category, len(ids), len(results.bfcl_results(tool, category)[0]))


def main(args: argparse.Namespace) -> None:
    run = suite.start(args)
    suite.log("generating")
    errors = generate(run)
    refuse_errors(run.tool, errors)
    suite.log("evaluating")
    options = ["--model", run.model["id"], "--test-category", ",".join(results.BFCL_CATEGORIES)]
    bfcl(run, "evaluate", *options, *(["--partial-eval"] if run.limit else []))
    settings = {
        "categories": list(results.BFCL_CATEGORIES),
        "packages_as_of": suite.PACKAGES_AS_OF,
        "regenerations": REGENERATIONS,
        "sampling": {"max_tokens": MAX_TOKENS, "seed": suite.SEED, "temperature": 0},
        "thinking": suite.THINKING_OFF,
    }
    suite.finish(run, "bfcl", PACKAGES, settings, generation_errors=errors)


if __name__ == "__main__":
    sys.exit(suite.main(main, suite.parser(__doc__)))
