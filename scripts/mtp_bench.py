"""Measures speculative decoding with `vllm bench serve` (ADR-0011, R-29).

    uv run python scripts/mtp_bench.py ENDPOINT --served-name NAME --model ID (--revision SHA | --commit SHA)
        --out DIR [--limit N] --serving FILE --level K [--sampled] [--vllm COMMAND]

    --serving  the serving example, a TOML file; its `vllm` is the version the client must report
    --level    the MTP level the server drafts at (`num_speculative_tokens`)
    --sampled  temperature 0.6 and top-p 0.95 instead of greedy
    --vllm     the command that runs vLLM's client, split as a shell would; default `vllm`. Everything the client
               reads or writes lies under --out, so a container needs only that directory and the host's network.
               vLLM's serving image lacks pandas, which the client needs, and starts without a GPU only with
               VLLM_TARGET_DEVICE=cpu.

scripts/suite.py states the other arguments, what lands in DIR and the exit codes. One call is one pass: one
checkpoint at one level on a freshly started server that serves nothing else, started with
`--per-request-spec-decode-metrics summary`. The suite first sends the server one warm-up request of its own, which
enters no result; if it fails, the pass stops. The pass then runs two prompt sets, each at 1 and then 16 concurrent
requests: MT-Bench's 80 first turns and their German translation, thinking off, at most 256 tokens, each answer
ending where the model ends it. The random dataset and `--ignore-eos` are refused, because acceptance on random
or overlong text says nothing about real text.

The bench client drops the counts the server returns per request, so it talks to a local proxy that records them and
changes nothing. Their sums must equal the change of the server's counters that the client reports; other traffic on
the server therefore refuses the pass. Under tool/, per prompt set and concurrency:

    <set>-<n>.bench.json     the client's own result with the latency, length and text of each request
    <set>-<n>.prompts.jsonl  per prompt: id, steps, drafted and accepted tokens, level, sha256 of the output
"""

import argparse
import hashlib
import http.client
import json
import shlex
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import suite

from checkpointsmith import results
from checkpointsmith.errors import EnvironmentFailure, Failure, MalformedInput, UsageError

PROMPTS = {
    "mt-bench": (
        "https://raw.githubusercontent.com/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d"
        "/fastchat/llm_judge/data/mt_bench/question.jsonl",
        "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    ),
    "mt-bench-german": (
        "https://huggingface.co/datasets/VAGOsolutions/MT-Bench-TrueGerman/resolve"
        "/517dd6dee7ab7fd9ec0a3f0d100711ddbe9757cf/question_de.jsonl",
        "fa64e1e773778f9dd85f420d69edcb2e34ded353f83b468f2883d5544b12382e",
    ),
}
CONCURRENCY = (1, 16)
MAX_TOKENS = 256
GREEDY = {"temperature": 0}
SAMPLED = {"temperature": 0.6, "top_p": 0.95}
# In neither prompt set, and unlike each of their prompts from the first word on: the server keeps the beginnings of
# prompts it has seen, and a measured prompt must not find its own there.
WARM_UP = "Name the twelve months in order and write one sentence about the weather in each."
# The counts of a request, by the server's names (`metrics.speculative_decoding`) and by the prompt file's.
COUNTS = {
    "num_spec_steps": "steps",
    "num_draft_tokens": "drafted",
    "num_accepted_draft_tokens": "accepted",
    "num_spec_tokens": "level",
}
SETTLE_SECONDS = 10


def recorded_counts(body: bytes) -> dict[str, int] | None:
    """The speculative-decoding counts in an answer, streamed or whole; None if it carries none."""
    found = None
    if body.lstrip().startswith(b"{"):
        messages = [body]
    else:
        messages = [line.removeprefix(b"data:") for line in body.split(b"\n") if line.startswith(b"data:")]
    for message in messages:
        if message.strip() == b"[DONE]":
            continue
        try:
            metrics = json.loads(message).get("metrics") or {}
            counts = metrics.get("speculative_decoding")
            found = {name: counts[key] for key, name in COUNTS.items()} if counts else found
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return found


class Recorder(suite.Hooks):
    """Keeps the counts of each answer by the request id the bench client sends."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self.counts: dict[str, list[dict[str, int] | None]] = {}

    def before_get(self, path: str) -> None:
        """Holds the client's look at the counters until they rest: they may lag the answer they count."""
        if path != "/metrics":
            return
        deadline = time.monotonic() + SETTLE_SECONDS
        seen = None
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"{self.endpoint}/metrics", timeout=60) as response:  # noqa: S310
                    now = [line for line in response.read().split(b"\n") if line.startswith(b"vllm:spec_decode")]
            except (OSError, http.client.HTTPException):
                return  # the client's own request reports it
            if now == seen:
                return
            seen = now
            time.sleep(0.1)

    def response(self, path: str, headers: Mapping[str, str], body: bytes) -> None:
        # one call per request thread; setdefault and append are atomic
        self.counts.setdefault(headers.get("x-request-id", ""), []).append(recorded_counts(body))


def client_command(text: str) -> list[str]:
    try:
        command = shlex.split(text)
    except ValueError:
        raise UsageError("--vllm: not a command") from None
    if not command:
        raise UsageError("--vllm: an empty command")
    if any(part.split("=")[0] in ("--dataset-name", "--ignore-eos") for part in command):
        raise UsageError("--vllm: the suite chooses the dataset, and an answer ends where the model ends it")
    return command


def expected_version(serving: Path) -> str:
    try:
        version = tomllib.loads(serving.read_text(encoding="utf-8")).get("vllm")
    except OSError:
        raise UsageError("--serving: cannot be read") from None
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        raise MalformedInput("--serving: not valid TOML") from None
    if not isinstance(version, str) or not results.VERSION.fullmatch(version):
        raise MalformedInput("--serving: `vllm` does not name a version")
    return version


def check_client(command: list[str], expected: str) -> None:
    try:
        done = subprocess.run([*command, "--version"], capture_output=True, text=True, check=False)
    except OSError as error:
        raise EnvironmentFailure(f"--vllm: the command did not start ({error.__class__.__name__})") from None
    lines = done.stdout.split()
    if done.returncode or not lines:
        raise EnvironmentFailure(f"--vllm: `--version` failed with exit {done.returncode}")
    if lines[-1] != expected:  # imports may print before it
        raise Failure(f"--vllm: the client is not vLLM {expected}, which the serving example names")


def fetch_prompts(name: str, limit: int | None, target: Path) -> list[str]:
    """Writes the first turns of a prompt set for the client; returns their question ids in order."""
    questions = [
        json.loads(line) for line in suite.fetch(*PROMPTS[name]).read_text(encoding="utf-8").split("\n") if line
    ]
    questions = questions[:limit]
    target.write_text("".join(json.dumps({"prompt": q["turns"][0]}) + "\n" for q in questions), encoding="utf-8")
    return [str(q["question_id"]) for q in questions]


def warm_up(run: suite.Run, sampling: dict[str, Any]) -> None:
    """One request to a fresh server, so its one-time costs fall on no measured prompt.

    It goes past the recording proxy and is answered before the client first reads the server's counters.
    """
    body = {
        "model": run.served,
        "messages": [{"role": "user", "content": WARM_UP}],
        "max_completion_tokens": MAX_TOKENS,
        "chat_template_kwargs": suite.THINKING_OFF,
        **sampling,
    }
    request = urllib.request.Request(  # noqa: S310 - http(s), checked by suite.start
        f"{run.endpoint}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=suite.REQUEST_TIMEOUT) as response:  # noqa: S310
            problem = "" if json.loads(response.read())["choices"][0]["message"]["content"] else "an empty answer"
    except urllib.error.HTTPError as error:
        problem = f"status {error.code}"
    except (OSError, http.client.HTTPException) as error:
        problem = error.__class__.__name__
    except (LookupError, TypeError, ValueError):
        problem = "an answer without a message"
    if problem:
        raise EnvironmentFailure(f"the warm-up request failed ({problem})")


def bench_arguments(
    base: str, served: str, tool: Path, name: str, prompts: int, concurrency: int, sampling: dict[str, Any]
) -> list[str]:
    argv = ["bench", "serve", "--backend", "openai-chat", "--base-url", base, "--endpoint", "/v1/chat/completions"]
    argv += ["--model", served, "--tokenizer", str(tool / "tokenizer")]
    argv += ["--dataset-name", "custom", "--dataset-path", str(tool / f"{name}.jsonl"), "--num-prompts", str(prompts)]
    argv += ["--disable-shuffle", "--no-oversample", "--custom-output-len", str(MAX_TOKENS)]
    argv += ["--max-concurrency", str(concurrency), "--request-id-prefix", request_prefix(name, concurrency)]
    argv += ["--extra-body", json.dumps({"chat_template_kwargs": suite.THINKING_OFF})]
    for option, value in sampling.items():
        argv += [f"--{option.replace('_', '-')}", str(value)]
    argv += ["--save-result", "--save-detailed", "--disable-tqdm"]
    return [*argv, "--result-dir", str(tool), "--result-filename", f"{name}-{concurrency}.bench.json"]


def request_prefix(name: str, concurrency: int) -> str:
    return f"{name}-{concurrency}-"


def prompt_rows(
    ids: list[str], prefix: str, counts: Mapping[str, list[dict[str, int] | None]], bench: Path
) -> list[dict[str, Any]]:
    """The recorded counts of each prompt beside a hash of its output; the client numbers its requests in order."""
    try:
        texts = json.loads(bench.read_text(encoding="utf-8"))["generated_texts"]
    except (OSError, KeyError, ValueError):
        raise Failure(f"{bench.name}: no result with texts") from None
    if len(texts) != len(ids):
        raise Failure(f"{bench.name}: {len(texts)} requests for {len(ids)} prompts")
    rows = []
    for index, (key, text) in enumerate(zip(ids, texts, strict=True)):
        answers = counts.get(f"{prefix}{index}", [])
        if len(answers) != 1:
            raise Failure(f"{bench.name}: prompt {key} was answered {len(answers)} times, not once")
        if answers[0] is None:
            raise Failure(
                f"{bench.name}: the answer to prompt {key} carries no speculative-decoding counts; start the server "
                "with speculative decoding and --per-request-spec-decode-metrics summary"
            )
        rows.append({"id": key, **answers[0], "output_sha256": hashlib.sha256(text.encode()).hexdigest()})
    return rows


def bench(run: suite.Run, command: list[str], sampling: dict[str, Any]) -> None:
    """Both prompt sets, each at every concurrency."""
    for name in PROMPTS:
        ids = fetch_prompts(name, run.limit, run.tool / f"{name}.jsonl")
        for concurrency in CONCURRENCY:
            suite.log(f"running {name} at {concurrency} concurrent requests")
            recorder = Recorder(run.endpoint)
            with suite.Proxy(run.endpoint, recorder) as proxy:
                argv = bench_arguments(proxy.base, run.served, run.tool, name, len(ids), concurrency, sampling)
                suite.execute([*command, *argv], run.tool / f"{name}-{concurrency}.log", run.tool)
            result = run.tool / f"{name}-{concurrency}.bench.json"
            rows = prompt_rows(ids, request_prefix(name, concurrency), recorder.counts, result)
            lines = "".join(json.dumps(row) + "\n" for row in rows)
            (run.tool / f"{name}-{concurrency}.prompts.jsonl").write_text(lines, encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    made = suite.parser(__doc__)
    made.add_argument("--serving", required=True, type=Path, metavar="FILE", help="the serving example")
    made.add_argument("--level", required=True, type=int, metavar="K", help="the MTP level the server drafts at")
    made.add_argument("--sampled", action="store_true", help="temperature 0.6 and top-p 0.95 instead of greedy")
    made.add_argument("--vllm", default="vllm", metavar="COMMAND", help="the command that runs vLLM's client")
    return made


def main(args: argparse.Namespace) -> None:
    if args.level < 1:
        raise UsageError("--level: not a positive number")
    command, version = client_command(args.vllm), expected_version(args.serving)
    run = suite.start(args)
    check_client(command, version)
    tokenizer = suite.fetch_tokenizer(run.tool / "tokenizer")
    sampling = SAMPLED if args.sampled else GREEDY
    suite.log("sending the warm-up request")
    warm_up(run, sampling)
    bench(run, command, sampling)
    settings = {
        "concurrency": list(CONCURRENCY),
        "level": args.level,
        "max_tokens": MAX_TOKENS,
        "prompts": {name: sha256 for name, (_, sha256) in PROMPTS.items()},
        "sampled": args.sampled,
        "sampling": sampling,
        "thinking": suite.THINKING_OFF,
        "tokenizer": tokenizer,
        "warm_up_requests": 1,
    }
    suite.finish(run, "mtp", {"vllm": version}, settings)


if __name__ == "__main__":
    sys.exit(suite.main(main, parser()))
