"""Measures answer quality with lm-evaluation-harness (ADR-0011, R-26).

    uv run python scripts/lm_eval_suite.py ENDPOINT --served-name NAME --model ID (--revision SHA | --commit SHA)
        --out DIR [--limit N]

scripts/suite.py states the arguments, what lands in DIR and the exit codes. The harness runs once per entry of
GROUPS, whose tasks share a way of asking: log-likelihoods without a chat template, chat with thinking off, and two
groups with thinking on. `results.LM_EVAL_SCORES` holds the metric that scores each task. Under tool/, each group
has a folder with the harness's results_*.json and samples_*.jsonl, and a log.

The harness runs offline. The suite fetches the tasks' datasets, each file pinned in lm_eval_datasets.toml, into
directories named like their repositories, where `datasets` finds them before it asks the Hub; the sentence tokenizer
that IFEval needs; and the checkpoint's tokenizer-compat/ files, with which the harness tokenizes the
log-likelihood prompts as the server does. One dataset, GPQA, is gated: accept its terms on the Hub and log in
(`hf auth login`, or HF_TOKEN) before the run.

The harness cannot pass `chat_template_kwargs`, which switch the model's thinking. A local proxy between it and the
endpoint adds them to each chat request, and answers `/tokenizer_info` from the tokenizer files, should the harness ask
the endpoint for its special tokens; it changes nothing else.
"""

import argparse
import json
import sys
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import suite

from checkpointsmith.errors import MalformedInput

PACKAGES = {"lm-eval[api,ifeval]": "0.4.13", "transformers": "5.27.1"}
SEEDS = "0,1234,1234,1234"
DATASETS = Path(__file__).resolve().parent / "lm_eval_datasets.toml"
PUNKT = (
    "https://raw.githubusercontent.com/nltk/nltk_data/4f15a3d89eefe9748ec1c05be495d91289197155"
    "/packages/tokenizers/punkt_tab.zip",
    "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
)
TOKENIZER = "tokenizer"  # a folder of the harness's working directory
CHAT = "/v1/chat/completions"


@dataclass(frozen=True)
class Group:
    """Tasks that one run of the harness asks alike. `thinking` is the request's `chat_template_kwargs`."""

    tasks: tuple[str, ...]
    thinking: dict[str, Any] | None = None
    generation: dict[str, Any] = field(default_factory=dict)
    limit: int | None = None
    fewshot: int | None = None
    multiturn: bool = False


# `until` replaces the tasks' own stop strings: the server also looks for them in the thinking, where MMLU-Pro's
# "Question:" would end the answer before it begins
SAMPLED = {"do_sample": True, "max_gen_toks": 16384, "temperature": 0.6, "top_p": 0.95, "until": "<|im_end|>"}
HIGH = {"reasoning_effort": "high"}
# IFEval's own limit, for GSM8K and MGSM too: they set none, and the harness's default of 256 cuts off many answers
CHAT_GENERATION = {"max_gen_toks": 1280, "temperature": 0}
GROUPS = {
    "loglikelihood": Group(("mmlu", "arc_challenge", "hellaswag", "winogrande", "belebele_deu_Latn")),
    "chat": Group(("gsm8k", "ifeval", "mgsm_native_cot_de"), suite.THINKING_OFF, CHAT_GENERATION, multiturn=True),
    "gpqa": Group(("gpqa_diamond_cot_zeroshot",), HIGH, SAMPLED),
    "mmlu_pro": Group(("mmlu_pro",), HIGH, SAMPLED, limit=100, fewshot=0),
}


class Thinking(suite.Hooks):
    def __init__(self, kwargs: dict[str, Any] | None, tokens: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.tokens = json.dumps(tokens).encode()

    def answer(self, path: str) -> bytes | None:
        return self.tokens if path.rstrip("/").endswith("/tokenizer_info") else None

    def request(self, path: str, body: bytes) -> bytes:
        if path != CHAT or self.kwargs is None:
            return body
        return json.dumps(json.loads(body) | {"chat_template_kwargs": self.kwargs}).encode()


def fetch_datasets(work: Path) -> dict[str, str]:
    """Lays the pinned datasets out under `work`, where `datasets` finds them by name; returns their revisions."""
    pins = tomllib.loads(DATASETS.read_text(encoding="utf-8"))
    for repo, pin in pins.items():
        suite.log(f"checking the dataset {repo}")
        for path, sha256 in pin["files"].items():
            target = work / repo / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(suite.fetch_hub(repo, pin["revision"], path, sha256, "dataset"))
        if "config" in pin:
            files = [{"split": split, "path": path} for split, path in pin["splits"].items()]
            config = {"configs": [{"config_name": pin["config"], "data_files": files}]}
            # overrides the card's list of configurations; JSON is YAML
            (work / repo / ".huggingface.yaml").write_text(json.dumps(config), encoding="utf-8")
    return {repo: pin["revision"] for repo, pin in pins.items()}


def fetch_punkt(target: Path) -> None:
    with zipfile.ZipFile(suite.fetch(*PUNKT)) as z:
        z.extractall(target / "tokenizers")


def special_tokens(tokenizer: Path) -> dict[str, Any]:
    config = json.loads((tokenizer / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokens = {name: config.get(name) for name in ("bos_token", "eos_token", "pad_token")}
    if not isinstance(tokens["eos_token"], str):
        raise MalformedInput("tokenizer-compat/tokenizer_config.json names no eos_token")
    return tokens


def limit(group: Group, run_limit: int | None) -> int | None:
    limits = [n for n in (group.limit, run_limit) if n is not None]
    return min(limits, default=None)


def harness(group: Group, base: str, served: str, out: Path, run_limit: int | None) -> list[str]:
    """The harness's arguments for one group, against the proxy at `base`."""
    model_args = [f"model={served}", "max_retries=3", f"timeout={suite.REQUEST_TIMEOUT}"]
    argv = ["lm_eval", "--tasks", ",".join(group.tasks), "--log_samples", "--seed", SEEDS, "--output_path", str(out)]
    if group.thinking is None:
        model_args += [f"base_url={base}/v1/completions", "tokenizer_backend=huggingface", f"tokenizer={TOKENIZER}"]
        # four batches of eight prompts at once; the longest prompt is far below the length limit
        model_args += ["num_concurrent=4", "max_length=8192"]
        argv += ["--model", "local-completions", "--batch_size", "8"]
    else:
        model_args += [f"base_url={base}{CHAT}", f"num_concurrent={suite.CONCURRENCY}"]
        argv += ["--model", "local-chat-completions", "--apply_chat_template"]
        argv += ["--gen_kwargs", ",".join(f"{name}={value}" for name, value in group.generation.items())]
    if group.multiturn:
        argv.append("--fewshot_as_multiturn")
    if group.fewshot is not None:
        argv += ["--num_fewshot", str(group.fewshot)]
    if (items := limit(group, run_limit)) is not None:
        argv += ["--limit", str(items)]
    return [*argv, "--model_args", ",".join(model_args)]


def described(group: Group) -> dict[str, Any]:
    """What a record says of a group; the shots and the items per task are in the harness's own results."""
    return {
        "chat": group.thinking is not None,
        "limit": group.limit,
        "sampling": group.generation,
        "tasks": list(group.tasks),
        "thinking": group.thinking,
    }


def main(args: argparse.Namespace) -> None:
    run = suite.start(args)
    with tempfile.TemporaryDirectory(dir=suite.cache()) as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        revisions = fetch_datasets(work)
        tokenizer = suite.fetch_tokenizer(work / TOKENIZER)
        fetch_punkt(Path(tmp) / "nltk")
        env = {
            "HF_DATASETS_CACHE": f"{tmp}/datasets",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HOME": f"{tmp}/hf",
            "HF_HUB_OFFLINE": "1",
            "NLTK_DATA": f"{tmp}/nltk",
            "OPENAI_API_KEY": "none",
        }
        tokens = special_tokens(work / TOKENIZER)
        for name, group in GROUPS.items():
            suite.log(f"running {name}: {', '.join(group.tasks)}")
            with suite.Proxy(run.endpoint, Thinking(group.thinking, tokens)) as proxy:
                argv = harness(group, proxy.base, run.served, run.tool / name, run.limit)
                suite.execute(suite.isolated(PACKAGES, *argv), run.tool / f"{name}.log", work, env)
    settings = {
        "datasets": revisions,
        "groups": {name: described(group) for name, group in GROUPS.items()},
        "packages_as_of": suite.PACKAGES_AS_OF,
        "seeds": SEEDS,
        "tokenizer": tokenizer,
    }
    tool = {name.partition("[")[0]: version for name, version in PACKAGES.items()}
    suite.finish(run, "lm_eval", tool, settings)


if __name__ == "__main__":
    sys.exit(suite.main(main, suite.parser(__doc__)))
