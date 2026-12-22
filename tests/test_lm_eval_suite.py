"""R-26: the lm-evaluation-harness suite against a stub endpoint and a stub harness."""

import json
import shutil
import tomllib
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lm_eval_suite
import pytest
import suite
from stub_endpoint import StubEndpoint
from support import SAMBIT, suite_arguments

from checkpointsmith import results
from checkpointsmith.errors import MalformedInput
from checkpointsmith.recipe import REVISION, SHA256

FIXTURE = Path(__file__).parent / "fixtures" / "results" / "lm_eval"
TOKENS = {"bos_token": None, "eos_token": "<eos>", "pad_token": "<pad>"}


def option(argv: Sequence[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def model_args(argv: Sequence[str]) -> dict[str, str]:
    return dict(part.split("=", 1) for part in (option(argv, "--model_args") or "").split(","))


class Harness:
    """Stands in for `suite.execute`: asks the endpoint once per run and leaves the fixture's files."""

    def __init__(self) -> None:
        self.runs: dict[str, list[str]] = {}
        self.datasets: set[str] = set()

    def __call__(self, argv: Sequence[str], logfile: Path, cwd: Path, env: Mapping[str, str]) -> None:
        group = logfile.stem
        self.runs[group] = argv[argv.index("lm_eval") :]
        assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"
        assert (Path(env["NLTK_DATA"]) / "tokenizers" / "punkt_tab" / "made-up").is_file()
        self.datasets = {str(path.relative_to(cwd).parent) for path in cwd.glob("*/*/README.md")}
        arguments = model_args(argv)
        assert (cwd / arguments.get("tokenizer", ".")).is_dir()
        body = {"model": arguments["model"], "messages": [], "prompt": [[1, 2]], "group": group}
        request = urllib.request.Request(arguments["base_url"], json.dumps(body).encode())
        urllib.request.urlopen(request).close()
        with urllib.request.urlopen(f"{arguments['base_url'].split('/v1')[0]}/tokenizer_info") as answer:
            assert json.loads(answer.read()) == TOKENS
        shutil.copytree(FIXTURE / "tool" / group, option(argv, "--output_path") or "")


@pytest.fixture
def harness(checkout: Path, downloads: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    (tmp_path / "zip" / "punkt_tab").mkdir(parents=True)
    (tmp_path / "zip" / "punkt_tab" / "made-up").touch()
    downloads["punkt_tab.zip"] = Path(
        shutil.make_archive(str(tmp_path / "punkt"), "zip", tmp_path / "zip")
    ).read_bytes()
    downloads["tokenizer_config.json"] = json.dumps(TOKENS | {"chat_template": "made up"}).encode()
    stub = Harness()
    monkeypatch.setattr(suite, "execute", stub)
    return stub


def run(out: Path, *extra: str) -> StubEndpoint:
    with StubEndpoint() as endpoint:
        argv = suite_arguments(endpoint.base, out, *extra)
        assert suite.main(lm_eval_suite.main, suite.parser(None), argv) == 0
    return endpoint


def test_asks_each_group_of_tasks_as_the_record_states(harness: Harness, tmp_path: Path) -> None:
    endpoint = run(tmp_path / "out")
    assert list(harness.runs) == ["loglikelihood", "chat", "gpqa", "mmlu_pro"]
    tasks = {task for argv in harness.runs.values() for task in (option(argv, "--tasks") or "").split(",")}
    assert tasks == set(results.LM_EVAL_SCORES)
    for argv in harness.runs.values():
        assert option(argv, "--seed") == "0,1234,1234,1234" and "--log_samples" in argv
    plain, chat, gpqa, pro = harness.runs.values()
    assert option(plain, "--model") == "local-completions" and "--apply_chat_template" not in plain
    assert model_args(plain)["tokenizer_backend"] == "huggingface"
    for argv in (chat, gpqa, pro):
        assert option(argv, "--model") == "local-chat-completions" and "--apply_chat_template" in argv
        assert model_args(argv)["num_concurrent"] == "16"
    assert option(chat, "--gen_kwargs") == "max_gen_toks=1280,temperature=0" and "--fewshot_as_multiturn" in chat
    sampled = "do_sample=True,max_gen_toks=16384,temperature=0.6,top_p=0.95,until=<|im_end|>"
    assert option(gpqa, "--gen_kwargs") == option(pro, "--gen_kwargs") == sampled
    assert (option(pro, "--num_fewshot"), option(pro, "--limit")) == ("0", "100")
    assert option(plain, "--limit") is option(chat, "--limit") is option(gpqa, "--limit") is None
    sent = {body["group"]: (path, body) for path, _, body in endpoint.requests}
    assert {group: path for group, (path, _) in sent.items()} == {
        "loglikelihood": "/v1/completions",
        "chat": "/v1/chat/completions",
        "gpqa": "/v1/chat/completions",
        "mmlu_pro": "/v1/chat/completions",
    }
    thinking = {group: body.get("chat_template_kwargs") for group, (_, body) in sent.items()}
    high = {"reasoning_effort": "high"}
    assert thinking == {"loglikelihood": None, "chat": {"enable_thinking": False}, "gpqa": high, "mmlu_pro": high}


def test_leaves_the_harnesss_files_unchanged_beside_a_record_that_reads_back(harness: Harness, tmp_path: Path) -> None:
    run(tmp_path / "out")
    for path in (FIXTURE / "tool").rglob("*.json*"):
        assert (tmp_path / "out" / "tool" / path.relative_to(FIXTURE / "tool")).read_bytes() == path.read_bytes()
    read = results.read(tmp_path / "out", suite.known_models())
    assert read.tool == {"lm-eval": "0.4.13", "transformers": "5.27.1"}
    assert read.settings["tokenizer"] == {"repo": SAMBIT[0], "revision": SAMBIT[1]}
    assert set(read.settings["datasets"]) == harness.datasets == set(tomllib.loads(lm_eval_suite.DATASETS.read_text()))


def test_a_limit_never_raises_the_groups_own(harness: Harness, tmp_path: Path) -> None:
    run(tmp_path / "low", "--limit", "2")
    assert {option(argv, "--limit") for argv in harness.runs.values()} == {"2"}
    run(tmp_path / "high", "--limit", "500")
    assert [option(argv, "--limit") for argv in harness.runs.values()] == ["500", "500", "500", "100"]


def test_the_proxy_adds_only_the_thinking_switch_to_a_chat_request() -> None:
    hooks = lm_eval_suite.Thinking({"enable_thinking": False}, TOKENS)
    body = {"model": "m", "messages": [{"role": "user", "content": "ä"}], "temperature": 0.6, "stop": ["\n"], "seed": 1}
    changed = json.loads(hooks.request("/v1/chat/completions", json.dumps(body).encode()))
    assert changed.pop("chat_template_kwargs") == {"enable_thinking": False}
    assert changed == body
    untouched = b'{"prompt" : [1]}'
    assert hooks.request("/v1/completions", untouched) is untouched
    assert hooks.answer("/v1/models") is None


def test_refuses_a_tokenizer_without_an_end_token(tmp_path: Path) -> None:
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(MalformedInput, match="names no eos_token"):
        lm_eval_suite.special_tokens(tmp_path)


def test_every_dataset_file_is_pinned() -> None:
    pins = tomllib.loads(lm_eval_suite.DATASETS.read_text())
    for repo, pin in pins.items():
        assert REVISION.fullmatch(pin["revision"]), repo
        assert pin["files"] and all(SHA256.fullmatch(digest) for digest in pin["files"].values())


def test_offers_datasets_only_the_configuration_whose_files_are_there(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: dict[str, Any] = {}

    def look(argv: Sequence[str], logfile: Path, cwd: Path, env: Mapping[str, str]) -> None:
        for path in cwd.glob("*/*/.huggingface.yaml"):
            (config,) = json.loads(path.read_text())["configs"]
            patterns = [entry["path"] for entry in config["data_files"]]
            assert all(list(path.parent.glob(pattern)) for pattern in patterns)
            configs[str(path.parent.relative_to(cwd))] = config["config_name"]
        harness(argv, logfile, cwd, env)

    monkeypatch.setattr(suite, "execute", look)
    run(tmp_path / "out")
    assert configs == {
        "Idavidrein/gpqa": "gpqa_diamond",
        "allenai/winogrande": "winogrande_xl",
        "facebook/belebele": "deu_Latn",
        "juletxara/mgsm": "de",
    }
