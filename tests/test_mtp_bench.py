"""R-29: the MTP benchmark against a stub endpoint, with a stand-in for vLLM's client as a real subprocess."""

import json
import shlex
import shutil
import sys
import urllib.request
from pathlib import Path

import mtp_bench
import pytest
import suite
from stub_endpoint import StubEndpoint
from support import suite_arguments

from checkpointsmith import results, stats
from checkpointsmith.errors import Failure

STUB = Path(__file__).resolve().parent / "stub_vllm.py"
VERSION = "0.1.dev1+gabcdef0"


@pytest.fixture
def prepared(checkout: Path, downloads: dict[str, bytes], tmp_path: Path) -> Path:
    """The serving file; the prompt sets hold 40 made-up questions each, and the client lies at a path with a space."""
    downloads["tokenizer_config.json"] = b"{}"
    for name, language in (("question.jsonl", "en"), ("question_de.jsonl", "de")):
        questions = [{"question_id": 81 + n, "turns": [f"{language} {n}\u2028", "unused"]} for n in range(40)]
        downloads[name] = "\n".join(json.dumps(q, ensure_ascii=False) for q in questions).encode()
    (tmp_path / "with space").mkdir()
    shutil.copy(STUB, tmp_path / "with space")
    (tmp_path / "serving.toml").write_text(f'vllm = "{VERSION}"\nargs = []\n')
    return tmp_path


def run(prepared: Path, endpoint: StubEndpoint, out: str = "out", *extra: str) -> int:
    client = shlex.join([sys.executable, str(prepared / "with space" / "stub_vllm.py")])
    options = ["--serving", str(prepared / "serving.toml"), "--level", "3", "--vllm", client, *extra]
    argv = suite_arguments(endpoint.base, prepared / out, *options)
    return suite.main(mtp_bench.main, mtp_bench.parser(), argv)


def test_a_pass_runs_both_prompt_sets_at_1_and_16_requests(prepared: Path) -> None:
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint) == 0
    assert endpoint.most_active == 16
    read = results.read(prepared / "out", suite.known_models())
    groups = ["mt-bench-german/1", "mt-bench-german/16", "mt-bench/1", "mt-bench/16"]
    assert sorted(read.items) == groups and all(len(read.items[group]) == 40 for group in groups)
    assert (read.tool, read.settings["level"], read.settings["sampled"]) == ({"vllm": VERSION}, 3, False)
    for path, _, body in endpoint.requests:
        assert path == "/v1/chat/completions" and "ignore_eos" not in body
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert (body["temperature"], body["max_completion_tokens"]) == (0.0, 256)
    text = (prepared / "out" / "record.json").read_text()
    assert endpoint.base not in text and "stub-model" not in text and str(prepared) not in text


def test_counts_belong_to_the_prompt_that_caused_them_at_16_requests(prepared: Path) -> None:
    """The stub's answer and counts follow from the prompt alone, so 1 and 16 concurrent requests must agree."""
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint) == 0
    read = results.read(prepared / "out", suite.known_models())
    one, many = read.items["mt-bench/1"], read.items["mt-bench/16"]
    assert list(one) == [str(81 + n) for n in range(40)]
    assert len({item.values["accepted"] for item in one.values()}) > 5
    for key in one:
        assert one[key].output == many[key].output
        for name in ("steps", "drafted", "accepted", "tokens"):
            assert one[key].values[name] == many[key].values[name]


@pytest.mark.parametrize("extra", [[], ["--sampled"]])
def test_a_pass_sends_one_warm_up_request_that_enters_no_count(
    prepared: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str]
) -> None:
    original = StubEndpoint.metrics
    looks: list[tuple[int, int]] = []

    def look(self: StubEndpoint) -> str:
        looks.append((len(self.requests), self.counters["drafts"]))
        return original(self)

    monkeypatch.setattr(StubEndpoint, "metrics", look)
    with StubEndpoint(level=3) as endpoint:
        endpoint.lag = 1  # the first look still misses the end of the warm-up
        assert run(prepared, endpoint, "out", *extra) == 0
    (_, headers, warm_up), *measured = endpoint.requests
    assert warm_up["messages"] == [{"role": "user", "content": mtp_bench.WARM_UP}]
    assert len(measured) == 4 * 40 and all(body["messages"] != warm_up["messages"] for _, _, body in measured)
    assert "x-request-id" not in {name.lower() for name in headers}
    for name in ("chat_template_kwargs", "max_completion_tokens", "model", "temperature"):
        assert warm_up[name] == measured[0][2][name]
    sent, counted = looks[0]
    assert sent == 1 and counted > 0  # the server has answered it before anyone looks at the counters
    read = results.read(prepared / "out", suite.known_models())
    steps = sum(item.values["steps"] for group in read.items.values() for item in group.values())
    assert steps == endpoint.counters["drafts"] - counted
    assert read.settings["warm_up_requests"] == 1


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        (None, "status 500"),
        ({"choices": []}, "an answer without a message"),
        ({"choices": [{"message": {"content": ""}}]}, "an empty answer"),
    ],
)
def test_a_failed_warm_up_stops_the_pass(
    prepared: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: dict[str, object] | None,
    problem: str,
) -> None:
    monkeypatch.setattr(StubEndpoint, "chat", lambda self, body: answer)
    with StubEndpoint(level=3, fail=lambda body: answer is None) as endpoint:
        assert run(prepared, endpoint) == 3
    assert f"the warm-up request failed ({problem})" in capsys.readouterr().err
    assert len(endpoint.requests) == 1
    assert not (prepared / "out" / "record.json").exists()


def test_a_repeated_pass_pairs_and_another_level_or_a_sampled_pass_does_not(prepared: Path) -> None:
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint, "a") == run(prepared, endpoint, "b") == 0
        assert run(prepared, endpoint, "sampled", "--sampled") == 0
        assert endpoint.requests[-1][2]["temperature"] == 0.6
    a, b, sampled = (results.read(prepared / name, suite.known_models()) for name in ("a", "b", "sampled"))
    assert stats.differing_outputs(*stats.pair(a, b), "mt-bench/16") == 0
    with pytest.raises(stats.Failure, match="settings.sampled"):
        stats.pair(a, sampled)


def test_everything_the_client_reads_or_writes_lies_under_out(prepared: Path) -> None:
    argv = mtp_bench.bench_arguments("http://127.0.0.1:1", "m", prepared, "mt-bench", 80, 16, mtp_bench.SAMPLED)
    options = {name: argv[i + 1] for i, name in enumerate(argv[:-1]) if name.startswith("--")}
    paths = {
        name: value for name, value in options.items() if name in ("--tokenizer", "--dataset-path", "--result-dir")
    }
    assert len(paths) == 3 and all(Path(path).is_relative_to(prepared) for path in paths.values())
    assert options["--dataset-name"] == "custom" and "--ignore-eos" not in argv
    assert {"--disable-shuffle", "--no-oversample", "--save-detailed"} <= set(argv)
    assert (options["--temperature"], options["--top-p"], options["--custom-output-len"]) == ("0.6", "0.95", "256")


def test_refuses_a_client_of_another_version(
    prepared: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STUB_VLLM_VERSION", "0.32.0")
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint) == 1
    assert f"the client is not vLLM {VERSION}" in capsys.readouterr().err
    assert not endpoint.requests


@pytest.mark.parametrize(
    ("command", "problem", "code"),
    [
        ("", "an empty command", 2),
        ("'", "not a command", 2),
        ("no-such-client", "the command did not start", 3),
        ("false", "failed with exit 1", 3),
    ],
)
def test_refuses_a_client_command_that_does_not_run(
    prepared: Path, capsys: pytest.CaptureFixture[str], command: str, problem: str, code: int
) -> None:
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint, "out", "--vllm", command) == code
    assert problem in capsys.readouterr().err


def test_refuses_a_level_below_one_and_a_missing_serving_file(prepared: Path) -> None:
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint, "out", "--level", "0") == 2
        assert run(prepared, endpoint, "out", "--serving", str(prepared / "none.toml")) == 2


def test_refuses_a_bench_result_that_does_not_fit_the_prompts(tmp_path: Path) -> None:
    result = tmp_path / "x.bench.json"
    with pytest.raises(Failure, match="no result with texts"):
        mtp_bench.prompt_rows(["81"], "x-", {}, result)
    result.write_text('{"generated_texts": ["a", "b"]}')
    with pytest.raises(Failure, match="2 requests for 1 prompts"):
        mtp_bench.prompt_rows(["81"], "x-", {}, result)


@pytest.mark.parametrize("extra", [["--ignore-eos"], ["--dataset-name", "random"]])
def test_refuses_the_random_dataset_and_ignore_eos(prepared: Path, extra: list[str]) -> None:
    with StubEndpoint(level=3) as endpoint:
        with pytest.raises(SystemExit, match="2"):
            run(prepared, endpoint, "out", *extra)
        with pytest.raises(suite.UsageError, match="the suite chooses the dataset"):
            mtp_bench.client_command(shlex.join(["vllm", *extra]))
    assert not endpoint.requests


@pytest.mark.parametrize("serving", ["args = []", 'vllm = "latest"', "vllm = 1", "no toml"])
def test_refuses_a_serving_file_without_a_version(prepared: Path, serving: str) -> None:
    (prepared / "serving.toml").write_text(serving)
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint) == 1


def test_refuses_a_pass_with_other_traffic(
    prepared: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A request beside the client's reaches the counters and no recorded answer."""
    original = StubEndpoint.metrics
    looks = []

    def with_other_traffic(self: StubEndpoint) -> str:
        looks.append(1)
        if len(looks) == 4:  # between the client's two looks, each of which the recorder precedes with its own
            self.speculate(5, 4)
        return original(self)

    monkeypatch.setattr(StubEndpoint, "metrics", with_other_traffic)
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint) == 1
    assert "did it serve anything else?" in capsys.readouterr().err
    assert not (prepared / "out" / "record.json").exists()


def test_refuses_a_prompt_sent_twice(
    prepared: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STUB_VLLM_LOSE", "2")
    with StubEndpoint(level=3) as endpoint:
        assert run(prepared, endpoint) == 1
    assert "prompt 83 was answered 2 times, not once" in capsys.readouterr().err


def test_refuses_a_server_without_per_request_counts_or_at_another_level(
    prepared: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with StubEndpoint(level=0) as endpoint:
        assert run(prepared, endpoint, "none") == 1
    assert "--per-request-spec-decode-metrics summary" in capsys.readouterr().err
    with StubEndpoint(level=2) as endpoint:
        assert run(prepared, endpoint, "two") == 1
    assert "did not draft at MTP level 3" in capsys.readouterr().err


def test_waits_for_counters_that_lag_the_answers() -> None:
    with StubEndpoint(level=3) as endpoint:
        endpoint.speculate(7, 5)
        endpoint.lag = 1
        with suite.Proxy(endpoint.base, mtp_bench.Recorder(endpoint.base)) as proxy:
            assert 'num_drafts_total{engine="0"} 5.0' in read_text(f"{proxy.base}/metrics")
        endpoint.lag = 1
        assert 'num_drafts_total{engine="0"} 4.0' in read_text(f"{endpoint.base}/metrics")


def read_text(url: str) -> str:
    with urllib.request.urlopen(url) as answer:
        return answer.read().decode()


def test_reads_the_counts_of_a_streamed_and_of_a_whole_answer() -> None:
    counts = {"num_spec_steps": 4, "num_draft_tokens": 12, "num_accepted_draft_tokens": 5, "num_spec_tokens": 3}
    expected = {"steps": 4, "drafted": 12, "accepted": 5, "level": 3}
    last = json.dumps({"choices": [], "usage": {}, "metrics": {"speculative_decoding": counts}})
    streamed = f'data: {{"choices": [{{"delta": {{"content": "data: x"}}}}]}}\n\ndata: {last}\n\ndata: [DONE]\n\n'
    assert mtp_bench.recorded_counts(streamed.encode()) == expected
    assert mtp_bench.recorded_counts(last.encode()) == expected
    assert mtp_bench.recorded_counts(b'data: {"choices": [], "metrics": null}\n\ndata: [DONE]\n\n') is None
    assert mtp_bench.recorded_counts(b"not an answer") is None
