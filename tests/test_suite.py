"""R-30, R-17: what every suite checks before it runs, the downloads, the isolated tools, the record and the proxy."""

import argparse
import http.client
import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import suite
from stub_endpoint import StubEndpoint
from support import SAMBIT, git, sha256, suite_arguments

from checkpointsmith import results
from checkpointsmith.errors import EnvironmentFailure, Failure, UsageError

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted([*(ROOT / "scripts").glob("*_suite.py"), ROOT / "scripts" / "mtp_bench.py", ROOT / "scripts/suite.py"])
SCRIPTS += sorted((ROOT / "scripts" / "isolated").glob("*.py"))
PUBLISHED = "Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4"
RECIPE = "recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml"


def parse(*argv: str) -> argparse.Namespace:
    return suite.parser("A suite.").parse_args(argv)


def begin(base: str, out: Path, *extra: str) -> suite.Run:
    return suite.start(parse(*suite_arguments(base, out, *extra)))


def named(base: str, out: Path, *model: str) -> list[str]:
    return [base, "--served-name", "stub-model", "--model", *model, "--out", str(out)]


def test_checks_the_endpoint_and_starts_the_output_directory(checkout: Path, tmp_path: Path) -> None:
    with StubEndpoint() as endpoint:
        run = begin(f"{endpoint.base}/v1/", tmp_path / "a result", "--limit", "3")
    assert (run.endpoint, run.server, run.limit) == (endpoint.base, "0.1.dev1+gabcdef0", 3)
    assert run.model == {"id": SAMBIT[0], "revision": SAMBIT[1]}
    assert run.checkpointsmith == "v9.9.9"
    assert run.tool.is_dir() and not list(run.tool.iterdir())


def test_refuses_a_name_the_endpoint_does_not_serve(checkout: Path, tmp_path: Path) -> None:
    argv = suite_arguments("", tmp_path / "out")
    argv[argv.index("stub-model")] = "another"
    with StubEndpoint() as endpoint:
        argv[0] = endpoint.base
        with pytest.raises(Failure, match="serves no model of that name") as refusal:
            suite.start(parse(*argv))
    assert endpoint.base not in str(refusal.value) and "stub-model" not in str(refusal.value)
    assert not (tmp_path / "out").exists()


def test_an_endpoint_that_does_not_answer_is_an_environment_failure(checkout: Path, tmp_path: Path) -> None:
    with pytest.raises(EnvironmentFailure, match="does not answer /v1/models") as refusal:
        begin("http://127.0.0.1:9/made-up-path", tmp_path / "out")
    assert "127.0.0.1" not in str(refusal.value) and "made-up-path" not in str(refusal.value)
    with pytest.raises(UsageError, match="not an http or https URL"):
        begin("127.0.0.1:9", tmp_path / "out")


@pytest.mark.parametrize(
    ("answers", "failure", "problem"),
    [
        ({}, EnvironmentFailure, "answers /v1/models with status 404"),
        ({"/v1/models": b"<html>"}, Failure, "answer to /v1/models is not JSON"),
        ({"/v1/models": b"[]"}, Failure, "does not answer as a vLLM server"),
        ({"/version": b"{}"}, Failure, "does not answer as a vLLM server"),
        ({"/version": b'{"version": "http://127.0.0.1"}'}, Failure, "a server version of an unknown form"),
    ],
)
def test_refuses_an_endpoint_that_is_no_vllm_server(
    checkout: Path, tmp_path: Path, answers: dict[str, bytes], failure: type[Failure], problem: str
) -> None:
    defaults = {"/v1/models": b'{"data": [{"id": "stub-model"}]}', "/version": b'{"version": "0.32.0"}'}

    class Other(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = (defaults | answers).get(self.path) if answers else None
            self.send_response(200 if body else 404)
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    with pytest.raises(failure, match=problem):
        begin(f"http://127.0.0.1:{server.server_address[1]}", tmp_path / "out")
    server.shutdown()


def test_refuses_recipes_that_pin_two_revisions_of_a_source(checkout: Path) -> None:
    recipe = checkout / RECIPE
    recipe.write_text(recipe.read_text().replace(SAMBIT[1], "0" * 40))
    with pytest.raises(Failure, match=f"two revisions of {SAMBIT[0]}"):
        suite.known_models()


def test_refuses_a_directory_that_is_no_checkout(checkout: Path, tmp_path: Path) -> None:
    (checkout / ".git").rename(tmp_path / "moved")
    with pytest.raises(Failure, match="git status failed in the checkout"):
        begin("http://127.0.0.1:9", tmp_path / "out")


def test_refuses_a_checkout_with_uncommitted_changes(checkout: Path, tmp_path: Path) -> None:
    (checkout / "note").touch()
    with StubEndpoint() as endpoint, pytest.raises(Failure, match="uncommitted changes"):
        begin(endpoint.base, tmp_path / "out")


@pytest.mark.parametrize("tag", ["v10.0.0-rc1", "mine"])
def test_names_the_checkout_by_its_release_tags_only(checkout: Path, tmp_path: Path, tag: str) -> None:
    git(checkout, "commit", "--allow-empty", "-qm", "test: more work")
    git(checkout, "tag", tag)
    with StubEndpoint() as endpoint:
        assert re.fullmatch(r"v9\.9\.9-1-g[0-9a-f]+", begin(endpoint.base, tmp_path / "out").checkpointsmith)
        git(checkout, "tag", "-d", "v9.9.9")
        name = begin(endpoint.base, tmp_path / "another").checkpointsmith
    assert git(checkout, "rev-parse", "HEAD").startswith(name)


def test_refuses_before_the_run_a_version_no_record_may_hold(checkout: Path, tmp_path: Path) -> None:
    git(checkout, "tag", "-d", "v9.9.9")
    git(checkout, "tag", "v9.9.9beta")
    with pytest.raises(Failure, match="not of the form vX.Y.Z"):
        begin("http://127.0.0.1:9", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_output_directory_in_the_checkout_must_be_ignored_by_git(checkout: Path) -> None:
    (checkout / ".git" / "info" / "exclude").write_text("ignored/\n")
    with StubEndpoint() as endpoint:
        for out in (checkout, checkout / "results" / "lcb"):
            with pytest.raises(UsageError, match="--out: in the checkout"):
                begin(endpoint.base, out)
        assert not (checkout / "results").exists()
        begin(endpoint.base, checkout / "ignored" / "lcb").lock.close()
        begin(endpoint.base, checkout / "ignored" / "lcb")


@pytest.mark.parametrize(
    ("model", "problem"),
    [
        ([SAMBIT[0], "--revision", "0488090"], "--revision: not 40"),
        ([SAMBIT[0], "--revision", "0" * 40], "--revision: the recipes pin"),
        ([SAMBIT[0], "--commit", SAMBIT[1]], "--commit: only for a recipe's name"),
        (["example/other", "--revision", "0" * 40], "--model: neither"),
        ([PUBLISHED, "--commit", "HEAD"], "--commit: not 40"),
        ([PUBLISHED, "--commit", "0" * 40], "--commit: this checkout has no commit"),
    ],
)
def test_refuses_a_model_whose_origin_is_not_clear(
    checkout: Path, tmp_path: Path, model: list[str], problem: str
) -> None:
    with StubEndpoint() as endpoint, pytest.raises(Failure, match=problem):
        suite.start(parse(*named(endpoint.base, tmp_path / "out", *model)))


def test_a_model_takes_a_revision_or_a_commit_and_not_both(tmp_path: Path) -> None:
    for pins in ([], ["--revision", "0" * 40, "--commit", "0" * 40]):
        with pytest.raises(SystemExit):
            parse(*named("http://127.0.0.1:9", tmp_path, PUBLISHED, *pins))


def test_a_commit_must_hold_the_recipe_locked(checkout: Path, tmp_path: Path) -> None:
    locked = git(checkout, "rev-parse", "HEAD").strip()
    recipe = checkout / RECIPE
    recipe.write_text(re.sub(r"(?ms)^\[outputs\].*", "", recipe.read_text()))
    git(checkout, "commit", "-qam", "test: unlock the recipe")
    unlocked = git(checkout, "rev-parse", "HEAD").strip()
    git(checkout, "rm", "-q", RECIPE)
    git(checkout, "commit", "-qm", "test: remove the recipe")
    without = git(checkout, "rev-parse", "HEAD").strip()
    git(checkout, "revert", "--no-edit", "HEAD")
    with StubEndpoint() as endpoint:

        def started(commit: str) -> suite.Run:
            return suite.start(parse(*named(endpoint.base, tmp_path / "out", PUBLISHED, "--commit", commit)))

        assert started(locked).model == {"id": PUBLISHED, "commit": locked}
        with pytest.raises(Failure, match="is not locked at"):
            started(unlocked)
        with pytest.raises(Failure, match="no recipe is called"):
            started(without)
        tree = git(checkout, "rev-parse", "HEAD^{tree}").strip()
        git(checkout, "tag", "-am", "made up", "v9.9.10")
        annotated = git(checkout, "rev-parse", "v9.9.10").strip()
        git(checkout, "checkout", "-q", "--orphan", "anew", locked)
        git(checkout, "commit", "-qm", "test: start over")
        for elsewhere in (tree, annotated, locked):  # the clone still holds all three
            with pytest.raises(Failure, match="has no commit"):
                started(elsewhere)


def test_never_overwrites_a_result_and_starts_only_its_own_leftovers_anew(checkout: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "tool").mkdir(parents=True)
    (out / "tool" / "notes").touch()
    with StubEndpoint() as endpoint:
        with pytest.raises(UsageError, match="that no suite left there"):
            begin(endpoint.base, out)
        assert (out / "tool" / "notes").exists()
        run = begin(endpoint.base, tmp_path / "other")
        (run.tool / "half").touch()
        run.lock.close()  # as when its process ends
        assert not list(begin(endpoint.base, tmp_path / "other").tool.iterdir())
        (out / "record.json").touch()
        with pytest.raises(UsageError, match="holds a finished result"):
            begin(endpoint.base, out)


def test_refuses_a_directory_another_run_is_writing_to(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with StubEndpoint() as endpoint:
        run = begin(endpoint.base, tmp_path / "out")
        (run.tool / "half").touch()
        with pytest.raises(EnvironmentFailure, match="another run is writing there"):
            begin(endpoint.base, tmp_path / "out")
        assert (run.tool / "half").exists()

        claim = suite._claim

        def finished_just_before(out: Path) -> Any:
            (out / "record.json").touch()
            run.lock.close()
            return claim(out)

        monkeypatch.setattr(suite, "_claim", finished_just_before)
        with pytest.raises(UsageError, match="holds a finished result"):
            begin(endpoint.base, tmp_path / "out")
        assert (run.tool / "half").exists()


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_refuses_a_limit_below_one(checkout: Path, tmp_path: Path, limit: str) -> None:
    with pytest.raises(UsageError, match="--limit"):
        begin("http://127.0.0.1:9", tmp_path / "out", "--limit", limit)


def test_a_download_is_checked_kept_and_not_fetched_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "data.bin"
    source.write_bytes(b"made up")
    with pytest.raises(Failure, match=r"data\.bin: its sha256 is not the pinned one"):
        suite.fetch(source.as_uri(), sha256(b"other"))
    assert not list(suite.cache().iterdir())
    kept = suite.fetch(source.as_uri(), sha256(b"made up"))
    source.unlink()
    assert suite.fetch(source.as_uri(), sha256(b"made up")) == kept
    kept.write_bytes(b"damaged")
    with pytest.raises(EnvironmentFailure, match="download failed"):  # it asks again rather than use the file
        suite.fetch(source.as_uri(), sha256(b"made up"))


def test_a_hub_file_with_another_sha256_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "f").write_bytes(b"made up")
    monkeypatch.setattr(suite, "hf_hub_download", lambda *_, **__: str(tmp_path / "f"))
    assert suite.fetch_hub("a/b", "0" * 40, "f", sha256(b"made up"), "model") == tmp_path / "f"
    with pytest.raises(Failure, match="a/b: f: its sha256 is not the pinned one"):
        suite.fetch_hub("a/b", "0" * 40, "f", sha256(b"other"), "model")


def test_a_hub_file_out_of_reach_is_an_environment_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def gated(*_: object, **__: object) -> str:
        raise PermissionError("made up, with a path")

    monkeypatch.setattr(suite, "hf_hub_download", gated)
    with pytest.raises(EnvironmentFailure) as failure:
        suite.fetch_hub("a/b", "0" * 40, "f", "0" * 64, "dataset")
    assert str(failure.value) == "a/b: fetching f failed (PermissionError)"


def test_the_tokenizer_comes_from_the_base_source_as_the_recipe_pins_it(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []

    def fetched(repo: str, revision: str, path: str, sha256: str, repo_type: str) -> Path:
        asked.append((repo, revision, path, len(sha256), repo_type))
        (tmp_path / "f").touch()
        return tmp_path / "f"

    monkeypatch.setattr(suite, "fetch_hub", fetched)
    assert suite.fetch_tokenizer(tmp_path / "tokenizer") == {"repo": SAMBIT[0], "revision": SAMBIT[1]}
    assert {entry[:2] + entry[3:] for entry in asked} == {(*SAMBIT, 64, "model")}
    assert {"tokenizer.json", "tokenizer_config.json"} <= {path.name for path in (tmp_path / "tokenizer").iterdir()}


def test_refuses_recipes_without_a_tokenizer_to_borrow(checkout: Path) -> None:
    for recipe in (checkout / "recipes").glob("*.toml"):
        recipe.write_text(recipe.read_text().replace("tokenizer-compat/tokenizer.json", "tokenizer-compat/other.json"))
    with pytest.raises(Failure, match="no recipe source carries"):
        suite.tokenizer_source()


def test_a_tool_runs_in_an_isolated_environment_at_pinned_versions() -> None:
    command = suite.isolated({"a[b]": "1.2", "c": "3"}, "tool", "--flag")
    assert command[:2] == ["uv", "run"] and {"--isolated", "--no-project"} <= set(command)
    assert command[command.index("--exclude-newer") + 1].startswith(suite.PACKAGES_AS_OF)
    assert [command[i + 1] for i, part in enumerate(command) if part == "--with"] == ["a[b]==1.2", "c==3"]
    assert command[command.index("--") + 1 :] == ["tool", "--flag"]


def test_a_tool_sees_no_credentials_and_its_failure_names_only_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HF_TOKEN", "OPENAI_BASE_URL", "AWS_SECRET_ACCESS_KEY", "DB_PASSWORD", "GH_PAT", "SSH_AUTH_SOCK"):
        monkeypatch.setenv(name, "made up")
    script = "import json, os; print(json.dumps(dict(os.environ)))"
    suite.execute([sys.executable, "-c", script], tmp_path / "tool.log", tmp_path, {"OPENAI_API_KEY": "none"})
    seen = json.loads((tmp_path / "tool.log").read_text())
    assert "made up" not in seen.values() and seen["OPENAI_API_KEY"] == "none" and "PATH" in seen
    with pytest.raises(EnvironmentFailure) as failure:
        suite.execute([sys.executable, "-c", "raise SystemExit(7)"], tmp_path / "tool.log", tmp_path)
    assert str(failure.value) == "the tool failed with exit 7; see tool/tool.log in --out"
    with pytest.raises(EnvironmentFailure, match=r"no-such-tool did not start \(FileNotFoundError\)"):
        suite.execute([str(tmp_path / "no-such-tool")], tmp_path / "tool.log", tmp_path)


def test_writes_the_record_last_and_only_for_files_that_read_back(checkout: Path, tmp_path: Path) -> None:
    settings = {"sampling": {"seed": 1}}
    with StubEndpoint() as endpoint:
        run = begin(endpoint.base, tmp_path / "out")
    with pytest.raises(Failure, match=r"rows\.jsonl: missing"):
        suite.finish(run, "lcb", {"language-confusion": "0" * 40}, settings)
    assert not (run.out / "record.json").exists()
    row = {"task": "t", "source": "s", "language": "de", "row": 0, "skipped": False, "line": False, "word": False}
    (run.tool / "rows.jsonl").write_text(json.dumps(row))
    suite.finish(run, "lcb", {"language-confusion": "0" * 40}, settings)
    text = (run.out / "record.json").read_text()
    assert endpoint.base not in text and "stub-model" not in text and str(tmp_path) not in text
    assert results.read(run.out, run.known).checkpointsmith == "v9.9.9"
    assert sorted(path.name for path in run.out.iterdir()) == ["record.json", "tool"]


def test_a_refusal_ends_with_its_exit_code(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    def refuse(_: argparse.Namespace) -> None:
        raise EnvironmentFailure("made up")

    argv = suite_arguments("http://127.0.0.1:9", tmp_path)
    assert suite.main(refuse, suite.parser("A suite."), argv) == 3
    assert capsys.readouterr().err == "error: made up\n"


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_the_scripts_hold_no_cluster_tool_and_no_address(path: Path) -> None:
    text = path.read_text()
    assert not re.search(r"\b(kubectl|helm|argocd|talosctl|docker|systemctl|ssh)\b", text)
    hosts = {"127.0.0.1", "cotonoha-dic.s3-ap-northeast-1.amazonaws.com", "dl.fbaipublicfiles.com", "huggingface.co"}
    assert set(re.findall(r"https?://([^/\s\"'{:]+)", text)) <= hosts | {"raw.githubusercontent.com"}


@pytest.mark.parametrize("name", ["bfcl_suite", "lcb_suite", "lm_eval_suite", "mtp_bench"])
def test_every_suite_prints_its_command_line(name: str) -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{name}.py"), "--help"], capture_output=True, text=True, check=True
    )
    for option in ("ENDPOINT", "--served-name", "--model", "--revision", "--commit", "--out", "--limit"):
        assert option in done.stdout


class Capture(suite.Hooks):
    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, str], bytes]] = []

    def response(self, path: str, headers: Any, body: bytes) -> None:
        self.seen.append((path, dict(headers), body))


def post(base: str, body: bytes, headers: dict[str, str] | None = None) -> http.client.HTTPResponse:
    request = urllib.request.Request(f"{base}/v1/chat/completions", body, headers or {})
    return urllib.request.urlopen(request, timeout=30)


def test_the_proxy_changes_no_request_and_no_answer() -> None:
    body = b'{"messages" :  [{"content": "\\u00e4", "role": "user"}], "x": 1.0}'
    headers = {"Content-Type": "application/json", "X-Request-Id": "p-1", "Accept": "text/plain", "User-Agent": "u"}
    raw: list[Any] = []

    class Echo(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw.append((self.path, dict(self.headers.items()), self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response_only(201, "Made Up")
            self.send_header("X-Made-Up", "1")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    direct = f"http://127.0.0.1:{server.server_address[1]}"
    with suite.Proxy(direct, suite.Hooks()) as proxy:
        for base in (direct, proxy.base):
            with post(base, body, headers) as answer:
                raw.append((answer.status, answer.reason, answer.headers.items(), answer.read()))
    server.shutdown()
    (sent, answered), (sent_by_proxy, answered_by_proxy) = raw[:2], raw[2:]
    for request in (sent, sent_by_proxy):
        assert request[1].pop("Host") and request[1].pop("Connection", None) in (None, "close")
    assert sent == sent_by_proxy and sent[2] == body
    assert answered == answered_by_proxy


def test_the_proxy_passes_sixteen_streams_at_once_as_they_arrive() -> None:
    capture = Capture()
    with StubEndpoint(level=2) as endpoint, suite.Proxy(endpoint.base, capture) as proxy:

        def stream(number: int) -> tuple[bytes, float, float]:
            body = json.dumps({"messages": [{"role": "user", "content": str(number)}], "stream": True}).encode()
            start = time.perf_counter()
            with post(proxy.base, body, {"X-Request-Id": f"p-{number}"}) as answer:
                first = answer.readline()
                early = time.perf_counter() - start
                return first + answer.read(), early, time.perf_counter() - start

        with ThreadPoolExecutor(16) as pool:
            answers = list(pool.map(stream, range(64)))
    assert endpoint.most_active == 16
    assert sorted(headers["x-request-id"] for _, headers, _ in capture.seen) == sorted(f"p-{n}" for n in range(64))
    recorded = {headers["x-request-id"]: body for _, headers, body in capture.seen}
    assert all(recorded[f"p-{number}"] == answer for number, (answer, _, _) in enumerate(answers))
    longest = max(answers, key=lambda a: a[2])
    assert longest[1] < longest[2]


def test_the_proxy_passes_an_error_on_and_observes_no_answer() -> None:
    capture = Capture()
    with StubEndpoint(fail=lambda _: True) as endpoint, suite.Proxy(endpoint.base, capture) as proxy:
        with pytest.raises(urllib.error.HTTPError) as error:
            post(proxy.base, b'{"messages": []}')
        assert error.value.code == 500 and json.loads(error.value.read()) == {"error": "made up"}
    assert not capture.seen


def test_the_proxy_refuses_a_request_without_a_length() -> None:
    with StubEndpoint() as endpoint, suite.Proxy(endpoint.base, suite.Hooks()) as proxy:
        client = http.client.HTTPConnection(proxy.base.removeprefix("http://"))
        client.request("POST", "/v1/chat/completions", iter([b"{}"]))
        assert client.getresponse().status == 411
        client.close()
    assert not endpoint.requests


def test_the_proxy_reports_a_server_that_is_gone_without_its_address() -> None:
    with suite.Proxy("http://127.0.0.1:9", suite.Hooks()) as proxy, pytest.raises(urllib.error.HTTPError) as error:
        post(proxy.base, b"{}")
    assert error.value.code == 502 and b"127.0.0.1" not in error.value.read()


@pytest.mark.parametrize(
    "framing", [b"Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n", b"Content-Length: 9\r\n\r\nhello"]
)
def test_the_proxy_does_not_complete_an_answer_that_broke_off(framing: bytes) -> None:
    class Broken(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.wfile.write(b"HTTP/1.1 200 OK\r\n" + framing)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Broken)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    capture = Capture()
    with suite.Proxy(f"http://127.0.0.1:{server.server_address[1]}", capture) as proxy:
        with post(proxy.base, b"{}") as answer, pytest.raises(http.client.IncompleteRead):
            answer.read()
    server.shutdown()
    assert not capture.seen
