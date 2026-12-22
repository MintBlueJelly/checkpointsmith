"""What the evaluation suites share (ADR-0011, R-30): lm_eval_suite.py, bfcl_suite.py, lcb_suite.py, mtp_bench.py.

Every suite measures one served checkpoint and has this command line:

    uv run python scripts/<suite>.py ENDPOINT --served-name NAME --model ID (--revision SHA | --commit SHA)
        --out DIR [--limit N]

    ENDPOINT       base URL of a vLLM OpenAI-compatible server, without /v1
    --served-name  the name the server serves the checkpoint under; the suite checks it
    --model        the checkpoint's public id: a source of a recipe in recipes/, or a recipe's name
    --revision     its Hub revision, 40 characters; for a recipe's source the one the recipes pin
    --commit       instead, for a recipe's name: the commit of this repository, 40 characters, whose
                   locked recipe the served files match; HEAD or one of its ancestors
    --out          the output directory, outside the checkout or ignored by git there; a finished
                   result in it is never overwritten
    --limit        at most N items per task, category, language file or prompt set

A suite starts, stops and changes no server. It refuses a checkout with uncommitted changes, fetches every file
its tool would download and checks it against a sha256, runs the tool in an isolated environment at pinned
versions, and leaves in DIR the tool's own files unchanged under tool/, then record.json in the schema of
`checkpointsmith.results`. A run without record.json did not finish; the next one into the same DIR starts tool/
anew, and a second one beside it is refused. The record and the console name neither the endpoint nor the served
name; the tool's files and logs may.

Downloads are kept in $XDG_CACHE_HOME/checkpointsmith (default ~/.cache/checkpointsmith), those from the Hugging
Face Hub in its own cache. Exit codes: 0 finished, 1 refused, 2 wrong command line, 3 the network, the server
or the tool failed.
"""

import argparse
import fcntl
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any

from huggingface_hub import hf_hub_download

from checkpointsmith import recipe, results
from checkpointsmith.errors import EnvironmentFailure, Failure, UsageError
from checkpointsmith.hub import file_sha256
from checkpointsmith.recipe import REVISION
from checkpointsmith.stats import Result

ROOT = Path(__file__).resolve().parents[1]
ISOLATED = Path(__file__).resolve().parent / "isolated"
# The isolated environments resolve every dependency a tool does not pin itself as of this day.
PACKAGES_AS_OF = "2026-12-22"
SEED = 1234
# Stands in --out, locked, from the start of a run to its record: only then is tool/ there to be started anew.
UNFINISHED = "unfinished"
CONCURRENCY = 16
THINKING_OFF = {"enable_thinking": False}
REQUEST_TIMEOUT = 3600
# Names left out of the tools' environment: they need no credential, and BFCL executes the calls a model writes.
SECRET = re.compile(r"AUTH|COOKIE|CREDENTIAL|KEY|PASSW|SECRET|TOKEN|(^|_)PAT$|^OPENAI_", re.IGNORECASE)


@dataclass(frozen=True)
class Run:
    """One suite's checked command line, and what the endpoint and the checkout said."""

    endpoint: str
    served: str
    model: dict[str, str]
    out: Path
    limit: int | None
    server: str
    checkpointsmith: str
    known: dict[str, str | None]
    lock: IO[bytes]  # held as long as the run is

    @property
    def tool(self) -> Path:
        return self.out / results.TOOL


def log(message: str) -> None:
    print(message, flush=True)


def parser(doc: str | None) -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(description=(doc or "").split("\n\n")[0], allow_abbrev=False)
    made.add_argument("endpoint", metavar="ENDPOINT", help="base URL of the vLLM server, without /v1")
    made.add_argument("--served-name", required=True, metavar="NAME", help="the name the server serves it under")
    made.add_argument("--model", required=True, metavar="ID", help="a recipe's source or a recipe's name")
    pin = made.add_mutually_exclusive_group(required=True)
    pin.add_argument("--revision", metavar="SHA", help="the checkpoint's Hub revision")
    pin.add_argument("--commit", metavar="SHA", help="the commit whose locked recipe the served files match")
    made.add_argument("--out", required=True, type=Path, metavar="DIR", help="the output directory")
    made.add_argument("--limit", type=int, metavar="N", help="at most N items per task, category or file")
    return made


def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)
    if done.returncode:
        raise Failure(f"git {args[0]} failed in the checkout")
    return done.stdout


def version() -> str:
    """The checkout as `git describe` names it by its release tags, or its commit where it has none."""
    # Any other tag, such as a fork's own, makes a name that a record may not hold, which would show only once
    # the tool has run
    release = ["--match", "v[0-9]*.[0-9]*.[0-9]*", "--exclude", "*-*"]
    name = git("describe", "--tags", "--always", *release).strip()
    if not results.DESCRIBE.fullmatch(name):
        raise Failure("the checkout's nearest release tag is not of the form vX.Y.Z")
    return name


def known_models() -> dict[str, str | None]:
    return results.known_models(ROOT / "recipes")


def _locked_at(commit: str, name: str) -> None:
    """Refuses unless `commit` is in the checkout's history and the recipe called `name` is locked there."""
    # a clone also keeps commits that no branch holds any more, which nobody else could look up
    if commit not in git("rev-list", "HEAD").split():
        raise Failure(f"--commit: this checkout has no commit {commit} in its history")
    for path in git("ls-tree", "--name-only", commit, "recipes/").splitlines():
        if not path.endswith(".toml"):
            continue
        with tempfile.TemporaryDirectory(prefix="checkpointsmith-") as tmp:
            copy = Path(tmp) / Path(path).name
            copy.write_text(git("show", f"{commit}:{path}"), encoding="utf-8")
            loaded = recipe.load(copy)
        if loaded.name == name:
            if loaded.unlocked():
                raise Failure(f"--commit: the recipe {name} is not locked at {commit}")
            return
    raise Failure(f"--commit: no recipe is called {name} at {commit}")


def _model(args: argparse.Namespace, known: Mapping[str, str | None]) -> dict[str, str]:
    kind = "revision" if args.revision is not None else "commit"
    pin = getattr(args, kind)
    if not REVISION.fullmatch(pin):
        raise UsageError(f"--{kind}: not 40 lower-case hexadecimal characters")
    if args.model not in known:
        raise UsageError("--model: neither a source of a recipe in recipes/ nor a recipe's name")
    pinned = known[args.model]
    if kind == "commit":
        if pinned is not None:
            raise UsageError("--commit: only for a recipe's name; a recipe's source has a Hub revision")
        _locked_at(pin, args.model)
    elif pinned is not None and pin != pinned:
        raise UsageError(f"--revision: the recipes pin {args.model} at {pinned}")
    return {"id": args.model, kind: pin}


def _answer(endpoint: str, path: str) -> Any:
    try:
        with urllib.request.urlopen(endpoint + path, timeout=60) as response:  # noqa: S310 - http(s), checked by `start`
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise EnvironmentFailure(f"the endpoint answers {path} with status {error.code}") from None
    except (OSError, http.client.HTTPException) as error:
        raise EnvironmentFailure(f"the endpoint does not answer {path} ({error.__class__.__name__})") from None
    except ValueError:
        raise Failure(f"the endpoint's answer to {path} is not JSON") from None


def _dirties_checkout(out: Path) -> bool:
    """Whether git would list what a run writes to `out` as uncommitted, and so refuse every later run."""
    if not out.is_relative_to(ROOT):
        return False
    ignored = ["git", "-C", str(ROOT), "check-ignore", "--quiet", str(out / UNFINISHED)]
    return subprocess.run(ignored, capture_output=True, check=False).returncode != 0


def _claim(out: Path) -> IO[bytes]:
    """Creates `out` and locks its UNFINISHED; refused while another run holds it."""
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / UNFINISHED, "ab")  # the lock lasts until the file is closed
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise EnvironmentFailure("--out: another run is writing there") from None
    if (out / results.RECORD).exists():  # that run finished since `start` looked
        lock.close()
        (out / UNFINISHED).unlink(missing_ok=True)
        raise UsageError("--out: holds a finished result; name another directory")
    return lock


def start(args: argparse.Namespace) -> Run:
    """Checks everything that can be checked before a download or a request to the model, and clears `tool/`."""
    endpoint = args.endpoint.rstrip("/").removesuffix("/v1")
    if urllib.parse.urlsplit(endpoint).scheme not in ("http", "https"):
        raise UsageError("ENDPOINT: not an http or https URL")
    if args.limit is not None and args.limit < 1:
        raise UsageError("--limit: not a positive number")
    known = known_models()
    model = _model(args, known)
    out = args.out.resolve()
    if (out / results.RECORD).exists():
        raise UsageError("--out: holds a finished result; name another directory")
    if (out / results.TOOL).exists() and not (out / UNFINISHED).exists():
        raise UsageError("--out: holds a tool/ that no suite left there; name another directory")
    if _dirties_checkout(out):
        raise UsageError("--out: in the checkout, where git does not ignore it; name a directory outside")
    if git("status", "--porcelain"):
        raise Failure("the checkout has uncommitted changes, so a record could not name what ran")
    checkpointsmith = version()
    listed = _answer(endpoint, "/v1/models")
    try:
        names = {entry["id"] for entry in listed["data"]}
        server = _answer(endpoint, "/version")["version"]
    except (KeyError, TypeError):
        raise Failure("the endpoint does not answer as a vLLM server") from None
    if args.served_name not in names:
        raise Failure("--served-name: the endpoint serves no model of that name")
    if not isinstance(server, str) or not results.VERSION.fullmatch(server):
        raise Failure("the endpoint reports a server version of an unknown form")
    run = Run(
        endpoint=endpoint,
        served=args.served_name,
        model=model,
        out=out,
        limit=args.limit,
        server=server,
        checkpointsmith=checkpointsmith,
        known=known,
        lock=_claim(out),
    )
    if run.tool.exists():
        shutil.rmtree(run.tool)
    run.tool.mkdir()
    return run


def main(
    suite: Callable[[argparse.Namespace], None], made: argparse.ArgumentParser, argv: Sequence[str] | None = None
) -> int:
    """Runs a suite's `main` with its command line; returns the exit code."""
    args = made.parse_args(argv)
    try:
        suite(args)
    except Failure as error:
        print(f"error: {error}", file=sys.stderr)
        return error.exit_code
    return 0


def cache() -> Path:
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "checkpointsmith"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _checked(path: Path, sha256: str, name: str) -> Path:
    if file_sha256(path) != sha256:
        raise Failure(f"{name}: its sha256 is not the pinned one")
    return path


def fetch(url: str, sha256: str) -> Path:
    """The file at `url`, from the cache or downloaded into it; refused unless its sha256 is `sha256`."""
    name = url.rsplit("/", 1)[1]
    kept = cache() / sha256
    if kept.is_file() and file_sha256(kept) == sha256:
        return kept
    log(f"fetching {name}")
    with tempfile.TemporaryDirectory(dir=cache()) as tmp:
        partial = Path(tmp) / name
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as f:  # noqa: S310 - pinned
                shutil.copyfileobj(response, f)
        except (OSError, http.client.HTTPException) as error:
            raise EnvironmentFailure(f"{name}: download failed ({error.__class__.__name__})") from None
        _checked(partial, sha256, name).replace(kept)
    return kept


def fetch_hub(repo: str, revision: str, path: str, sha256: str, repo_type: str) -> Path:
    """One file of a Hub repository at `revision`, in the Hub's own cache; refused unless its sha256 is `sha256`."""
    try:
        local = hf_hub_download(repo, path, revision=revision, repo_type=repo_type)
    except Exception as error:  # the library raises many types; a gated repository without access is one of them
        raise EnvironmentFailure(f"{repo}: fetching {path} failed ({error.__class__.__name__})") from None
    return _checked(Path(local), sha256, f"{repo}: {path}")


def tokenizer_source() -> recipe.Source:
    """The recipe source that carries `tokenizer-compat/`, which tokenizes like the server without remote code."""
    for path in sorted((ROOT / "recipes").glob("*.toml")):
        for source in recipe.load(path).sources.values():
            if "tokenizer-compat/tokenizer.json" in source.files:
                return source
    raise Failure("no recipe source carries tokenizer-compat/tokenizer.json")


def fetch_tokenizer(target: Path) -> dict[str, str]:
    """Copies the `tokenizer-compat/` files into `target`; returns what a record says about them."""
    source = tokenizer_source()
    target.mkdir(parents=True)
    for path, sha256 in source.files.items():
        folder, _, name = path.partition("/")
        if folder == "tokenizer-compat" and sha256:
            shutil.copyfile(fetch_hub(source.repo, source.revision, path, sha256, "model"), target / name)
    return {"repo": source.repo, "revision": source.revision}


def isolated(packages: Mapping[str, str], *argv: str) -> list[str]:
    """`argv` in a throwaway environment with Python 3.12 and `packages`, given as requirement and version."""
    command = ["uv", "run", "--quiet", "--isolated", "--no-project", "--python", "3.12"]
    command += ["--exclude-newer", f"{PACKAGES_AS_OF}T00:00:00Z"]
    for name, version in packages.items():
        command += ["--with", f"{name}=={version}"]
    return [*command, "--", *argv]


def execute(argv: Sequence[str], logfile: Path, cwd: Path, env: Mapping[str, str] | None = None) -> None:
    """Runs a tool with its output in `logfile`, which may name the endpoint: a message names only the file."""
    clean = {name: value for name, value in os.environ.items() if not SECRET.search(name)}
    with open(logfile, "ab") as f:
        try:
            done = subprocess.run(argv, cwd=cwd, env=clean | dict(env or {}), stdout=f, stderr=f, check=False)
        except OSError as error:
            raise EnvironmentFailure(f"{Path(argv[0]).name} did not start ({error.__class__.__name__})") from None
    if done.returncode:
        raise EnvironmentFailure(f"the tool failed with exit {done.returncode}; see tool/{logfile.name} in --out")


def finish(
    run: Run,
    suite: str,
    tool: Mapping[str, str],
    settings: Mapping[str, Any],
    check: Callable[[Result], None] = lambda _: None,
    **extra: Any,
) -> None:
    """Checks the record and the tool's files as a reader will, then writes the record as the run's last act."""
    record = {
        "format": results.RECORD_FORMAT,
        "suite": suite,
        "tool": dict(tool),
        "settings": dict(settings),
        "limit": run.limit,
        "model": run.model,
        "server": run.server,
        "checkpointsmith": run.checkpointsmith,
        **extra,
    }
    results.check_record(record, run.known)
    read = results.read_tool(run.tool, record)
    check(read)
    partial = run.out / f"{results.RECORD}.partial"
    partial.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(run.out / results.RECORD)
    (run.out / UNFINISHED).unlink()
    run.lock.close()
    log(f"finished: {sum(len(group) for group in read.items.values())} items in {len(read.items)} groups")


# Describe one connection, not the message (RFC 9110 § 7.6.1); Host and the length are set anew for the next one.
HOP = {"connection", "content-length", "host", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade"}


class Hooks:
    """What a proxy does beside forwarding. The base class does nothing."""

    def answer(self, path: str) -> bytes | None:
        """The JSON answer to a GET the server is not asked."""
        return None

    def before_get(self, path: str) -> None:
        """Runs before a GET is forwarded."""

    def request(self, path: str, body: bytes) -> bytes:
        """The body to forward."""
        return body

    def response(self, path: str, headers: Mapping[str, str], body: bytes) -> None:
        """Sees a whole successful answer to a POST, before the client gets its last byte."""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # so a client keeps its connections, and a streamed answer is chunked
    disable_nagle_algorithm = True
    server: "_Server"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        own = self.server.hooks.answer(self.path)
        if own is not None:
            self._reply(200, own)
            return
        self.server.hooks.before_get(self.path)
        self._forward(None)

    def do_POST(self) -> None:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self._reply(411, b'{"error": "a request needs a Content-Length"}')
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._forward(self.server.hooks.request(self.path, body))

    def _reply(self, status: int, body: bytes) -> None:
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, body: bytes | None) -> None:
        target = self.server.target
        secure = target.scheme == "https"
        kind = http.client.HTTPSConnection if secure else http.client.HTTPConnection
        # a connection per request: one kept open could be closed by the server between two requests, and a
        # request lost that way must not be sent twice
        upstream = kind(target.hostname or "", target.port, timeout=REQUEST_TIMEOUT)
        try:
            try:
                upstream.putrequest(self.command, target.path + self.path, skip_accept_encoding=True)
                for name, value in self.headers.items():
                    if name.lower() not in HOP:
                        upstream.putheader(name, value)
                if body is not None:
                    upstream.putheader("Content-Length", str(len(body)))
                upstream.endheaders(body)
                response = upstream.getresponse()
            except (OSError, http.client.HTTPException) as error:
                self._reply(502, json.dumps({"error": f"no answer ({error.__class__.__name__})"}).encode())
                return
            try:
                self._relay(response, observe=body is not None)
            except (OSError, http.client.HTTPException):
                # the answer broke off: closing without its end is the only way left to tell the client so
                self.close_connection = True
        finally:
            upstream.close()

    def _relay(self, response: http.client.HTTPResponse, observe: bool) -> None:
        length = response.length
        self.send_response_only(response.status, response.reason)
        for name, value in response.getheaders():
            if name.lower() not in HOP:
                self.send_header(name, value)
        if length is None:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(length))
        self.end_headers()
        seen = bytearray()
        received = 0
        while chunk := response.read1(65536):  # each piece as it arrives: the client measures latencies
            received += len(chunk)
            if observe:
                seen += chunk
            if length is not None and received == length:
                self._observe(response, seen, observe)
            self.wfile.write(b"%x\r\n%b\r\n" % (len(chunk), chunk) if length is None else chunk)
        if length is None:
            self._observe(response, seen, observe)
            self.wfile.write(b"0\r\n\r\n")
        elif received != length:
            raise http.client.IncompleteRead(b"")

    def _observe(self, response: http.client.HTTPResponse, seen: bytearray, observe: bool) -> None:
        if observe and response.status == 200:
            headers = {name.lower(): value for name, value in self.headers.items()}
            self.server.hooks.response(self.path, headers, bytes(seen))


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # the default backlog of 5 drops a burst of connections, which then retry after a second
    request_queue_size = 128
    target: urllib.parse.SplitResult
    hooks: Hooks

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # a client that went away; its own report counts


class Proxy:
    """Forwards from a local port to `endpoint`, changing nothing but what `hooks` says. A context manager."""

    def __init__(self, endpoint: str, hooks: Hooks) -> None:
        self._server = _Server(("127.0.0.1", 0), _Handler)
        self._server.target = urllib.parse.urlsplit(endpoint)
        self._server.hooks = hooks
        self.base = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> "Proxy":
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
