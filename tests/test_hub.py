"""R-6, R-7, R-24: the real Hub client against a stand-in Hub on 127.0.0.1, and its failures sorted into exit codes."""

import hashlib
import json
import re
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from huggingface_hub import constants
from huggingface_hub.utils._runtime import is_xet_available
from support import BASE_REVISION, DONOR_REVISION, sha256

from checkpointsmith import cli
from checkpointsmith.errors import EnvironmentFailure, Failure
from checkpointsmith.hub import HubClient, RemoteFile

PR_REVISION = "fedcba9876543210fedcba9876543210fedcba98"
TAGGED_REVISION = "1111111111111111111111111111111111111111"
CONFIG = b'{"model_type": "example"}'
SHARD_SHA256 = sha256(b"shard")
ROUTE = re.compile(r"(?:/api/[a-z]+)?/(?P<repo>[\w.-]+/[\w.-]+)/(?P<rest>.+)")


def commit(commit_id: str) -> dict:
    return {
        "id": commit_id,
        "authors": [{"user": "example"}],
        "date": "2026-01-01T00:00:00.000Z",
        "title": "t",
        "message": "",
    }


class StandIn(BaseHTTPRequestHandler):
    """Answers the few Hub API routes the client uses, for repository `example/base` only."""

    def log_message(self, *_: object) -> None:
        pass

    def reply(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, value: object) -> None:
        self.reply(200, json.dumps(value).encode(), {"Content-Type": "application/json"})

    def route(self) -> None:
        # API routes are /api/<repo type>s/<repo>/<rest>, downloads /<repo>/resolve/<revision>/<file>
        match = ROUTE.fullmatch(unquote(urlsplit(self.path).path))
        repo, rest = (match["repo"], match["rest"]) if match else ("", "")
        if repo == "example/down":
            return self.reply(503, b"unavailable")
        if repo != "example/base":
            return self.reply(404, b"", {"X-Error-Code": "RepoNotFound"})
        if rest == "refs":
            return self.json(
                {
                    "branches": [{"name": "main", "ref": "refs/heads/main", "targetCommit": BASE_REVISION}],
                    "converts": [],
                    "tags": [{"name": "v1", "ref": "refs/tags/v1", "targetCommit": "2" * 40}],
                }
            )
        if rest == "commits/main":
            return self.json([commit(BASE_REVISION), commit(DONOR_REVISION)])
        if rest == "commits/v1":
            return self.json([commit("2" * 40), commit(TAGGED_REVISION)])
        if rest.startswith("paths-info/"):
            if rest != f"paths-info/{BASE_REVISION}":
                return self.reply(404, b"", {"X-Error-Code": "RevisionNotFound"})
            length = int(self.headers["Content-Length"])
            asked = parse_qs(self.rfile.read(length).decode())["paths"]
            known = {
                "config.json": {"type": "file", "path": "config.json", "size": len(CONFIG), "oid": "1" * 40},
                "model.safetensors": {
                    "type": "file",
                    "path": "model.safetensors",
                    "size": 5,
                    "oid": "3" * 40,
                    "lfs": {"oid": SHARD_SHA256, "size": 5, "pointerSize": 130},
                },
            }
            return self.json([known[p] for p in asked if p in known])
        if rest == f"resolve/{BASE_REVISION}/config.json":
            etag = hashlib.sha1(b"blob %d\0" % len(CONFIG) + CONFIG).hexdigest()  # noqa: S324 (git's blob id)
            return self.reply(200, CONFIG, {"X-Repo-Commit": BASE_REVISION, "ETag": f'"{etag}"'})
        return self.reply(404, b"", {"X-Error-Code": "EntryNotFound"})

    do_GET = do_HEAD = do_POST = route


@pytest.fixture
def endpoint() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_reads_file_metadata(endpoint: str) -> None:
    files = HubClient(endpoint).files("example/base", BASE_REVISION, ["config.json", "model.safetensors", "absent"])
    assert files == {
        "config.json": RemoteFile("config.json", len(CONFIG), None),
        "model.safetensors": RemoteFile("model.safetensors", 5, SHARD_SHA256),
    }


def test_downloads_and_hashes_a_small_file(endpoint: str) -> None:
    assert HubClient(endpoint).sha256("example/base", BASE_REVISION, "config.json") == sha256(CONFIG)


def test_downloads_a_file_into_a_hub_cache(endpoint: str, tmp_path: Path) -> None:
    HubClient(endpoint).download("example/base", BASE_REVISION, "config.json", tmp_path, force=False)
    assert (tmp_path / "models--example--base" / "snapshots" / BASE_REVISION / "config.json").read_bytes() == CONFIG


def test_a_revision_on_the_default_branch_is_published(endpoint: str) -> None:
    assert HubClient(endpoint).published("example/base", DONOR_REVISION)


def test_a_revision_in_a_tag_history_is_published(endpoint: str) -> None:
    assert HubClient(endpoint).published("example/base", TAGGED_REVISION)
    assert HubClient(endpoint).published("example/base", "2" * 40)


def test_a_revision_only_in_a_pull_request_is_not_published(endpoint: str) -> None:
    assert not HubClient(endpoint).published("example/base", PR_REVISION)


def test_a_revision_the_hub_does_not_know_is_a_failed_check(endpoint: str) -> None:
    with pytest.raises(Failure) as error:
        HubClient(endpoint).files("example/base", PR_REVISION, ["config.json"])
    assert error.value.exit_code == 1
    assert "revision" in str(error.value)


def test_a_repository_the_hub_does_not_know_is_a_failed_check(endpoint: str) -> None:
    with pytest.raises(Failure) as error:
        HubClient(endpoint).files("example/other", BASE_REVISION, ["config.json"])
    assert error.value.exit_code == 1


def test_a_server_error_is_an_environment_error(endpoint: str) -> None:
    with pytest.raises(EnvironmentFailure):
        HubClient(endpoint).files("example/down", BASE_REVISION, ["config.json"])


def test_a_refused_connection_is_an_environment_error(closed_port: int) -> None:
    with pytest.raises(EnvironmentFailure):
        HubClient(f"http://127.0.0.1:{closed_port}").files("example/base", BASE_REVISION, ["config.json"])


def test_pin_exits_3_when_the_network_fails(
    tmp_path: Path, closed_port: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe = tmp_path / "recipe.toml"
    text = (
        f'format = 1\nname = "example"\n[sources.base]\nrepo = "example/base"\nrevision = "{BASE_REVISION}"\n'
        'carry = true\n[sources.base.files]\n"config.json" = ""\n'
    )
    recipe.write_text(text)
    monkeypatch.setattr(cli, "make_hub", lambda: HubClient(f"http://127.0.0.1:{closed_port}"))
    assert cli.main(["pin", str(recipe)]) == 3
    assert "Hub request failed" in capsys.readouterr().err
    assert recipe.read_text() == text


def test_pin_fills_hashes_through_the_real_client(
    tmp_path: Path, endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        f'format = 1\nname = "example"\n[sources.base]\nrepo = "example/base"\nrevision = "{BASE_REVISION}"\n'
        'carry = true\n[sources.base.files]\n"config.json" = ""\n"model.safetensors" = ""\n'
    )
    monkeypatch.setattr(cli, "make_hub", lambda: HubClient(endpoint))
    assert cli.main(["pin", str(recipe)]) == 0
    text = recipe.read_text()
    assert f'"config.json" = "{sha256(CONFIG)}"' in text
    assert f'"model.safetensors" = "{SHARD_SHA256}"' in text


@pytest.mark.parametrize(("setting", "xet"), [(None, False), ("1", False), ("0", True)])
def test_downloads_avoid_xet_and_its_memory_unless_the_caller_asks_for_it(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, xet: bool
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", setting == "1")  # as the library reads it when imported
    if setting is None:
        monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    else:
        monkeypatch.setenv("HF_HUB_DISABLE_XET", setting)
    HubClient()
    assert is_xet_available() is xet
