"""R-27: the BFCL suite against a stub of bfcl-eval, and the registration that runs in bfcl-eval's environment."""

import json
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import bfcl_suite
import pytest
import suite
from stub_endpoint import StubEndpoint
from support import SAMBIT, suite_arguments

from checkpointsmith import results

FIXTURE = Path(__file__).parent / "fixtures" / "results" / "bfcl"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "isolated" / "run_bfcl.py"
IRRELEVANCE = Path("result/model/non_live/BFCL_v4_irrelevance_result.json")


class Bfcl:
    """Stands in for `suite.execute`: leaves the fixture's files; `failing` items recover after `recover` retries."""

    def __init__(self, failing: Sequence[str], recover: int) -> None:
        self.failing, self.recover = failing, recover
        self.calls: list[list[str]] = []
        self.regenerated: list[dict[str, list[str]]] = []

    def __call__(self, argv: Sequence[str], logfile: Path, cwd: Path, env: Mapping[str, str]) -> None:
        call = list(argv[argv.index(str(SCRIPT)) + 1 :])
        assert call[:4] == [SAMBIT[0], "stub-model", "1234", "4096"]
        assert env["OPENAI_BASE_URL"].endswith("/v1") and env["BFCL_PROJECT_ROOT"] == str(cwd)
        self.calls.append(call[4:])
        if call[4] == "generate":
            if "--allow-overwrite" in call:
                self.regenerated.append(json.loads((cwd / "test_case_ids_to_generate.json").read_text()))
            shutil.copytree(FIXTURE / "tool" / "result", cwd / "result", dirs_exist_ok=True)
            failing = self.failing if len(self.regenerated) < self.recover else ()
            lines = [json.loads(line) for line in (cwd / IRRELEVANCE).read_text().splitlines()]
            for line in lines:
                line["result"] = "Error during inference: made up" if line["id"] in failing else []
            (cwd / IRRELEVANCE).write_text("".join(json.dumps(line) + "\n" for line in lines))
        elif call[4] == "evaluate":
            shutil.copytree(FIXTURE / "tool" / "score", cwd / "score")


def run(monkeypatch: pytest.MonkeyPatch, out: Path, stub: Bfcl, *extra: str) -> int:
    monkeypatch.setattr(suite, "execute", stub)
    with StubEndpoint() as endpoint:
        return suite.main(bfcl_suite.main, suite.parser(None), suite_arguments(endpoint.base, out, *extra))


def test_runs_the_offline_categories_and_records_the_settings(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = Bfcl([], 0)
    assert run(monkeypatch, tmp_path / "out", stub) == 0
    generate, evaluate = stub.calls
    assert generate[generate.index("--temperature") + 1] == "0"
    categories = generate[generate.index("--test-category") + 1].split(",")
    assert len(categories) == 17 and not any("memory" in c or "web" in c or "format" in c for c in categories)
    assert "--partial-eval" not in evaluate
    read = results.read(tmp_path / "out", suite.known_models())
    assert read.settings["sampling"] == {"max_tokens": 4096, "seed": 1234, "temperature": 0}
    assert read.settings["thinking"] == {"enable_thinking": False}
    assert not any(read.errors.values())


def test_generates_a_failed_item_again_until_it_succeeds(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = Bfcl(["irrelevance_7"], recover=2)
    assert run(monkeypatch, tmp_path / "out", stub) == 0
    assert stub.regenerated == [{"irrelevance": ["irrelevance_7"]}] * 2
    assert all("--run-ids" in call for call in stub.calls[1:3])
    assert not results.read(tmp_path / "out", suite.known_models()).errors["irrelevance"]


def test_records_an_item_that_still_fails_after_three_more_attempts(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = Bfcl(["irrelevance_7"], recover=99)
    assert run(monkeypatch, tmp_path / "out", stub) == 0
    assert len(stub.regenerated) == 3
    # the score file counts it as a pass; the record is what takes it out
    assert results.read(tmp_path / "out", suite.known_models()).errors["irrelevance"] == {"irrelevance_7"}


def test_refuses_a_category_that_loses_more_than_one_percent(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stub = Bfcl(["irrelevance_7", "irrelevance_8"], recover=99)
    assert run(monkeypatch, tmp_path / "out", stub) == 1
    assert "irrelevance: 2 of 120 items are generation errors" in capsys.readouterr().err
    assert not (tmp_path / "out" / "record.json").exists()


def test_a_limit_takes_the_first_items_of_each_category(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = Bfcl([], 0)
    assert run(monkeypatch, tmp_path / "out", stub, "--limit", "2") == 0
    first, generate, evaluate = stub.calls
    assert first == ["first", "2", *results.BFCL_CATEGORIES]
    assert "--run-ids" in generate and "--test-category" not in generate
    assert "--partial-eval" in evaluate


FAKE = {
    "__init__.py": "",
    "__main__.py": """
import json, sys
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
def cli():
    (key, config), = MODEL_CONFIG_MAPPING.items()
    handler = config.model_handler()
    print(json.dumps([sys.argv[1:], key, config.values["model_name"], config.values["is_fc_model"],
                      config.values["underscore_to_dot"], handler.generate_with_backoff(model="m", temperature=0)]))
""",
    "constants/__init__.py": "",
    "constants/eval_config.py": """
from pathlib import Path
TEST_IDS_TO_GENERATE_PATH = Path("ids.json")
""",
    "constants/model_config.py": """
MODEL_CONFIG_MAPPING = {}
class ModelConfig:
    def __init__(self, **values):
        self.values, self.model_handler = values, values["model_handler"]
""",
    "model_handler/__init__.py": "",
    "model_handler/api_inference/__init__.py": "",
    "model_handler/api_inference/openai_completion.py": """
class OpenAICompletionsHandler:
    def generate_with_backoff(self, **kwargs):
        return kwargs
""",
    "utils.py": """
def load_dataset_entry(category):
    return [{"id": f"{category}_{n}"} for n in (2, 0, 1)]
def sort_key(entry):
    return entry["id"]
""",
}


@pytest.fixture
def isolated(tmp_path: Path) -> Path:
    """A directory with a stand-in for the parts of bfcl_eval that run_bfcl.py uses."""
    for name, text in FAKE.items():
        path = tmp_path / "bfcl_eval" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def run_script(directory: Path, *argv: str) -> str:
    command = [sys.executable, str(SCRIPT), "org/name", "served", "1234", "4096", *argv]
    env = {"PYTHONPATH": str(directory)}
    return subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True, check=True).stdout


def test_registers_the_model_in_the_process_that_runs_bfcls_command_line(isolated: Path) -> None:
    argv, key, model_name, calls, dots, sent = json.loads(run_script(isolated, "generate", "--model", "org/name"))
    assert argv == ["generate", "--model", "org/name"]
    assert (key, model_name, calls, dots) == ("org/name", "served", True, True)
    assert sent == {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "max_tokens": 4096,
        "model": "m",
        "seed": 1234,
        "temperature": 0,
    }


def test_lists_the_first_items_of_a_category_in_bfcls_order(isolated: Path) -> None:
    run_script(isolated, "first", "2", "multiple", "parallel")
    ids = json.loads((isolated / "ids.json").read_text())
    assert ids == {"multiple": ["multiple_0", "multiple_1"], "parallel": ["parallel_0", "parallel_1"]}
