"""R-34: the serving example's keys, the flags and values it may hold, and the command the card shows."""

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
import tomlkit

from checkpointsmith import serving
from checkpointsmith.errors import MalformedInput, UsageError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "recipes" / "serving").iterdir())
SOUND = {
    "image": "docker.io/vllm/vllm-openai:v0.32.0@sha256:" + "0" * 64,
    "vllm": "0.32.0",
    "gpu": "one example GPU, 32 GB",
    "args": ["--max-model-len=4096", '--speculative-config={"method":"mtp","num_speculative_tokens":3}'],
}


def write(tmp_path: Path, **changes: Any) -> Path:
    path = tmp_path / "serving.toml"
    path.write_text(tomlkit.dumps({key: value for key, value in (SOUND | changes).items() if value is not None}))
    return path


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_example_lies_under_its_recipes_name_and_loads(path: Path) -> None:
    recipe = ROOT / "recipes" / path.name
    assert recipe.is_file() and serving.beside(recipe) == path
    loaded = serving.load(path)
    assert list(loaded.args) == tomllib.loads(path.read_text())["args"]


def test_evaluation_args_replace_arguments_of_the_example(tmp_path: Path) -> None:
    text = next((ROOT / "recipes" / "serving").glob("*.toml")).read_text()
    path = tmp_path / "example.toml"
    path.write_text(text)
    example = serving.load(path)
    assert [arg.partition("=")[0] for arg in example.evaluation_args] == ["--kv-cache-memory", "--max-model-len"]
    assert not set(example.evaluation_args) & set(example.args)
    path.write_text(text.replace('"--max-model-len=393216"', '"--enable-auto-tool-choice", "--kv-transfer=1"'))
    with pytest.raises(MalformedInput, match=r"evaluation_args\[3\]: its flag is not on the list"):
        serving.load(path)
    path.write_text(text.replace('  "--max-model-len=693248",\n', ""))
    with pytest.raises(MalformedInput, match="replaces --max-model-len, which 'args' does not hold"):
        serving.load(path)


def test_the_command_shows_placeholders_and_every_argument(tmp_path: Path) -> None:
    command = serving.load(write(tmp_path)).command()
    assert command == (
        "vllm serve <model> --port <port> \\\n  --max-model-len=4096 \\\n"
        """  '--speculative-config={"method":"mtp","num_speculative_tokens":3}'"""
    )


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"host": "x"}, "unknown or missing key 'host'"),
        ({"gpu": None}, "unknown or missing key 'gpu'"),
        ({"vllm": "latest"}, "'vllm' is not"),
        ({"vllm": "192.0.2.7"}, "'vllm' is not"),
        ({"vllm": "0.32.0\n\n## Known limits"}, "'vllm' is not"),
        ({"vllm": 1}, "'vllm' is not"),
        ({"gpu": "a GPU](https://example.test)"}, "'gpu' is not"),
        ({"gpu": "a GPU\n## Owned"}, "'gpu' is not"),
        ({"image": "docker.io/vllm/vllm-openai:v0.32.0"}, "'image' is not"),
        ({"image": "docker.io/vllm/vllm-openai@sha256:" + "0" * 64}, "'image' is not"),
        ({"image": SOUND["image"].replace("docker.io", "registry.example.test")}, "'image' is not"),
        ({"args": []}, "'args' is not"),
        ({"args": "--enforce-eager"}, "'args' is not"),
        ({"args": [1]}, r"args\[1\]: must be a string"),
    ],
)
def test_refuses_a_malformed_example(tmp_path: Path, changes: dict[str, Any], problem: str) -> None:
    with pytest.raises(MalformedInput, match=problem):
        serving.load(write(tmp_path, **changes))


@pytest.mark.parametrize(
    "arg",
    [
        "/srv/variant",  # the model path
        "example/variant",
        "--model=example",
        "--port=8000",
        "--host=127.0.0.1",
        "--served-model-name=example",
        "--api-key=example",
        "--chat-template=example",
        "--download-dir=example",
        "--tokenizer=example",
        "--max-model-len 4096",
        "--max_model_len=4096",
        "-O3",
        "",
    ],
)
def test_refuses_a_flag_off_the_list(tmp_path: Path, arg: str) -> None:
    with pytest.raises(MalformedInput, match=r"args\[2\]: its flag is not on the list"):
        serving.load(write(tmp_path, args=["--trust-remote-code", arg]))


@pytest.mark.parametrize(
    "value",
    [
        "",
        "/srv/kv",
        "gpu1.example.test",
        "192.0.2.7",
        "192.0.2.7:8000",
        ".5",
        "two words",
        "a\n```\n## Owned",
        json.dumps({"model": "/srv/draft"}),
        json.dumps({"model": {"path": "gpu1.example.test"}}),
        json.dumps({"https://example.test": 1}),
        json.dumps({"method": ["mtp"]}),
        json.dumps({"method": None}),
        '{"model": "gpu1.example.test", "model": "mtp"}',
        '{"method":\n"mtp"}',
        '{"method": NaN}',
        '{"method": "mtp"',
    ],
)
def test_refuses_a_value_that_could_carry_a_path_or_a_host(tmp_path: Path, value: str) -> None:
    with pytest.raises(MalformedInput, match=r"args\[1\]: the value of --speculative-config"):
        serving.load(write(tmp_path, args=[f"--speculative-config={value}"]))


@pytest.mark.parametrize("value", ["4096", "-1", "0.5", "5.5e9", "1e-3", "nvfp4", '{"ratio":0.5}'])
def test_takes_a_word_a_number_or_an_object_of_these(tmp_path: Path, value: str) -> None:
    assert serving.load(write(tmp_path, args=[f"--kv-cache-memory={value}"])).args == (f"--kv-cache-memory={value}",)


def test_a_missing_example_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="no such serving example"):
        serving.load(tmp_path / "absent.toml")


def test_refuses_an_example_that_is_no_toml(tmp_path: Path) -> None:
    path = tmp_path / "serving.toml"
    path.write_text("not toml =")
    with pytest.raises(MalformedInput, match="not valid TOML"):
        serving.load(path)
