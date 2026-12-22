"""The tested serving example beside a recipe, `serving/<recipe file name>` (ADR-0012, R-34).

The model card shows its values as they are, so each is held to a form that can carry no host, path, URL, served
name or markup: a flag is one of FLAGS, and a value is a word, a number or a JSON object of these. The model path,
the port, the address and the served names are no part of the example; their flags are not on the list.
"""

import json
import re
import shlex
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from checkpointsmith import strictjson
from checkpointsmith.errors import MalformedInput, UsageError
from checkpointsmith.results import VERSION
from checkpointsmith.strictjson import is_int

# Serving, cache, speculative-decoding, parser and capacity flags. One that takes a path, a URL, a name, a key or a
# template stays off the list: the card is public.
FLAGS = frozenset(
    {
        "--attention-config.indexer_kv_dtype",
        "--enable-auto-tool-choice",
        "--enable-prefix-caching",
        "--engram-config",
        "--kv-cache-dtype",
        "--kv-cache-memory",
        "--mamba-ssm-cache-dtype",
        "--max-model-len",
        "--max-num-batched-tokens",
        "--max-num-seqs",
        "--mm-processor-kwargs",
        "--reasoning-parser",
        "--scheduling-policy",
        "--speculative-config",
        "--tool-call-parser",
        "--trust-remote-code",
    }
)
IMAGE = re.compile(
    r"(docker\.io|ghcr\.io|nvcr\.io|quay\.io)(/[a-z0-9]+([._-][a-z0-9]+)*)+:[A-Za-z0-9_][A-Za-z0-9_.-]*@sha256:[0-9a-f]{64}"
)
GPU = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ,-]*")
WORD = re.compile(r"[A-Za-z0-9_-]+")
NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class Serving:
    image: str
    vllm: str
    gpu: str
    args: tuple[str, ...]
    evaluation_args: tuple[str, ...] = ()  # in place of those of `args` with the same flag, for the evaluation suites

    def command(self) -> str:
        """The command as the card shows it, with placeholders for the model and the port."""
        return " \\\n  ".join(["vllm serve <model> --port <port>", *map(shlex.quote, self.args)])

    def mtp_level(self) -> int | None:
        """The tokens drafted per step, as `--speculative-config` sets them; None without one."""
        for arg in self.args:
            flag, _, value = arg.partition("=")
            if flag == "--speculative-config" and value.startswith("{"):
                level = json.loads(value).get("num_speculative_tokens")
                return level if is_int(level) else None
        return None


def beside(recipe: Path) -> Path:
    return recipe.parent / "serving" / recipe.name


def _plain(value: Any) -> bool:
    if isinstance(value, dict):
        return all(map(_plain, [*value, *value.values()]))
    return isinstance(value, bool | int | float) or (isinstance(value, str) and WORD.fullmatch(value) is not None)


def _argument(arg: Any, where: str) -> str:
    if not isinstance(arg, str):
        raise MalformedInput(f"{where}: must be a string")
    flag, equals, value = arg.partition("=")
    if flag not in FLAGS:
        raise MalformedInput(f"{where}: its flag is not on the list a card may show (checkpointsmith.serving.FLAGS)")
    if value.startswith("{"):
        # strict: of a key given twice, the check would see only the last value and the card would show both
        sound = value.isprintable() and _plain(strictjson.loads(value.encode(), f"{where}: the value of {flag}"))
    else:
        sound = not equals or any(form.fullmatch(value) for form in (WORD, NUMBER))
    if not sound:
        raise MalformedInput(f"{where}: the value of {flag} is no word, number or JSON object of these")
    return arg


def _arguments(document: dict[str, Any], key: str) -> tuple[str, ...]:
    args = document[key]
    if not isinstance(args, list) or not args:
        raise MalformedInput(f"serving example: {key!r} is not a list of arguments")
    return tuple(_argument(arg, f"serving example: {key}[{number}]") for number, arg in enumerate(args, 1))


def _flag(arg: str) -> str:
    return arg.partition("=")[0]


def load(path: Path) -> Serving:
    if not path.is_file():
        raise UsageError(f"{path}: no such serving example")
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise MalformedInput(f"serving example: not valid TOML ({error})") from None
    keys = {"args", "gpu", "image", "vllm"}
    if wrong := set(document) - {"evaluation_args"} ^ keys:
        raise MalformedInput(f"serving example: unknown or missing key {min(wrong)!r}")
    for key, pattern, form in (
        ("image", IMAGE, "an image in a public registry with its tag and digest"),
        ("vllm", VERSION, "the version the server reports, such as 0.32.0"),
        ("gpu", GPU, "one line of letters, digits, spaces, commas and hyphens"),
    ):
        if not isinstance(document[key], str) or not pattern.fullmatch(document[key]):
            raise MalformedInput(f"serving example: {key!r} is not {form}")
    args = _arguments(document, "args")
    evaluation = _arguments(document, "evaluation_args") if "evaluation_args" in document else ()
    if unknown := {_flag(arg) for arg in evaluation} - {_flag(arg) for arg in args}:
        raise MalformedInput(f"serving example: 'evaluation_args' replaces {min(unknown)}, which 'args' does not hold")
    return Serving(document["image"], document["vllm"], document["gpu"], args, evaluation)
