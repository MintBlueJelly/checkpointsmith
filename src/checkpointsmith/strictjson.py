"""JSON parsing for downloaded files (ADR-0003).

Python's `json` keeps the last of two equal keys and accepts `NaN` and `Infinity`. Either would let
two readers of the same file see different values, so both are refused here.
"""

import json
from typing import Any

from checkpointsmith.errors import MalformedInput


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise MalformedInput(f"duplicate key {key!r}")
        result[key] = value
    return result


def _constant(name: str) -> Any:
    raise MalformedInput(f"non-standard JSON constant {name}")


def loads(data: bytes | str, what: str) -> Any:
    """Parse `data` as strict JSON; `what` names the file or header in the message."""
    try:
        return json.loads(data, object_pairs_hook=_pairs, parse_constant=_constant)
    except MalformedInput as error:
        raise MalformedInput(f"{what}: {error}") from None
    except (UnicodeDecodeError, ValueError) as error:
        raise MalformedInput(f"{what}: not valid JSON ({error})") from None
    except RecursionError:
        raise MalformedInput(f"{what}: JSON nested too deeply") from None


def is_int(value: Any) -> bool:
    """True for a JSON or TOML integer; `bool` is a subclass of `int` in Python and does not count."""
    return isinstance(value, int) and not isinstance(value, bool)
