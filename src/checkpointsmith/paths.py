"""The path rule of ADR-0003 § Paths, for every path a recipe, an index or a header names.

Such a path comes from a file someone else wrote. It is checked before it is joined to a root, so a
value like `../x` or `/etc/x` never reaches `open`. Paths given on the command line are the
operator's and are not checked here.
"""

import errno
from pathlib import Path

from checkpointsmith.errors import MalformedInput, UsageError


def check_relative(path: object, field: str) -> str:
    """Return `path` if it is a relative, normalised path with `/` separators; refuse it otherwise.

    `field` names where the path came from, for the message.
    """
    if not isinstance(path, str) or not path:
        raise MalformedInput(f"{field}: a path must be a non-empty string")
    if any(ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F for c in path):
        raise MalformedInput(f"{field}: path {path!r} holds a control character")
    if "\\" in path:
        raise MalformedInput(f"{field}: path {path!r} holds a backslash; use /")
    if path.startswith("/"):
        raise MalformedInput(f"{field}: path {path!r} is absolute")
    for part in path.split("/"):
        if part == "":
            raise MalformedInput(f"{field}: path {path!r} has an empty component")
        if part in (".", ".."):
            raise MalformedInput(f"{field}: path {path!r} has a {part!r} component")
    return path


def resolve_under(root: Path, path: str, field: str) -> Path:
    """Join a checked relative `path` to `root` and refuse it if, with symbolic links resolved, it leaves `root`."""
    check_relative(path, field)
    base = _resolve(root)
    if base is None:
        raise UsageError(f"{root}: resolves through a symbolic link loop")
    target = _resolve(base / path)
    if target is None:
        raise MalformedInput(f"{field}: path {path!r} resolves through a symbolic link loop")
    if not target.is_relative_to(base):
        raise MalformedInput(f"{field}: path {path!r} resolves outside its root")
    return target


def _resolve(path: Path) -> Path | None:
    """`path` with symbolic links resolved, or None if they loop."""
    try:
        return path.resolve()
    except (OSError, RuntimeError) as error:
        # Python 3.12 raises RuntimeError on a link loop, later versions OSError with ELOOP
        if isinstance(error, OSError) and error.errno != errno.ELOOP:
            raise
        return None
