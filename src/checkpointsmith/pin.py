"""`pin`: fill a recipe's missing source hashes from the Hub (ADR-0005, R-6).

Every file is checked, not only the unpinned ones: a hash already in the recipe is compared with
the Hub's and never changed. The recipe is rewritten only when every file exists and no hash
differs, so a refused run leaves it as it was.
"""

from collections.abc import Callable
from pathlib import Path

import tomlkit

from checkpointsmith.errors import Failure
from checkpointsmith.hub import Hub
from checkpointsmith.recipe import parse, read_text, replace_text


def pin(path: Path, hub: Hub, log: Callable[[str], None]) -> int:
    text = read_text(path)
    recipe = parse(text, pinned=False)

    filled: list[tuple[str, str, str]] = []
    problems: list[str] = []
    for source in recipe.sources.values():
        where = f"sources.{source.id}"
        remote = hub.files(source.repo, source.revision, list(source.files))
        for name, pinned in source.files.items():
            info = remote.get(name)
            if info is None:
                problems.append(f'{where}.files."{name}": not in {source.repo} at {source.revision}')
                continue
            digest = info.sha256 or hub.sha256(source.repo, source.revision, name)
            if pinned is None:
                filled.append((source.id, name, digest))
            elif pinned != digest:
                problems.append(f'{where}.files."{name}": the recipe has {pinned}, the Hub has {digest}')
        if not hub.published(source.repo, source.revision):
            log(
                f"warning: {where}.revision {source.revision} is in neither the history of {source.repo}'s "
                "default branch nor of a tag; it may exist only in a pull request, which anyone can open"
            )

    for problem in problems:
        log(f"mismatch: {problem}")
    if problems:
        raise Failure(f"pin: {len(problems)} file(s) do not match the Hub; the recipe is unchanged")

    if filled:
        doc = tomlkit.parse(text)
        for sid, name, digest in filled:
            doc["sources"][sid]["files"][name] = digest
            log(f'pinned sources.{sid}.files."{name}" = {digest}')
        new = tomlkit.dumps(doc)
        parse(new, pinned=True)
        replace_text(path, new)
    count = sum(len(source.files) for source in recipe.sources.values())
    log(f"pin: {count} file(s) checked, {len(filled)} hash(es) added")
    return 0
