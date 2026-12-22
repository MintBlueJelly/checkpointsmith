"""The `checkpointsmith` command (ADR-0005): exit 0 success, 1 a check failed, 2 usage, 3 environment."""

import argparse
import os
import resource
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from checkpointsmith import __version__, card, recipe
from checkpointsmith.build import build
from checkpointsmith.errors import Failure
from checkpointsmith.hub import Hub, HubClient
from checkpointsmith.lock import lock
from checkpointsmith.pin import pin
from checkpointsmith.verify import log_findings, report, verify


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def make_hub() -> Hub:
    """The Hub `pin` and `build` talk to; tests replace it with a stub."""
    return HubClient()


def _pin(args: argparse.Namespace) -> int:
    return pin(args.recipe, make_hub(), log)


def _build(args: argparse.Namespace) -> int:
    loaded = recipe.load(args.recipe)
    try:
        return build(loaded, args.out, args.cache, None if args.offline else make_hub, log)
    finally:
        # ru_maxrss counts kibibytes on Linux; the build runs in this one process (R-15)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        log(f"build: peak resident memory {peak // 1024} MiB")


def _lock(args: argparse.Namespace) -> int:
    return lock(args.recipe, args.out, args.replace, log)


def _verify(args: argparse.Namespace) -> int:
    loaded = recipe.load(args.recipe)
    mismatches, matched, companions = verify(loaded, args.dir)
    log_findings(mismatches, companions, log)
    if args.json:
        print(report(loaded, mismatches, matched, companions))
    if mismatches:
        log(f"verify: {len(mismatches)} mismatch(es)")
        return 1
    log(f"verify: ok, {matched} file(s) match the recipe")
    return 0


def _card(args: argparse.Namespace) -> int:
    if not args.out.parent.is_dir():
        log(f"checkpointsmith: {args.out.parent} is not a directory")
        return 2
    text, reasons = card.make(args.recipe, args.results)
    partial = args.out.with_name(f".{args.out.name}.partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(args.out)
    log(f"card: {args.out} written" + (f", a draft: {'; '.join(reasons)}" if reasons else ""))
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="checkpointsmith",
        description="Builds LLM checkpoint variants from pinned recipes, reproducibly, and verifies and "
        "documents them.",
        epilog="Exit codes: 0 success, 1 a check failed, 2 usage error, 3 environment error (network, disk, "
        "permissions); a retry may fix 3.",
    )
    root.add_argument("--version", action="version", version=f"checkpointsmith {__version__}")
    commands = root.add_subparsers(dest="command", metavar="command", required=True)

    p = commands.add_parser("pin", help="fill the sources' file hashes from the Hub")
    p.add_argument("recipe", type=Path, help="recipe file (TOML), rewritten in place")
    p.set_defaults(run=_pin)

    b = commands.add_parser("build", help="build a recipe's output directory")
    b.add_argument("recipe", type=Path, help="recipe file (TOML)")
    b.add_argument("out", type=Path, help="output directory; below the output volume's root, created by the build")
    b.add_argument(
        "--cache",
        type=Path,
        help="Hugging Face hub cache to read the sources from and fetch missing ones into "
        "(default: .checkpointsmith-cache beside the output)",
    )
    b.add_argument("--offline", action="store_true", help="fetch nothing; every source must be in the cache")
    b.set_defaults(run=_build)

    k = commands.add_parser("lock", help="write a build's output hashes into the recipe")
    k.add_argument("recipe", type=Path, help="recipe file (TOML), rewritten in place")
    k.add_argument("out", type=Path, help="the build's output directory")
    k.add_argument("--replace", action="store_true", help="replace output hashes the recipe already holds")
    k.set_defaults(run=_lock)

    v = commands.add_parser("verify", help="check a checkpoint directory against a locked recipe")
    v.add_argument("recipe", type=Path, help="recipe file (TOML) with its [outputs] hashes")
    v.add_argument("dir", type=Path, help="checkpoint directory")
    v.add_argument("--json", action="store_true", help="also write the result as JSON to stdout")
    v.set_defaults(run=_verify)

    r = commands.add_parser("card", help="render a model card from a recipe and its evaluation results")
    r.add_argument("recipe", type=Path, help="locked recipe file (TOML), its serving example in serving/ beside it")
    r.add_argument(
        "--results",
        type=Path,
        nargs="+",
        required=True,
        metavar="DIR",
        help="output directories of the evaluation suites, or directories that hold them",
    )
    r.add_argument("--out", type=Path, required=True, help="the card to write, such as README.md")
    r.set_defaults(run=_card)
    return root


# The commands that reach the Hub: huggingface_hub writes below HOME, and `pin` into a temporary directory
NEEDS_HOME_AND_TMPDIR = frozenset({"build", "pin"})


def make_environment_directories() -> None:
    """Creates the directories `HOME` and `TMPDIR` name, if they are missing.

    The image points both below the output volume, which a deployment mounts empty, on a read-only root
    (ADR-0013); a library that writes a cache or a temporary file then finds them in place.
    """
    for name in ("HOME", "TMPDIR"):
        if value := os.environ.get(name):
            Path(value).mkdir(mode=0o700, parents=True, exist_ok=True)
    # gettempdir() caches its first answer, which an import may have asked for before TMPDIR existed
    tempfile.tempdir = None


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        # Only these, so that elsewhere a HOME that cannot be created (an account's /nonexistent) stops nothing
        if args.command in NEEDS_HOME_AND_TMPDIR:
            make_environment_directories()
        return args.run(args)
    except Failure as error:
        log(f"checkpointsmith: {error}")
        return error.exit_code
    except OSError as error:
        log(f"checkpointsmith: {error.__class__.__name__}: {error}")
        return 3
