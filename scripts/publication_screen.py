"""Publication screen: refuses environment details in the repository, its history and gate comments.

Usage: python scripts/publication_screen.py [--stdin | --commit SHA | --generic-only]

Without arguments it screens every file version reachable from any ref (so a detail a later commit
removed is still found), every path, and every commit and annotated tag object in full: headers
with author and committer, and the message. Of a binary file, one with a NUL byte in its first 8 KiB,
it screens the paths and not the content. Outside CI ($CI unset) it also screens the working-tree
copy of every file in the index, which is what the next commit would hold. With --stdin it screens
only standard input, such as a gate comment before it is posted. With --commit it screens the
history of that commit alone, for the public mirror (ADR-0014): what other branches and tags hold
does not count, and no part of any line is skipped.

Otherwise one part of one line is skipped: in the last paragraph of a commit message, the scheme and host of
the forge's `Reviewed-on: <scheme>://<host>/<owner>/<repo>/pulls/<number>` trailer, which every
merge the forge makes carries, and only when they are this forge's own. The forge is $GITHUB_SERVER_URL
in CI, otherwise the `origin` remote; when neither names one, nothing is skipped. The rest of that
line is screened like any other.

Two kinds of pattern apply. The generic ones (private IP ranges, home directories, internal-only
host names) live here; a line holding the marker `publication-screen: allow` is exempt from them,
and so are this script and its test, which spell them out. The private ones come from
$PUBLICATION_SCREEN_PATTERNS, one case-insensitive regular expression per line, never enter the
repository and apply everywhere. A finding names its pattern by label or number, never the pattern
or the matching text, so a CI log leaks neither. In CI a missing or empty
$PUBLICATION_SCREEN_PATTERNS is an error, except with --generic-only, the mode of the public
mirror's own workflow, which has no private list. That mode is refused in any CI but GitHub's and
beside a private list, so that the forge's CI cannot fall into it. Exit code: 0 clean, 1 findings,
2 setup error.
"""

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from urllib.parse import urlsplit

ALLOW = "publication-screen: allow"
HOST_SUFFIX = r"(?:lan|home\.arpa|intranet|internal|local|corp)"
GENERIC = {
    "home directory": re.compile(r"(?<![\w.-])(?:/home/|/var/home/|/Users/|[A-Za-z]:\\Users\\)[A-Za-z0-9._-]+"),
    # a host name in a URL, an address or before a port or path, so that code like `threading.local()` passes
    "internal host": re.compile(
        rf"(?:(?<=//)|(?<=@))[\w-]+(?:\.[\w-]+)*\.{HOST_SUFFIX}\b"
        rf"|\b[\w-]+(?:\.[\w-]+)*\.{HOST_SUFFIX}(?=:\d|/)"
        r"|\b[\w-]+\.(?:lan|home\.arpa)\b",
        re.IGNORECASE,
    ),
    # RFC 1918 and the shared range 100.64.0.0/10
    "private IPv4": re.compile(
        r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
        r"\.\d{1,3}\.\d{1,3}\b"
    ),
    "private IPv6": re.compile(r"\bf[cd][0-9a-f]{2}:[0-9a-f:]*:[0-9a-f]{1,4}\b", re.IGNORECASE),
}
COMMIT = re.compile(r"[0-9a-f]{40}")
MIRROR_SERVER = "https://github.com"
SELF = {"scripts/publication_screen.py", "tests/test_publication_screen.py"}
# The forge writes `Reviewed-on: <its URL>/<owner>/<repo>/pulls/<number>` into the trailers of every
# merge it makes, and a merge cannot be made without it. Only the scheme and host are skipped, and
# only when they are this forge's: a trailer copied from another forge, an address or user-info as
# host, and the owner and repository names are all still screened.
MERGE_TRAILER = re.compile(r"Reviewed-on: (?P<base>https?://[^\s/@]+)(?P<path>/[^\s/]+/[^\s/]+/pulls/\d+)")


class SetupError(Exception):
    pass


def git(*args: str, stdin: bytes | None = None) -> bytes:
    try:
        return subprocess.run(["git", *args], check=True, capture_output=True, input=stdin).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise SetupError(f"git {args[0]} failed; run from inside the repository") from error


def private_patterns() -> list[re.Pattern[str]]:
    patterns = []
    lines = [line.strip() for line in os.environ.get("PUBLICATION_SCREEN_PATTERNS", "").splitlines()]
    for number, line in enumerate(filter(None, lines), 1):
        try:
            patterns.append(re.compile(line, re.IGNORECASE))
        except re.error as error:
            raise SetupError(f"private pattern {number} is not a valid regular expression") from error
    return patterns


def screen(where: str, text: str, private: list[re.Pattern[str]], generic: bool = True) -> Iterator[str]:
    """One finding per matching pattern and line: generic patterns by name, private ones by number."""
    for number, line in enumerate(text.splitlines(), 1):
        if generic and ALLOW not in line:
            yield from (f"{where}:{number}: {label}" for label, p in GENERIC.items() if p.search(line))
        yield from (f"{where}:{number}: private pattern {i}" for i, p in enumerate(private, 1) if p.search(line))


def forge() -> str | None:
    """This forge's `<scheme>://<host>[:<port>]`, lower case: CI's server URL, else the `origin` remote's."""
    url = os.environ.get("GITHUB_SERVER_URL")
    if not url:
        remote = subprocess.run(["git", "config", "--get", "remote.origin.url"], capture_output=True, text=True)
        url = remote.stdout.strip()
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    return f"{parts.scheme}://{parts.hostname}" + (f":{port}" if port else "")


def without_merge_trailer(message: str, own: str | None) -> str:
    """The message with the forge's own scheme and host cut from each merge trailer in its last paragraph.

    The rest of the line stays, so it is still screened and line numbers stay.
    """
    lines = message.splitlines()
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1
    start = end
    while start and lines[start - 1].strip():
        start -= 1
    for i in range(start, end):
        match = MERGE_TRAILER.fullmatch(lines[i].strip())
        if own and match and match["base"].lower() == own:
            lines[i] = match["path"]
    return "\n".join(lines)


def decode(data: bytes) -> str | None:
    """The text of a file, or None for a binary one."""
    return None if b"\0" in data[:8192] else data.decode(errors="replace")


def objects(shas: Iterable[str]) -> Iterator[tuple[str, bytes]]:
    """Each object's id and content, read whole: sizes delimit them, so no byte in a message can."""
    batch = git("cat-file", "--batch", stdin="".join(f"{sha}\n" for sha in shas).encode())
    while batch:
        header, _, batch = batch.partition(b"\n")
        fields = header.decode().split(" ")
        if len(fields) != 3:  # `<id> missing`
            raise SetupError(f"git cat-file: object {fields[0]} is missing")
        sha, _, size = fields
        data, batch = batch[: int(size)], batch[int(size) + 1 :]
        yield sha, data


def history(private: list[re.Pattern[str]], commit: str | None = None) -> Iterator[str]:
    """Findings in everything any ref reaches, or with `commit` in what that commit reaches, skipping nothing."""
    revisions = commit or "--all"
    listed = git("rev-list", "--objects", revisions, "--filter=object:type=blob").decode(errors="replace")
    paths = {}
    for line in listed.splitlines():
        sha, _, path = line.partition(" ")
        if path:
            paths.setdefault(sha, path)
    # `rev-list` names one path per content; a file with the same content elsewhere shows only as a change
    named = git("log", revisions, "--format=", "--name-only", "--no-renames", "-m", "--root", "-z")
    changed = {path.strip("\n") for path in named.decode(errors="replace").split("\0")}
    for path in sorted((changed | set(paths.values())) - {""}):
        yield from screen(f"path {path}", path, private, generic=path not in SELF)
    for sha, data in objects(paths):
        if (text := decode(data)) is not None:
            yield from screen(f"{paths[sha]} (blob {sha[:12]})", text, private, generic=paths[sha] not in SELF)
    # `git log` ends a message at its first NUL byte, so commits and tags are read as objects
    own = None if commit else forge()
    commits = git("rev-list", revisions).decode().split()
    for sha, data in objects(commits):
        head, blank, message = data.decode(errors="replace").partition("\n\n")
        yield from screen(f"commit {sha[:12]}", head + blank + without_merge_trailer(message, own), private)
    if commit:
        return  # the mirror gets its tags as bare names on a commit, never a tag object
    refs = git("for-each-ref", "refs/tags", "--format=%(objecttype) %(objectname) %(refname:short)").decode()
    tags = {sha: name for kind, sha, name in (ref.split(" ", 2) for ref in refs.splitlines()) if kind == "tag"}
    for sha, data in objects(tags):
        yield from screen(f"tag {tags[sha]}", data.decode(errors="replace"), private)


def working_tree(private: list[re.Pattern[str]]) -> Iterator[str]:
    root = git("rev-parse", "--show-toplevel").decode().strip()
    for path in filter(None, git("ls-files", "-z").decode().split("\0")):
        try:
            with open(os.path.join(root, path), "rb") as f:
                text = decode(f.read())
        except FileNotFoundError:
            continue  # deleted, not yet committed
        if text is not None:
            yield from screen(f"{path} (working tree)", text, private, generic=path not in SELF)


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(description="Refuses environment details.", allow_abbrev=False)
    mode = made.add_mutually_exclusive_group()
    mode.add_argument("--stdin", action="store_true", help="screen only standard input")
    mode.add_argument("--commit", metavar="SHA", help="screen only the history of this commit, skipping nothing")
    mode.add_argument("--generic-only", action="store_true", help="the public mirror's CI: without the private list")
    return made


def refuse_generic_only(private: list[re.Pattern[str]]) -> None:
    if private:
        raise SetupError("--generic-only beside a private list: run without it")
    if os.environ.get("CI") and os.environ.get("GITHUB_SERVER_URL") != MIRROR_SERVER:
        raise SetupError("--generic-only is for the public mirror's CI; here the private list is required")


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    try:
        private = private_patterns()
        if args.generic_only:
            refuse_generic_only(private)
        elif not private:
            if os.environ.get("CI"):
                raise SetupError("PUBLICATION_SCREEN_PATTERNS is empty: set it as a CI secret")
            print("note: PUBLICATION_SCREEN_PATTERNS is empty; screening generic patterns only", file=sys.stderr)
        if args.stdin:
            findings = list(screen("stdin", sys.stdin.read(), private))
        elif args.commit is not None:
            if not COMMIT.fullmatch(args.commit):
                raise SetupError("--commit: not a full commit hash, 40 lower-case hexadecimal characters")
            findings = list(history(private, args.commit))
        else:
            findings = list(history(private))
            if not os.environ.get("CI"):
                findings += working_tree(private)
    except SetupError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for finding in findings:
        print(finding)
    print(f"publication screen: {len(findings)} findings", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
