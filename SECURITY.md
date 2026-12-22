# Security policy

## Supported versions

Only the latest release is supported: the newest tag `vX.Y.Z` and the image built from it
([CONTRIBUTING.md § Commits](CONTRIBUTING.md#commits)). Security fixes go into `main` and ship in
the next release; upgrade to it.

## Reporting a vulnerability

Report it privately on GitHub, with
[Report a vulnerability](https://github.com/MintBlueJelly/checkpointsmith/security/advisories/new),
not in an issue or a pull request. You get an answer there, and the advisory is published once a
release holds the fix.

Include:

- the commit or image the problem was found in;
- the recipe and the files that show the problem, with anything from a real deployment removed;
- what you expected and what happened.

## Scope

- **In scope:** checkpointsmith and its recipes. Examples: a crafted recipe, index, safetensors
  header or adapter that makes checkpointsmith read or write outside its source and output
  directories, or run code; a source that passes the pinned-hash check although its bytes differ;
  a checkpoint that passes `verify` although it differs from its recipe; a build that changes an
  existing output directory or a file in the cache; a serving example or a result file that makes
  `card` run code, write anything but its `--out`, or show a path, URL, host or text it should leave
  out.
- **Out of scope:**
  - The content of the two companions that `verify` reports without hashing, `README.md` and
    `.cache/huggingface/` ([docs/cli.md § verify](docs/cli.md#verify-recipe-dir---json)).
  - The trustworthiness of a published checkpoint's weights themselves: checkpointsmith checks that
    they are the pinned bytes, not that those bytes behave well.
  - What bfcl-eval executes for `scripts/bfcl_suite.py`: it evaluates the calls a model writes, so
    that suite is only for a checkpoint you trust.
  - Vulnerabilities in Python, NumPy, `huggingface_hub`, `tomlkit` or another dependency that
    checkpointsmith does not make reachable; report those to their projects.
