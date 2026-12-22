# ADR-0003: Reading downloaded files and the paths they name

**Status:** Accepted
**Date:** 2026-12-18

## Context

Every source is downloaded from a third party's repository. Its sha256 is pinned (C-2), which
proves the bytes are the reviewed ones, not that they are harmless. Model repositories hold
safetensors shards and JSON configs, and often more: tokenizer files, remote-code `.py` files,
and sometimes pickle files (`.bin`, `.pt`, `.pth`, `.pkl`), which run code when loaded. Paths come
from untrusted places too: a shard's file name from a downloaded index's `weight_map`, the keys of
a recipe's `files` and `[outputs]` tables. A value such as `../x` or `/etc/x` would read or write
outside the source and output directories. Command-line arguments come from the operator and are
trusted.

## Options considered

- **Parse only safetensors, JSON and TOML:** every other source file is copied byte for byte and
  never imported, executed or deserialised; a step refuses a pickle file as input. An adapter that
  exists only as a pickle has to be converted elsewhere first.
- **Also accept `torch.load(weights_only=True)`:** opens legacy `.bin` adapters through torch's
  restricted unpickler. Needs torch ([ADR-0002](0002-dependencies-and-layout.md) rejects it), and a
  pickle remains a program whose restrictions have been bypassed before.

## Decision

checkpointsmith interprets only safetensors files, JSON files and its own TOML recipes. Every other
file a recipe carries is copied byte for byte. A step whose input is a pickle format refuses before
anything is written. No download runs with remote code enabled. This is an invariant in
[AGENTS.md](../../AGENTS.md#invariants).

**Paths.** Every path that a recipe, an index or a header names is checked before it is opened:

- a path inside a source, the cache or the output is relative, normalised, uses `/` only, and has
  no `..` component, no empty component, no backslash and no control character;
- a shard named by an index must be a file the recipe declares for that source;
- after resolving symbolic links, a file read from the cache stays under the cache's root, and
  every file written stays under `<out>.partial`.

**Headers.** The own safetensors reader refuses, before reading any tensor data:

- a header length larger than the file or than 100 MiB, or a header that is not a JSON object of
  tensor entries plus an optional `__metadata__` of strings;
- a tensor name that occurs twice in the header (the JSON is parsed with a hook that refuses
  duplicate keys);
- a dtype outside the list the code holds; a shape or offset entry that is not a non-negative
  integer (JSON `true` and `1.0` included); a shape whose element count times the dtype's size
  differs from the entry's byte length;
- data offsets that are out of order, overlap, leave gaps, or end anywhere but at the end of the
  file. Out of order means a tensor whose begin comes after its end; overlaps and gaps are checked
  over the offsets in sorted order, whatever order the header lists the entries in.

## Consequences

- Remote-code files are carried for serving and never run by checkpointsmith; whether a server runs
  them is the deployment's choice.
- Each refusal above has a test with a crafted input
  ([SECURITY.md § Scope](../../SECURITY.md#scope) names this class of report).
