# ADR-0010: Golden-test fixtures

**Status:** Accepted
**Date:** 2026-12-18

## Context

The golden tests of C-3 compare the quantizer and the lm_head merge with published bytes on small
pinned slices: one routed expert's `down_proj` (layer 13, expert 130) in BF16 from
`Qwen/Qwen4-35B-A3B` and in NVFP4 from `sambit9238/Qwen4-35B-A3B-NVFP4` and
`nvidia/Qwen4-35B-A3B-NVFP4` (about 3.3 MB together), and 64 rows of `lm_head` with the matching
LoRA rows of `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`. All sources are Apache-2.0. Tests run
in CI and on contributors' machines.

## Options considered

- **Committed fixtures:** a script fetches each pinned byte range and checks its sha256; the slices
  are committed under `tests/`, and NOTICE names each source. Tests run offline everywhere; the
  history carries about 4 MB of binary data.
- **Fetched in CI:** tests fetch the ranges at the pinned revisions and check their sha256. No
  binaries in git, but every run depends on the Hub being reachable and not rate-limiting.
- **Git LFS:** keeps the history small; adds tooling and a mirror's LFS quota, for 4 MB.

## Decision

Fixtures are committed under `tests/fixtures/`. `scripts/fetch_fixtures.py` lists each fixture's
repository, revision, file, tensor and byte range with its sha256, fetches them, and refuses on a
mismatch; `--check` verifies the committed files without network. The script composes the ranges
into the quantizer's golden slice, the lm_head rows, and, with a few small synthetic tensors, the
hub cache from which the test recipe `tests/fixtures/recipe.toml` builds offline. The lm_head rows'
expected merged bytes come from a build whose lm_head shard has the sha256 that
[ADR-0008](0008-lm-head-merge.md) names; no repository holds them. NOTICE names every fixture source
and its license.

## Consequences

- A fixture change is a reviewed binary diff with its provenance in the script.
- The publication screen checks the fixture files' paths and the script like any other file.
