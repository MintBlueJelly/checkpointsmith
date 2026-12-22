# ADR-0007: Source of the MTP tensors

**Status:** Accepted
**Date:** 2026-12-18

## Context

Both recipes take all 31 `mtp.*` tensors from `nvidia/Qwen4-35B-A3B-NVFP4` at `00b1f612…`.
NVIDIA's commit names them as Qwen's updated MTP weights. Hashed in full over HTTP range requests,
the 31 tensors are identical in name, dtype, shape and sha256 to those of `Qwen/Qwen4-35B-A3B` at
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. The build downloads NVIDIA's shards anyway, for the
routed experts; Qwen's MTP tensors sit in three BF16 shards of 9.75 GB. The card (C-8) states the
provenance of every part.

## Options considered

- **From NVIDIA, the card naming Qwen as origin:** no extra download; the recipe records the
  per-tensor hashes and Qwen's revision, so the claim is checked on every build. Provenance runs
  through a second party's copy.
- **From Qwen directly:** the card names the original author directly; 9.75 GB more download per
  build site, for identical bytes.

## Decision

Both recipes graft the MTP tensors from NVIDIA's checkpoint. The graft step records, for each of
the 31 tensors, its sha256 (`sha256`), with `Qwen/Qwen4-35B-A3B` and revision `c93e56b8…` as their
origin (`origin`), and checks every grafted MTP tensor against those hashes before writing. The
card states that the MTP layer is Qwen's, taken from NVIDIA's checkpoint.

The evidence stays repeatable: the 31 hashes as read from Qwen's repository are a fixture
(`tests/fixtures/`), a test compares the recipes' tables with it, and `scripts/fetch_fixtures.py`
hashes the tensors again from Qwen's repository by range requests when asked to (network only on
that request).

## Consequences

- A later NVIDIA revision whose MTP tensors differ from Qwen's fails the build instead of changing
  the card's claim silently.
- The published variant quantizes these same bytes, so its error is measured against Qwen's BF16
  weights (C-5, [ADR-0009](0009-nvfp4-and-mtp-experts.md)).
