# ADR-0004: Host-independent arithmetic

**Status:** Accepted
**Date:** 2026-12-18

## Context

C-1 requires the same bytes from the same recipe on any host: CI and a workstation with a different
CPU must agree. Floating-point results depend on the order of operations. NumPy's reductions
(`sum`, `mean`, `dot`) use pairwise or blocked summation whose grouping can follow the SIMD path a
CPU selects; matrix products go to a BLAS whose blocking follows CPU type and thread count;
`exp` and `log` come from libraries that may round differently. A value written to a checkpoint,
and a choice that decides one (the NVFP4 scale search's best scale per block), must avoid all of
these. Element-wise IEEE 754 arithmetic (one add, multiply, divide or comparison per element) gives
the same result on every conforming CPU, whatever the vector width.

## Options considered

- **Element-wise rules:** written values and decisions use element-wise NumPy arithmetic only;
  sums run in an explicit fixed order; rounding to BF16, E4M3 and E2M1 is bit and table arithmetic.
  Slower than BLAS ([ADR-0009](0009-nvfp4-and-mtp-experts.md#consequences) estimates the
  scale search's cost).
- **float64 with NumPy's reductions:** simpler code, and float64 makes differences rare; a rare
  near-tie can still flip a choice on another host, which CI's comparison would catch as a failed
  C-1.
- **Integer fixed-point arithmetic throughout:** exact by construction; much more code, slower and
  harder to review.

## Decision

In every code path that produces a written value or decides one:

- **Arithmetic is element-wise**: `+`, `-`, `*`, `/`, `sqrt` (IEEE 754 rounds it correctly),
  comparisons, `abs`, `maximum`, `minimum`, `where`, bit operations, on NumPy arrays of a fixed
  dtype. A sum over an axis is a loop over that axis that adds one slice at a time, in index order.
- **The only reduction** is the maximum of absolute values, after a check that no value is NaN:
  `max` of signed values is not order-independent (`max(0.0, -0.0)` depends on the order).
- **Casts** from float to integer happen only after a range check.
- **Everything else is excluded there:** matrix products, `dot`, `einsum`, `sum`, `mean`, `std`,
  `prod`, `cumsum`, `linalg`, `exp`, `log`, non-integer powers, and any library that calls a BLAS.
- **Rounding** to BF16, E4M3 and E2M1 is done with integer bit operations or lookup tables,
  rounding to nearest with ties to even unless a format's reference behaviour (checked by a golden
  test) says otherwise.
- **A search** keeps its best candidate by element-wise comparison, candidate by candidate in the
  documented order; a tie keeps the earlier candidate.
- **Checks that decide a refusal** (an error bound a recipe asserts) follow the same rules, in
  float64, with the summation order the check's record names.
- **NumPy is pinned**; reports (errors, statistics) that are printed and decide nothing may use any
  arithmetic.

A test scans the operations' source against an allowlist of the NumPy calls above and fails on any
other. CI and a workstation build the same test recipe and compare every output hash (C-1's
verification).

## Consequences

- Under these rules, the lm_head merge reproduces the shard of a reference merge in torch bit for
  bit ([ADR-0008](0008-lm-head-merge.md)).
- The quantizer's search loops over candidates and over the 16 values of a block in a fixed order
  ([ADR-0009](0009-nvfp4-and-mtp-experts.md)).
- CI's comparison on a second CPU type is the standing check of these rules.
