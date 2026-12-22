# ADR-0008: Arithmetic of the lm_head LoRA merge

**Status:** Accepted
**Date:** 2026-12-22

## Context

Both recipes merge an lm_head-only LoRA (`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` at
`b34eb577…`, rank 37, alpha 37) into the BF16 `lm_head.weight` [248320, 2048]. The merge has to be
host-independent (C-1, [ADR-0004](0004-host-independent-arithmetic.md)). An independent
implementation checks it: the reference merge, `(W.float() + alpha/r * (B @ A)).to(bfloat16)` in
torch, in chunks of 8,192 rows, on the same sources.

Every product of two BF16 values is exact in float32 (8 + 8 significant bits fit in 24) unless it
underflows, so a float32 product summed over the rank in index order gives one defined result;
NumPy computes the product and the sum as separate operations. The base shard that holds `lm_head`,
grafted, with the LoRA merged in three ways, compares with the reference's shard as follows (the
whole shard hashed):

| Arithmetic | Shard sha256 equals the reference's | BF16 values differing from the first row |
| --- | --- | --- |
| NumPy, float32, rank summed in index order, then W added, then rounded to BF16 (ties to even) | Yes | 0 |
| NumPy, float64 sum, then W added, one rounding to BF16 | No | 2,559 of 508,559,360 |
| torch 2.14.0 on the CPU (MKL, AVX-512, 12 threads), the reference's formula | Yes | 0 |

## Options considered

- **NumPy, float32 in index order:** reproduces the reference's shard bit for bit;
  host-independent under ADR-0004; no torch.
- **NumPy, float64 with one rounding:** slightly more exact and host-independent, but no
  independent implementation confirms its bytes.
- **torch, as the reference:** matches on the measured host, but MKL's summation order may change
  with CPU type and thread count, and torch enters the image.

## Decision

The merge computes, per row chunk: an accumulator of zeros in float32; for k = 0 … r−1 in order,
the accumulator plus `B[:, k] * A[k, :]` (element-wise, float32); then `W` (BF16 widened to float32)
plus `s` times the accumulator, in float32, where `s` is `alpha / r` computed in float64 and
rounded to float32; then rounding to BF16, nearest with ties to even. A value that is not finite
after the rounding to BF16 refuses the build. The chunk size changes nothing in the result.

The merge reads the adapter's configuration and refuses any setting that changes this formula:
`use_rslora`, `use_dora`, a `rank_pattern` or `alpha_pattern`, `fan_in_fan_out`, a bias other than
`none`, and `modules_to_save`.

## Consequences

- The lm_head shard of both recipes equals the reference's shard (`cb3a9565…79650f`), and the
  golden test's merged rows come from it ([ADR-0010](0010-golden-fixtures.md)).
- A LoRA whose `alpha / r` is not exactly representable in float32 still follows the same order;
  its result is defined by these steps, not by any torch version.
