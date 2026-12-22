# ADR-0002: Dependencies and package layout

**Status:** Accepted
**Date:** 2026-12-18

## Context

Every operation of C-3 works on tensors that a recipe names, on the CPU, within a memory bound set
by the largest tensor a step rewrites. The arithmetic of the lm_head merge
([ADR-0008](0008-lm-head-merge.md)) and of the NVFP4 quantizer
([ADR-0009](0009-nvfp4-and-mtp-experts.md)) needs nothing beyond NumPy. Each dependency ends up in
the image (C-6) and in the reproducibility argument (C-1): a library whose arithmetic depends on the
host cannot produce a value that is written.

## Options considered

- **numpy, huggingface_hub, tomlkit, own safetensors reader and writer:** NumPy for the arithmetic,
  huggingface_hub for downloads and Hub metadata, tomlkit for the lock step's edit of a recipe
  ([ADR-0005](0005-recipes-and-cli.md)). The `safetensors` library writes a shard only from tensors
  held in memory at once, which breaks C-3's bound for a new shard, and a graft needs raw byte
  ranges rather than decoded tensors; so reading and writing are own code with strict header
  checks ([ADR-0003](0003-reading-downloads.md)). The image stays near 150 MB.
- **The same, with `safetensors` reading at runtime:** its Rust parser checks headers and is well
  tested. The own writer and the byte-range access for grafts are still needed, so it adds a
  dependency without removing code.
- **torch on the CPU for the arithmetic:** its matrix products run through MKL or oneDNN, whose
  summation order may change with CPU type and thread count; the image grows by more than 1 GB.

## Decision

- **Runtime dependencies:** `numpy`, `huggingface_hub`, `tomlkit`. No torch, no transformers, no
  datasets. `safetensors` is a development dependency: tests cross-check every shard the writer
  produces with it.
- **Layout:** a `src/checkpointsmith/` package; the CLI uses `argparse` from the standard library.
- **Versions:** pinned in `uv.lock`, and in a hash-locked `requirements.txt` for the image
  ([ADR-0013](0013-image-and-release.md)).

## Consequences

- The project owns its safetensors parser, an input-facing parser of third-party files; its checks
  are listed in [ADR-0003](0003-reading-downloads.md) and tested with crafted headers.
- A NumPy upgrade is a change to review against the arithmetic rules of
  [ADR-0004](0004-host-independent-arithmetic.md); CI's hash comparison (C-1) catches a change in
  results.
