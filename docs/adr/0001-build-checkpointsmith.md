# ADR-0001: Build checkpointsmith

**Status:** Accepted
**Date:** 2026-12-22

## Context

The published variant, `Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4`
([REQUIREMENTS.md § Core](../REQUIREMENTS.md#core), C-5), is built from three published
checkpoints: routed-expert and MTP tensors grafted byte for byte between two NVFP4 checkpoints in
ModelOpt layout, an lm_head-only LoRA merged into one shard, and the MTP layer's routed experts
quantized to NVFP4 weight-only. Its comparison partner, `Qwen4-35B-A3B-NVFP4-LangFix`, is the same
build with the MTP experts left in BF16. A tool for this has to work on pre-quantized tensors in
ModelOpt layout, pin every source file by sha256, rebuild byte for byte, and run on the CPU within
bounded memory.

The tool's name is the repository's name, the Python package, the CLI command, the image name and
the "built with" line of every model card (C-8). The published models get their own neutral names
(C-8); the account that holds the repositories stays the namespace. The name should be free on PyPI:
a reader who wants to rebuild a variant and types `pip install` with a name that another project
holds would install that project's code.

## Options considered

**The tool**, from the repositories, release metadata and documentation of each:

- **mergekit** (LGPL-3.0) merges tensors lazily with little memory, takes YAML configurations and
  pins a source to a commit (`path@revision`). It does not handle quantized layouts such as NVFP4,
  merges no LoRA into quantized weights, and checks no per-file hash. Extending it would change its
  core.
- **NVIDIA Model Optimizer** (Apache-2.0) is the reference NVFP4 quantizer, with weight-only
  W4A16, an MSE block-scale search and the export that writes `hf_quant_config.json`. Its
  documented flows quantize a loaded model. It grafts nothing and pins nothing.
- **llm-compressor** (Apache-2.0) quantizes a loaded model with `oneshot`, and its
  `examples/mtp/qwen4_moe_mtp.py` quantizes the BF16 Qwen4-35B-A3B, MTP decoder included, to
  dynamic FP8 that way. Its `model_free_ptq` quantizes safetensors shards directly, without a
  model definition or calibration data, including the weight-only `NVFP4A16` scheme. Both write
  the compressed-tensors layout, while every source is in ModelOpt layout; a checkpoint's
  `quantization_config` names one method, so its tensors are not mixed across the two layouts
  without a conversion. It grafts nothing, merges no adapter and pins no file hash.
- **AutoRound** (Apache-2.0) quantizes whole models with tuned rounding and recommends the
  compressed-tensors export for NVFP4.
- **PEFT** (Apache-2.0) merges a LoRA into a loaded model; on a quantized base it dequantizes and
  requantizes, so the other bytes change.
- **model_signing** (Apache-2.0) hashes every file into a manifest, signs it and verifies it. It
  builds nothing.
- **BrainSurgery** (MIT) applies declarative YAML plans to checkpoint tensors; its documentation
  mentions neither quantized tensors nor hash pinning, and it has no release.
- **huggingface_hub** (Apache-2.0) renders model cards from templates with model-index results.
- **No tool:** build with scripts inside a deployment's job, without pinned sources, tests or a
  card.

None of the surveyed tools combines per-file sha256 pins, a byte-for-byte rebuild, and grafting
or merging on ModelOpt-layout checkpoints.

**The name:**

- **`checkpointsmith`:** says what it works on; free on PyPI, as a GitHub user, organisation and
  repository name, on Hugging Face and on npm. Long to type.
- **`graftwright`:** short and free everywhere checked, but names one of the operations.
- **`ckptsmith`:** free everywhere checked; harder to read aloud.
- **A short alias such as `cksm` next to the long name:** less to type; a second command name to
  keep stable and test, one letter from coreutils' `cksum`, and a shell alias does the same.

## Decision

- **Build checkpointsmith** in this repository: a Python package and CLI with pinned recipes, on the
  safetensors format and `huggingface_hub`, rather than extending mergekit or building with scripts.
  The records that follow decide which further libraries it uses and which parts it writes itself.
- **The name is checkpointsmith**: repository, package, image and the one CLI command. No alias is
  installed.
- **The stable gate** is the first public release, `v1.0.0` ([ADR-0015](0015-publication.md)).
  Until then a record is rewritten in place. From then on, the recipe format, the CLI's commands
  and arguments, and the image's interface are held outside this repository, and a changed
  decision gets a new record that supersedes the old one.

## Consequences

- The project owns the correctness of whatever it writes itself; golden tests against published
  checkpoints check the quantizer and the lm_head merge (C-3,
  [ADR-0010](0010-golden-fixtures.md)).
- Building on the CPU without calibration keeps the tool to weight-only formats (C-10).
- The variants are measured with standard benchmarks, not with code of this repository
  ([ADR-0011](0011-standard-evaluation.md)).
- The PyPI name is free, so a later PyPI release can use it.
