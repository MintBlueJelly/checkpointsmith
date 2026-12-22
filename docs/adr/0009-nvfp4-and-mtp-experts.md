# ADR-0009: NVFP4 quantizer, the MTP experts' layout and the shard writer

**Status:** Accepted
**Date:** 2026-12-22

## Context

C-3 needs NVFP4 weight-only quantization (W4A16, group size 16) in ModelOpt layout with max and
searched block scales, on the CPU and under the arithmetic rules of
[ADR-0004](0004-host-independent-arithmetic.md). A NumPy prototype, checked on one routed expert's
`down_proj` (layer 13, expert 130, [2048, 512]) against Qwen's BF16 weights, reproduced
`sambit9238/Qwen4-35B-A3B-NVFP4`'s tensor with max scaling (100 % of the block scales, 99.98 % of the
packed bytes, the rest rounding ties; 9.485 % relative error) and reached the 8.127 % of
`nvidia/Qwen4-35B-A3B-NVFP4` with a per-block scale search; about 40 % of NVIDIA's blocks map their
largest value to 4 rather than 6.

The published variant (C-5) quantizes the MTP layer's routed experts, stored fused in BF16 as
`mtp.layers.0.mlp.experts.gate_up_proj` [256, 1024, 2048] (gate in the first 512 rows) and
`mtp.layers.0.mlp.experts.down_proj` [256, 2048, 512], to NVFP4 weight-only;
`Qwen4-35B-A3B-NVFP4-LangFix` keeps them in BF16. The checkpoint is in ModelOpt layout:
`config.json`'s `quantization_config` has `quant_algo: MIXED_PRECISION` and a `quantized_layers`
table (130 `FP8` and 40 `NVFP4` entries in the base), mirrored in `hf_quant_config.json`; the loader
treats a layer the table does not list as not quantized.

Read in upstream vLLM's loader source (`vllm-project/vllm` at `cc01988`, `modelopt.py`), as is the
statement above:

- `W4A16_NVFP4` is accepted per layer inside `MIXED_PRECISION`; MoE experts with it run on Marlin
  kernels. Per expert and projection the loader expects `weight` U8 [N, K/2], `weight_scale` E4M3
  [N, K/16] and `weight_scale_2` F32, and no `input_scale`. A published checkpoint
  (`local-inference-lab/Qwen4-35B-A3B-NVFP4` at `79ff2f57`) stores its MTP experts this way.
- The MTP model remaps `quantized_layers` entries from `mtp.layers.0.*` to its own layer index
  (`_remap_quantized_layers`), so one entry under `mtp.layers.0` reaches the draft layer. The
  precedent also lists the remapped index and nine `mtp.*` patterns under `ignore`; the remap makes
  the first redundant, and the base's `ignore` lists no `mtp.*` pattern.
- For fused gate and up weights, the NVFP4 MoE loader takes gate's `weight_scale_2` for both
  halves and only logs a warning when up's differs. NVIDIA's routed experts give both the same
  value (240 of 240 checked in layer 39).

## Options considered

**The quantizer:**

- **Own NumPy implementation:** host-independent under ADR-0004, small image, full control of the
  ModelOpt layout; correctness rests on golden tests against the published checkpoints.
- **NVIDIA Model Optimizer on the CPU:** `NVFP4QTensor.quantize` runs on the CPU and is NVIDIA's
  reference. It brings torch and modelopt into the image, its arithmetic follows torch's kernels,
  and its error-minimising scale search belongs to calibration flows rather than that function.
- **llm-compressor's `model_free_ptq` with a conversion:** quantizes shards directly to `NVFP4A16`,
  in the compressed-tensors layout. No converter to the ModelOpt layout exists, its global scale is
  stored inverted (a float32 round trip that is not bit-exact), and it needs torch.

**The MTP experts' layout:**

- **A global scale per projection** instead of one shared by gate and up: slightly lower error for
  the smaller projection, but the loader dequantizes both halves with gate's scale, so up would
  load wrong.
- **The quantized experts written into the shard that held the fused tensors:** one file fewer,
  but that shard is rewritten either way; a separate shard keeps the old shard's rewrite a plain
  removal and the new tensors in one place.

**How `lock` knows which carried shard a quantize step changes**, which the output's index no
longer shows:

- **A `fused_shard` parameter on the step, checked by the build:** exact, and needs nothing but the
  recipe.
- **`lock` finding the shard in the pinned source index, read from the hub cache
  (`lock --cache`):** exact without a recipe parameter, but it changes the CLI
  ([ADR-0005](0005-recipes-and-cli.md)) and needs the cache present to lock.
- **Counting one differing shard per quantize step:** lets a tampered shard through when a graft
  already explains the shrunk one, and cannot lock a step whose fused tensors lie in two shards.

**Shards with `__metadata__`:**

- **Keep it when it has at most one key:** the library writes several keys in an order that
  changes from run to run, so only those are reproducible.
- **Refuse every shard with `__metadata__`:** simpler, but narrows C-3's "any sharded safetensors
  checkpoint", as many shards carry `{"format": "pt"}`.

## Decision

The quantizer is own NumPy code.

**NVFP4, ModelOpt layout.** For a weight `W` [N, K], K a multiple of 16:

- `weight_scale_2` (float32 scalar) is `amax / (6 × 448)`, with `amax` the largest absolute value
  of `W`, or of every tensor that must share the scale.
- `weight_scale` [N, K/16] holds one E4M3 code per 16 consecutive values along K: the nearest E4M3
  value (ties to even, at most 448) to `amax_block / 6 × m / weight_scale_2`. Max scaling uses
  m = 1. The search tries the 191 values m_i = (800 + 5i) / 1000, i = 0 … 190, each computed in
  float64 and rounded to float32, in that order, and keeps, per block, the first candidate with the
  smallest sum of squared errors over its 16 values, summed in index order. All quantizer
  arithmetic is float32.
- `weight` [N, K/2] (U8) holds the nearest E2M1 code of `W / (block scale × weight_scale_2)`,
  sign in bit 3, two codes per byte with the even element in the low nibble. A value halfway
  between two codes takes the even code (the values 0, 1, 2 and 4): on the golden slice, with
  sambit9238's own block scales, this matches 524,288 of 524,288 packed bytes, against 99.9798 %
  for ties to the smaller magnitude (measured).
- No `input_scale` (weight-only).

**The quantize step** (`quantize_nvfp4`, in the published variant's recipe after the steps it
shares with `Qwen4-35B-A3B-NVFP4-LangFix`): each expert's fused tensors are split into `gate_proj`
and `up_proj` [512, 2048] and `down_proj` [2048, 512] and quantized with searched scales
(`scales = "searched"`; `"max"` selects max scaling). Gate and up of one expert share one
`weight_scale_2`, computed from the larger of their two maxima; down has its own. The 256 × 3 × 3
tensors go into a new shard, `model-mtp-nvfp4.safetensors`; the shard that held the two fused
tensors is rewritten without them. The step names that shard in its `fused_shard` parameter, and
the build refuses, before writing, unless both fused tensors lie there.
`"mtp.layers.0.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16}` is added to
`quantized_layers` in both config files.

**Error bound.** The step computes, per tensor and under ADR-0004's rules, the relative error
‖W_q − W‖ / ‖W‖ against the BF16 source, for searched and for max scaling: the squared errors are
added row by row into per-column float64 sums, then the columns are added, both in index order.
The reported means are the unweighted means over the 768 tensors. The bounds (C-5: a searched mean
of at most 8.2 %, at least 1 percentage point below max scaling) are the step's `max_mean_error`
and `min_margin`; a breach refuses the build with no output.

**Shard writer.** A shard whose tensor set changes is written byte-identical to what the
`safetensors` library (the pinned version) writes for the same tensors and metadata: its tensor
order (by the library's dtype order, wider types first, then by name), its key order within an
entry, its header padding. A rewritten shard keeps its source's `__metadata__`, written first as
the library writes it, when the object has at most one key; the library writes several keys in a
hash map's order, which changes from run to run (`safetensors` 0.8.0, checked), so a shard with
more is refused before writing. The base shards have none. The new shard has no `__metadata__`.
Tensors stream one at a time.

**JSON files.** `config.json`, `hf_quant_config.json` and `model.safetensors.index.json` are
rewritten in their source's format: the same indentation (two spaces in `config.json` and the
index, four in `hf_quant_config.json`), keys in their existing order with new keys appended at the
end of their object, `ensure_ascii` off, and a final newline only where the source has one (none of
the three has). The index's `weight_map` drops the two fused tensors and appends the new tensors in
name order; its `metadata.total_size` is updated only when the source has one (the base's
`metadata` is empty).

**Golden tests** ([ADR-0010](0010-golden-fixtures.md)) on the pinned slice: max scaling matches
100 % of sambit9238's block scales and 100 % of its packed bytes; the search's relative error
equals NVIDIA's 8.127 % to three decimals. Unit tests cover the tie at each boundary between codes,
since the slice only holds ties where two rules agree.

## Consequences

- The project owns the quantizer's correctness; the golden tests and the build's error report
  (C-5) carry it.
- The build checks C-5's bound on all 768 tensors. Measured on the published variant's build:
  searched mean 8.146 %, max-scaling mean 9.407 %, a margin of 1.261 points; the bound holds with
  0.054 points to spare. A breach refuses the build.
- The search costs 191 trial quantizations per tensor: the published variant's build took 24 to
  25 minutes on a workstation (measured), in one process.
- Loading in vLLM and the MTP acceptance are measured as C-7 states
  ([ADR-0011](0011-standard-evaluation.md)); the single `mtp.layers.0` entry is part of what that
  load proves.
