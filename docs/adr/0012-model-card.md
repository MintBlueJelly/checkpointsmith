# ADR-0012: Model card

**Status:** Accepted
**Date:** 2026-12-22

## Context

C-8 asks `card` to render a Hugging Face model card from the recipe, the results of C-7 and a
serving file: a neutral, descriptive name without internal names; provenance and every change; the
build command and the checkpointsmith release; measurements with intervals against each parent and
the speculative-decoding comparison; the tested vLLM serving example with every flag, capacity
values included, and the GPU; known limits; license and NOTICE with a statement that it is no
official release; Hub metadata. A test asserts that no result field outside an allow-list reaches
the card. C-9 lets the serving example be the only tuned values the repository and the card hold.

The results are the tools' own files ([ADR-0011](0011-standard-evaluation.md)), and some fields in
them describe the machine that ran them: lm-evaluation-harness records the base URL and the
tokenizer's local path in `model_args`, bfcl-eval's error entries carry tracebacks with install
paths, and `vllm bench serve` records the served model id, which is a path when a server serves a
directory. On the Hub, `base_model` may list several parents, and `base_model_relation` is one of
`adapter`, `merge`, `quantized` and `finetune`; none covers a build that grafts tensors between
quantized checkpoints and merges a LoRA exactly. The Hub lists a model only under the `base_model`s its
card names, by that relation, and does not follow them to their own base models. From a clone, the package reports version 0.0.0.

## Options considered

- **Rendering:** in Python, sections assembled from the recipe and results, no template engine, the
  test using the same data; or a Jinja2 template (wording editable without code; a dependency, and
  logic split between template and code).
- **Results the card reads:** the tools' raw output files, parsed with an allow-list per tool; or a
  normalised result per model and benchmark that each script writes, so the card reads one format.
- **Where the serving example lives:** beside its recipe in the repository, so the card renders
  from repository files and results; or outside, supplied by the operator at render time, so the
  repository holds no tuned values.
- **The summary:** assembled from the recipe's steps, which says again what the changes say; or
  written for each recipe, which can say why the checkpoint is worth a reader's time, and whose
  claims a review has to check.
- **Relation:** `merge` with every source as `base_model`, which keeps the variant out of the
  quantized versions listed for Qwen's model, where a reader looks for one; `quantized` with Qwen as
  the only parent, which leaves the sources to the card's text; or `quantized` with Qwen and every
  source, which calls the variant a quantization of a LoRA and of checkpoints that are quantized already.
- **The version on the card:** the package version, with `git describe` of the checkout when that
  is 0.0.0; or a version derived from the tags at install time (a build dependency, and a change to
  how the image and the release set it).
- **Naming the measured bytes:** the Hub revision that holds the checkpoint without its card, uploaded
  privately before the measurements, so that a reader can look up and verify what was measured; or
  the commit of this repository whose locked recipe the served files match, which says the same
  through the hashes but names nothing on the Hub. A card can't name the revision it is itself
  part of.
- **The checkpointsmith that measured:** only the card's own release, so that a release which only
  rewords the card needs every measurement again; that release or an earlier one in its history, which
  the card names and a reader can check out; or any version, so that a card can cite what nobody can
  look up.

## Decision

`card <recipe> --results DIR … --out README.md` assembles the card in Python.

- **Front matter:** `license: apache-2.0`; and the base model, the relation to it, the task, languages
  and tags by which the Hub finds a model, as the summary text names them. The published variant is
  `quantized` from `Qwen/Qwen4-35B-A3B`; Changes and Provenance name every source. A summary that names
  no base model leaves the recipe's model sources, as a `merge`. No `library_name`: loading it with Transformers is not tested.
- **Sections, in reading order,** for a reader who decides in the first screen whether to go on, and
  who would not find the changes and the limits behind the tables:
  1. The recipe's `name` (the Hub repository name, [ADR-0005](0005-recipes-and-cli.md)), a summary, a
     sentence that the checkpoint is no official release of any source, and a few results at a glance.
     The summary says what the reader gains and does not repeat the changes. It is a text written for
     the recipe, `recipes/summary/<recipe name>.md`; the figures it shares with the serving example
     and the recipe are tested against them. Which results stand at a glance is fixed in the code
     before anything is measured, so none is picked for looking good: five lm-eval tasks, one BFCL
     category and the line-level rate in German and Japanese against each parent, and acceptance
     length and single-request speed at the serving example's MTP level against recipe (b).
  2. Serving: the tested example from the serving file, and a request to try it with.
  3. Changes, one line per step.
  4. Known limits: what was not measured; that the drafter's precision changes speed, not answers;
     the tested vLLM build; that the serving example is sized for one GPU with nothing else on it;
     what the language-confusion benchmark cannot see; that no table isolates the LoRA; the
     MMLU-Pro subset; that no bias or safety evaluation was done; that the checkpoint carries its base's tokenizer and processor code, which
     `--trust-remote-code` runs.
  5. Measurements. First, which bytes were measured: the published variant's Hub revision, with the
     statement that the card was added after it and that every checkpoint file is the same, with the
     sha256 listed under Build; and recipe (b)'s commit. Then the results, each with its tool and
     version, the server version, settings and item count, and the paired difference with its 95 %
     interval from `checkpointsmith.stats`: quality per lm-eval task against each parent; tool calls
     per BFCL category against each parent, with the items left out as generation errors; language
     confusion (line-level and word-level pass rate and their harmonic mean, as the benchmark's
     scorer aggregates them) per reported language against each parent; for speculative decoding
     against recipe (b), per MTP level and prompt set, acceptance length and rate and single-request
     output tokens per second, paired per prompt, and the rate per draft position and throughput at
     16 concurrent requests as point values with the spread of the repeated pass
     ([ADR-0011](0011-standard-evaluation.md)). The serving example's MTP level is shown, the others
     are folded. The size of the MTP layer's experts in NVFP4 and in BF16 is computed from the
     recipe's shapes.
  6. Build: the commands, every output file's sha256, and the checkpointsmith version: the package
     version, or `git describe --tags` of the checkout when the package reports 0.0.0; a checkout
     with uncommitted changes refuses the card. The published card is rendered from a clone on the
     release tag; any other is a draft.
  7. Provenance: each source with repository, revision and per-file sha256, and the MTP tensors'
     origin in Qwen's repository ([ADR-0007](0007-mtp-source.md)).
  8. License and NOTICE: Apache-2.0, each source's license, each benchmark and dataset with its
     license (one declares none), and "built with checkpointsmith".

  Tables of sha256 are folded: they are for a check, not for reading.
- **A draft** says so in its first line, with every reason that applies. A card is one when it is
  rendered off a release tag, from a result with an item limit, or from results that name the
  published variant by commit instead of Hub revision. So a rehearsal renders every section, and its
  card cannot pass for the published one. A card is a draft too unless every result was measured from
  the card's own release or an earlier release in its history, and every commit a result names is in
  that history, so that whoever has the release can look up what measured. Outside a clone there is
  no history to check, so a card rendered there is always a draft.
- **The results on one card belong together.** Each suite has one result per checkpoint compared, and
  the speculative-decoding benchmark two greedy passes of the published variant and one of recipe (b)
  per MTP level, and one sampled pass of each. The values paired per prompt sum both passes, so
  neither is picked over the other; a level that was not run is named under Known limits. A missing,
  second or unrelated result refuses the card, as do results of one model that name different
  revisions or commits, and a server version other than the serving example's.
- **Results, read raw with an allow-list per tool.** The card reads each tool's own files from the
  result directories and takes only:
  - lm-evaluation-harness: from `samples_*.jsonl`, `doc_id`, `doc_hash`, `prompt_hash` and the
    task's scored metric under its filter; from `results_*.json`, `lm_eval_version`,
    `transformers_version`, the task versions, `n-shot`, `n-samples`, the task hashes and the seeds;
  - bfcl-eval: from result files, `id` and whether `result` is bfcl-eval's error string, never the
    string itself; from score files, the header counts and the failed items' `id` and
    `test_category`;
  - the Language Confusion Benchmark: the per-row key and pass values the script writes;
  - `vllm bench serve`: the `spec_decode_*` fields, request counts, durations and token
    throughputs, and from `--save-detailed` the per-request latencies and output lengths; from the
    recording proxy's file, the per-prompt counts of steps, drafted and accepted tokens, the sha256
    of the output, and the `level`, only to check it against the record's;
  - every script's record, in its fixed schema ([ADR-0011](0011-standard-evaluation.md)). The
    public model id must be a recipe source or a recipe's name, and its Hub revision, or for a
    recipe's name the commit that stands in its place, 40 hexadecimal characters. Of the settings,
    the card shows the numbers and the thinking switch, never another string.

  Nothing else is copied: no URL, path, served model name, traceback, prompt or generated text.
  Every string taken is one line without control characters, and a version must look like one (a
  release such as `0.32.0` or a development build such as `0.1.dev26393+gf247de72b`), so that neither
  a host name nor an address passes for one.
  Two results pair only with the same tool version, server version, settings, limit and item set;
  otherwise `card` refuses and names the difference.
- **The serving example** lives beside its recipe as `recipes/serving/<recipe file name>` (a
  folder of its own, so the image, which carries `recipes/*.toml`, does not take it along):
  `image` (repository, tag and digest, in a public registry), `vllm` (the version string the server
  reports), `gpu` (the model, its memory and what else runs on it), and `args`, every argument after
  `vllm serve <model>`, written as `--flag` or `--flag=value`; and where a compared checkpoint does not
  fit with these, `evaluation_args`, the values that replace some of them in every evaluation run
  ([ADR-0011](0011-standard-evaluation.md)), which the card states with the measurements. Each argument's flag must be on an
  allow-list in the code (the serving, cache, speculative-decoding, parser and capacity flags the
  example uses), and its value a word, a number or a JSON object of these, which can hold no path,
  host or URL; the model path, the port, served model names and anything else refuse the card, which
  shows placeholders for the model and the port. It is the one place for tuned values the repository
  holds (C-9), and its values come from measured runs.

## Consequences

- A test renders a card from result files written by hand in each tool's format, and asserts every
  section, every recipe source and change, and that no field outside the allow-lists, no path, URL
  or internal name appears.
- Wording changes are code changes, except for the summary, a text beside the recipe.
- A tool's file format change surfaces as a refusal, not as a wrong card; a new tool version needs
  its allow-list checked.
- The Hub lists the variant among the quantized versions of Qwen's model, and not under the
  checkpoints and the LoRA it is built from.
- Uploading the card is part of publication ([ADR-0015](0015-publication.md)).
