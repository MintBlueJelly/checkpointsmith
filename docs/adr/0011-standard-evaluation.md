# ADR-0011: Standard evaluation

**Status:** Accepted
**Date:** 2026-12-22

## Context

C-7 asks for measurements with standard tools, each pinned, run from scripts in this repository
that hold no deployment code, against a vLLM OpenAI-compatible endpoint given as an argument,
paired per item with 95 % bootstrap intervals:

- answer quality with lm-evaluation-harness, tool calling with the Berkeley Function Calling
  Leaderboard (bfcl-eval) and language confusion with the Language Confusion Benchmark, each for
  the published variant against each parent checkpoint (`sambit9238/Qwen4-35B-A3B-NVFP4`,
  `nvidia/Qwen4-35B-A3B-NVFP4`), served alike;
- speculative decoding with `vllm bench serve`: the published variant against recipe (b), the same
  build with BF16 MTP experts.

Recipes (a) and (b) carry the same main model, lm_head included; they differ only in the MTP
layer's experts. A drafter only proposes tokens that the main model verifies, so the MTP experts'
precision changes speed, not answers. Quality, tool calls and language confusion therefore compare
the published variant against the parents, and the MTP comparison measures acceptance and speed
only.

What the tools offer:

- **lm-evaluation-harness 0.4.13** (MIT) runs against `/v1/completions` and
  `/v1/chat/completions` and writes, with `--log_samples`, one `samples_<task>_*.jsonl` per task
  (`doc_id`, `doc_hash`, `prompt_hash`, the metrics per item) and a `results_*.json`. That results
  file records `model_args`, which hold the run's base URL and the tokenizer's local path. It cannot
  pass `chat_template_kwargs`, which switch Qwen4's thinking mode.
- **bfcl-eval 2026.3.23** (Apache-2.0, data inside the package, Apache-2.0) has no handler for
  Qwen4. Its generic `OpenAICompletionsHandler` sends tools through the OpenAI `tools` parameter,
  so vLLM's own tool and reasoning parsers parse the answer; a model it does not know must be added
  to its model table in the same process before its CLI runs. Results and scores carry a stable id
  per item; the score files list the failed items, and their error entries may carry tracebacks
  with install paths. Its web-search category needs a paid SerpAPI key and live pages, and its
  format-sensitivity category is skipped for tool-calling models.
- **The Language Confusion Benchmark** (Marchisio et al., EMNLP 2024) ships its 6,586 prompts in 15
  languages only as `test_sets.zip` in its repository; part of them (Okapi) is CC BY-NC 4.0. Its
  scorer `compute_metrics.py` needs fasttext 0.9.3 with NumPy 1.26.4 and the fastText model
  `lid.176.bin` (CC BY-SA 3.0, downloaded without a checksum). It computes the line-level pass
  rate in every language and the word-level pass rate only for Arabic, Hindi, Japanese, Korean,
  Russian and Chinese. Its prompts have no id; a prompt is its row in its file. No standard
  harness has a task for it.
- **`vllm bench serve`** (in the tested vLLM build) reads the server's speculative-decoding
  counters before and after a run and reports acceptance rate, acceptance length and the rate per
  draft position. Its default dataset is random tokens with `--ignore-eos`, which says nothing
  about acceptance on real text. Its `hf` datasets cannot be pinned to a revision. Per-request
  acceptance exists only through the server flag `--per-request-spec-decode-metrics`, which the
  bench client does not record. vLLM's own speculative-decoding check uses MT-Bench's 80 first
  turns, greedy, 256 tokens.

## Options considered

- **Results from a deployment's scripts,** where they exist: no GPU time; no script of this
  repository produces the numbers.
- **Every measurement from repository scripts:** every number on the card has one public method; a
  few GPU hours per model.
- **BFCL categories:** non-live, live and multi-turn (offline, reproducible); adding web search
  (needs SerpAPI or a substitute search engine and live pages, so a rerun scores differently);
  adding memory (needs an embedding model at run time). Thinking on (the model's default, 1 to
  3 hours per model, estimated) or off.
- **Language Confusion scorer:** the benchmark's own `compute_metrics.py` in an isolated
  environment, or a re-implementation on current NumPy (no longer the benchmark's scorer).
- **MTP prompts:** MT-Bench's first turns in English; plus a German set; Spec-Bench's 480 prompts
  (licenses of 400 of them unchecked).
- **Per-prompt MTP figures:** a recording proxy between the bench and the server, so the bench
  stays the client that measures; or a client of our own (its numbers would not be the bench's).
- **MTP levels:** only the serving example's level (3 server starts); its neighbours (9); levels
  1 to 4 (12), which shows whether the gain holds at every level.

## Decision

Four scripts in `scripts/`, one per tool, under common rules:

- **Inputs:** the endpoint, the served model name, the public model id with where its bytes come
  from, an output directory, and optionally a limit of items per task, category, language file or
  prompt set. The script checks that the endpoint lists the served name and records the version the
  server reports.
- **The model id and its origin:** the id is a recipe source or a recipe's name, and 40 characters
  go with it, stated as what they are: a Hub `revision`, for a recipe source the one the recipe pins;
  or, for a recipe's name only, a `commit` of this repository whose locked recipe the served files
  match. The card's results for the published variant name its Hub revision. Those of recipe (b),
  which is never published and so has no revision, name the commit; the script refuses a commit the
  checkout does not have or whose recipe is not locked.
- **Isolation:** each tool runs in an isolated environment (`uv run --isolated` with the pinned
  packages, and every dependency they leave open resolved as of a fixed day), so none is a
  dependency of checkpointsmith. Every download a tool or scorer would make on its own is fetched by
  the script first and checked against a sha256 in the repository. The tools' environment leaves out
  every variable that is named like a credential.
- **Output:** the tool's own files, unchanged, and a record in a fixed schema: tool and version,
  settings, limit, the public model id with its revision or commit, the server's reported version,
  and the checkout as `git describe --tags` (a dirty tree refuses). The record holds neither the
  endpoint nor the served name. It is written last, after the script has read the tool's files back
  as the card will (`checkpointsmith.results`), so a directory without one holds no result.
- **No deployment code:** serving is the operator's part; the scripts start, stop and change no
  server. All runs of one comparison use the card's tested serving example
  ([ADR-0012](0012-model-card.md)) for every model. Where its KV cache is sized for the published
  variant, the larger weights of the others do not fit beside it; every run then uses, for every
  model alike, the smaller values the example names (`evaluation_args`). They set how much text fits
  at once, not what the model answers. The server answers only the suite's requests.
- **Tests** use files written by hand in each tool's format, holding ids and scores but no
  benchmark text, prompt or answer; a test asserts that.

The suites:

- **`scripts/lm_eval_suite.py`:** `lm-eval[api,ifeval]==0.4.13` with `transformers==5.27.1`,
  `--log_samples`, `--seed 0,1234,1234,1234` (the harness's defaults, passed explicitly). Four task
  groups:
  - log-likelihood, `local-completions` without a chat template, tokenized with the checkpoint's
    own `tokenizer-compat/` files at the base source's pinned revision (they tokenize like the
    server and need no remote code): `mmlu` (acc), `arc_challenge` (acc_norm), `hellaswag`
    (acc_norm), `winogrande` (acc), `belebele_deu_Latn` (acc);
  - chat, thinking off, temperature 0, up to 1,280 tokens: `gsm8k` (5-shot as multi-turn, exact
    match, strict), `ifeval` (prompt-level strict accuracy), `mgsm_native_cot_de` (exact match,
    flexible). 1,280 is `ifeval`'s own limit. The other two set none, and the harness's default of
    256 would measure brevity as well as maths: it cuts off 26 to 29 % of a model's German MGSM
    answers, more than half of the wrong ones among them, and 2 to 3 % of its GSM8K answers
    (measured);
  - thinking high, temperature 0.6, top-p 0.95, up to 16,384 tokens, stopping only at the end of a
    turn, because the server also looks for a stop string in the thinking and `mmlu_pro`'s own,
    `Question:`, would cut it off: `gpqa_diamond_cot_zeroshot` (exact match, flexible; the dataset is
    gated, so the run needs a Hub token with access);
  - as the previous group, zero-shot, the first 100 questions of each of the 14 subjects:
    `mmlu_pro` (exact match, custom extract).

  A local proxy between the harness and the endpoint adds `chat_template_kwargs` to chat requests
  and answers `/tokenizer_info`; it changes nothing else. The harness runs offline: the script lays
  the tasks' datasets out in its working directory, where `datasets` finds them by their name, each
  file pinned by revision and sha256 in `scripts/lm_eval_datasets.toml`.
- **`scripts/bfcl_suite.py`:** `bfcl-eval==2026.3.23`, its non-live, live and multi-turn categories
  (4,441 items), thinking off, temperature 0, a fixed seed and token limit through a subclass of
  `OpenAICompletionsHandler`, registered under one key per model before the CLI runs. No web
  search, no memory, no format sensitivity. A generation error is detected by its result string,
  not by the score: the item is regenerated up to three times; one that still fails is recorded as
  a generation error and left out of the paired set of every model, and the card counts these
  items per category. A category with more than 1 % of its items left out refuses. Per-item pass
  is "the id is in the result file, is no generation error and is not among the failed items". The
  card reports each category, not BFCL's "Overall", which counts the missing categories as zero.
  bfcl-eval executes the calls a model writes in the multi-turn categories with Python's `eval`; the
  isolated environment is no sandbox, so the suite is for checkpoints the operator trusts.
- **`scripts/lcb_suite.py`:** the benchmark at commit `0cfdbb4a64502648938c456b2fa9689968f22298`;
  `test_sets.zip`, `compute_metrics.py`, its word list, `lid.176.bin` and the unidic dictionary the
  scorer uses for Japanese, each downloaded by the script and checked against a sha256, never
  committed. The paper's settings: one completion per prompt, at most 100 tokens, temperature 0.3,
  top-p 0.75, thinking off, a fixed seed. The scorer runs unchanged in an isolated Python 3.12
  environment with its pinned dependencies and prints its own aggregates, which the script keeps.
  Per row, the script records the key (task, source, language, row) and whether the row was
  skipped, failed at line level or failed at word level, using the scorer's own functions.
  Languages reported first, fixed before any run: Japanese, Korean, Russian, Arabic, Hindi and
  German, with Chinese and English as controls. The benchmark cannot see stray Chinese characters
  in a line it scores as the right language, which is the main fault the LoRA addresses; the card
  says so.
- **`scripts/mtp_bench.py`:** `vllm bench serve` is the only client, but for one warm-up request
  that the script sends before every pass. The script checks that
  `vllm --version` equals the serving example's `vllm` and refuses otherwise. Chat backend,
  `--dataset-name custom` on local prompt files, `--disable-shuffle`, `--no-oversample`,
  `--save-detailed`, greedy, 256 output tokens, stopping at the end of a turn, thinking off; it
  refuses the random dataset and `--ignore-eos`. Prompts: MT-Bench's 80 first turns (FastChat's
  `question.jsonl`, Apache-2.0) and the 80 questions of `VAGOsolutions/MT-Bench-TrueGerman` at
  revision `517dd6dee7ab7fd9ec0a3f0d100711ddbe9757cf` (a hand-corrected German translation that
  declares no license), each downloaded and checked against a sha256, never committed. A local
  recording proxy between the bench and the server keeps, per request, the
  `metrics.speculative_decoding` counts the server returns when it runs with
  `--per-request-spec-decode-metrics summary`; the script checks their sums against the bench's
  counter deltas.
  - **The warm-up request** takes a fresh server's one-time costs off the first measured prompt. It
    has the pass's settings and a prompt that is in neither set and begins like none of theirs, so
    no measured prompt finds its beginning in the prefix cache. It goes to the server past the
    recording proxy and is answered before the bench first reads the counters, so it enters no
    result. If it fails, the pass stops.
  - **A pass** is one variant on one freshly started server that serves nothing else, at one MTP
    level: the warm-up request, then both prompt sets, each at 1 and then 16 concurrent requests.
    Per MTP level 1 to 4 the passes go published variant, recipe (b), published variant again: 12
    server starts. One sampled pass (temperature 0.6, top-p 0.95) per variant follows at the serving
    example's level.
  - **Paired per prompt:** acceptance length and rate, from the per-request counts; at 1 concurrent
    request also output tokens per second, from the per-request latencies and lengths.
  - **Point values with the spread of the repeated published-variant pass:** the rate per draft
    position, and throughput at 16 concurrent requests.
  - Greedy outputs of both variants are compared per prompt, by a sha256 the script keeps beside the
    prompt's counts, and the count of differing prompts is reported.
  - The client is a command prefix given as an argument, so it can run from a
    container; everything it reads or writes lies under the output directory. The serving example's
    image needs two things added for that: pandas, and on a host without a GPU
    `VLLM_TARGET_DEVICE=cpu`.
- **Statistics,** in `checkpointsmith.stats`: the bootstrap (10,000 resamples from
  `random.Random(0)`, paired indices) of every statistic the card shows. Each is recomputed on every
  resample: a ratio of sums (accuracies, pass rates, acceptance), a relative difference, the
  harmonic mean of two rates (the benchmark's LCPR), and the language-confusion benchmark's own
  aggregate (rows not skipped, averaged per source and language as its scorer does), so the card's
  value equals the scorer's. The refusal of results whose tool version, server version, settings,
  limit or item set differ lives there too. The card shows each difference with its interval and
  draws no pass or fail line.

## Consequences

- One GPU window runs all three models through three suites and the two variants through the
  bench; the scripts' records show what ran and on which server version.
- The benchmark data, the fastText model and the dictionaries stay outside the repository; NOTICE
  names only what the repository carries, and the card cites each benchmark with its license.
- The repository holds no evals of its own and no eval texts; nothing here measures perplexity.
- Results from different tool versions do not pair: a version change reruns every model.
- No measurement isolates the LoRA: against sambit9238 the difference combines NVIDIA's experts and
  the LoRA, against NVIDIA it combines the base's other tensors and the LoRA. The card says so.
