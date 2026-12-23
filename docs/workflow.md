# From a recipe to a published checkpoint

How to make a variant with checkpointsmith and publish it (§ 1 to § 5), and how to use a published one
(§ 6). The [CLI reference](cli.md) holds every command's details, exit codes and the recipe format.

Every command runs from a clone of this repository with [uv](https://docs.astral.sh/uv/) installed;
`uv sync` sets it up. Replace each `path/to/…`, and `example/my-variant` with your Hub repository. A
variant needs disk space for its sources and its output, and a GPU only for the measurements.

## 1. Write and pin the recipe

A recipe in `recipes/` names its sources at full commit revisions, the files it uses from each, and
the steps ([recipe format](cli.md#recipe-format)). Leave every file's sha256 empty (`""`) and let `pin`
fill them from the Hub. List the `.gitattributes` of the source the variant carries: the Hub puts one
into every new repository, and `verify` refuses a file that the recipe does not write.

```sh
uv run checkpointsmith pin recipes/my-variant.toml
```

`pin` warns about a revision that is on no branch or tag of its repository: anyone can create such a
commit in a pull request.

## 2. Build it and lock the output

The build downloads the pinned sources beside the output, checks each one and runs the steps:

```sh
uv run checkpointsmith build recipes/my-variant.toml path/to/volume/my-variant
```

`lock` writes the sha256 of every output file into the recipe. From then on, `build` refuses any other
output, and `verify` checks a copy against the recipe:

```sh
uv run checkpointsmith lock recipes/my-variant.toml path/to/volume/my-variant
uv run checkpointsmith verify recipes/my-variant.toml path/to/volume/my-variant
```

Read the hashes that `pin` and `lock` wrote, and commit the recipe. A build on a second machine that
exits 0 shows that the hashes do not depend on the first.

## 3. Upload it privately

The measurements name the bytes they were made with, so the checkpoint goes to the Hub before them:
into a private repository, without a card. Upload the output of a build from a fresh clone with an
empty download cache, so that it is what everyone else gets. Log in first, with `uv run hf auth login`
and a token that may write.

```sh
uv run hf repos create example/my-variant --private
uv run hf upload example/my-variant path/to/volume/my-variant .
```

The repository's page lists its commits; the 40 characters of the newest one are the revision that § 4
asks for. A variant that you only compare with and do not publish has none: its results name the
commit of your clone that holds its locked recipe, with `--commit` in place of `--revision`.

## 4. Measure it

**The serving example.** Write down how the checkpoint is served in `recipes/serving/`, in a file named
like the recipe: the image, the vLLM version, the GPU and every argument
([keys and flags](cli.md#the-serving-example)).
[The published variant's](../recipes/serving/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml) is a start.

**The summary.** Write in `recipes/summary/my-variant.md` what a reader gains from the variant: the card
opens with it. Claim only what you have checked. Its first
lines may name the base model and the relation to it, the task, languages and tags by which the Hub finds
the model. The Hub lists a model as a quantized version of another only if its card names that one as
`base_model` with `base_model_relation: quantized`.

Commit both, and put a release tag (`vX.Y.Z`) on that commit. Run the suites from the clone at that tag:
the card is a draft if a result was measured from a commit without one.

**The runs.** Serve one checkpoint at a time with that example and nothing else on the GPU, and run
the three suites against it: the variant, then each checkpoint it is built from. If one of them runs out
of GPU memory with the example's values, name smaller ones as `evaluation_args` in the example and serve
them all with those in every run below. `--model` is the recipe's name, or the source's repository with
the revision the recipe pins:

```sh
uv run python scripts/lm_eval_suite.py http://127.0.0.1:8000 --served-name my-variant --model my-variant --revision 0123456789abcdef0123456789abcdef01234567 --out path/to/results/my-variant/lm_eval
uv run python scripts/bfcl_suite.py http://127.0.0.1:8000 --served-name my-variant --model my-variant --revision 0123456789abcdef0123456789abcdef01234567 --out path/to/results/my-variant/bfcl
uv run python scripts/lcb_suite.py http://127.0.0.1:8000 --served-name my-variant --model my-variant --revision 0123456789abcdef0123456789abcdef01234567 --out path/to/results/my-variant/lcb
```

- One dataset, GPQA, is gated: accept its terms on the Hub with the account you are logged in with.
- `bfcl_suite.py` executes calls the model writes. Run it only for a checkpoint you trust.
- `--limit 2` makes a short rehearsal. A card from limited results is a draft.
- The revision is the one from § 3 for your variant, and the recipe's for a source.

**Speculative decoding.** A recipe with a quantize step is compared with the recipe beside it that has
the same sources and steps without that one. Each pass needs a freshly started server that drafts at
the pass's level and runs with `--per-request-spec-decode-metrics summary`. For every level from 1 to 4,
run your variant, the other build, and your variant again, each into a directory of its own (the card
names a level you leave out):

```sh
uv run python scripts/mtp_bench.py http://127.0.0.1:8000 --served-name my-variant --model my-variant --revision 0123456789abcdef0123456789abcdef01234567 --serving recipes/serving/my-variant.toml --level 3 --out path/to/results/mtp/3-first
```

Last, run each of the two once more with `--sampled` at the example's level. The script measures with
vLLM's own client, `vllm bench serve`, in the version the example names; `--vllm` gives the command that
runs it where that is not `vllm`. The suites' docstrings
([scripts/suite.py](../scripts/suite.py) and the four beside it) say what each one does and leaves.

## 5. Render the card and publish

`card` reads the results, compares them and writes the model card. It takes minutes, because it
resamples every comparison 10,000 times:

```sh
uv run checkpointsmith card recipes/my-variant.toml --results path/to/results --out path/to/README.md
```

It refuses uncommitted changes and results that do not belong together, and names the reason. The card
is a draft, and says so in its first line, unless the clone is on a release tag, every result was
measured from that release or an earlier one in its history, every commit a result names is in that
history, no result has an item limit, and the variant's results name its Hub revision. The clone
command on the card names this repository; in a fork, change `REPOSITORY` in
`src/checkpointsmith/card.py` first.

Read the card. Then upload it, download the new revision and check that copy; the card changes no
checkpoint file:

```sh
uv run hf upload example/my-variant path/to/README.md README.md
uv run hf download example/my-variant --local-dir path/to/download
uv run checkpointsmith verify recipes/my-variant.toml path/to/download
```

When it exits 0 and the download holds the recipe's outputs, the card and nothing else, make the
repository public.

## 6. Use a published variant

**Download and verify it.** Take the recipe from the checkpointsmith release that the card names, and
pin the Hub revision you download:

```sh
uv run hf download MintBlueJelly/Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4 --revision 0123456789abcdef0123456789abcdef01234567 --local-dir path/to/download
uv run checkpointsmith verify recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml path/to/download
```

Exit 0 means that every checkpoint file is the one the recipe locks. `verify` reports the card and the
download's own folder and does not check them. A Hugging Face cache directory
(`…/snapshots/<revision>`) verifies the same way.

**Or build it in a job of your own.** No image is public; build it from the clone. It runs without root
rights on a read-only filesystem and writes only to the volume at `/work`
([image](cli.md#image)):

```sh
podman build --platform linux/amd64 -f checkpointsmith.dockerfile -t checkpointsmith:local .
podman run --rm --read-only --read-only-tmpfs=false --user 1000:1000 -v checkpointsmith-work:/work checkpointsmith:local build /usr/share/checkpointsmith/recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml /work/variant
podman run --rm --read-only --read-only-tmpfs=false --user 1000:1000 -v checkpointsmith-work:/work checkpointsmith:local verify /usr/share/checkpointsmith/recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml /work/variant
```

A job may run `build` again at any time: an output that verifies is left as it is, and exit 3 marks a
failure that a retry may fix. The same image verifies a download on the volume.

Serve only a directory that verified, with the command under "Serving with vLLM" on the card.
