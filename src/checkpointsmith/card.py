"""The model card: a Hugging Face README.md rendered from a recipe, the evaluation results and the serving example
and the summary text beside the recipe (ADR-0012, R-32 to R-35).

`make` checks what goes in: the checkout the card's version names, the serving example (`checkpointsmith.serving`)
and the results (`checkpointsmith.measurements`). `render` writes the sections of SECTIONS from them. A card that may
not be published as it is, a draft, says so in its first line.
"""

import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from pathlib import Path

from checkpointsmith import __version__, measurements, serving
from checkpointsmith import recipe as recipes
from checkpointsmith.errors import Failure, MalformedInput
from checkpointsmith.measurements import Measurements
from checkpointsmith.recipe import Recipe, Step
from checkpointsmith.serving import Serving

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "https://github.com/MintBlueJelly/checkpointsmith"
RELEASE = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+")
SECTIONS = (
    "Serving with vLLM",
    "Changes",
    "Known limits",
    "Measurements",
    "Build",
    "Provenance",
    "License and NOTICE",
)
# The weight sources' licenses, as NOTICE states them
LICENSES = {
    "LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA": "Apache-2.0",
    "nvidia/Qwen4-35B-A3B-NVFP4": "Apache-2.0",
    "Qwen/Qwen4-35B-A3B": "Apache-2.0",
    "sambit9238/Qwen4-35B-A3B-NVFP4": "Apache-2.0",
}
# Each benchmark's and dataset's license, as its own repository states it
BENCHMARKS = {
    "ARC-Challenge": ("https://huggingface.co/datasets/allenai/ai2_arc", "CC BY-SA 4.0"),
    "Belebele": ("https://huggingface.co/datasets/facebook/belebele", "CC BY-SA 4.0"),
    "Berkeley Function Calling Leaderboard": ("https://github.com/ShishirPatil/gorilla", "Apache-2.0"),
    "GPQA": ("https://huggingface.co/datasets/Idavidrein/gpqa", "CC BY 4.0"),
    "GSM8K": ("https://huggingface.co/datasets/openai/gsm8k", "MIT"),
    "HellaSwag": ("https://huggingface.co/datasets/Rowan/hellaswag", "MIT"),
    "IFEval": ("https://huggingface.co/datasets/google/IFEval", "Apache-2.0"),
    "Language Confusion Benchmark": (
        "https://github.com/for-ai/language-confusion",
        "Apache-2.0; its Okapi prompts CC BY-NC 4.0",
    ),
    "MGSM": ("https://huggingface.co/datasets/juletxara/mgsm", "CC BY-SA 4.0"),
    "MMLU": ("https://huggingface.co/datasets/cais/mmlu", "MIT"),
    "MMLU-Pro": ("https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro", "MIT"),
    "WinoGrande": ("https://github.com/allenai/winogrande", "CC BY"),
}
MTP_BENCHMARKS = {
    "MT-Bench": ("https://github.com/lm-sys/FastChat", "Apache-2.0"),
    "MT-Bench, German": ("https://huggingface.co/datasets/VAGOsolutions/MT-Bench-TrueGerman", "none declared"),
}


@dataclass(frozen=True)
class Version:
    """The checkpointsmith a card is rendered from: a release tag, or `git describe` of another commit.

    `cloned` says that the name is that of a clone's commit, whose history can be looked up, and not a package's.
    """

    name: str
    released: bool
    cloned: bool


def _git(*args: str) -> str | None:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)
    return None if done.returncode else done.stdout.strip()


def version(files: Iterable[Path]) -> Version:
    """The package's version, or in a checkout the release tag on its commit, else `git describe`.

    A checkout with uncommitted changes is refused, and so is one that does not hold `files`: its version would not
    name what the card is made from.
    """
    if __version__ != "0.0.0":
        return Version(f"v{__version__}", RELEASE.fullmatch(f"v{__version__}") is not None, False)
    # an installed copy may lie in another project's checkout, below its .venv
    if _git("rev-parse", "--show-toplevel") != str(ROOT):
        raise Failure("checkpointsmith reports no version and runs from no git checkout; render the card from a clone")
    if _git("status", "--porcelain") != "":
        raise Failure("the checkout has uncommitted changes, so no version names what the card is made from")
    for file in files:
        if _git("ls-files", "--error-unmatch", "--", str(file.resolve())) is None:
            raise Failure(f"{file.name} is no file of the checkout, so no version names what the card is made from")
    tags = (_git("tag", "--points-at", "HEAD", "--sort=-version:refname") or "").splitlines()
    release = next((tag for tag in tags if RELEASE.fullmatch(tag)), None)
    return Version(release or _git("describe", "--tags", "--always") or "", release is not None, True)


def _unknown_origins(made: Measurements, built: Version) -> list[str]:
    """What the results name that a reader could not look up in the history of the card's version."""
    reasons = []
    releases = {tag for tag in (_git("tag", "--merged", "HEAD") or "").splitlines() if RELEASE.fullmatch(tag)}
    unreleased = sorted({result.checkpointsmith for result in made.every()} - releases)
    if unreleased:
        reasons.append(
            f"results were measured with checkpointsmith {' and '.join(unreleased)}, which is no release in the "
            f"history of {built.name}"
        )
    # a clone also keeps commits that no branch holds any more
    history = set((_git("rev-list", "HEAD") or "").splitlines())
    unknown = sorted({result.model["commit"] for result in made.every() if "commit" in result.model} - history)
    if unknown:
        reasons.append(f"results name commit {' and '.join(unknown)}, which is not in the history of {built.name}")
    return reasons


def draft_reasons(made: Measurements, built: Version) -> list[str]:
    """Why the card is only a draft; none for a card that may be published."""
    reasons = []
    if not built.released:
        reasons.append(f"checkpointsmith {built.name} is not a release")
    limits = sorted({result.limit for result in made.every() if result.limit is not None})
    if limits:
        reasons.append(f"results stop at {' or '.join(map(str, limits))} items per task")
    if "revision" not in made.this:
        reasons.append("this checkpoint was measured before it had a Hub revision")
    if built.cloned:
        reasons += _unknown_origins(made, built)
    else:
        reasons.append("it was rendered outside a clone, where no history shows what the results were measured from")
    return reasons


def hub(repo: str) -> str:
    return f"[{repo}](https://huggingface.co/{repo})"


def front_matter(recipe: Recipe, metadata: str) -> list[str]:
    """The card's Hub metadata. A summary that names no base model leaves the recipe's sources, as a merge."""
    lines = metadata.splitlines()
    if "base_model" not in metadata_keys(metadata):
        sources = [f"- {source.repo}" for source in recipe.sources.values()]
        lines = ["base_model:", *sources, "base_model_relation: merge", *lines]
    return ["---", "license: apache-2.0", *lines, "---", ""]


def metadata_keys(metadata: str) -> set[str]:
    return set(re.findall(r"(?m)^(\w+):", metadata))


def written(text: str) -> tuple[str, str]:
    """The Hub metadata and the words of a recipe's summary text; the metadata stands between two lines `---`."""
    if not text.startswith("---\n"):
        return "", text.strip()
    metadata, found, words = text.removeprefix("---\n").partition("\n---\n")
    keys, base = metadata_keys(metadata), {"base_model", "base_model_relation"}
    if not found or not keys <= {"language", "pipeline_tag", "tags", *base}:
        raise MalformedInput(
            "summary: its metadata may hold base_model, base_model_relation, language, pipeline_tag and tags, "
            "and ends with a line ---"
        )
    if len(keys & base) == 1:
        raise MalformedInput("summary: its metadata holds base_model and base_model_relation together or neither")
    return metadata, words.strip()


def summary_beside(recipe: Path) -> Path:
    return recipe.parent / "summary" / f"{recipe.stem}.md"


def summary(recipe: Recipe, words: str, glance: list[str]) -> list[str]:
    """Why a reader should care, in the words written for the recipe, then a few results. What was changed is under
    Changes; a recipe without a text of its own only names its sources."""
    sources = " and ".join(hub(source.repo) for source in recipe.sources.values())
    return [
        f"# {recipe.name}",
        "",
        words or f"{recipe.name} is built from {sources}; Changes lists what was done.",
        "",
        "It is not an official release of any of its sources.",
        "",
        *glance,
    ]


def hashes(what: str, files: Sequence[tuple[str, str]]) -> list[str]:
    rows = ([f"`{path}`", f"`{digest}`"] for path, digest in files)
    return measurements.folded(f"sha256 of the {len(files)} {what}", measurements.table(["File", "sha256"], rows))


def provenance(recipe: Recipe) -> list[str]:
    lines = ["## Provenance", ""]
    for source in recipe.sources.values():
        lines += [f"### {hub(source.repo)}", "", f"Revision `{source.revision}`.", ""]
        lines += hashes("source files", sorted(source.files.items()))
    for step in recipe.steps:
        if "origin" in step.params:
            origin = step.params["origin"]
            lines += [
                f"The {step.params['count']} tensors matching `{step.params['pattern']}` originate in "
                f"{hub(origin['repo'])} at revision `{origin['revision']}`; the recipe records each one's sha256 "
                "there, and the build checks them.",
                "",
            ]
    return lines


def change(step: Step, recipe: Recipe) -> str:
    p = step.params
    into = recipe.sources[p["into"]].repo
    if step.op == "graft":
        donor = recipe.sources[p["donor"]].repo
        line = f"{p['count']:,} tensors of {hub(into)} are replaced, byte for byte, by those of {hub(donor)}"
        if "origin" in p:
            line += f", which are {hub(p['origin']['repo'])}'s own, checked against its sha256"
        return f"{line}: `{p['pattern']}`."
    if step.op == "merge_lora":
        adapter = recipe.sources[p["adapter"]].repo
        return f"The LoRA {hub(adapter)} (rank {p['rank']}, alpha {p['alpha']}) is merged into `{p['tensor']}`."
    if step.op == "quantize_nvfp4":
        return (
            f"The BF16 experts of `{p['layer']}` are quantized per expert to NVFP4, weight-only (W4A16, group size "
            f"16, {p['scales']} block scales): {p['count']:,} tensors in `{p['shard']}`."
        )
    return f"`{step.op}`."


def build_section(recipe: Recipe, recipe_file: str, built: Version) -> list[str]:
    return [
        "## Build",
        "",
        f"Built with checkpointsmith {built.name}. A rebuild gives the same bytes:",
        "",
        "```sh",
        f"git clone {REPOSITORY} && cd checkpointsmith && git checkout {built.name}",
        "uv sync",
        f"uv run checkpointsmith build {recipe_file} path/to/variant",
        "```",
        "",
        "`verify` checks a rebuild or a download of this repository, this card included, against the recipe:",
        "",
        "```sh",
        f"uv run checkpointsmith verify {recipe_file} path/to/variant",
        "```",
        "",
        *hashes("output files", [(path, recipe.outputs[path]) for path in recipe.output_files()]),
    ]


def measured_bytes(model: Mapping[str, str]) -> str:
    """Which bytes the results of the recipe's own checkpoint come from."""
    if "revision" in model:
        return (
            f"This checkpoint was measured as revision `{model['revision']}` of its Hub repository. This card was "
            "added after that revision and changes no other file: in both, every checkpoint file has the sha256 "
            "listed under Build."
        )
    return (
        f"This checkpoint was measured from a build whose files match the recipe at checkpointsmith commit "
        f"`{model['commit']}`."
    )


def partner_bytes(model: Mapping[str, str]) -> str:
    if "revision" in model:
        return f"{model['id']} was measured as revision `{model['revision']}` of its Hub repository."
    return (
        f"{model['id']} is not published; it was measured from a build whose files match its recipe at checkpointsmith "
        f"commit `{model['commit']}`, from which anyone can build it."
    )


def _gigabytes(size: int) -> str:
    return f"{size / 1e9:.2f} GB"


def expert_sizes(step: Step) -> str:
    """What the quantized experts take in NVFP4 and in BF16, from the recipe's shapes."""
    values = prod(step.params["gate_up_shape"]) + prod(step.params["down_shape"])
    # 4 bits per value, a one-byte scale per 16 values, and per quantized weight, a third of the tensors, a float32
    nvfp4 = values // 2 + values // 16 + 4 * (step.params["count"] // 3)
    return (
        f"The experts of `{step.params['layer']}` take {_gigabytes(nvfp4)} in NVFP4 and {_gigabytes(2 * values)} in "
        "BF16, computed from their shapes."
    )


def measurements_section(recipe: Recipe, example: Serving, made: Measurements) -> list[str]:
    ran = sorted({result.checkpointsmith for result in made.every()})
    lines = [
        "## Measurements",
        "",
        measured_bytes(made.this) + " Its parents were measured at the revisions listed under Provenance.",
        "",
    ]
    if made.partner:
        lines += [partner_bytes(made.partner), ""]
    served = "as in the example under Serving with vLLM"
    if example.evaluation_args:
        served += (
            f", but with {' and '.join(f'`{arg}`' for arg in example.evaluation_args)} for every checkpoint alike: "
            "with the example's values, a larger checkpoint runs out of GPU memory"
        )
    lines += [f"All results come from vLLM {made.quality[0].server}, served {served}."]
    if made.mtp:
        # mtp_bench.py needs the counts this flag adds to the answers; it is no part of the serving example
        lines[-1] += (
            " The speculative-decoding runs use the MTP level each row names and `--per-request-spec-decode-metrics "
            "summary`."
        )
    lines += [
        "",
        f"The evaluation scripts are those of checkpointsmith {' and '.join(ran)}. A difference is this checkpoint "
        "minus the other one, on the same items, with its 95 % interval in brackets (paired bootstrap, 10,000 "
        "resamples). Rates are in %, and differences of rates in percentage points.",
        "",
        *measurements.tables(made, example.mtp_level()),
    ]
    for step in recipe.steps:
        if step.op == "quantize_nvfp4":
            lines += [expert_sizes(step), ""]
    return lines


def serving_section(example: Serving) -> list[str]:
    return [
        "## Serving with vLLM",
        "",
        f"Tested with vLLM {example.vllm} in the image `{example.image}` on {example.gpu}. `<model>` is this "
        "checkpoint's repository or directory, `<port>` a port of your choice:",
        "",
        "```sh",
        example.command(),
        "```",
        "",
        "Then ask it something. `enable_thinking` switches the model's thinking off; leave the line out to keep it on:",
        "",
        "```sh",
        "curl http://localhost:<port>/v1/chat/completions -H 'Content-Type: application/json' -d '{",
        '  "model": "<model>",',
        '  "messages": [{"role": "user", "content": "Explain speculative decoding in three sentences."}],',
        '  "chat_template_kwargs": {"enable_thinking": false},',
        '  "max_tokens": 300',
        "}'",
        "```",
        "",
    ]


def limits(recipe: Recipe, example: Serving, made: Measurements) -> list[str]:
    lines = [
        "- Only what the tables show was measured: no image or video input, no perplexity, no BFCL web-search, memory "
        "or format-sensitivity category, and no load beyond 16 concurrent requests.",
    ]
    if made.mtp:
        greedy = {one.level for one in made.mtp if not one.sampled}
        if missing := [str(level) for level in measurements.MTP_LEVELS if level not in greedy]:
            lines.append(f"- Not measured: MTP level {', '.join(missing)}.")
        lines.append(
            "- The MTP layer only drafts tokens, which the main model verifies: the precision of its experts changes "
            "speed, not answers."
        )
    for step in recipe.steps:
        if step.op == "quantize_nvfp4":
            bound = step.params.get("max_mean_error")
            most = f"; the build refuses a mean relative error above {100 * bound:.4g} %" if bound else ""
            lines.append(f"- The experts of `{step.params['layer']}` carry quantization error{most}.")
    lines += [
        f"- Only vLLM {example.vllm} was tested.",
        "- No bias or safety evaluation was done. The checkpoint inherits what its base model learned: it can be "
        "wrong, and it can repeat biases of its training data. Check it for your use.",
        f"- The serving example's capacity values are sized for {example.gpu}.",
    ]
    if any(step.op == "merge_lora" for step in recipe.steps):
        lines += [
            "- The Language Confusion Benchmark does not see stray Chinese characters in a line it scores as the "
            "right language, the main fault the LoRA addresses.",
            "- No table below isolates the LoRA: each difference to a parent also holds the other changes.",
        ]
    subset = measurements.setting(made.quality[0], "groups", "mmlu_pro", "limit", kind=int)
    subjects = sum(name.startswith("mmlu_pro_") for name in made.quality[0].settings["measured"])
    lines.append(f"- MMLU-Pro is a subset: the first {subset} questions of each of its {subjects} subjects.")
    code = [path for path in recipe.output_files() if path.endswith(".py")]
    if code:
        lines.append(
            f"- The checkpoint carries its base's tokenizer and processor code ({', '.join(f'`{p}`' for p in code)}), "
            "which `--trust-remote-code` runs. Read it before you serve with that flag."
        )
    return ["## Known limits", "", *lines, ""]


def license_section(recipe: Recipe, built: Version, mtp: bool) -> list[str]:
    repos = [source.repo for source in recipe.sources.values()]
    repos += [step.params["origin"]["repo"] for step in recipe.steps if "origin" in step.params]
    benchmarks = BENCHMARKS | (MTP_BENCHMARKS if mtp else {})
    return [
        "## License and NOTICE",
        "",
        "Apache-2.0. This checkpoint is built from parts of these checkpoints:",
        "",
        *(f"- {hub(repo)}: {LICENSES.get(repo, 'its repository states its license')}" for repo in dict.fromkeys(repos)),
        "",
        "It carries nothing of the benchmarks it was measured with. Their licenses:",
        "",
        *(f"- [{name}]({url}): {license}" for name, (url, license) in sorted(benchmarks.items())),
        "",
        f"Built with [checkpointsmith]({REPOSITORY}) {built.name} (Apache-2.0).",
    ]


def render(recipe: Recipe, recipe_file: str, built: Version, example: Serving, made: Measurements, text: str) -> str:
    reasons = draft_reasons(made, built)
    metadata, words = written(text)
    lines = [
        *([f"> **Draft, not for publication:** {'; '.join(reasons)}.", ""] if reasons else []),
        *front_matter(recipe, metadata),
        *summary(recipe, words, measurements.glance(made, example.mtp_level())),
        *serving_section(example),
        "## Changes",
        "",
        *[f"{step.number}. {change(step, recipe)}" for step in recipe.steps],
        "",
        *limits(recipe, example, made),
        *measurements_section(recipe, example, made),
        *build_section(recipe, recipe_file, built),
        *provenance(recipe),
        *license_section(recipe, built, bool(made.mtp)),
    ]
    return "\n".join(lines) + "\n"


def make(path: Path, directories: Iterable[Path]) -> tuple[str, list[str]]:
    """The card of the recipe at `path` from the results in `directories`, and why it is a draft."""
    recipe = recipes.load(path)
    if recipe.unlocked():
        raise Failure("the recipe is not locked, so the card could name no output file's sha256")
    beside, text = serving.beside(path), summary_beside(path)
    example = serving.load(beside)
    words = text.read_text(encoding="utf-8") if text.is_file() else ""
    built = version([path, beside, *([text] if words else [])])
    made = measurements.collect(recipe, path.parent, directories, example.vllm)
    return render(recipe, f"recipes/{path.name}", built, example, made, words), draft_reasons(made, built)
