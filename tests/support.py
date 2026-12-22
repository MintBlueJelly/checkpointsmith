"""Synthetic checkpoints and recipes shared by the tests. Nothing here is a real model or a real host."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tomlkit
from safetensors.numpy import save_file

from checkpointsmith import serving

BASE_REVISION = "0123456789abcdef0123456789abcdef01234567"
DONOR_REVISION = "89abcdef0123456789abcdef0123456789abcdef"
LAYER = "mtp.layers.0.mlp.experts"
NVFP4 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(recipe: dict[str, Any]) -> str:
    return tomlkit.dumps(recipe)


def minimal_recipe() -> dict[str, Any]:
    """A pinned recipe with one carried source and no steps; outputs left to the test."""
    return {
        "format": 1,
        "name": "example",
        "sources": {
            "base": {
                "repo": "example/base",
                "revision": BASE_REVISION,
                "carry": True,
                "files": {"config.json": sha256(b"{}")},
            }
        },
    }


@dataclass
class Checkpoint:
    """A synthetic checkpoint with quantized MTP experts in `root` and the locked recipe that describes it."""

    root: Path
    recipe: dict[str, Any]
    recipe_path: Path

    def write_recipe(self, recipe: dict[str, Any] | None = None) -> Path:
        self.recipe_path.write_text(dump(self.recipe if recipe is None else recipe))
        return self.recipe_path

    def edited(self) -> dict[str, Any]:
        return copy.deepcopy(self.recipe)


def _json_bytes(value: Any, indent: int) -> bytes:
    return json.dumps(value, indent=indent, ensure_ascii=False).encode()


def make_checkpoint(tmp_path: Path) -> Checkpoint:
    root = tmp_path / "out"
    root.mkdir()
    save_file(
        {"a": np.arange(4, dtype=np.float32), "b": np.ones((2, 2), dtype=np.uint8)},
        root / "model-00001-of-00002.safetensors",
    )
    save_file({"c": np.zeros(3, dtype=np.float16)}, root / "model-00002-of-00002.safetensors")
    save_file({"d.weight": np.full((2, 8), 7, dtype=np.uint8)}, root / "model-mtp-nvfp4.safetensors")
    weight_map = {
        "a": "model-00001-of-00002.safetensors",
        "b": "model-00001-of-00002.safetensors",
        "c": "model-00002-of-00002.safetensors",
        "d.weight": "model-mtp-nvfp4.safetensors",
    }
    files = {
        "config.json": _json_bytes(
            {
                "model_type": "example",
                "quantization_config": {"quant_algo": "MIXED_PRECISION", "quantized_layers": {LAYER: NVFP4}},
            },
            2,
        ),
        "hf_quant_config.json": _json_bytes({"quantization": {"quantized_layers": {LAYER: NVFP4}}}, 4),
        "model.safetensors.index.json": _json_bytes(
            {"metadata": {"total_size": 16 + 4 + 6 + 16}, "weight_map": weight_map}, 2
        ),
        "tokenizer.json": b'{"version": "1.0"}',
    }
    for name, data in files.items():
        (root / name).write_bytes(data)

    carried = sorted(p.name for p in root.iterdir() if p.name != "model-mtp-nvfp4.safetensors")
    hashes = {p.name: sha256(p.read_bytes()) for p in root.iterdir()}
    recipe = {
        "format": 1,
        "name": "example-quantized",
        "sources": {
            "base": {
                "repo": "example/base",
                "revision": BASE_REVISION,
                "carry": True,
                "files": {name: hashes[name] for name in carried},
            },
            "donor": {
                "repo": "example/donor",
                "revision": DONOR_REVISION,
                "files": {"model.safetensors": sha256(b"donor")},
            },
        },
        "steps": [
            {
                "op": "graft",
                "into": "base",
                "donor": "donor",
                "pattern": r"mtp\..*",
                "count": 1,
            },
            {
                "op": "quantize_nvfp4",
                "into": "base",
                "gate_up": "mtp.layers.0.mlp.experts.gate_up_proj",
                "gate_up_shape": [256, 1024, 2048],
                "down": "mtp.layers.0.mlp.experts.down_proj",
                "down_shape": [256, 2048, 512],
                "fused_shard": "model-00002-of-00002.safetensors",
                "layer": LAYER,
                "shard": "model-mtp-nvfp4.safetensors",
                "count": 2304,
                "scales": "searched",
                "max_mean_error": 0.082,
                "min_margin": 0.01,
            },
        ],
        "outputs": dict(sorted(hashes.items())),
    }
    result = Checkpoint(root, recipe, tmp_path / "recipe.toml")
    result.write_recipe()
    return result


ADAPTER_REVISION = "fedcba9876543210fedcba9876543210fedcba98"
ORIGIN_REVISION = "1111111111111111111111111111111111111111"
EXPERTS = r"model\.layers\.\d+\.mlp\.experts\.\d+\..*"
ROWS, COLUMNS, RANK = 8, 16, 2


def safetensors_bytes(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    """A safetensors file of `tensors` (name -> dtype, shape, data), laid out in name order."""
    header: dict[str, Any] = {}
    position = 0
    for name, (dtype, shape, data) in sorted(tensors.items()):
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [position, position + len(data)]}
        position += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + b"".join(data for _, (_, _, data) in sorted(tensors.items()))


def pattern_bytes(seed: str, size: int) -> bytes:
    """`size` bytes that differ by `seed`."""
    block = hashlib.sha256(seed.encode()).digest()
    return (block * (size // len(block) + 1))[:size]


def bf16(values: np.ndarray) -> bytes:
    """float32 values truncated to BF16 bytes; the tests choose values BF16 holds exactly."""
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def put_in_cache(cache: Path, repo: str, revision: str, path: str, data: bytes) -> Path:
    """Store `data` the way huggingface_hub does: a blob, and a relative link to it in the revision's snapshot."""
    folder = cache / ("models--" + repo.replace("/", "--"))
    blob = folder / "blobs" / sha256(data)
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(data)
    link = folder / "snapshots" / revision / path
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(blob, link.parent))
    return blob


def mtp_data(side: str) -> bytes:
    return pattern_bytes(f"mtp {side}", 32)


def source_files() -> dict[str, dict[str, bytes]]:
    """Synthetic base, donor and adapter files: experts and an MTP tensor to graft, an lm_head to merge."""
    w = np.arange(ROWS * COLUMNS, dtype=np.float32).reshape(ROWS, COLUMNS) / 8 - 4
    a = np.arange(RANK * COLUMNS, dtype=np.float32).reshape(RANK, COLUMNS) / 64
    b = np.arange(ROWS * RANK, dtype=np.float32).reshape(ROWS, RANK) / 16 - 0.5

    def experts(side: str) -> dict[str, tuple[str, list[int], bytes]]:
        return {
            f"model.layers.0.mlp.experts.{e}.down_proj.weight": ("U8", [4, 8], pattern_bytes(f"{side} {e}", 32))
            for e in range(2)
        }

    base_1 = {
        "lm_head.weight": ("BF16", [ROWS, COLUMNS], bf16(w)),
        "model.norm.weight": ("BF16", [COLUMNS], bf16(np.ones(COLUMNS))),
    }
    base_2 = {
        **experts("base"),
        "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 4], pattern_bytes("attention", 16)),
        "mtp.fc.weight": ("BF16", [4, 4], mtp_data("base")),
    }
    donor_1 = {**experts("donor"), "mtp.fc.weight": ("BF16", [4, 4], mtp_data("donor"))}
    base_map = {name: "model-00001-of-00002.safetensors" for name in base_1}
    base_map |= {name: "model-00002-of-00002.safetensors" for name in base_2}
    donor_map = {name: "model-00001-of-00002.safetensors" for name in donor_1}
    donor_map["model.embed_tokens.weight"] = "model-00002-of-00002.safetensors"  # a shard the recipe leaves out
    adapter_config = {
        "base_model_name_or_path": "example/base",
        "bias": "none",
        "fan_in_fan_out": False,
        "lora_alpha": 4,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": RANK,
        "target_modules": ["lm_head"],
    }
    return {
        "base": {
            "config.json": _json_bytes({"model_type": "example"}, 2),
            "model-00001-of-00002.safetensors": safetensors_bytes(base_1),
            "model-00002-of-00002.safetensors": safetensors_bytes(base_2),
            "model.safetensors.index.json": _json_bytes({"metadata": {}, "weight_map": base_map}, 2),
            "tokenizer/tokenizer.json": b'{"version": "1.0"}',
        },
        "donor": {
            "model-00001-of-00002.safetensors": safetensors_bytes(donor_1),
            "model.safetensors.index.json": _json_bytes({"weight_map": donor_map}, 2),
        },
        "adapter": {
            "peft/adapter_config.json": _json_bytes(adapter_config, 2),
            "peft/adapter_model.safetensors": safetensors_bytes(
                {
                    "base_model.model.lm_head.lora_A.weight": ("BF16", [RANK, COLUMNS], bf16(a)),
                    "base_model.model.lm_head.lora_B.weight": ("BF16", [ROWS, RANK], bf16(b)),
                }
            ),
        },
    }


SOURCES = {
    "base": ("example/base", BASE_REVISION),
    "donor": ("example/donor", DONOR_REVISION),
    "adapter": ("example/adapter", ADAPTER_REVISION),
}


def build_recipe(files: dict[str, dict[str, bytes]] | None = None) -> dict[str, Any]:
    """An unlocked recipe that grafts the experts and the MTP tensor and merges the lm_head LoRA."""
    files = files or source_files()
    sources: dict[str, Any] = {}
    for sid, (repo, revision) in SOURCES.items():
        sources[sid] = {"repo": repo, "revision": revision}
        if sid == "base":
            sources[sid]["carry"] = True
        sources[sid]["files"] = {path: sha256(data) for path, data in sorted(files[sid].items())}
    return {
        "format": 1,
        "name": "example-grafted",
        "sources": sources,
        "steps": [
            {"op": "graft", "into": "base", "donor": "donor", "pattern": EXPERTS, "count": 2},
            {
                "op": "graft",
                "into": "base",
                "donor": "donor",
                "pattern": r"mtp\..*",
                "count": 1,
                "sha256": {"mtp.fc.weight": sha256(mtp_data("donor"))},
                "origin": {"repo": "example/origin", "revision": ORIGIN_REVISION},
            },
            {
                "op": "merge_lora",
                "into": "base",
                "adapter": "adapter",
                "config": "peft/adapter_config.json",
                "weights": "peft/adapter_model.safetensors",
                "tensor": "lm_head.weight",
                "dtype": "BF16",
                "shape": [ROWS, COLUMNS],
                "rank": RANK,
                "alpha": 4,
            },
        ],
    }


@dataclass
class Build:
    """A hub cache holding synthetic sources, a recipe over them, and where its output goes."""

    cache: Path
    recipe: dict[str, Any]
    recipe_path: Path
    out: Path
    files: dict[str, dict[str, bytes]]

    def write_recipe(self, recipe: dict[str, Any] | None = None) -> Path:
        self.recipe_path.write_text(dump(self.recipe if recipe is None else recipe))
        return self.recipe_path

    def argv(self, *extra: str) -> list[str]:
        return ["build", str(self.recipe_path), str(self.out), "--cache", str(self.cache), *extra]

    def blob(self, sid: str, path: str) -> Path:
        repo, revision = SOURCES[sid]
        return (self.cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / path).resolve()


def make_build(tmp_path: Path, files: dict[str, dict[str, bytes]] | None = None, cached: bool = True) -> Build:
    files = files or source_files()
    cache = tmp_path / "hub"
    cache.mkdir()
    if cached:
        for sid, (repo, revision) in SOURCES.items():
            for path, data in files[sid].items():
                put_in_cache(cache, repo, revision, path, data)
    result = Build(cache, build_recipe(files), tmp_path / "recipe.toml", tmp_path / "volume" / "out", files)
    result.out.parent.mkdir()
    result.write_recipe()
    return result


@dataclass
class StubHub:
    """A Hub that serves `upstream` (repo -> path -> bytes) into a cache, recording each download."""

    upstream: dict[str, dict[str, bytes]]
    downloads: list[tuple[str, str, bool]] = field(default_factory=list)
    failure: Exception | None = None

    def download(self, repo: str, revision: str, path: str, cache: Path, force: bool) -> None:
        self.downloads.append((repo, path, force))
        if self.failure is not None:
            raise self.failure
        put_in_cache(cache, repo, revision, path, self.upstream[repo][path])


def upstream(files: dict[str, dict[str, bytes]]) -> dict[str, dict[str, bytes]]:
    return {SOURCES[sid][0]: dict(paths) for sid, paths in files.items()}


# A build with quantized MTP experts, as the published variant's: the fused experts graft from the donor
# with the MTP layer, then a quantize step splits and quantizes them. The columns fit NVFP4's groups.
EXPERT_COUNT = 2
GATE_UP_SHAPE = [EXPERT_COUNT, 260, 144]
DOWN_SHAPE = [EXPERT_COUNT, 130, 144]
FUSED = {"mtp.layers.0.mlp.experts.gate_up_proj": GATE_UP_SHAPE, "mtp.layers.0.mlp.experts.down_proj": DOWN_SHAPE}


def fused_values(side: str, shape: list[int]) -> np.ndarray:
    """Normal-distributed float32 values that BF16 holds exactly, different per side and shape."""
    rng = np.random.default_rng(sum(map(ord, side)) * 1000 + shape[1])
    values = rng.normal(0, 0.02, size=shape).astype(np.float32)
    return ((values.view(np.uint32) >> 16) << 16).view(np.float32)


def fused_files(total_size: bool = False) -> dict[str, dict[str, bytes]]:
    """source_files() with fused MTP experts on both sides and the base's quantization configs."""
    files = source_files()
    for side, path in (("base", "model-00002-of-00002.safetensors"), ("donor", "model-00001-of-00002.safetensors")):
        data = files[side][path]
        length = int.from_bytes(data[:8], "little")
        header = json.loads(data[8 : 8 + length])
        tensors = {
            name: (
                entry["dtype"],
                entry["shape"],
                data[8 + length + entry["data_offsets"][0] : 8 + length + entry["data_offsets"][1]],
            )
            for name, entry in header.items()
        }
        for name, shape in FUSED.items():
            tensors[name] = ("BF16", shape, bf16(fused_values(side, shape)))
        files[side][path] = safetensors_bytes(tensors)
        index = json.loads(files[side]["model.safetensors.index.json"])
        index["weight_map"] |= dict.fromkeys(FUSED, path)
        if side == "base" and total_size:
            index["metadata"] = {"total_size": 0}
            for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
                raw = files["base"][shard]
                n = int.from_bytes(raw[:8], "little")
                index["metadata"]["total_size"] += len(raw) - 8 - n
        files[side]["model.safetensors.index.json"] = _json_bytes(index, 2)
    files["base"]["config.json"] = _json_bytes(
        {
            "model_type": "example",
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}},
                "producer": {"name": "modelopt"},
            },
            "vocab_size": 16,
        },
        2,
    )
    files["base"]["hf_quant_config.json"] = _json_bytes(
        {
            "producer": {"name": "modelopt"},
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}},
                "exclude_modules": ["lm_head"],
            },
        },
        4,
    )
    return files


def quantize_step(**params: Any) -> dict[str, Any]:
    step: dict[str, Any] = {
        "op": "quantize_nvfp4",
        "into": "base",
        "gate_up": "mtp.layers.0.mlp.experts.gate_up_proj",
        "gate_up_shape": GATE_UP_SHAPE,
        "down": "mtp.layers.0.mlp.experts.down_proj",
        "down_shape": DOWN_SHAPE,
        "fused_shard": "model-00002-of-00002.safetensors",
        "layer": LAYER,
        "shard": "model-mtp-nvfp4.safetensors",
        "count": EXPERT_COUNT * 3 * 3,
        "scales": "searched",
        "max_mean_error": 0.082,
        "min_margin": 0.01,
    }
    return step | params


def make_quantize_build(tmp_path: Path, step: dict[str, Any] | None = None, total_size: bool = False) -> Build:
    """make_build() on fused_files(), with the MTP graft covering the fused experts and `step` appended."""
    files = fused_files(total_size)
    build = make_build(tmp_path, files)
    mtp = build.recipe["steps"][1]
    donor = files["donor"]["model-00001-of-00002.safetensors"]
    n = int.from_bytes(donor[:8], "little")
    header = json.loads(donor[8 : 8 + n])
    mtp["count"] = 1 + len(FUSED)
    for name in FUSED:
        begin, end = header[name]["data_offsets"]
        mtp["sha256"][name] = sha256(donor[8 + n + begin : 8 + n + end])
    build.recipe["steps"].append(step or quantize_step())
    build.write_recipe()
    return build


def run_for_peak_memory(argv: list[str]) -> subprocess.CompletedProcess[str]:
    """Runs a command that reports its own `ru_maxrss`, through a shell that stays its parent.

    Linux carries the peak of the process that starts a program over into that program's `ru_maxrss`;
    started from here, it would report pytest's peak whenever that is the larger one.
    """
    return subprocess.run(["sh", "-c", '"$@"; exit $?', "sh", *argv], capture_output=True, text=True, check=False)


def git(root: Path, *args: str) -> str:
    """Runs git in a test repository, with an identity and no signing."""
    identity = {
        f"GIT_{role}_{field}": "t@example.test" for role in ("AUTHOR", "COMMITTER") for field in ("NAME", "EMAIL")
    }
    command = ["git", "-C", str(root), "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args]
    return subprocess.run(command, env=os.environ | identity, check=True, capture_output=True, text=True).stdout


SAMBIT = ("sambit9238/Qwen4-35B-A3B-NVFP4", "04880905661d6feb572acc6b9d1c1f5e7d882e2f")
NVIDIA = ("nvidia/Qwen4-35B-A3B-NVFP4", "00b1f612ea8c24739c2fc38d010d92ce54349e22")
PUBLISHED_NAME = "Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4"
COMPARISON_NAME = "Qwen4-35B-A3B-NVFP4-LangFix"


def suite_arguments(base: str, out: Path, *extra: str) -> list[str]:
    """A suite's command line against `base` for a parent checkpoint at the revision the recipes pin."""
    return [
        base,
        "--served-name",
        "stub-model",
        "--model",
        SAMBIT[0],
        "--revision",
        SAMBIT[1],
        "--out",
        str(out),
        *extra,
    ]


RESULTS = Path(__file__).resolve().parent / "fixtures" / "results"
SERVER = "0.1.dev1+gabcdef0"  # the fixtures' server


def put_result(out: Path, suite: str, model: dict[str, str], **record: Any) -> Path:
    """The fixture result of `suite` in the new directory `out`, as one of `model`, `record` replacing its fields."""
    shutil.copytree(RESULTS / suite, out)
    document = json.loads((out / "record.json").read_text()) | {"model": model} | record
    (out / "record.json").write_text(json.dumps(document))
    return out


def edit_lines(path: Path, change: Callable[[list[Any]], Any]) -> None:
    """Changes a file of JSON lines."""
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    change(lines)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def put_pass(
    out: Path, model: dict[str, str], level: int, sampled: bool = False, tokens: int = 0, accepted: int = 0
) -> Path:
    """An MTP pass at `level`, made from the fixture's; `tokens` and `accepted` are added to every prompt's counts."""
    put_result(out, "mtp", model)
    record = json.loads((out / "record.json").read_text())
    record["settings"] |= {"level": level, "sampled": sampled}
    record["settings"]["sampling"] = {"temperature": 0.6, "top_p": 0.95} if sampled else {"temperature": 0}
    (out / "record.json").write_text(json.dumps(record))
    for path in (out / "tool").glob("*.prompts.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row |= {"level": level, "drafted": level * row["steps"]}
            row["accepted"] = min(row["accepted"] + accepted, row["drafted"])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        bench = path.with_name(path.name.replace(".prompts.jsonl", ".bench.json"))
        document = json.loads(bench.read_text())
        document["output_lens"] = [length + tokens for length in document["output_lens"]]
        document["spec_decode_draft_tokens"] = sum(row["drafted"] for row in rows)
        document["spec_decode_accepted_tokens"] = sum(row["accepted"] for row in rows)
        document["spec_decode_per_position_acceptance_rates"] = [0.8 - 0.1 * n for n in range(level)]
        bench.write_text(json.dumps(document))
    return out


def put_results(
    out: Path,
    this: dict[str, str],
    parents: list[dict[str, str]],
    partner: dict[str, str],
    levels: tuple[int, ...] = (3,),
) -> Path:
    """Every result a card compares: three suites per checkpoint, three greedy passes per level, one level sampled."""
    for number, model in enumerate([this, *parents]):
        for suite in ("bfcl", "lcb", "lm_eval"):
            put_result(out / str(number) / suite, suite, model)
    for level in levels:
        put_pass(out / "mtp" / f"{level}-this-1", this, level)
        put_pass(out / "mtp" / f"{level}-partner", partner, level)
        put_pass(out / "mtp" / f"{level}-this-2", this, level)
    if levels:
        put_pass(out / "mtp" / "sampled-this", this, levels[-1], sampled=True)
        put_pass(out / "mtp" / "sampled-partner", partner, levels[-1], sampled=True)
    return out


def make_released(root: Path) -> Path:
    """A clean checkout with this repository's recipes at the tag v9.9.9, its serving example naming SERVER.

    An earlier commit has the tag v0.1.1, the release that the fixtures' records name.
    """
    shutil.copytree(Path(__file__).resolve().parents[1] / "recipes", root / "recipes")
    for path in (root / "recipes" / "serving").iterdir():
        path.write_text(path.read_text().replace(serving.load(path).vllm, SERVER))
    git(root, "init", "-q")
    git(root, "commit", "--allow-empty", "-qm", "test: start")
    git(root, "tag", "v0.1.1")
    git(root, "add", ".")
    git(root, "commit", "-qm", "test: add recipes")
    git(root, "tag", "v9.9.9")
    return root
