"""Fetch and check the golden-test fixtures and the test recipe's sources (ADR-0010, R-16).

Usage:
    uv run python scripts/fetch_fixtures.py --merged DIR   fetch every range, write tests/fixtures/
    uv run python scripts/fetch_fixtures.py --fetch        the same, the merged rows from the committed fixtures
    uv run python scripts/fetch_fixtures.py --mtp          hash Qwen's MTP tensors again, compare with the fixture
    uv run python scripts/fetch_fixtures.py --check        check the committed files, without network

Each fixture is a byte range of a pinned file, listed in RANGES with its repository, revision,
file, tensor, range and sha256. Fetching reads each range from the Hub at its revision and refuses
on a mismatch. The merged lm_head rows are the exception: no repository holds them, so they are
read from the lm_head shard of a build in DIR of either recipe in recipes/, whose sha256 must be
MERGED_SHARD, the one ADR-0008 names; `--fetch` takes them from the committed fixtures instead,
checked against their sha256 like every range.

The ranges are composed, with a few small synthetic tensors, into the files of a Hugging Face hub
cache under tests/fixtures/hub, from which tests/fixtures/recipe.toml builds offline, and into
tests/fixtures/lm-head-merged.safetensors, and the quantizer's golden slice (ADR-0009, ADR-0010),
one routed expert's down_proj in BF16 and in NVFP4 from two checkpoints, into
tests/fixtures/nvfp4-down-proj.safetensors. FILES lists the sha256 of every fixture file; --check
verifies those and, inside the composed ones, every range's sha256.

tests/fixtures/mtp-tensor-sha256.json holds the name, dtype, shape and sha256 of each of Qwen's MTP
tensors, the origin both recipes record (ADR-0007, R-36). `--mtp` reads those tensors from Qwen's
repository, about 1.7 GB in byte ranges, and compares.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from checkpointsmith import strictjson
from checkpointsmith.errors import MalformedInput
from checkpointsmith.hub import file_sha256
from checkpointsmith.layout import CHUNK, INDEX_SUFFIX
from checkpointsmith.paths import check_relative
from checkpointsmith.shards import Shard, read_header

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

BASE = ("sambit9238/Qwen4-35B-A3B-NVFP4", "04880905661d6feb572acc6b9d1c1f5e7d882e2f")
ADAPTER = ("LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA", "b34eb577a3a488f593a992c8f7a2f82cbf940a67")
QWEN = ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8")
NVIDIA = ("nvidia/Qwen4-35B-A3B-NVFP4", "00b1f612ea8c24739c2fc38d010d92ce54349e22")
MERGED = ("a build of a recipe", "")
LM_HEAD_SHARD = "model-00003-of-00007.safetensors"
MERGED_SHARD = "cb3a956563612c01355e7bf2195cb3afc2ffad4bc7ec9b863d4c4c76af79650f"
MTP_FIXTURE = "mtp-tensor-sha256.json"
# The golden slice: layer 13, expert 130, down_proj [2048, 512].
EXPERT = "model.language_model.layers.13.mlp.experts.130.down_proj"
# Rows 1024-1055 (26 of them changed by the merge, 6 left as they are) and 100000-100031 (all changed).
ROWS, COLUMNS, RANK = 64, 2048, 37


@dataclass(frozen=True)
class Range:
    """Bytes `start` to `stop` of `file` at `revision`, inside `tensor` there; sha256 of those bytes."""

    name: str
    source: tuple[str, str]
    file: str
    tensor: str
    start: int
    stop: int
    sha256: str


RANGES = [
    Range(
        "lm_head rows 1024-1055",
        BASE,
        LM_HEAD_SHARD,
        "lm_head.weight",
        4630272,
        4761344,
        "0ecf8e64de8608ff1d9daa84b1d14be4bc0baacfe294cb38dc293dc03ea6faad",
    ),
    Range(
        "lm_head rows 100000-100031",
        BASE,
        LM_HEAD_SHARD,
        "lm_head.weight",
        410035968,
        410167040,
        "560b9fe5107ff4bde1bbc844ecb2c10f27670748c497e247b4b72d0c0a33b641",
    ),
    Range(
        "adapter config",
        ADAPTER,
        "peft/adapter_config.json",
        "",
        0,
        364,
        "aa79c150693c7b0d4fa69472814c90bf78683917240e6b8702ce205b285f8544",
    ),
    Range(
        "LoRA A",
        ADAPTER,
        "peft/adapter_model.safetensors",
        "base_model.model.lm_head.lora_A.weight",
        222,
        151774,
        "d6c1449da8fdbdd716e58b36fa8f7bdf07c3c807accdb320ae6e3c4e195c064e",
    ),
    Range(
        "LoRA B rows 1024-1055",
        ADAPTER,
        "peft/adapter_model.safetensors",
        "base_model.model.lm_head.lora_B.weight",
        227550,
        229918,
        "ebfe33d70450afd14a6b4e86d7b419ed0a857c895cfe3716dc12edce7e11c738",
    ),
    Range(
        "LoRA B rows 100000-100031",
        ADAPTER,
        "peft/adapter_model.safetensors",
        "base_model.model.lm_head.lora_B.weight",
        7551774,
        7554142,
        "62473ce0b5375237f2daf339cc65ba150cc579a3cf90819a805e8808cc3d4141",
    ),
    Range(
        "merged rows 1024-1055",
        MERGED,
        LM_HEAD_SHARD,
        "lm_head.weight",
        4630272,
        4761344,
        "b5ffa8d91957ae17c8fe5c896178e09f04009a6e28fb51b9ff753e4eb6e1b6e0",
    ),
    Range(
        "merged rows 100000-100031",
        MERGED,
        LM_HEAD_SHARD,
        "lm_head.weight",
        410035968,
        410167040,
        "1dec61ecd66557b58c0de83491b3e4416465a9ba5201e0bc467629964af2794c",
    ),
    Range(
        "Qwen down_proj",
        QWEN,
        "model-00018-of-00033.safetensors",
        "model.language_model.layers.13.mlp.experts.down_proj",  # [256, 2048, 512]; expert 130's rows
        272630336,
        274727488,
        "3cec02dcff55535e4bdd88d37cb98001ba824cf0045859a9f0897d2863682dc5",
    ),
    Range(
        "sambit9238 weight",
        BASE,
        "model-00001-of-00007.safetensors",
        f"{EXPERT}.weight",
        4222269168,
        4222793456,
        "2adc2391333922497d929345e3b5366298a03afc85b97b745df4a2324d7b3be2",
    ),
    Range(
        "sambit9238 weight_scale",
        BASE,
        "model-00001-of-00007.safetensors",
        f"{EXPERT}.weight_scale",
        984594160,
        984659696,
        "9438bd3a6a2858f0dd2f4a363cac9754f2a4d138432fc4da8ef81a58f8fd5a18",
    ),
    Range(
        "sambit9238 weight_scale_2",
        BASE,
        "model-00001-of-00007.safetensors",
        f"{EXPERT}.weight_scale_2",
        8173612,
        8173616,
        "82b318c8e37ac261d4be0e5726f826a67725b5e93ddccabb93374137a223c72c",
    ),
    Range(
        "nvidia weight",
        NVIDIA,
        "model-00002-of-00004.safetensors",
        f"{EXPERT}.weight",
        6097549592,
        6098073880,
        "d5441dfad56a7403846088505de42736729f39873745e4cabd6b41a429bc9be9",
    ),
    Range(
        "nvidia weight_scale",
        NVIDIA,
        "model-00002-of-00004.safetensors",
        f"{EXPERT}.weight_scale",
        3539089688,
        3539155224,
        "e4585a1be325fb6c2a96a61851bec0fab001c75f0ead06d4ecb64bc71a7f5829",
    ),
    Range(
        "nvidia weight_scale_2",
        NVIDIA,
        "model-00002-of-00004.safetensors",
        f"{EXPERT}.weight_scale_2",
        6243908,
        6243912,
        "82b318c8e37ac261d4be0e5726f826a67725b5e93ddccabb93374137a223c72c",
    ),
]

# The test recipe's sources, which exist only in this cache; revisions mark them as made up.
IN_BASE = "hub/models--checkpointsmith-fixtures--base/snapshots/" + "1" * 40
IN_DONOR = "hub/models--checkpointsmith-fixtures--donor/snapshots/" + "2" * 40
IN_ADAPTER = "hub/models--checkpointsmith-fixtures--adapter/snapshots/" + "3" * 40

# Each composed safetensors file: tensor -> dtype, shape, and either the ranges it is made of or
# the seed of synthetic bytes. Experts and MTP tensors exist so the test recipe grafts as those in recipes/ do.
EXPERTS = {f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight": ("U8", [4, 8]) for e in (0, 1)}
SHARDS: dict[str, dict[str, tuple[str, list[int], list[str] | str]]] = {
    f"{IN_BASE}/model-00001-of-00002.safetensors": {
        "lm_head.weight": ("BF16", [ROWS, COLUMNS], ["lm_head rows 1024-1055", "lm_head rows 100000-100031"]),
        "model.language_model.norm.weight": ("BF16", [16], "base norm"),
    },
    f"{IN_BASE}/model-00002-of-00002.safetensors": {
        **{name: (dtype, shape, f"base {name}") for name, (dtype, shape) in EXPERTS.items()},
        "model.language_model.layers.0.self_attn.q_proj.weight": ("U8", [4, 4], "base attention"),
        "mtp.fc.weight": ("BF16", [4, 4], "base mtp"),
    },
    f"{IN_DONOR}/model-00001-of-00002.safetensors": {
        **{name: (dtype, shape, f"donor {name}") for name, (dtype, shape) in EXPERTS.items()},
        "mtp.fc.weight": ("BF16", [4, 4], "donor mtp"),
    },
    f"{IN_ADAPTER}/peft/adapter_model.safetensors": {
        "base_model.model.lm_head.lora_A.weight": ("BF16", [RANK, COLUMNS], ["LoRA A"]),
        "base_model.model.lm_head.lora_B.weight": (
            "BF16",
            [ROWS, RANK],
            ["LoRA B rows 1024-1055", "LoRA B rows 100000-100031"],
        ),
    },
    "lm-head-merged.safetensors": {
        "lm_head.weight": ("BF16", [ROWS, COLUMNS], ["merged rows 1024-1055", "merged rows 100000-100031"]),
    },
    "nvfp4-down-proj.safetensors": {
        "qwen.weight": ("BF16", [2048, 512], ["Qwen down_proj"]),
        **{
            f"{side}.{name}": (dtype, shape, [f"{side} {name}"])
            for side in ("nvidia", "sambit9238")
            for name, dtype, shape in (
                ("weight", "U8", [2048, 256]),
                ("weight_scale", "F8_E4M3", [2048, 32]),
                ("weight_scale_2", "F32", []),
            )
        },
    },
}
WHOLE = {f"{IN_ADAPTER}/peft/adapter_config.json": "adapter config"}

FILES = {
    f"{IN_ADAPTER}/peft/adapter_config.json": "aa79c150693c7b0d4fa69472814c90bf78683917240e6b8702ce205b285f8544",
    f"{IN_ADAPTER}/peft/adapter_model.safetensors": "b444fbc3a7e94d058f53bb13945704994b7fefe899831ab94067454dfc8cf8dd",
    f"{IN_BASE}/config.json": "5fb08efafdb45eeee00bdbb7b637e826b3a61c610bdf4305807bb03bd20be9c8",
    f"{IN_BASE}/model-00001-of-00002.safetensors": "582c95b1ce4110d6674943a5749f55380f9509708d8e28a1b00da91625a62fdc",
    f"{IN_BASE}/model-00002-of-00002.safetensors": "9e86a8984ba175f5ca070d4e015376e48cf8e89db9b73f98a416f6e5fa404894",
    f"{IN_BASE}/model.safetensors.index.json": "2a41ecaf4ff53ec6791e981c6cae25a8039118b272f5df99880a591c52f2528d",
    f"{IN_DONOR}/model-00001-of-00002.safetensors": "e567ad89b2ff338ae5a1075caa8e793708550791fecd372c135c93d25674d7b1",
    f"{IN_DONOR}/model.safetensors.index.json": "65c22d7f4e7fba17ef3bf2bc32c73324db6e6a630d3ee43da1f6ac944d695313",
    "lm-head-merged.safetensors": "f39d4714d307296d1483a55d28ed56cb459e3e4201fb97b55f0d3d1bb08b6d69",
    MTP_FIXTURE: "fbf64804191a84cc179725a49cd1448480b5757462555e4317b9aa259b72eb22",
    "nvfp4-down-proj.safetensors": "f3700d58333f9b2622e878f630842ff8fe632227c607482212539ecf9eaa808a",
}


def synthetic(seed: str, size: int) -> bytes:
    block = hashlib.sha256(seed.encode()).digest()
    return (block * (size // len(block) + 1))[:size]


def safetensors(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    """A safetensors file of `tensors` in name order, its header padded with spaces to 8 bytes."""
    header, position = {}, 0
    for name, (dtype, shape, data) in sorted(tensors.items()):
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [position, position + len(data)]}
        position += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + b"".join(data for _, (_, _, data) in sorted(tensors.items()))


def index(files: dict[str, bytes], folder: str, absent: dict[str, str] | None = None) -> bytes:
    """The index of the shards in `folder`; `absent` maps tensors to shards left out, as in a partial download."""
    weight_map, total = dict(absent or {}), 0
    for path in sorted(p for p in files if p.startswith(folder + "/") and p.endswith(".safetensors")):
        header = json.loads(files[path][8 : 8 + int.from_bytes(files[path][:8], "little")])
        for name, entry in header.items():
            weight_map[name] = path.removeprefix(folder + "/")
            total += entry["data_offsets"][1] - entry["data_offsets"][0]
    doc = {"weight_map": dict(sorted(weight_map.items()))}
    if not absent:
        doc = {"metadata": {"total_size": total}, **doc}
    return (json.dumps(doc, indent=2) + "\n").encode()


def compose(ranges: dict[str, bytes]) -> dict[str, bytes]:
    """Every fixture file, from the fetched ranges."""
    sizes = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}
    files: dict[str, bytes] = {}
    for path, tensors in SHARDS.items():
        parts = {}
        for name, (dtype, shape, source) in tensors.items():
            size = sizes[dtype] * math.prod(shape)
            data = b"".join(ranges[r] for r in source) if isinstance(source, list) else synthetic(source, size)
            if len(data) != size:
                raise SystemExit(f"{path}: {name}: {len(data)} bytes for a {size}-byte tensor")
            parts[name] = (dtype, shape, data)
        files[path] = safetensors(parts)
    for path, name in WHOLE.items():
        files[path] = ranges[name]
    files[f"{IN_BASE}/config.json"] = b'{\n  "model_type": "checkpointsmith-fixture"\n}\n'
    files[f"{IN_BASE}/model.safetensors.index.json"] = index(files, IN_BASE)
    # like the donor in recipes/, the test recipe declares only the donor shard it grafts from
    absent = {"model.language_model.embed_tokens.weight": "model-00002-of-00002.safetensors"}
    files[f"{IN_DONOR}/model.safetensors.index.json"] = index(files, IN_DONOR, absent)
    return dict(sorted(files.items()))


def fetch(build: Path | None) -> dict[str, bytes]:
    """Every range: from the Hub, and the merged rows from `build` or, without one, the committed fixtures."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    shard = build / LM_HEAD_SHARD if build else None
    if shard and file_sha256(shard) != MERGED_SHARD:
        raise SystemExit(f"{shard}: not the merged lm_head shard (sha256 {MERGED_SHARD})")
    result = {}
    for r in RANGES:
        if r.source == MERGED and shard is None:
            data = _embedded(r) or b""
        elif r.source == MERGED:
            with open(shard, "rb") as f:
                f.seek(r.start)
                data = f.read(r.stop - r.start)
        else:
            repo, revision = r.source
            with fs.open(f"{repo}/{r.file}", "rb", revision=revision) as f:
                f.seek(r.start)
                data = f.read(r.stop - r.start)
        if hashlib.sha256(data).hexdigest() != r.sha256:
            raise SystemExit(f"{r.name}: sha256 {hashlib.sha256(data).hexdigest()}, the list has {r.sha256}")
        result[r.name] = data
    return result


def mtp_tensors(open_file: Callable[[str], BinaryIO]) -> dict[str, dict[str, Any]]:
    """Dtype, shape and sha256 of every `mtp.*` tensor of the sharded checkpoint whose files `open_file` opens."""
    with open_file("model" + INDEX_SUFFIX) as f:
        doc = strictjson.loads(f.read(), "the index")
    weight_map = doc.get("weight_map") if isinstance(doc, dict) else None
    if not isinstance(weight_map, dict):
        raise MalformedInput("the index: no weight_map object")
    mtp = {name: path for name, path in weight_map.items() if name.startswith("mtp.")}
    shards = {check_relative(path, f"the index: weight_map[{name!r}]") for name, path in mtp.items()}
    result = {}
    for shard in sorted(shards):
        with open_file(shard) as f:
            header = read_header(f, f.seek(0, os.SEEK_END), shard)
            for tensor in header.tensors.values():
                if not tensor.name.startswith("mtp."):
                    continue
                f.seek(header.data_start + tensor.begin)
                digest, left = hashlib.sha256(), tensor.nbytes
                while left:
                    data = f.read(min(left, CHUNK))
                    if not data:
                        raise SystemExit(f"{shard}: ended inside {tensor.name}")
                    digest.update(data)
                    left -= len(data)
                entry = {"dtype": tensor.dtype, "shape": list(tensor.shape), "sha256": digest.hexdigest()}
                result[tensor.name] = entry
    return result


def check_mtp() -> list[str]:
    """Every difference between Qwen's MTP tensors on the Hub and the fixture."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    repo, revision = QWEN
    fixture = json.loads((FIXTURES / MTP_FIXTURE).read_text())
    if (fixture["repo"], fixture["revision"]) != QWEN:
        return [f"{MTP_FIXTURE}: names {fixture['repo']} at {fixture['revision']}, not {repo} at {revision}"]
    try:
        found = mtp_tensors(lambda path: fs.open(f"{repo}/{path}", "rb", revision=revision))
    except MalformedInput as error:
        return [f"{repo} at {revision}: {error}"]
    listed = fixture["tensors"]
    return [
        f"{name}: the Hub has {found.get(name)}, {MTP_FIXTURE} has {listed.get(name)}"
        for name in sorted(found.keys() | listed.keys())
        if found.get(name) != listed.get(name)
    ]


def check() -> list[str]:
    """Every problem with the committed fixtures; empty when they are as listed."""
    problems = []
    found = {p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*") if p.is_file()} - {"recipe.toml"}
    # the evaluation suites' fixtures, written by hand and taken from no source; tests/test_results.py checks them
    found = {p for p in found if not p.startswith("results/")}
    problems += [f"{p}: listed, not committed" for p in sorted(FILES.keys() - found)]
    problems += [f"{p}: committed, not listed in FILES" for p in sorted(found - FILES.keys())]
    for path, digest in FILES.items():
        if path in found and file_sha256(FIXTURES / path) != digest:
            problems.append(f"{path}: sha256 {file_sha256(FIXTURES / path)}, FILES has {digest}")
    for r in RANGES:
        data = _embedded(r)
        if data is None or hashlib.sha256(data).hexdigest() != r.sha256:
            problems.append(f"{r.name}: not in the fixtures with sha256 {r.sha256}")
    return problems


def _embedded(r: Range) -> bytes | None:
    """The bytes of range `r` as the committed fixtures hold them, or None where they are missing."""
    for path, name in WHOLE.items():
        if name == r.name and (FIXTURES / path).exists():
            return (FIXTURES / path).read_bytes()
    lengths = {other.name: other.stop - other.start for other in RANGES}
    for path, tensors in SHARDS.items():
        for tensor, (_, _, source) in tensors.items():
            if isinstance(source, list) and r.name in source and (FIXTURES / path).exists():
                offset = sum(lengths[n] for n in source[: source.index(r.name)])
                with Shard(FIXTURES / path) as shard:
                    return shard.read(tensor, offset, offset + lengths[r.name])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="check the committed fixtures without network")
    mode.add_argument("--merged", type=Path, help="fetch, the merged lm_head rows from this build of a recipe")
    mode.add_argument("--mtp", action="store_true", help="hash Qwen's MTP tensors again, compare with the fixture")
    mode.add_argument("--fetch", action="store_true", help="fetch, the merged lm_head rows from the fixtures")
    args = parser.parse_args()
    if args.check or args.mtp:
        problems = check() if args.check else check_mtp()
        for problem in problems:
            print(f"fixture: {problem}", file=sys.stderr)
        what = f"{len(FILES)} file(s), {len(RANGES)} range(s)" if args.check else "Qwen's MTP tensors on the Hub"
        print(f"fetch_fixtures: {what}, {len(problems)} problem(s)")
        return 1 if problems else 0
    files = compose(fetch(args.merged))
    wrong = [p for p, data in files.items() if FILES.get(p) != hashlib.sha256(data).hexdigest()]
    for path in wrong:
        print(f"{path}: composed sha256 {hashlib.sha256(files[path]).hexdigest()}, FILES has {FILES.get(path)}")
    if wrong:
        return 1
    for path, data in files.items():
        (FIXTURES / path).parent.mkdir(parents=True, exist_ok=True)
        (FIXTURES / path).write_bytes(data)
        print(f"wrote tests/fixtures/{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
