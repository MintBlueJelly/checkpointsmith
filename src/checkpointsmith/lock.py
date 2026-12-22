"""`lock`: write a build's output hashes into the recipe's `[outputs]` table (R-8, ADR-0005).

The hashes become the reference every later build and `verify` is held to, so `lock` takes them only
from a complete build of the recipe, and only after every file carried unchanged has been found
equal to its source's pin: a file no step rewrites can only be its source's bytes. A quantize step
rewrites `config.json`, `hf_quant_config.json`, the index, and its `fused_shard`, the shard that held
its fused tensors, as `build` asserts. A hash already in `[outputs]` is replaced only with
`--replace`. The recipe is rewritten with tomlkit, which keeps its comments and layout, and only
when every check passes.
"""

import re
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import tomlkit

from checkpointsmith import __version__
from checkpointsmith.errors import Failure, UsageError
from checkpointsmith.hub import file_sha256
from checkpointsmith.layout import INDEX_SUFFIX, Checkpoint
from checkpointsmith.recipe import QUANT_CONFIGS, QUANT_ENTRIES, Recipe, parse, read_text, replace_text
from checkpointsmith.verify import list_files


def rewritten(recipe: Recipe, out: str, files: dict[str, Path]) -> set[str]:
    """The output files whose bytes the recipe's steps change, found from the output's own index and headers.

    A quantize step also rewrites the shard that held its fused tensors, which the output's index no
    longer names; the step's `fused_shard` names it.
    """
    result: set[str] = set()
    with ExitStack() as stack:
        # the shards quantize steps add hold tensors that a graft's pattern may match in the output's index
        added = [step.params["shard"] for step in recipe.steps if "shard" in step.params]
        sources = {
            sid: Checkpoint(out, {path: files[path] for path in [*source.files, *added]}, stack)
            for sid, source in recipe.sources.items()
            if source.carry
        }
        for step in recipe.steps:
            into = sources[step.params["into"]]
            if step.op == "graft":
                pattern = re.compile(step.params["pattern"])
                result.update(into.locate(name)[0] for name in into.names() if pattern.fullmatch(name))
            elif step.op == "merge_lora":
                result.add(into.locate(step.params["tensor"])[0])
            elif step.op in QUANT_ENTRIES:
                source = recipe.sources[step.params["into"]]
                result.update(QUANT_CONFIGS)
                result.update(p for p in source.files if p.endswith(INDEX_SUFFIX))
                result.add(step.params["fused_shard"])
            else:
                raise Failure(f"{step.where}.op: {step.op} is not implemented in checkpointsmith {__version__}")
    return result


def lock(path: Path, out: Path, replace: bool, log: Callable[[str], None]) -> int:
    text = read_text(path)
    recipe = parse(text)
    if not out.is_dir():
        raise UsageError(f"{out}: not a directory")

    expected = recipe.output_files()
    found = list_files(out)
    problems = [f"{p}: not in {out}" for p in expected if p not in found]
    problems += [f"{p}: in {out}, not a file the recipe writes" for p in sorted(found.keys() - set(expected))]
    problems += [f"{p}: a symbolic link; build writes none" for p in expected if p in found and found[p].is_symlink()]
    if not problems:
        changed = rewritten(recipe, str(out), found)
        hashes = {p: file_sha256(found[p]) for p in expected}
        for source in recipe.sources.values():
            if source.carry:
                differ = [p for p, pin in sorted(source.files.items()) if p not in changed and hashes[p] != pin]
                problems += [
                    f"{p}: sha256 {hashes[p]}, but no step changes it and sources.{source.id} pins {source.files[p]}"
                    for p in differ
                ]
    for problem in problems:
        log(f"mismatch: {problem}")
    if problems:
        raise Failure(f"lock: {out} is not a build of this recipe; the recipe is unchanged")

    replaced = [p for p in expected if recipe.outputs.get(p) and recipe.outputs[p] != hashes[p]]
    for p in replaced:
        word = "replacing" if replace else "mismatch"
        log(f'{word}: outputs."{p}": the recipe has {recipe.outputs[p]}, {out} has {hashes[p]}')
    if replaced and not replace:
        raise Failure(f"lock: {len(replaced)} output hash(es) differ from the recipe's; --replace replaces them")

    doc = tomlkit.parse(text)
    if "outputs" not in doc:
        doc.add(tomlkit.nl())
        doc.add("outputs", tomlkit.table())
    table = doc["outputs"]
    for p in expected:
        table[p] = hashes[p]
    new = tomlkit.dumps(doc)
    parse(new)
    if new != text:
        replace_text(path, new)
    added = sum(1 for p in expected if not recipe.outputs.get(p))
    log(f"lock: {len(expected)} output hash(es), {added} added and {len(replaced)} replaced")
    return 0
