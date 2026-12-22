"""C-4 and R-18: `verify` names each mismatch between a checkpoint directory and its recipe."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from support import LAYER, Checkpoint, sha256

from checkpointsmith.cli import main


def run(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str], *extra: str) -> tuple[int, str, str]:
    code = main(["verify", str(checkpoint.recipe_path), str(checkpoint.root), *extra])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def relock(checkpoint: Checkpoint, *names: str) -> None:
    """Record the current hashes of `names` in the recipe, so only the check under test can fail."""
    for name in names:
        checkpoint.recipe["outputs"][name] = sha256((checkpoint.root / name).read_bytes())
    checkpoint.write_recipe()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2))


def test_a_matching_checkpoint_passes(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(checkpoint, capsys)
    assert code == 0, err
    assert "verify: ok, 7 file(s) match the recipe" in err
    assert out == ""


def test_names_a_flipped_byte(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    shard = checkpoint.root / "model-00002-of-00002.safetensors"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 0x01
    shard.write_bytes(bytes(data))
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert f"mismatch: sha256: model-00002-of-00002.safetensors: is {sha256(bytes(data))}" in err
    assert err.count("mismatch:") == 1


def test_names_a_missing_file(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "tokenizer.json").unlink()
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: missing: tokenizer.json: not in the directory" in err


def test_names_an_extra_file(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "eval").mkdir()
    (checkpoint.root / "eval" / "notes.txt").write_text("x")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: extra: eval/notes.txt: not a file the recipe writes" in err


def add_companions(root: Path) -> None:
    """What a download of a published checkpoint holds beside the recipe's files."""
    (root / "README.md").write_text("# The card")
    folder = root / ".cache" / "huggingface"
    (folder / "download").mkdir(parents=True)
    (folder / ".gitignore").write_text("*")
    (folder / "download" / "config.json.metadata").write_text("x")


def test_reports_the_card_and_the_download_folder_and_passes(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    add_companions(checkpoint.root)
    code, out, err = run(checkpoint, capsys, "--json")
    assert code == 0, err
    assert [line for line in err.splitlines() if line.startswith("companion: ")] == [
        "companion: .cache/huggingface/: not the recipe's, not hashed",
        "companion: README.md: not the recipe's, not hashed",
    ]
    assert json.loads(out)["companions"] == [".cache/huggingface/", "README.md"]
    assert "verify: ok, 7 file(s) match the recipe" in err


@pytest.mark.parametrize(
    "path",
    [
        ".cache/huggingface",
        ".cache/huggingface.txt",
        ".cache/other/x",
        "README.md.bak",
        "README.md/x",
        "docs/README.md",
        "docs/.cache/huggingface/x",
        "readme.md",
    ],
)
def test_accepts_no_other_file_as_a_companion(
    path: str, checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    file = checkpoint.root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("x")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert f"mismatch: extra: {path}: not a file the recipe writes" in err
    assert "companion: " not in err


@pytest.mark.parametrize("path", ["README.md", ".cache", ".cache/huggingface"])
def test_a_directory_link_in_a_companions_place_is_extra(
    path: str, checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    link = checkpoint.root / path
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(checkpoint.root.parent)
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert f"mismatch: extra: {path}: not a file the recipe writes" in err


def test_a_dangling_link_in_the_cards_place_is_extra(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    (checkpoint.root / "README.md").symlink_to(checkpoint.root / "absent")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: extra: README.md: not a file the recipe writes" in err


def test_checks_a_readme_that_the_recipe_writes(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "README.md").write_text("# As built")
    checkpoint.recipe["sources"]["base"]["files"]["README.md"] = sha256(b"# As built")
    relock(checkpoint, "README.md")
    assert run(checkpoint, capsys)[0] == 0
    (checkpoint.root / "README.md").write_text("# Another")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: sha256: README.md" in err


def test_names_a_wrong_shard_in_the_index(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    index = checkpoint.root / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    doc["weight_map"]["c"] = "model-00001-of-00002.safetensors"
    write_json(index, doc)
    relock(checkpoint, "model.safetensors.index.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "'c' is mapped to 'model-00001-of-00002.safetensors', which does not hold it" in err


def test_names_a_shard_tensor_missing_from_the_index(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    index = checkpoint.root / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    del doc["weight_map"]["d.weight"]
    doc["metadata"]["total_size"] -= 16
    write_json(index, doc)
    relock(checkpoint, "model.safetensors.index.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "index: model-mtp-nvfp4.safetensors: tensor 'd.weight' is missing from model.safetensors.index.json" in err
    assert err.count("mismatch:") == 1


def test_names_a_tensor_another_shard_also_holds(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    second = "model-00002-of-00002.safetensors"
    save_file({"a": np.full(4, 9, dtype=np.float32), "c": np.zeros(3, dtype=np.float16)}, checkpoint.root / second)
    index = checkpoint.root / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    del doc["metadata"]["total_size"]
    write_json(index, doc)
    relock(checkpoint, second, "model.safetensors.index.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert (
        f"mismatch: index: {second}: tensor 'a' is mapped to 'model-00001-of-00002.safetensors' "
        "in model.safetensors.index.json"
    ) in err
    assert err.count("mismatch:") == 1


def test_names_a_wrong_total_size(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    index = checkpoint.root / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    doc["metadata"]["total_size"] = 41
    write_json(index, doc)
    relock(checkpoint, "model.safetensors.index.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "metadata.total_size is 41, the shards hold 42 bytes" in err


def test_refuses_an_index_naming_a_shard_outside_the_directory(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    index = checkpoint.root / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    doc["weight_map"]["c"] = "../model-00002-of-00002.safetensors"
    write_json(index, doc)
    relock(checkpoint, "model.safetensors.index.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "weight_map['c']: path '../model-00002-of-00002.safetensors' has a '..' component" in err


def test_refuses_an_index_naming_a_shard_the_recipe_does_not_write(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    index = checkpoint.root / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    doc["weight_map"]["c"] = "other.safetensors"
    write_json(index, doc)
    relock(checkpoint, "model.safetensors.index.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "'c' is mapped to 'other.safetensors', a file the recipe does not write" in err


def test_names_an_index_with_duplicate_keys(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    index = checkpoint.root / "model.safetensors.index.json"
    text = index.read_text().replace('"weight_map": {', '"weight_map": {"a": "x.safetensors", ', 1)
    index.write_text(text)
    relock(checkpoint, "model.safetensors.index.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "duplicate key 'a'" in err


def test_names_a_malformed_shard_header(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    shard = checkpoint.root / "model-00002-of-00002.safetensors"
    shard.write_bytes(shard.read_bytes() + b"\0")
    relock(checkpoint, "model-00002-of-00002.safetensors")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "index: model-00002-of-00002.safetensors: model-00002-of-00002.safetensors: tensor data ends" in err


def test_names_a_wrong_quantization_entry(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    config = checkpoint.root / "hf_quant_config.json"
    write_json(config, {"quantization": {"quantized_layers": {LAYER: {"quant_algo": "NVFP4", "group_size": 16}}}})
    relock(checkpoint, "hf_quant_config.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert (
        "mismatch: quantization: hf_quant_config.json: quantized_layers['mtp.layers.0.mlp.experts'] is "
        '{"group_size": 16, "quant_algo": "NVFP4"}, the recipe\'s is {"group_size": 16, "quant_algo": "W4A16_NVFP4"}'
    ) in err
    assert err.count("mismatch:") == 1


def test_names_a_quantization_entry_of_another_json_type(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    config = checkpoint.root / "config.json"
    doc = json.loads(config.read_text())
    doc["quantization_config"]["quantized_layers"][LAYER]["group_size"] = 16.0
    write_json(config, doc)
    relock(checkpoint, "config.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "quantization: config.json: quantized_layers['mtp.layers.0.mlp.experts'] is" in err


def test_names_a_missing_quantization_entry(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    write_json(checkpoint.root / "config.json", {"quantization_config": {"quantized_layers": {}}})
    relock(checkpoint, "config.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "quantization: config.json: quantized_layers has no entry 'mtp.layers.0.mlp.experts'" in err


def test_refuses_an_unlocked_recipe(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    del checkpoint.recipe["outputs"]
    checkpoint.write_recipe()
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: unlocked: config.json: [outputs] holds no sha256 for it; lock the recipe" in err
    assert err.count("mismatch: unlocked:") == 7


def test_refuses_a_partly_locked_recipe(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    del checkpoint.recipe["outputs"]["tokenizer.json"]
    checkpoint.recipe["outputs"]["config.json"] = ""
    checkpoint.write_recipe()
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: unlocked: config.json:" in err
    assert "mismatch: unlocked: tokenizer.json:" in err
    assert err.count("mismatch:") == 2


def test_hashes_through_symbolic_links(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "README.md").write_text("# The card")
    blobs = checkpoint.root.parent / "blobs"
    blobs.mkdir()
    for path in list(checkpoint.root.iterdir()):
        target = blobs / sha256(path.read_bytes())
        path.rename(target)
        path.symlink_to(os.path.relpath(target, checkpoint.root))
    code, _, err = run(checkpoint, capsys)
    assert code == 0, err


def test_names_a_dangling_link(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "tokenizer.json").unlink()
    (checkpoint.root / "tokenizer.json").symlink_to("nowhere")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: unreadable: tokenizer.json: a dangling link or not a regular file" in err


def test_names_a_link_loop_as_unreadable(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "tokenizer.json").unlink()
    (checkpoint.root / "tokenizer.json").symlink_to("tokenizer.json")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: unreadable: tokenizer.json: a dangling link or not a regular file" in err


def test_names_a_directory_link_as_extra(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "alias").symlink_to(".")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: extra: alias: not a file the recipe writes" in err
    assert err.count("mismatch:") == 1


def test_names_a_directory_link_where_a_file_is_expected(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    (checkpoint.root / "tokenizer.json").unlink()
    (checkpoint.root / "tokenizer.json").symlink_to(".")
    code, _, err = run(checkpoint, capsys)
    assert code == 1
    assert "mismatch: unreadable: tokenizer.json: a dangling link or not a regular file" in err


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory whatever its mode")
def test_does_not_walk_a_directory_link_out_of_the_directory(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    outside = checkpoint.root.parent / "elsewhere"
    hidden = outside / "hidden"
    hidden.mkdir(parents=True)
    hidden.chmod(0)
    (checkpoint.root / "elsewhere").symlink_to(outside)
    try:
        code, _, err = run(checkpoint, capsys)
    finally:
        hidden.chmod(0o755)
    assert code == 1
    assert "mismatch: extra: elsewhere: not a file the recipe writes" in err


def test_escapes_a_file_name_in_a_mismatch_line(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "x\nverify: ok, 7 file(s) match the recipe\x1b[2K").write_text("x")
    code, out, err = run(checkpoint, capsys, "--json")
    assert code == 1
    assert "mismatch: extra: x\\nverify: ok, 7 file(s) match the recipe\\x1b[2K: not a file" in err
    assert not any(line.startswith("verify: ok") for line in err.splitlines())
    assert "\x1b" not in err
    assert json.loads(out)["mismatches"][0]["path"] == "x\nverify: ok, 7 file(s) match the recipe\x1b[2K"


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory whatever its mode")
def test_a_directory_it_cannot_list_is_an_environment_error(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    hidden = checkpoint.root / "eval"
    hidden.mkdir()
    (hidden / "notes.txt").write_text("x")
    hidden.chmod(0)
    try:
        code, _, err = run(checkpoint, capsys)
    finally:
        hidden.chmod(0o755)
    assert code == 3
    assert "PermissionError" in err


def test_json_output_parses(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    (checkpoint.root / "tokenizer.json").unlink()
    code, out, _ = run(checkpoint, capsys, "--json")
    assert code == 1
    doc = json.loads(out)
    assert doc["recipe"] == "example-quantized"
    assert doc["ok"] is False
    assert doc["files_matched"] == 6
    assert doc["mismatches"] == [{"kind": "missing", "path": "tokenizer.json", "detail": "not in the directory"}]


def test_json_output_of_a_pass(checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(checkpoint, capsys, "--json")
    assert code == 0
    assert json.loads(out) == {
        "recipe": "example-quantized",
        "ok": True,
        "files_matched": 7,
        "companions": [],
        "mismatches": [],
    }


def test_a_directory_that_does_not_exist_is_a_usage_error(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["verify", str(checkpoint.recipe_path), str(checkpoint.root / "absent")])
    assert code == 2
    assert "not a directory" in capsys.readouterr().err
