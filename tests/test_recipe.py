"""R-5: the recipe schema of ADR-0005, and R-10's path and pickle refusals for what a recipe names."""

from pathlib import Path
from typing import Any

import pytest
from support import BASE_REVISION, Checkpoint, dump, minimal_recipe, sha256

from checkpointsmith.cli import main
from checkpointsmith.errors import MalformedInput
from checkpointsmith.recipe import parse


def refusal(recipe: dict[str, Any] | str, pinned: bool = True) -> str:
    with pytest.raises(MalformedInput) as error:
        parse(recipe if isinstance(recipe, str) else dump(recipe), pinned=pinned)
    return str(error.value)


def merge_step(**overrides: Any) -> dict[str, Any]:
    step = {
        "op": "merge_lora",
        "into": "base",
        "adapter": "lora",
        "config": "peft/adapter_config.json",
        "weights": "peft/adapter_model.safetensors",
        "tensor": "lm_head.weight",
        "dtype": "BF16",
        "shape": [248320, 2048],
        "rank": 37,
        "alpha": 37,
    }
    return step | overrides


def with_lora(**overrides: Any) -> dict[str, Any]:
    recipe = minimal_recipe()
    recipe["sources"]["lora"] = {
        "repo": "example/lora",
        "revision": BASE_REVISION,
        "files": {"peft/adapter_config.json": sha256(b"a"), "peft/adapter_model.safetensors": sha256(b"b")},
    }
    recipe["steps"] = [merge_step(**overrides)]
    return recipe


def test_loads_the_synthetic_recipe(checkpoint: Checkpoint) -> None:
    recipe = parse(dump(checkpoint.recipe))
    assert recipe.name == "example-quantized"
    assert [step.op for step in recipe.steps] == ["graft", "quantize_nvfp4"]
    assert recipe.steps[1].where == "steps[2]"
    assert "model-mtp-nvfp4.safetensors" in recipe.output_files()
    assert "model.safetensors" not in recipe.output_files()  # the donor source is not carried
    assert recipe.unlocked() == []
    assert recipe.quantized_layers() == {"mtp.layers.0.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16}}


def test_loads_a_merge_step_with_files_in_a_folder() -> None:
    recipe = parse(dump(with_lora()))
    assert recipe.steps[0].params["shape"] == (248320, 2048)
    assert recipe.output_files() == ["config.json"]


def test_refuses_an_unknown_top_level_key() -> None:
    assert refusal(minimal_recipe() | {"extra": 1}) == "extra: unknown key"


def test_refuses_an_unknown_key_in_a_source() -> None:
    recipe = minimal_recipe()
    recipe["sources"]["base"]["revison"] = BASE_REVISION
    assert refusal(recipe) == "sources.base.revison: unknown key"


def test_refuses_an_unknown_key_in_a_step(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][0]["counts"] = 1
    assert refusal(recipe) == "steps[1].counts: unknown key"


def test_refuses_a_short_revision() -> None:
    recipe = minimal_recipe()
    recipe["sources"]["base"]["revision"] = BASE_REVISION[:12]
    assert refusal(recipe).startswith("sources.base.revision: must be a full commit revision")


def test_refuses_an_uppercase_or_branch_revision() -> None:
    for revision in (BASE_REVISION.upper(), "main"):
        recipe = minimal_recipe()
        recipe["sources"]["base"]["revision"] = revision
        assert refusal(recipe).startswith("sources.base.revision:")


def test_refuses_a_missing_hash() -> None:
    recipe = minimal_recipe()
    recipe["sources"]["base"]["files"]["config.json"] = ""
    assert refusal(recipe) == 'sources.base.files."config.json": no sha256; run checkpointsmith pin'


def test_pin_mode_accepts_a_missing_hash() -> None:
    recipe = minimal_recipe()
    recipe["sources"]["base"]["files"]["config.json"] = ""
    assert parse(dump(recipe), pinned=False).sources["base"].files == {"config.json": None}


def test_refuses_a_malformed_hash() -> None:
    recipe = minimal_recipe()
    recipe["sources"]["base"]["files"]["config.json"] = "abc"
    assert refusal(recipe, pinned=False).startswith('sources.base.files."config.json": must be a sha256')


def test_refuses_an_unknown_operation() -> None:
    recipe = minimal_recipe() | {"steps": [{"op": "slerp"}]}
    assert refusal(recipe).startswith("steps[1].op: unknown operation 'slerp'; known: graft, merge_lora")


@pytest.mark.parametrize(("key", "value"), [("op", ["graft"]), ("donor", ["donor"]), ("into", {"a": 1})])
def test_refuses_a_value_of_the_wrong_type(checkpoint: Checkpoint, key: str, value: object) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][0][key] = value
    assert refusal(recipe).startswith(f"steps[1].{key}:")


def test_refuses_a_step_without_an_operation() -> None:
    assert refusal(minimal_recipe() | {"steps": [{"into": "base"}]}) == "steps[1].op: missing"


def test_refuses_a_step_missing_a_parameter(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    del recipe["steps"][0]["count"]
    assert refusal(recipe) == "steps[1].count: missing"


@pytest.mark.parametrize("count", [0, -1, True, 1.0, "1"])
def test_refuses_a_count_that_is_not_a_positive_integer(checkpoint: Checkpoint, count: object) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][0]["count"] = count
    assert refusal(recipe) == "steps[1].count: must be a positive integer"


def test_refuses_a_step_naming_an_unknown_source(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][0]["donor"] = "elsewhere"
    assert refusal(recipe) == "steps[1].donor: 'elsewhere' is not a source of this recipe"


def test_refuses_a_step_writing_into_a_source_that_is_not_carried(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][0]["into"] = "donor"
    assert "steps[1].into: source 'donor' is not carried" in refusal(recipe)


def test_refuses_a_pickle_adapter() -> None:
    assert "steps[1].weights: 'peft/adapter_model.bin' is not a .safetensors file" in refusal(
        with_lora(weights="peft/adapter_model.bin")
    )


def test_refuses_an_adapter_file_the_source_does_not_declare() -> None:
    assert "steps[1].config: 'adapter_config.json' is not a file of source 'lora'" in refusal(
        with_lora(config="adapter_config.json")
    )


@pytest.mark.parametrize("path", ["../config.json", "/etc/passwd", "a//b.json", "a\\b.json", "./config.json"])
def test_refuses_a_source_file_outside_the_path_rule(path: str) -> None:
    recipe = minimal_recipe()
    recipe["sources"]["base"]["files"] = {path: sha256(b"")}
    assert refusal(recipe).startswith(f'sources.base.files."{path}": path')


def test_refuses_a_step_shard_outside_the_path_rule(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][1]["shard"] = "../model-mtp-nvfp4.safetensors"
    assert refusal(recipe).startswith("steps[2].shard: path")


def test_refuses_an_output_outside_the_path_rule(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["outputs"]["../x"] = sha256(b"")
    assert refusal(recipe).startswith('outputs."../x": path')


def test_refuses_an_output_the_recipe_does_not_write(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["outputs"]["model.safetensors"] = sha256(b"")
    assert refusal(recipe) == 'outputs."model.safetensors": not a file this recipe writes'


def test_refuses_a_shard_a_step_writes_that_a_source_also_carries(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][1]["shard"] = "model-00001-of-00002.safetensors"
    assert "also written by sources.base" in refusal(recipe)


def test_refuses_an_output_file_that_lies_under_another(checkpoint: Checkpoint) -> None:
    recipe = minimal_recipe()
    recipe["sources"]["extra"] = {
        "repo": "example/extra",
        "revision": BASE_REVISION,
        "carry": True,
        "files": {"config.json/inner.json": sha256(b"{}")},
    }
    assert refusal(recipe) == (
        """sources.extra.files."config.json/inner.json": lies under 'config.json', an output file of sources.base"""
    )
    recipe = checkpoint.edited()
    recipe["steps"][1]["shard"] = "config.json/model-mtp-nvfp4.safetensors"
    assert refusal(recipe) == "steps[2].shard: lies under 'config.json', an output file of sources.base"


@pytest.mark.parametrize("shape", [[248320, 0], [0, 2048]])
def test_refuses_a_merge_shape_with_a_zero_dimension(shape: list[int]) -> None:
    assert refusal(with_lora(shape=shape)) == "steps[1].shape: an lm_head has no dimension of 0"


def test_refuses_two_steps_quantizing_one_layer(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    second = dict(recipe["steps"][1], shard="model-mtp-again.safetensors")
    recipe["steps"].append(second)
    assert "steps[3].layer: 'mtp.layers.0.mlp.experts' is also quantized by steps[2]" in refusal(recipe)


@pytest.mark.parametrize("path", ["model-00003-of-00003.safetensors", "../model-00002-of-00002.safetensors"])
def test_refuses_a_fused_shard_that_is_not_a_file_of_the_source(path: str, checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][1]["fused_shard"] = path
    assert refusal(recipe).startswith("steps[2].fused_shard: ")


def test_refuses_a_bound_without_its_margin(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    del recipe["steps"][1]["min_margin"]
    assert refusal(recipe) == "steps[2]: max_mean_error and min_margin go together"


def test_refuses_another_format() -> None:
    assert refusal(minimal_recipe() | {"format": 2}).startswith("format: must be 1")
    assert refusal(minimal_recipe() | {"format": True}).startswith("format: must be 1")


def test_refuses_invalid_toml() -> None:
    assert refusal("format = 1\nformat = 1\n").startswith("recipe: not valid TOML")


def test_refuses_arrays_nested_too_deeply() -> None:
    text = f'format = 1\nname = "x"\nsteps = {"[" * 5000}{"]" * 5000}\n'
    assert refusal(text) == "recipe: arrays or tables nested too deeply"


@pytest.mark.parametrize("alpha", [10**400, 0, -1.5], ids=["beyond a float", "zero", "negative"])
def test_refuses_an_alpha_that_is_not_a_positive_finite_number(alpha: int | float) -> None:
    assert refusal(with_lora(alpha=alpha)) == "steps[1].alpha: must be a positive number"


def test_accepts_a_fractional_alpha() -> None:
    assert parse(dump(with_lora(alpha=74.5))).steps[0].params["alpha"] == 74.5


def test_refuses_a_malformed_repository_name() -> None:
    recipe = minimal_recipe()
    recipe["sources"]["base"]["repo"] = "../base"
    assert refusal(recipe).startswith("sources.base.repo:")


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda r: r["sources"]["base"].update(revison=BASE_REVISION), "sources.base.revison: unknown key"),
        (lambda r: r["sources"]["base"].update(revision="0123abc"), "sources.base.revision:"),
        (lambda r: r["sources"]["base"]["files"].update({"config.json": ""}), 'sources.base.files."config.json"'),
        (lambda r: r["steps"][0].update(op="slerp"), "steps[1].op: unknown operation"),
    ],
    ids=["unknown key", "short revision", "missing hash", "unknown operation"],
)
def test_the_cli_exits_1_naming_the_field(
    checkpoint: Checkpoint, capsys: pytest.CaptureFixture[str], change: Any, field: str
) -> None:
    recipe = checkpoint.edited()
    change(recipe)
    path: Path = checkpoint.write_recipe(recipe)
    assert main(["verify", str(path), str(checkpoint.root)]) == 1
    assert field in capsys.readouterr().err


def test_refuses_a_bound_on_max_scaling(checkpoint: Checkpoint) -> None:
    recipe = checkpoint.edited()
    recipe["steps"][1]["scales"] = "max"
    assert refusal(recipe) == ("steps[2].max_mean_error: bounds the searched scales' error; needs scales = searched")
