# checkpointsmith

checkpointsmith is a tool for building variants of published LLM checkpoints from their best parts
(tensors grafted from another checkpoint, weights quantized to NVFP4, an lm_head LoRA merged),
from pinned recipes, reproducibly, verified and with a model card. It is for operators who serve
such a variant and for anyone who wants to check or rebuild one.

Its command-line tool, `checkpointsmith`, pins a recipe's sources from the Hugging Face Hub
(`pin`), builds the checkpoint from them by grafting tensors, merging an lm_head LoRA and quantizing
fused experts to NVFP4 (`build`), writes the output's hashes into the recipe (`lock`), and checks a
checkpoint directory against a locked recipe (`verify`): every file's sha256, the tensor index and
the quantization entries in the configs. Scripts beside it measure a served checkpoint with standard
benchmarks, and `card` renders a Hugging Face model card from the recipe and those results.

[recipes/](recipes/) holds two recipes.
[`Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4`](https://huggingface.co/MintBlueJelly/Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4),
the published variant, takes
`sambit9238/Qwen4-35B-A3B-NVFP4` as its base, the routed experts and the MTP layer of
`nvidia/Qwen4-35B-A3B-NVFP4`, merges the lm_head LoRA of
`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`, and quantizes the MTP layer's experts to 4 bits.
`Qwen4-35B-A3B-NVFP4-LangFix` is the same build with the MTP experts left in BF16, to compare
against.

With [uv](https://docs.astral.sh/uv/) installed, a clone rebuilds and checks it:

```sh
git clone https://github.com/MintBlueJelly/checkpointsmith && cd checkpointsmith
uv sync
uv run checkpointsmith build recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml path/to/variant
uv run checkpointsmith verify recipes/qwen4-35b-a3b-nvfp4-langfix-mtp-nvfp4.toml path/to/variant
```

The repository also builds a container image for a job that makes a variant itself: the CLI as entry
point, user 1000, a read-only root with only the output volume at `/work` writable, and the recipes on
board ([docs/cli.md § Image](docs/cli.md#image)). No image is public; build it from the clone.

| If you want to… | Read |
| --- | --- |
| Take a recipe to a published checkpoint, or use a published one | [docs/workflow.md](docs/workflow.md) |
| Look up a command or the recipe format | [docs/cli.md](docs/cli.md) |
| Run the image | [docs/cli.md § Image](docs/cli.md#image) |
| Measure a served checkpoint with standard benchmarks | The docstrings of [scripts/suite.py](scripts/suite.py) and the four suites beside it |
| Know what checkpointsmith must do and how each part is checked | [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) |
| Know why it is built rather than reused | [ADR-0001](docs/adr/0001-build-checkpointsmith.md) |
| Know how it is designed | [docs/adr/](docs/adr/README.md) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Know how it is built with AI assistance | [docs/how-this-was-built.md](docs/how-this-was-built.md) |

## License and security

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Report a vulnerability as
[SECURITY.md](SECURITY.md) describes.
