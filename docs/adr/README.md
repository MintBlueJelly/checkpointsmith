# Decision records

Each record says what was decided, the options weighed and the consequences, as the design stands.
Until the stable gate ([ADR-0001](0001-build-checkpointsmith.md#decision)), a changed decision is
rewritten in place; from then on, a new record supersedes it and names the record it replaces.

| Record | Decision | Status |
| --- | --- | --- |
| [ADR-0001](0001-build-checkpointsmith.md) | Build checkpointsmith instead of extending an existing tool; one name for repository, package, image and command | Accepted |
| [ADR-0002](0002-dependencies-and-layout.md) | numpy, huggingface_hub and tomlkit; own safetensors reader and writer; no torch | Accepted |
| [ADR-0003](0003-reading-downloads.md) | Parse only safetensors, JSON and TOML; never a pickle; check every named path | Accepted |
| [ADR-0004](0004-host-independent-arithmetic.md) | Element-wise arithmetic, sums in index order, for every written value | Accepted |
| [ADR-0005](0005-recipes-and-cli.md) | TOML recipes named like the Hub repository; `pin` and `lock` write the hashes; one command per job, exit codes 0 to 3 | Accepted |
| [ADR-0006](0006-output-files-and-layout.md) | A recipe declares the files it carries; cache on the output volume; hardlink unchanged files, else copy; changed shards keep their header; atomic rename | Accepted |
| [ADR-0007](0007-mtp-source.md) | The MTP tensors from NVIDIA's checkpoint, checked against Qwen's hashes | Accepted |
| [ADR-0008](0008-lm-head-merge.md) | lm_head merge in float32, rank summed in order | Accepted |
| [ADR-0009](0009-nvfp4-and-mtp-experts.md) | Own NumPy NVFP4 quantizer; MTP experts per expert in NVFP4 with a shared gate and up scale | Accepted |
| [ADR-0010](0010-golden-fixtures.md) | Golden-test slices committed as fixtures | Accepted |
| [ADR-0011](0011-standard-evaluation.md) | lm-evaluation-harness, BFCL, the Language Confusion Benchmark and `vllm bench serve`, run from repository scripts | Accepted |
| [ADR-0012](0012-model-card.md) | Card rendered in Python from the tools' files through allow-lists; serving example beside the recipe | Accepted |
| [ADR-0013](0013-image-and-release.md) | Image in the forge's registry; only the output volume writable; Releasaurus, the first public tag by hand; no public image | Accepted |
| [ADR-0014](0014-contributions-and-mirror.md) | Changes land through repository branches; CI jobs feed the GitHub mirror after the private screen | Accepted |
| [ADR-0015](0015-publication.md) | The published variant from a verified rebuild, measured as uploaded; one root commit; private until checked | Accepted |
