---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
language:
- ar
- de
- en
- hi
- ja
- ko
- ru
- zh
- multilingual
tags:
- qwen4
- moe
- nvfp4
- modelopt
- vllm
- blackwell
- mtp
- speculative-decoding
- tool-calling
- long-context
---
**The strongest published parts of Qwen4-35B-A3B in one checkpoint: a context of 693,248 tokens on a single 32 GB GPU, speculative decoding included, and far fewer stray foreign characters in its German answers.**

There are many NVFP4 builds of Qwen4-35B-A3B, and they make you choose. The one with the most accurate experts we measured keeps its attention in BF16, which costs GPU memory. The compact one this checkpoint starts from has less accurate experts and an MTP layer from before Qwen's update. And like Qwen4 itself, both can drop Chinese characters or English words into answers in other languages. Here you don't have to choose: this checkpoint joins the best part of each, fixes the output layer and brings the MTP layer down to 4 bits.

- **More room for context.** With the MTP layer loaded, the weights take 22.5 GiB of GPU memory, against 23.6 and 24.8 GiB for the two checkpoints it is built from. What you save goes to the KV cache.
- **The most accurate experts.** The 4-bit experts are NVIDIA's. Of four NVFP4 builds we compared, they stay closest to Qwen's original weights: a mean relative error of 8.1 %, against 8.8 to 9.4 % for the others, over 24 sampled tensors.
- **Speculative decoding for little memory.** Qwen's updated MTP weights, with their experts in 4 bits: 0.45 GB instead of 1.61 GB.
- **Cleaner answers in German, but not in Chinese.** The Multilingual Fix LoRA is already merged, so there is nothing to load or configure. In our German test, on the base checkpoint, it cut the answers with foreign characters from 34 to 4 of 96. It reduces the problem; it does not remove it. Chinese got worse: in the Language Confusion Benchmark, English words slip into 10 to 15 % of this checkpoint's Chinese answers, against 2 to 10 % for the two checkpoints it is built from. If you mainly need Chinese, use one of those.
- **Nothing to take on trust.** Every source and every output file is pinned by its sha256, and anyone can rebuild the checkpoint byte for byte from public parts.

**The model.** Qwen4-35B-A3B is a mixture-of-experts model with 35B parameters, of which 3B are active per token, plus 20B in an n-gram table and 2B in the MTP layer. It combines linear and sparse attention, takes text, images and video, and has a native context of 1,048,576 tokens. This checkpoint keeps all of that. It is made for serving with vLLM on an NVIDIA Blackwell GPU: chat, agents that call tools, and long documents, in English and other languages. For fine-tuning, start from [Qwen's BF16 weights](https://huggingface.co/Qwen/Qwen4-35B-A3B).
