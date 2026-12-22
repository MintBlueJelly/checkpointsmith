"""A stand-in for vLLM's `vllm` command: `--version`, and `bench serve` with the requests, the looks at the counters
and the result file of the real client, as far as mtp_bench.py uses them.

STUB_VLLM_LOSE makes it send the prompt of that number twice; STUB_VLLM_VERSION replaces the version.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "0.1.dev1+gabcdef0"


def counters(base: str) -> dict[str, float]:
    with urllib.request.urlopen(f"{base}/metrics") as response:
        lines = response.read().decode().splitlines()
    return {line.split()[0]: float(line.split()[1]) for line in lines if line and line[0] != "#"}


def main() -> None:
    if "--version" in sys.argv:
        print("INFO made-up line of an import\n" + os.environ.get("STUB_VLLM_VERSION", VERSION))
        return
    assert sys.argv[1:3] == ["bench", "serve"]
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("backend", "base-url", "endpoint", "model", "tokenizer", "dataset-name", "dataset-path"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("num-prompts", "max-concurrency", "custom-output-len"):
        parser.add_argument(f"--{name}", required=True, type=int)
    for name in ("extra-body", "request-id-prefix", "result-dir", "result-filename"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    for name in ("disable-shuffle", "no-oversample", "save-result", "save-detailed", "disable-tqdm"):
        parser.add_argument(f"--{name}", action="store_true", required=True)
    args = parser.parse_args(sys.argv[3:])
    assert (args.backend, args.dataset_name) == ("openai-chat", "custom")
    assert (Path(args.tokenizer) / "tokenizer_config.json").is_file()
    prompts = [json.loads(line)["prompt"] for line in Path(args.dataset_path).read_text().splitlines()]
    assert len(prompts) == args.num_prompts

    def send(index: int) -> tuple[str, int, float]:
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompts[index]}],
            "max_completion_tokens": args.custom_output_len,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": args.temperature,
            **json.loads(args.extra_body),
        }
        headers = {"Content-Type": "application/json", "x-request-id": f"{args.request_id_prefix}{index}"}
        start = last = time.perf_counter()
        text, tokens = "", 0
        request = urllib.request.Request(args.base_url + args.endpoint, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request) as response:
            for line in response:
                if line.startswith(b"data: ") and line != b"data: [DONE]\n":
                    event = json.loads(line[6:])
                    if event["choices"]:
                        text += event["choices"][0]["delta"]["content"]
                        last = time.perf_counter()
                    else:
                        tokens = event["usage"]["completion_tokens"]
        return text, tokens, last - start

    before = counters(args.base_url)
    start = time.perf_counter()
    with ThreadPoolExecutor(args.max_concurrency) as pool:
        answers = list(pool.map(send, range(len(prompts))))
    if "STUB_VLLM_LOSE" in os.environ:
        send(int(os.environ["STUB_VLLM_LOSE"]))
    duration = time.perf_counter() - start
    after = counters(args.base_url)

    def delta(name: str) -> int:
        return int(sum(after[key] - before[key] for key in after if key.startswith(f"vllm:spec_decode_{name}_total")))

    result = {
        "model_id": args.model,
        "tokenizer_id": args.tokenizer,
        "duration": duration,
        "completed": len(answers),
        "failed": 0,
        "output_throughput": sum(tokens for _, tokens, _ in answers) / duration,
        "output_lens": [tokens for _, tokens, _ in answers],
        "latencies": [seconds for _, _, seconds in answers],
        "generated_texts": [text for text, _, _ in answers],
        "errors": [""] * len(answers),
    }
    if after:
        drafts = delta("num_drafts")
        positions = [key for key in after if "per_pos" in key]
        result |= {
            "spec_decode_num_drafts": drafts,
            "spec_decode_draft_tokens": delta("num_draft_tokens"),
            "spec_decode_accepted_tokens": delta("num_accepted_tokens"),
            "spec_decode_per_position_acceptance_rates": [(after[k] - before[k]) / drafts for k in positions],
        }
    (Path(args.result_dir) / args.result_filename).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
