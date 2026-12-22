"""Runs bfcl-eval's own command line with one model registered in its table (ADR-0011); bfcl_suite.py starts it.

    python run_bfcl.py MODEL SERVED SEED MAX_TOKENS ARGS...

It runs in bfcl-eval's isolated environment and can import nothing else. MODEL is the public id, the key in the
model table and the name of the result folder; SERVED the name the endpoint knows. ARGS are bfcl-eval's, except
`first N`, which writes the ids of the first N items of each category named after it into the file that
`generate --run-ids` reads.
"""

import json
import sys

from bfcl_eval.__main__ import cli
from bfcl_eval.constants.eval_config import TEST_IDS_TO_GENERATE_PATH
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from bfcl_eval.utils import load_dataset_entry, sort_key

MODEL, SERVED, SEED, MAX_TOKENS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])


class Handler(OpenAICompletionsHandler):
    def generate_with_backoff(self, **kwargs):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return super().generate_with_backoff(seed=SEED, max_tokens=MAX_TOKENS, **kwargs)


MODEL_CONFIG_MAPPING[MODEL] = ModelConfig(
    model_name=SERVED,
    display_name=MODEL,
    url="",
    org="",
    license="",
    model_handler=Handler,
    is_fc_model=True,
    # the handler replaces the dots of function names, which the API does not allow; the checker must know
    underscore_to_dot=True,
)


def first(limit: int, categories: list[str]) -> None:
    ids = {name: [e["id"] for e in sorted(load_dataset_entry(name), key=sort_key)[:limit]] for name in categories}
    TEST_IDS_TO_GENERATE_PATH.write_text(json.dumps(ids))


if __name__ == "__main__":
    del sys.argv[1:5]
    if sys.argv[1] == "first":
        first(int(sys.argv[2]), sys.argv[3:])
    else:
        cli()
