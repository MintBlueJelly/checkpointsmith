"""Scores completions with the Language Confusion Benchmark's unchanged scorer (ADR-0011); lcb_suite.py starts it.

    python score_lcb.py COMPLETIONS SCORES ROWS

It runs in the scorer's isolated environment and can import nothing else. The working directory holds
compute_metrics.py, the files it opens there (words, lid.176.bin), and unidic/, the dictionary it would otherwise
download. SCORES gets what the scorer prints. ROWS gets one JSON line per completion with its key and whether the
scorer skips it, fails it at line level or fails it at word level, found with the scorer's own functions.
"""

import collections
import contextlib
import csv
import json
import runpy
import sys
from pathlib import Path

import unidic

COMPLETIONS, SCORES, ROWS = sys.argv[1:4]
unidic.DICDIR = str(Path("unidic").resolve())  # where fugashi's Tagger looks

sys.argv = ["compute_metrics.py", COMPLETIONS]
with open(SCORES, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
    scorer = runpy.run_path("compute_metrics.py", run_name="__main__")


def judge(completion: str, language: str) -> dict[str, bool]:
    """One completion through the steps of the scorer's compute_metrics, which returns only rates."""
    lines = scorer["normalize"](completion).split("\n")
    kept = [(line, tokens) for line in lines if len(tokens := scorer["tokenize"](line, language)) >= 5]
    line_failed = any(scorer["langid"](line) != language for line, _ in kept)
    word_failed = any(token.strip() in scorer["en_words"] for _, tokens in kept for token in tokens)
    return {"skipped": not kept, "line": line_failed, "word": word_failed and not line_failed}


rows: collections.Counter[tuple[str, str, str]] = collections.Counter()
# opened as the scorer opens it: the newline mode decides what counts as a line of a completion
with open(COMPLETIONS, encoding="utf-8") as f, open(ROWS, "w", encoding="utf-8") as out:
    for entry in csv.DictReader(f):
        key = (entry["task"], entry["source"], entry["language"])
        named = {"task": key[0], "source": key[1], "language": key[2], "row": rows[key]}
        rows[key] += 1
        out.write(json.dumps(named | judge(entry["completion"], entry["language"])) + "\n")
