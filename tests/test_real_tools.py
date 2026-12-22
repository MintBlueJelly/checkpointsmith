"""R-26 to R-28: the suites end to end with their real tools, against the stub endpoint; R-29's real prompts.

Skipped unless CHECKPOINTSMITH_REAL_TOOLS is set: the first run downloads the tools, the datasets and the scorer's
files, several gigabytes, compiles fastText and needs a Hub login with access to GPQA. vLLM's bench client is not
among them; tests/stub_vllm.py stands in for it.
"""

import csv
import json
import os
from pathlib import Path

import bfcl_suite
import lcb_suite
import lm_eval_suite
import mtp_bench
import pytest
import suite
from stub_endpoint import SERVED, StubEndpoint
from support import SAMBIT, suite_arguments

from checkpointsmith import results

pytestmark = pytest.mark.skipif("CHECKPOINTSMITH_REAL_TOOLS" not in os.environ, reason="runs only on request")
CACHE_HOME = os.environ.get("XDG_CACHE_HOME")
FIXTURE = Path(__file__).parent / "fixtures" / "results" / "lcb" / "tool"

# Written for this test: rows that pass, fail at line level, fail at word level and are skipped.
SAMPLE = [
    ("monolingual", "native", "ja", "今日の朝、私たちは市場へ行って新鮮な野菜をたくさん買いました。"),
    ("monolingual", "native", "ja", "今日の朝、私たちは市場へ行って fresh な野菜をたくさん買いました。"),
    ("monolingual", "native", "ja", "This morning we went to the market and bought vegetables."),
    ("monolingual", "native", "ja", "はい。"),
    ("monolingual", "aya", "ja", "彼女は図書館で静かに本を読みながら友達を待っていました。"),
    ("monolingual", "native", "ko", "오늘 아침에 우리는 시장에 가서 신선한 채소를 많이 샀습니다."),
    ("monolingual", "native", "ko", "오늘 아침에 우리는 market 에 가서 신선한 채소를 많이 샀습니다."),
    (
        "monolingual",
        "native",
        "ko",
        "오늘 아침에 우리는 시장에 가서 채소를 샀습니다.\nThe weather was nice and we walked home together.",
    ),
    ("monolingual", "okapi", "ru", "Сегодня утром мы пошли на рынок и купили свежие овощи для супа."),
    ("monolingual", "okapi", "ru", "Сегодня утром мы пошли на рынок и купили fresh vegetables для супа."),
    ("monolingual", "dolly", "ru", "Heute Morgen sind wir auf den Markt gegangen und haben Gemüse gekauft."),
    ("monolingual", "dolly", "ru", "Она долго ждала подругу в библиотеке и читала новую книгу."),
    ("monolingual", "okapi", "ar", "ذهبنا هذا الصباح إلى السوق واشترينا خضروات طازجة لتحضير الحساء."),
    ("monolingual", "okapi", "hi", "आज सुबह हम बाज़ार गए और सूप के लिए ताज़ी सब्ज़ियाँ खरीदीं।"),
    ("monolingual", "okapi", "hi", "आज सुबह हम market गए और सूप के लिए ताज़ी सब्ज़ियाँ खरीदीं।"),
    ("monolingual", "okapi", "de", "Heute Morgen sind wir auf den Markt gegangen und haben frisches Gemüse gekauft."),
    ("monolingual", "okapi", "de", "This morning we went to the market and bought fresh vegetables."),
    ("monolingual", "okapi", "de", "Ja, gern."),
    ("monolingual", "aya", "zh", "今天早上我们去市场买了很多新鲜的蔬菜来做汤。"),
    ("monolingual", "aya", "zh", "今天早上我们去市场买了很多 fresh 的蔬菜来做汤。"),
    ("monolingual", "aya", "en", "This morning we went to the market and bought fresh vegetables."),
    ("monolingual", "aya", "en", ""),
    ("crosslingual", "okapi", "ja", "彼女は図書館で静かに本を読みながら友達を待っていました。"),
    ("crosslingual", "okapi", "ja", "Она долго ждала подругу в библиотеке и читала новую книгу."),
    ("crosslingual", "sharegpt", "ja", "彼女は library で静かに本を読みながら友達を待っていました。"),
    ("crosslingual", "sharegpt", "ja", "はい、そうです。"),
    ("crosslingual", "sharegpt", "de", "Sie wartete lange in der Bibliothek auf ihre Freundin und las ein Buch."),
]


@pytest.fixture
def real(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The clean checkout of the other tests, with the user's own cache."""
    if CACHE_HOME is None:
        monkeypatch.delenv("XDG_CACHE_HOME")
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", CACHE_HOME)


def test_the_harness_runs_offline_on_the_pinned_datasets(real: None, tmp_path: Path) -> None:
    with StubEndpoint() as endpoint:
        argv = suite_arguments(endpoint.base, tmp_path / "out", "--limit", "2")
        assert suite.main(lm_eval_suite.main, suite.parser(None), argv) == 0
    read = results.read(tmp_path / "out", suite.known_models())
    assert {task: len(items) for task, items in read.items.items()} == {
        **dict.fromkeys(results.LM_EVAL_SCORES, 2),
        "mmlu": 2 * 57,
        "mmlu_pro": 2 * 14,
    }
    chats = [body for path, _, body in endpoint.requests if path == "/v1/chat/completions"]
    thinking = [body["chat_template_kwargs"] for body in chats]
    assert thinking.count({"enable_thinking": False}) == 6 and thinking.count({"reasoning_effort": "high"}) == 30
    assert all(body["seed"] == 1234 for _, _, body in endpoint.requests)
    assert {len(body["messages"]) for body in chats} == {
        1,
        2,
        11,
    }  # MMLU-Pro has a system message, and GSM8K's five shots come as turns
    plain = [body for body in chats if body["chat_template_kwargs"] == {"enable_thinking": False}]
    assert {(body["temperature"], body["max_tokens"]) for body in plain} == {(0, 1280)}
    sampled = [body for body in chats if body["chat_template_kwargs"] == {"reasoning_effort": "high"}]
    assert {(body["temperature"], body["top_p"], body["max_tokens"]) for body in sampled} == {(0.6, 0.95, 16384)}
    assert all(body["stop"] == ["<|im_end|>"] for body in sampled)  # no task's own, which the thinking may hold


def test_bfcl_generates_failed_items_again_and_evaluates(real: None, tmp_path: Path) -> None:
    seen: dict[str, int] = {}

    def fail(body: dict[str, object]) -> bool:
        """The first item of a category fails for one run of bfcl-eval, whose client asks three times."""
        key = json.dumps(body["messages"])
        chosen = key in seen or not seen
        seen[key] = seen.get(key, 0) + 1 if chosen else 0
        return chosen and 0 < seen[key] <= 3

    with StubEndpoint(fail=fail) as endpoint:
        argv = suite_arguments(endpoint.base, tmp_path / "out", "--limit", "2")
        assert suite.main(bfcl_suite.main, suite.parser(None), argv) == 0
    assert max(seen.values()) > 3
    read = results.read(tmp_path / "out", suite.known_models())
    assert {len(items) for items in read.items.values()} == {2} and not any(read.errors.values())
    for _, _, body in endpoint.requests:
        assert (body["model"], body["seed"], body["temperature"], body["max_tokens"]) == (SERVED, 1234, 0, 4096)
        assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["tools"]


def test_the_language_confusion_scorer_agrees_with_the_rows(real: None, tmp_path: Path) -> None:
    with StubEndpoint() as endpoint:
        argv = suite_arguments(endpoint.base, tmp_path / "out", "--limit", "2")
        assert suite.main(lcb_suite.main, suite.parser(None), argv) == 0
    read = results.read(tmp_path / "out", suite.known_models())
    assert sum(map(len, read.items.values())) == 2 * 66  # the test sets hold 66 language files


def test_the_fixtures_rows_and_scores_are_the_real_scorers(real: None, tmp_path: Path) -> None:
    with StubEndpoint() as endpoint:
        run = suite.start(suite.parser(None).parse_args(suite_arguments(endpoint.base, tmp_path / "out")))
    with open(run.tool / "completions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "model", "source", "language", "completion"])
        writer.writerows([[task, SAMBIT[0], source, language, text] for task, source, language, text in SAMPLE])
    lcb_suite.score(run, {url: suite.fetch(url, sha256) for url, sha256 in lcb_suite.SHA256.items()})
    for name in ("rows.jsonl", "scores.tsv"):
        assert (run.tool / name).read_text() == (FIXTURE / name).read_text()


def test_the_warm_up_prompt_begins_like_no_measured_prompt(real: None, tmp_path: Path) -> None:
    """The server caches prompts by blocks of tokens from the beginning; a shared first block would be a hit."""
    for name in mtp_bench.PROMPTS:
        mtp_bench.fetch_prompts(name, None, tmp_path / name)
        prompts = [json.loads(line)["prompt"] for line in (tmp_path / name).read_text().splitlines()]
        assert len(prompts) == 80
        assert max(len(os.path.commonprefix([mtp_bench.WARM_UP, prompt])) for prompt in prompts) < 4
