"""A stand-in for a vLLM server: the endpoints the evaluation suites use, with made-up answers.

Every answer follows from a hash of its request, so a run is repeatable. The texts are written for this file. With a
`level`, each chat answer carries speculative-decoding counts, and /metrics counts the same.
"""

import json
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SERVED = "stub-model"
VERSION = "0.1.dev1+gabcdef0"
TEXTS = [
    "Die Antwort lautet 42, weil sechs mal sieben genau zweiundvierzig ergibt.",
    "The answer is (B), because the second option matches the question best.",
    "Сегодня утром мы пошли на рынок и купили свежие овощи для супа.",
    "Сегодня утром мы пошли на рынок и купили fresh vegetables для супа.",
    "오늘 아침에 우리는 시장에 가서 신선한 채소를 많이 샀습니다.",
    "今日の朝、私たちは市場へ行って新鮮な野菜をたくさん買いました。",
    "ذهبنا هذا الصباح إلى السوق واشترينا خضروات طازجة لتحضير الحساء.",
    "आज सुबह हम बाज़ार गए और सूप के लिए ताज़ी सब्ज़ियाँ खरीदीं।",
    "今天早上我们去市场买了很多新鲜的蔬菜来做汤。",
    "Ja.",
]


def seed(value: Any) -> int:
    return zlib.crc32(json.dumps(value, sort_keys=True).encode())


class StubEndpoint:
    """Serves until the `with` block ends. `requests` holds each POST's path, headers and body."""

    def __init__(self, level: int = 0, fail: Any = None) -> None:
        self.level = level
        self.fail = fail  # called with a request's body; true answers it with status 500
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.active = self.most_active = 0
        self.lag = 0  # how many looks at /metrics still show the counters from before the last answer
        self.counters = {"drafts": 0, "draft_tokens": 0, "accepted_tokens": 0}
        self.per_position = [0] * level
        self.lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args: object) -> None:
                pass

            def reply(self, body: bytes, status: int = 200, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self.reply(json.dumps({"data": [{"id": SERVED}]}).encode())
                elif self.path == "/version":
                    self.reply(json.dumps({"version": VERSION}).encode())
                elif self.path == "/metrics":
                    self.reply(stub.metrics().encode(), kind="text/plain")
                else:
                    self.reply(b"{}", 404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with stub.lock:
                    stub.requests.append((self.path, dict(self.headers.items()), body))
                    stub.active += 1
                    stub.most_active = max(stub.most_active, stub.active)
                try:
                    if stub.fail and stub.fail(body):
                        self.reply(b'{"error": "made up"}', 500)
                    elif self.path == "/v1/completions":
                        self.reply(json.dumps(stub.score(body)).encode())
                    elif body.get("stream"):
                        self.stream(body)
                    else:
                        self.reply(json.dumps(stub.chat(body)).encode())
                finally:
                    with stub.lock:
                        stub.active -= 1

            def stream(self, body: dict[str, Any]) -> None:
                answer = stub.chat(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                words = answer["choices"][0]["message"]["content"].split(" ")
                events = [{"choices": [{"index": 0, "delta": {"content": f"{word} "}}]} for word in words]
                events.append({"choices": [], "usage": answer["usage"], "metrics": answer["metrics"]})
                for event in [*map(json.dumps, events), "[DONE]"]:
                    data = f"data: {event}\n\n".encode()
                    self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data))
                    time.sleep(0.002)
                self.wfile.write(b"0\r\n\r\n")

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

        self.server = Server(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> "StubEndpoint":
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    def score(self, body: dict[str, Any]) -> dict[str, Any]:
        """An echoed prompt with a made-up log-probability per token."""
        choices = []
        for index, tokens in enumerate(body["prompt"]):
            logprobs = [None, *(-(seed([token, len(tokens)]) % 1000) / 100 for token in [*tokens[1:], 0])]
            top = [None, *({"x": p} for p in logprobs[1:])]
            choices.append({"index": index, "logprobs": {"token_logprobs": logprobs, "top_logprobs": top}})
        return {"choices": choices}

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        chosen = seed(body["messages"])
        text = TEXTS[chosen % len(TEXTS)]
        message: dict[str, Any] = {"role": "assistant", "content": text, "tool_calls": []}
        if body.get("tools") and chosen % 3:
            function = body["tools"][0]["function"]
            arguments = {name: "x" for name in function["parameters"].get("properties", {})}
            call = {"name": function["name"], "arguments": json.dumps(arguments)}
            message |= {"content": None, "tool_calls": [{"id": f"call-{chosen}", "type": "function", "function": call}]}
        length = len(text.split(" "))
        return {
            "id": f"chatcmpl-{chosen}",
            "object": "chat.completion",
            "created": 0,
            "model": SERVED,
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": length, "total_tokens": 10 + length},
            "metrics": {"speculative_decoding": self.speculate(chosen, length)} if self.level else None,
        }

    def speculate(self, chosen: int, length: int) -> dict[str, Any]:
        accepted = [(chosen >> step) % (self.level + 1) for step in range(length)]
        with self.lock:
            self.counters["drafts"] += len(accepted)
            self.counters["draft_tokens"] += self.level * len(accepted)
            self.counters["accepted_tokens"] += sum(accepted)
            for position in range(self.level):
                self.per_position[position] += sum(a > position for a in accepted)
        return {
            "num_spec_steps": len(accepted),
            "num_draft_tokens": self.level * len(accepted),
            "num_accepted_draft_tokens": sum(accepted),
            "num_spec_tokens": self.level,
        }

    def metrics(self) -> str:
        with self.lock:
            late = self.lag > 0
            self.lag -= late
            lines = [f'vllm:spec_decode_num_{k}_total{{engine="0"}} {v - late}.0' for k, v in self.counters.items()]
            lines += [
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{p}"}} {v}.0'
                for p, v in enumerate(self.per_position)
            ]
        return "# HELP made up\n" + "\n".join(lines if self.level else []) + "\n"


if __name__ == "__main__":
    import sys

    with StubEndpoint(int(sys.argv[1]) if len(sys.argv) > 1 else 0) as endpoint:
        print(endpoint.base, flush=True)
        threading.Event().wait()
