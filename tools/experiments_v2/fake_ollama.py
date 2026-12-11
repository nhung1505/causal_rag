#!/usr/bin/env python3
"""Máy chủ Ollama giả để chạy thử Bước 10 mà không cần mô hình ngôn ngữ.

Trả lời /api/tags và /api/chat theo đúng định dạng Ollama. Câu trả lời là JSON hợp lệ theo schema
của Bước 10: lấy AUTHORITATIVE_DECISION trong prompt nếu có, ngược lại trả UNCERTAIN, và trích dẫn
điều luật đầu tiên trong AVAILABLE_CITATIONS. Không dùng số liệu của nó.

Dùng: python tools/experiments_v2/fake_ollama.py --port 18080 [--model qwen3:8b]
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(model: str):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/tags"):
                self._send({"models": [{"name": model, "model": model}]})
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            if not self.path.startswith("/api/chat"):
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            user = next((m.get("content", "") for m in request.get("messages", []) if m.get("role") == "user"), "")
            decision = re.search(r"AUTHORITATIVE_DECISION:\s*(\S+)", user)
            decision = decision.group(1) if decision and decision.group(1) != "NONE" else "UNCERTAIN"
            citations = re.search(r"AVAILABLE_CITATIONS:\s*([^\n]+)", user)
            first = re.search(r"Điều\s+\d+", citations.group(1)) if citations else None
            content = {
                "verification_decision": decision,
                "decision_score": 0.5,
                "final_answer": "Câu trả lời giả để chạy thử.",
                "citations": [first.group(0)] if first else [],
            }
            self._send({
                "model": request.get("model", model),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)},
                "done": True,
                "done_reason": "stop",
                "eval_count": 1,
            })

        def log_message(self, *_args) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--model", default="qwen3:8b")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.model))
    print(f"Fake Ollama tại http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
