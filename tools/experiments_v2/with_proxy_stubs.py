#!/usr/bin/env python3
"""Chạy một script của pipeline với faiss và sentence_transformers giả.

Chỉ dùng để chạy thử đường nối trên máy không có hai thư viện này (ví dụ chạy thử
tools/server_v2/run_v2.sh trên máy cục bộ). Bộ mã hóa giả là TF-IDF băm của
lexical_proxy_pipeline.py, không phải BGE-M3; không dùng số liệu của nó.

Dùng: python tools/experiments_v2/with_proxy_stubs.py <script.py> [tham số của script...]
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lexical_proxy_pipeline as proxy  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Dùng: with_proxy_stubs.py <script.py> [tham số...]")
    proxy.install_stubs()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
