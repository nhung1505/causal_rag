#!/usr/bin/env python3
"""Kiểm tra máy chủ trước khi chạy pipeline v2 (tools/server_v2/run_v2.sh check).

Kiểm tra: thư viện Python, GPU, dung lượng đĩa, dữ liệu data/v2 khớp data_versions/v2_sha256.txt,
mô hình BGE-M3 đã có trong cache của Hugging Face, Ollama chạy và có mô hình sinh.
Thoát với mã 1 nếu có lỗi chặn việc chạy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data_versions" / "v2_sha256.txt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--require-ollama", action="store_true")
    args = parser.parse_args()
    problems: list[str] = []

    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    for name in ("numpy", "pandas", "networkx", "faiss", "sentence_transformers"):
        try:
            module = importlib.import_module(name)
            print(f"  {name:<22} {getattr(module, '__version__', 'có')}")
        except Exception as error:  # noqa: BLE001
            problems.append(f"Không import được {name}: {error}")
            print(f"  {name:<22} THIẾU ({error})")
    try:
        import torch  # noqa: PLC0415

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có GPU (BGE-M3 chạy trên CPU, chậm hơn nhiều)"
        print(f"  {'torch':<22} {torch.__version__}; {gpu}")
    except Exception as error:  # noqa: BLE001
        print(f"  {'torch':<22} không import được ({error})")

    free_gb = shutil.disk_usage(ROOT).free / 1e9
    print(f"Đĩa trống: {free_gb:.1f} GB")
    if free_gb < 5:
        problems.append(f"Chỉ còn {free_gb:.1f} GB đĩa; cần khoảng 5 GB cho bộ nhớ Bước 2 và kết quả.")

    if not MANIFEST.exists():
        problems.append(f"Thiếu {MANIFEST.relative_to(ROOT)}")
    else:
        bad = []
        lines = [line.split() for line in MANIFEST.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
        for expected, relative in lines:
            path = ROOT / relative
            if not path.exists():
                bad.append(f"{relative} (thiếu)")
            elif sha256(path) != expected:
                bad.append(f"{relative} (khác bản đã ghi)")
        print(f"Dữ liệu v2: {len(lines) - len(bad)}/{len(lines)} file khớp data_versions/v2_sha256.txt")
        problems.extend(f"Dữ liệu không khớp: {item}" for item in bad)

    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    cached = (hub / ("models--" + args.embedding_model.replace("/", "--"))).exists()
    print(f"{args.embedding_model} trong cache Hugging Face: {'có' if cached else 'chưa (sẽ tải khoảng 2,3 GB lần đầu)'}")

    try:
        with urllib.request.urlopen(f"{args.ollama_url.rstrip('/')}/api/tags", timeout=10) as response:
            names = [item.get("name", "") for item in json.loads(response.read()).get("models", [])]
        found = args.model in names or any(name.split(":")[0] == args.model and ":" not in args.model for name in names)
        print(f"Ollama {args.ollama_url}: chạy; {args.model} {'có' if found else 'CHƯA CÓ'}")
        if not found and args.require_ollama:
            problems.append(f"Ollama chưa có mô hình {args.model} (ollama pull {args.model}).")
    except Exception as error:  # noqa: BLE001
        print(f"Ollama {args.ollama_url}: không kết nối được ({error})")
        if args.require_ollama:
            problems.append("Ollama không chạy; bước test cần Ollama.")

    if problems:
        print("\nLỖI:")
        for item in problems:
            print("  -", item)
        return 1
    print("\nMôi trường sẵn sàng.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
