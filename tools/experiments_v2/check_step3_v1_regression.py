#!/usr/bin/env python3
"""Kiểm tra Bước 3 mặc định (conjunction_aware tắt) cho output giống hệt bản git trên dữ liệu v1.

Máy cục bộ không có faiss/BGE-M3 nên cả hai bản cùng dùng bản giả của
tools/experiments_v2/lexical_proxy_pipeline.py: bộ nhớ v1 được dựng lại bằng mã Bước 2 với bộ mã
hóa TF-IDF băm. Hai bản Bước 3 nhận cùng đầu vào, nên mọi khác biệt output đến từ mã của Bước 3.

Chạy: .venv-v2/bin/python -u tools/experiments_v2/check_step3_v1_regression.py [--rev HEAD] [--limit N]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "experiments_v2"))

import lexical_proxy_pipeline as proxy  # noqa: E402

GRAPH_V1 = ROOT / "data/legal_causal_knowledge_graph.graphml"
RULES_V1 = ROOT / "data/blhs_rules_final_all_normalized.json"
BENCH_V1 = ROOT / "data/blhs_multihop_benchmark_250.json"
RETRIEVE_KWARGS = dict(event_top_k=8, direct_rule_top_k=8, semantic_pool_size=100, max_hops=2,
                       max_paths_per_event=30, max_candidate_rules=200, final_top_k=12,
                       min_event_score=0.20, min_rule_score=0.15, direction="both")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    proxy.install_stubs()
    proxy.FLAT, proxy.GRAPH = RULES_V1, GRAPH_V1
    started = time.time()
    payload = json.loads(BENCH_V1.read_text(encoding="utf-8"))
    questions = payload["questions"] if isinstance(payload, dict) else payload
    questions = [q["question"] for q in questions][: args.limit]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        reference = tmp_dir / "step3_reference.py"
        reference.write_bytes(subprocess.run(
            ["git", "show", f"{args.rev}:3_multi_hop_causal_retriever.py"],
            cwd=ROOT, check=True, capture_output=True,
        ).stdout)
        step2 = proxy.load_module("step2_v1", ROOT / "2_build_causal_memory.py")
        memory = proxy.build_memory(step2, tmp_dir)
        print("Bộ nhớ v1:", json.dumps(memory["report"], ensure_ascii=False), flush=True)

        retrievers = []
        for name, path in (("step3_reference", reference), ("step3_current", ROOT / "3_multi_hop_causal_retriever.py")):
            module = proxy.load_module(name, path)
            with contextlib.redirect_stdout(io.StringIO()):
                store = module.CausalResourceStore(graph_path=str(GRAPH_V1), memory_path=memory["memory.csv"],
                                                   index_path=memory["memory.index"],
                                                   embeddings_path=memory["embeddings.npy"], model_name="hashing")
            retrievers.append(module.MultiHopCausalRetriever(store))

        identical = explicit_false = 0
        differences = []
        for index, question in enumerate(questions, start=1):
            with contextlib.redirect_stdout(io.StringIO()):
                old = asdict(retrievers[0].retrieve(question, **RETRIEVE_KWARGS))
                new = asdict(retrievers[1].retrieve(question, **RETRIEVE_KWARGS))
                new_false = asdict(retrievers[1].retrieve(question, conjunction_aware=False, **RETRIEVE_KWARGS))
            encode = lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)  # noqa: E731
            same = encode(old) == encode(new)
            identical += same
            explicit_false += encode(new) == encode(new_false)
            if not same:
                differences.append(index)
            if index % 50 == 0:
                print(f"  {index}/{len(questions)} ({time.time() - started:.0f}s)", flush=True)

    n = len(questions)
    print(f"Câu kiểm tra: {n}")
    print(f"Output Bước 3 giống hệt bản {args.rev}: {identical}/{n}")
    print(f"conjunction_aware=False tường minh giống mặc định: {explicit_false}/{n}")
    if differences:
        print("  khác ở câu:", differences[:10])
    return 0 if identical == n and explicit_false == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
