#!/usr/bin/env python3
"""Bước 4 (query_grounded) và cổng commit của Bước 10 trên benchmark v2, với đường "oracle".

Đường 0 của Bước 3 được thay bằng chuỗi sự kiện chuẩn (supporting_event_chain) của câu hỏi. Kết quả
là cận trên của phần Bước 3 đóng góp: nếu Bước 3 truy xuất đúng chuỗi này thì Bước 4 commit được bao
nhiêu câu và đúng bao nhiêu. Lượt thứ hai dùng đường "sai" (chuỗi chuẩn của một câu thuộc cụm khác)
để kiểm tra neo: đường không liên quan phải hiếm khi được commit, và nếu commit thì vẫn phải đúng.

Không cần mô hình embedding: bộ nhớ của Bước 2 được thay bằng bảng tối thiểu dựng từ graph v2
(Bước 4 chỉ đọc memory_id, memory_type, graph_node_id, event_id, rule_id của bộ nhớ).

Chạy: .venv-v2/bin/python -u tools/experiments_v2/check_step4_v2_oracle_path.py [--split dev|test|all]
      [--limit N] [--output data_quality/step4_v2_oracle_path.json]
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import importlib.util
import io
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402

GRAPH = ROOT / "data/v2/legal_causal_knowledge_graph_v2.graphml"
RULES = ROOT / "data/v2/blhs_rules_v2.json"
BENCH = ROOT / "data/v2/benchmark/blhs_benchmark_v2.json"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_minimal_memory(graph: nx.MultiDiGraph, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["memory_id", "memory_type", "graph_node_id", "event_id", "rule_id"])
        writer.writeheader()
        index = 0
        for node, data in graph.nodes(data=True):
            kind = data.get("node_type")
            if kind not in {"EVENT", "RULE"}:
                continue
            writer.writerow({
                "memory_id": index,
                "memory_type": kind,
                "graph_node_id": node,
                "event_id": data.get("event_id", "") if kind == "EVENT" else "",
                "rule_id": data.get("rule_id", "") if kind == "RULE" else "",
            })
            index += 1


def retrieval_for(question: str, chain: list[str]) -> dict:
    return {
        "query": question,
        "configuration": {"max_hops": max(1, len(chain) - 1)},
        "causal_paths": [{
            "event_nodes": [f"EVENT::{event_id}" for event_id in chain],
            "event_ids": list(chain),
            "direction": "forward",
        }],
        "evidence": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=str(ROOT / "data_quality" / "step4_v2_oracle_path.json"))
    args = parser.parse_args()

    step4 = load_module("step4_qg", ROOT / "4_counterfactual_verification.py")
    step10 = load_module("step10_qg", ROOT / "10_generate_system_baselines.py")
    questions = json.loads(BENCH.read_text(encoding="utf-8"))["questions"]
    split_of = {}
    for split in ("dev", "test"):
        for item in json.loads(BENCH.with_name(f"blhs_benchmark_v2_{split}.json").read_text(encoding="utf-8"))["questions"]:
            split_of[item["id"]] = split
    if args.split != "all":
        questions = [q for q in questions if split_of.get(q["id"]) == args.split]
    if args.limit:
        questions = questions[: args.limit]
    chains = [[e["event_id"] for e in q["supporting_event_chain"]] for q in questions]

    run_kwargs = dict(
        counterfactual_mode="structural_scm", max_cf_hops=3, max_cf_paths=30, verified_top_k=10,
        keep_threshold=0.52, reject_threshold=0.34, allow_primary_path_switch=False,
        factual_context_mode="query_grounded",
    )
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        graph = nx.read_graphml(GRAPH)
        memory_path = Path(tmp) / "memory_minimal.csv"
        write_minimal_memory(graph, memory_path)
        first = Path(tmp) / "retrieval_0.json"
        first.write_text(json.dumps(retrieval_for(questions[0]["question"], chains[0]), ensure_ascii=False), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            store = step4.CounterfactualResourceStore(
                graph_path=str(GRAPH), memory_path=str(memory_path), retrieval_result_path=str(first),
                rules_path=str(RULES), enable_semantic_mapping=False,
            )
        pipeline = step4.CounterfactualVerificationPipeline(store)
        print(f"Nạp tài nguyên: {time.time() - started:.0f}s", flush=True)

        def run(question: str, chain: list[str]) -> dict:
            store.retrieval_result = retrieval_for(question, chain)
            with contextlib.redirect_stdout(io.StringIO()):
                store._validate_retrieval_result()
                result = pipeline.run(**run_kwargs)
            verification = step4.json_serializable(asdict(result))
            guard = step10.detect_scm_guard(
                verification, allow_fallback=False, allow_context_rerank=False, valid_path_ids=[0],
                commit_threshold=step10.DEFAULT_SCM_COMMIT_THRESHOLD,
                grounding_threshold=step10.DEFAULT_SCM_GROUNDING_THRESHOLD,
            )
            analysis = verification.get("query_analysis") or {}
            return {
                "claim_type": analysis.get("claim_type"),
                "route": analysis.get("verification_route"),
                "decision": verification.get("final_decision"),
                "guard_status": guard["status"],
                "committed": bool(guard["verifier_commit"]),
                "effective_decision": guard["effective_decision"],
                "anchor_level": analysis.get("claim_anchor_level", ""),
                "fallback_reason": analysis.get("structural_fallback_reason", ""),
            }

        rows = []
        for index, q in enumerate(questions):
            # Đường sai: chuỗi chuẩn của câu kế tiếp thuộc cụm khác và có ít nhất hai sự kiện.
            other = next(
                j for step in range(1, len(questions))
                for j in [(index + 37 * step) % len(questions)]
                if questions[j]["cluster_id"] != q["cluster_id"] and len(chains[j]) >= 2
            )
            oracle = run(q["question"], chains[index])
            wrong = run(q["question"], chains[other])
            rows.append({
                "id": q["id"], "split": split_of.get(q["id"]), "question_type": q["question_type"],
                "variant": q["variant"], "expected_label": q["expected_label"],
                "oracle": {**oracle, "correct": oracle["committed"] and oracle["effective_decision"] == q["expected_label"]},
                "wrong_path_from": questions[other]["id"],
                "wrong": {**wrong, "correct": wrong["committed"] and wrong["effective_decision"] == q["expected_label"]},
            })
            if (index + 1) % 50 == 0:
                print(f"  {index + 1}/{len(questions)} ({time.time() - started:.0f}s)", flush=True)

    def table(selector, title):
        print(f"\n{title}")
        print(f"{'nhóm':<24}{'n':>5}{'commit':>8}{'đúng':>6}{'sai':>5} | {'sai đường: commit':>18}{'đúng':>6}{'sai':>5}")
        groups = collections.defaultdict(list)
        for row in rows:
            groups[selector(row)].append(row)
        total = collections.Counter()
        for key in sorted(groups):
            items = groups[key]
            c = collections.Counter()
            for row in items:
                c["n"] += 1
                c["commit"] += row["oracle"]["committed"]
                c["right"] += row["oracle"]["correct"]
                c["wrong_commit"] += row["oracle"]["committed"] and not row["oracle"]["correct"]
                c["w_commit"] += row["wrong"]["committed"]
                c["w_right"] += row["wrong"]["correct"]
                c["w_wrong"] += row["wrong"]["committed"] and not row["wrong"]["correct"]
            total.update(c)
            print(f"{str(key):<24}{c['n']:>5}{c['commit']:>8}{c['right']:>6}{c['wrong_commit']:>5} | "
                  f"{c['w_commit']:>18}{c['w_right']:>6}{c['w_wrong']:>5}")
        print(f"{'TỔNG':<24}{total['n']:>5}{total['commit']:>8}{total['right']:>6}{total['wrong_commit']:>5} | "
              f"{total['w_commit']:>18}{total['w_right']:>6}{total['w_wrong']:>5}")
        return total

    for split in ("dev", "test"):
        if any(row["split"] == split for row in rows):
            subset = [row for row in rows if row["split"] == split]
            saved, rows[:] = rows[:], subset
            table(lambda row: row["question_type"], f"[{split}] theo loại câu hỏi (đường oracle | đường sai)")
            rows[:] = saved
    table(lambda row: row["expected_label"], "[tất cả] theo nhãn")
    gates = collections.Counter(row["oracle"]["guard_status"] for row in rows if not row["oracle"]["committed"])
    print("\nLý do không commit (đường oracle):", dict(gates.most_common()))
    reasons = collections.Counter(row["oracle"]["fallback_reason"].split(";")[0][:70]
                                  for row in rows if not row["oracle"]["committed"] and row["oracle"]["fallback_reason"])
    print("Lý do fallback của Bước 4:", dict(reasons.most_common(8)))
    print("Mức neo khi commit:", dict(collections.Counter(row["oracle"]["anchor_level"] for row in rows if row["oracle"]["committed"])))
    routes = collections.Counter((row["question_type"], row["oracle"]["claim_type"]) for row in rows)
    print("Định tuyến (loại câu hỏi, claim_type):", dict(sorted(routes.items())))
    wrong_rows = [row["id"] for row in rows if row["oracle"]["committed"] and not row["oracle"]["correct"]]
    print("Commit sai (đường oracle):", wrong_rows[:20])
    print(f"Thời gian: {time.time() - started:.0f}s")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"split": args.split, "rows": rows}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
