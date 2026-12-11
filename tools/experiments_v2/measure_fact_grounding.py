#!/usr/bin/env python3
"""Đo độ chính xác của bộ ánh xạ dữ kiện (QueryFactGrounder, Bước 4) trên benchmark v2.

Bộ ánh xạ chỉ đọc câu hỏi. Script này so kết quả với evaluation.gold_spec để chẩn đoán.
claim_aligned dùng claim_parts + part_referents như chế độ query_grounded của Bước 4: mọi sự
kiện trong nhận định của gold_spec phải nằm trong tập sự kiện mà các vế nói tới.
Chạy: .venv-v2/bin/python tools/experiments_v2/measure_fact_grounding.py [--show 5]
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402

from causal_core.legal_scm import LegalSCM  # noqa: E402


def load_step4():
    spec = importlib.util.spec_from_file_location("step4", ROOT / "4_counterfactual_verification.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step4"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default=str(ROOT / "data/v2/benchmark/blhs_benchmark_v2.json"))
    parser.add_argument("--rules", default=str(ROOT / "data/v2/blhs_rules_v2.json"))
    parser.add_argument("--graph", default=str(ROOT / "data/v2/legal_causal_knowledge_graph_v2.graphml"))
    parser.add_argument("--show", type=int, default=0, help="In ra N ví dụ lỗi mỗi loại")
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all",
                        help="Chỉ đo trên một phần; chỉnh bộ ánh xạ chỉ nên dựa vào dev")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    step4 = load_step4()
    scm = LegalSCM.from_records(json.loads(Path(args.rules).read_text(encoding="utf-8")))
    graph = nx.read_graphml(args.graph)
    store = SimpleNamespace(legal_scm=scm, graph=graph, graph_path=Path(args.graph))
    grounder = step4.get_fact_grounder(store)
    questions = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))["questions"]
    if args.split != "all":
        split_path = Path(args.benchmark).with_name(f"blhs_benchmark_v2_{args.split}.json")
        keep = {q["id"] for q in json.loads(split_path.read_text(encoding="utf-8"))["questions"]}
        questions = [q for q in questions if q["id"] in keep]

    stats = collections.Counter()
    by_family = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    rows = []
    for q in questions:
        spec = q["evaluation"]["gold_spec"]
        family = f"{q['question_type']}/{q['variant']}"
        g = grounder.ground(q["question"])
        true_ids = {e for e, s in g["context"].items() if s == "TRUE"}
        unknown_ids = {e for c in g["clauses"] if c["polarity"] == "UNKNOWN" for e in c["event_ids"]}
        gold_facts, gold_unknown = set(spec["facts"]), set(spec["unknown"])
        gold_do = set(spec["do"])
        claim_events = spec["claim"].get("events") or [spec["claim"].get("event")]
        claim_event = claim_events[0]
        # Cùng cách Bước 4 (query_grounded) dùng: tách vế, tìm sự kiện của từng vế; vế "theo khoản k"
        # cần điều luật của hành vi trong tình huống.
        world = scm.infer({e: step4.EventState.TRUE if s == "TRUE" else step4.EventState.FALSE
                           for e, s in g["context"].items()})
        crime_articles = sorted({
            int(m.group(1)) for e, s in world.states.items() if s is step4.EventState.TRUE
            for m in [step4._CONDUCT_EVENT.match(e)] if m
        })
        part_refs = [grounder.part_referents(p, crime_articles)[0] for p in grounder.claim_parts(g["claim_text"])]
        claim = {
            "aligned": bool(part_refs) and all(part_refs)
            and all(any(e in refs for refs in part_refs) for e in claim_events),
            "best_event_ids": sorted({r for refs in part_refs for r in refs}),
        }
        unknown_unmatched = [c for c in g["clauses"] if c["polarity"] == "UNKNOWN" and not c["event_ids"]]
        complete = bool(g["scenario_found"] and g["context"] and not g["unmatched_clauses"]
                        and not unknown_unmatched and not g["conflicting_event_ids"]
                        and not g["unmatched_hypotheticals"])
        checks = {
            "facts_exact": true_ids == gold_facts,
            "facts_no_false_positive": true_ids <= gold_facts,
            "unknown_exact": unknown_ids == gold_unknown,
            "do_exact": set(g["hypothetical_targets"]) == gold_do,
            "claim_aligned": claim["aligned"] if spec["claim"]["type"] in {"STATE_TRUE", "ALL_TRUE"} else True,
            "complete": complete,
        }
        checks["all_ok"] = all(checks.values())
        for key, ok in checks.items():
            stats[key] += ok
            by_family[family][key] += ok
        by_family[family]["n"] += 1
        for key, ok in checks.items():
            if not ok and len(examples[key]) < args.show:
                examples[key].append({
                    "id": q["id"], "family": family,
                    "missing": sorted(gold_facts - true_ids), "extra": sorted(true_ids - gold_facts),
                    "unmatched": g["unmatched_clauses"][:3], "claim_best": claim.get("best_event_ids", [])[:3],
                    "claim_event": claim_event, "do": g["hypothetical_targets"], "gold_do": sorted(gold_do),
                })
        rows.append({"id": q["id"], "family": family, **checks})

    n = len(questions)
    print(f"Câu hỏi: {n}")
    for key in ("facts_exact", "facts_no_false_positive", "unknown_exact", "do_exact", "claim_aligned", "complete", "all_ok"):
        print(f"  {key:24s} {stats[key]:4d}/{n} ({100 * stats[key] / n:.1f}%)")
    print("\nTheo họ câu hỏi (facts_exact / complete / all_ok / n):")
    for family in sorted(by_family):
        c = by_family[family]
        print(f"  {family:28s} {c['facts_exact']:3d} / {c['complete']:3d} / {c['all_ok']:3d} / {c['n']:3d}")
    for key, items in examples.items():
        print(f"\n--- Ví dụ lỗi: {key}")
        for item in items:
            print(json.dumps(item, ensure_ascii=False))
    if args.output:
        Path(args.output).write_text(json.dumps({"summary": dict(stats), "n": n, "rows": rows},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
