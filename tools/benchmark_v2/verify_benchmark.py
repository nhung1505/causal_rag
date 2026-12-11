#!/usr/bin/env python3
"""Kiểm tra độc lập benchmark v2.

1. Tính lại nhãn của mọi câu từ gold_spec bằng một LegalSCM mới (không dùng bộ đệm của bộ sinh).
2. Kiểm tra tính nhất quán: id không trùng, rule/điều luật trong nhãn có tồn tại, đường chuẩn nối liền,
   câu can thiệp có kết luận xóa nút ghi kèm, cụm không bị chia giữa dev và test.
3. Nạp bằng load_benchmark của Bước 7 (7_compute_evaluation_metrics.py) để bảo đảm tương thích.
Chạy:  .venv-v2/bin/python tools/benchmark_v2/verify_benchmark.py [--benchmark PATH]
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_core.legal_scm import LegalSCM  # noqa: E402
from causal_core.schema import EventState  # noqa: E402

T, F = EventState.TRUE, EventState.FALSE


def holds(scm_rules_by_effect, res, spec):
    if spec["type"] in ("STATE_TRUE", "OPEN"):
        return res.state_of(spec["event"]) is T
    if spec["type"] == "ALL_TRUE":
        return all(res.state_of(e) is T for e in spec["events"])
    if spec["type"] == "DIRECT_RULE":
        act = set(res.activated_rule_ids)
        return any(r["rule_id"] in act and [c["event_id"] for c in r["conditions"]] == [spec["source"]]
                   for r in scm_rules_by_effect.get(spec["event"], ()))
    raise ValueError(spec["type"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", type=Path, default=ROOT / "data/v2/benchmark/blhs_benchmark_v2.json")
    args = ap.parse_args()
    payload = json.loads(args.benchmark.read_text(encoding="utf-8"))
    qs = payload["questions"]
    rules = json.loads((ROOT / "data/v2/blhs_rules_v2.json").read_text(encoding="utf-8"))
    rule_ids = {r["rule_id"] for r in rules}
    by_effect = collections.defaultdict(list)
    for r in rules:
        by_effect[r["effect"]["event_id"]].append(r)
    scm = LegalSCM.from_records(rules)
    problems = collections.defaultdict(list)

    for q in qs:
        spec = q["evaluation"]["gold_spec"]
        ctx = {f: T for f in spec["facts"]}
        do = {k: EventState.from_value(v) for k, v in spec["do"].items()} or None
        vals = []
        for mask in range(2 ** len(spec["unknown"])):
            c = dict(ctx)
            for i, u in enumerate(spec["unknown"]):
                c[u] = T if mask >> i & 1 else F
            vals.append(holds(by_effect, scm.infer(c, interventions=do), spec["claim"]))
        d = "SUPPORTED" if all(vals) else "REJECT_DIRECT_CLAIM" if not any(vals) else "UNCERTAIN"
        if d != q["expected_label"] or d != q["evaluation"]["gold_decision"]:
            problems["label_recomputed_differs"].append(q["id"])
        if any(r not in rule_ids for r in q["evaluation"]["gold_rule_ids"]):
            problems["unknown_rule_id"].append(q["id"])
        path = q["evaluation"]["gold_path"]
        if any(path[i]["target_event_id"] != path[i + 1]["source_event_id"] for i in range(len(path) - 1)):
            problems["broken_path"].append(q["id"])
        if any(p["rule_id"] not in rule_ids for p in path):
            problems["path_unknown_rule"].append(q["id"])
        if spec["do"]:
            cf = q["evaluation"].get("counterfactual_verification_target") or {}
            if "topological_ablation" not in cf:
                problems["intervention_without_topology_diagnostic"].append(q["id"])
        if not unicodedata.is_normalized("NFC", q["question"]):
            problems["question_not_nfc"].append(q["id"])
        if not q["evaluation"]["gold_citations"] and q["expected_label"] != "UNCERTAIN":
            problems["no_citation"].append(q["id"])

    ids = collections.Counter(q["id"] for q in qs)
    problems["duplicate_id"] = [i for i, n in ids.items() if n > 1]
    qtext = collections.Counter(q["question"] for q in qs)
    problems["duplicate_question"] = [q["id"] for q in qs if qtext[q["question"]] > 1]
    splits = collections.defaultdict(set)
    for q in qs:
        splits[q["cluster_id"]].add(q["split"])
    problems["cluster_in_both_splits"] = [c for c, s in splits.items() if len(s) > 1]

    spec7 = importlib.util.spec_from_file_location("step7", ROOT / "7_compute_evaluation_metrics.py")
    try:
        step7 = importlib.util.module_from_spec(spec7)
        sys.modules["step7"] = step7  # dataclass cần module có trong sys.modules
        spec7.loader.exec_module(step7)
        _, samples = step7.load_benchmark(args.benchmark)
        labels7 = collections.Counter(s.gold_decision for s in samples)
        mism = [s.sample_id for s, q in zip(samples, qs) if s.gold_decision != q["expected_label"]]
        step7_info = {"loaded": len(samples), "gold_decisions": dict(labels7), "label_mismatch": len(mism),
                      "samples_with_gold_path_edges": sum(1 for s in samples if s.gold_path_edges)}
        if mism:
            problems["step7_label_mismatch"] = mism
    except Exception as e:  # noqa: BLE001
        step7_info = {"error": f"{type(e).__name__}: {e}"}
        problems["step7_load_failed"].append(str(e)[:200])

    bench_name = str(args.benchmark.relative_to(ROOT)) if args.benchmark.is_relative_to(ROOT) else str(args.benchmark)
    report = {"benchmark": bench_name, "questions": len(qs),
              "labels": dict(collections.Counter(q["expected_label"] for q in qs)),
              "problems": {k: v for k, v in problems.items() if v}, "step7": step7_info}
    out = args.benchmark.with_name(args.benchmark.stem + "_verify_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:3000])
    sys.exit(1 if report["problems"] else 0)


if __name__ == "__main__":
    main()
