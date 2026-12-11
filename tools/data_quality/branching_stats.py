#!/usr/bin/env python3
"""Đo mức rẽ nhánh và hội tụ của bộ quy tắc v1, v2 và của các tình huống trong benchmark v2.

Định nghĩa theo Chương 3 của luận văn:
  * Rẽ nhánh: một sự kiện dẫn tới >= 2 hệ quả khác nhau.
  * Hội tụ: >= 2 quy tắc khác nhau cùng dẫn tới một hệ quả.
Đo ở hai mức:
  * Mức quy tắc (cấu trúc có sẵn trong dữ liệu). "Giữa chuỗi" nghĩa là sự kiện vừa là hệ quả vừa
    là điều kiện (sự kiện cầu nối), tức nhánh nằm bên trong một chuỗi nhiều bước. "Hội tụ của hai
    chuỗi" là hội tụ mà ít nhất hai quy tắc hội tụ đều có điều kiện là sự kiện được suy ra.
  * Mức tình huống (benchmark v2, tính bằng LegalSCM trên evaluation.gold_spec): trong lời giải của
    câu hỏi có hội tụ thực sự không (một sự kiện được >= 2 quy tắc đã kích hoạt cùng suy ra), có
    nhánh cạnh tranh bị chặn không (quy tắc đủ điều kiện nhưng bị ngoại lệ chặn), và tình huống
    suy ra được bao nhiêu hệ quả. Đo trong thế giới thực tế, trước do(). Dữ kiện chưa xác định
    được gán TRUE (thế giới nhiều nhánh nhất).

Chạy: .venv-v2/bin/python tools/data_quality/branching_stats.py [--output data_quality/branching_stats.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402

from causal_core.legal_scm import LegalSCM, RuleEvaluationStatus  # noqa: E402
from causal_core.schema import EventState  # noqa: E402

T = EventState.TRUE


def positive_conditions(rule) -> list[str]:
    return [c.event_id for c in rule.conditions if c.state is T]


def rule_level(scm: LegalSCM) -> dict:
    producers = collections.defaultdict(list)
    effects_of = collections.defaultdict(set)
    graph = nx.DiGraph()
    for rule in scm.rules:
        effect = rule.effect.event_id
        producers[effect].append(rule)
        for condition in positive_conditions(rule):
            if condition != effect:
                effects_of[condition].add(effect)
                graph.add_edge(condition, effect)
    derived = set(producers)
    bridges = {e for e in derived if effects_of.get(e)}
    branching = {e for e, out in effects_of.items() if len(out) >= 2}
    converging = {e for e, rules in producers.items() if len(rules) >= 2}
    chain_converging = {
        e for e, rules in producers.items()
        if sum(any(c in derived for c in positive_conditions(r)) for r in rules) >= 2
    }
    components = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    events = graph.number_of_nodes()
    return {
        "rules": len(scm.rules),
        "events_in_causes_graph": events,
        "bridge_events": len(bridges),
        "branching_events": len(branching),
        "branching_bridge_events": len(branching & bridges),
        "converging_events": len(converging),
        "chain_converging_events": len(chain_converging),
        "rules_with_conjunction": sum(len(positive_conditions(r)) >= 2 for r in scm.rules),
        "rules_with_exceptions": sum(bool(r.exceptions) for r in scm.rules),
        "weak_components": len(components),
        "largest_component_events": components[0] if components else 0,
        "largest_component_share": round(components[0] / events, 4) if events else 0.0,
        "events_in_components_le_3": sum(size for size in components if size <= 3),
    }


def proof_rules(scm: LegalSCM, result, target: str) -> list[str]:
    seen, stack, done = [], [target], set()
    while stack:
        event = stack.pop()
        if event in done:
            continue
        done.add(event)
        for rule_id in result.supporting_rule_ids.get(event, ()):
            if rule_id not in seen:
                seen.append(rule_id)
                stack.extend(positive_conditions(scm.rule_by_id[rule_id]))
    return seen


def scenario_level(scm: LegalSCM, questions: list[dict]) -> dict:
    rows = []
    for q in questions:
        spec = q["evaluation"]["gold_spec"]
        context = {f: T for f in spec["facts"]}
        context.update({u: T for u in spec["unknown"]})
        # Đo trong thế giới thực tế (trước do()): do() cắt bớt một nhánh nên
        # hội tụ chỉ quan sát được trước can thiệp.
        result = scm.infer(context)
        claim_event = spec["claim"].get("event") or spec["claim"]["events"][-1]  # ALL_TRUE: hệ quả cuối
        target = (q["evaluation"].get("gold_final_event") or {}).get("event_id") or claim_event
        if result.state_of(target) is not T:
            target = claim_event
        proof = proof_rules(scm, result, target) if result.state_of(target) is T else []
        proof_events = {scm.rule_by_id[r].effect.event_id for r in proof}
        converging = sorted(e for e in proof_events if len(result.supporting_rule_ids.get(e, ())) >= 2)
        blocked = [x.rule_id for x in result.rule_evaluations
                   if x.status is RuleEvaluationStatus.BLOCKED_BY_EXCEPTION]
        derived = [e for e in scm.endogenous_event_ids if result.state_of(e) is T]
        rows.append({
            "id": q["id"], "family": f"{q['question_type']}/{q['variant']}", "label": q["expected_label"],
            "proof_rules": len(proof), "active_convergence": bool(converging),
            "converging_events": converging[:5], "blocked_competing_rules": len(blocked),
            "derived_events": len(derived),
        })
    n = len(rows)
    by_family = collections.defaultdict(lambda: collections.Counter())
    for row in rows:
        c = by_family[row["family"]]
        c["n"] += 1
        c["active_convergence"] += row["active_convergence"]
        c["blocked_competition"] += row["blocked_competing_rules"] > 0
    return {
        "questions": n,
        "with_active_convergence": sum(r["active_convergence"] for r in rows),
        "with_blocked_competition": sum(r["blocked_competing_rules"] > 0 for r in rows),
        "median_derived_events": statistics.median(r["derived_events"] for r in rows),
        "median_proof_rules": statistics.median(r["proof_rules"] for r in rows),
        "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-rules", default=str(ROOT / "data/blhs_rules_final_all_normalized.json"))
    parser.add_argument("--v2-rules", default=str(ROOT / "data/v2/blhs_rules_v2.json"))
    parser.add_argument("--benchmark", default=str(ROOT / "data/v2/benchmark/blhs_benchmark_v2.json"))
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    started = time.time()
    scm_v1 = LegalSCM.from_records(json.loads(Path(args.v1_rules).read_text(encoding="utf-8")))
    scm_v2 = LegalSCM.from_records(json.loads(Path(args.v2_rules).read_text(encoding="utf-8")))
    report = {"rule_level": {"v1": rule_level(scm_v1), "v2": rule_level(scm_v2)}}
    print(f"{'chỉ số':34s} {'v1':>8s} {'v2':>8s}")
    for key in report["rule_level"]["v1"]:
        print(f"{key:34s} {report['rule_level']['v1'][key]!s:>8s} {report['rule_level']['v2'][key]!s:>8s}")

    questions = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))["questions"]
    scenario = scenario_level(scm_v2, questions)
    report["scenario_level_v2"] = scenario
    n = scenario["questions"]
    print(f"\nTình huống benchmark v2 ({n} câu):")
    print(f"  có hội tụ thực sự trong lời giải : {scenario['with_active_convergence']} ({100 * scenario['with_active_convergence'] / n:.1f}%)")
    print(f"  có nhánh cạnh tranh bị ngoại lệ chặn: {scenario['with_blocked_competition']} ({100 * scenario['with_blocked_competition'] / n:.1f}%)")
    print(f"  trung vị số hệ quả suy ra        : {scenario['median_derived_events']}")
    print(f"  trung vị số quy tắc trong lời giải: {scenario['median_proof_rules']}")
    print("  theo họ (hội tụ / cạnh tranh / n):")
    for family, c in scenario["by_family"].items():
        print(f"    {family:28s} {c.get('active_convergence', 0):3d} / {c.get('blocked_competition', 0):3d} / {c['n']:3d}")
    print(f"\n({time.time() - started:.0f}s)")
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
