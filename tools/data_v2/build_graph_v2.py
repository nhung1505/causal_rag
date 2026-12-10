#!/usr/bin/env python3
"""Bước 1 cho dữ liệu v2: dựng đồ thị dị thể từ quy tắc nhiều điều kiện.

Không sửa 1_build_legal_causal_graph.py (để v1 vẫn tái lập được). Script này dùng lại các hàm
tạo nút, trích đồ thị sự kiện, thống kê và xuất file của Bước 1, chỉ thay phần dựng cạnh:

  ARTICLE -HAS_RULE-> RULE -HAS_SUBJECT-> SUBJECT
  RULE -HAS_CONDITION{position}-> EVENT     (mỗi điều kiện của phép hội một cạnh)
  RULE -HAS_EXCEPTION-> EVENT               (mới)
  RULE -HAS_EFFECT-> EVENT
  EVENT(điều kiện) -CAUSES-> EVENT(hệ quả)  mỗi điều kiện một cạnh, kèm conjunct_count và
                                            co_conditions để bộ truy xuất biết cạnh thuộc phép hội.

Đồng thời ghi data/v2/blhs_rules_v2_flat.json: một dòng mỗi quy tắc theo định dạng phẳng của v1
(condition_event = điều kiện đặc thù nhất), cộng các trường condition_events, exception_events,
để Bước 2 (bộ nhớ) đọc được.

Chạy:  .venv-v2/bin/python tools/data_v2/build_graph_v2.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data" / "v2"
spec = importlib.util.spec_from_file_location("step1", ROOT / "1_build_legal_causal_graph.py")
step1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step1)

# literal "nền" xuất hiện ở rất nhiều quy tắc; khi làm phẳng, chọn điều kiện khác làm điều kiện chính
BASE_SUFFIXES = ("__hanh_vi", "__cau_thanh", "__pham_toi")
BASE_IDS = {"la_phap_nhan_thuong_mai"}


def primary_condition(conds: list[str]) -> int:
    for i in range(len(conds) - 1, -1, -1):
        c = conds[i]
        if not c.endswith(BASE_SUFFIXES) and c not in BASE_IDS:
            return i
    return len(conds) - 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", type=Path, default=V2 / "blhs_rules_v2.json")
    ap.add_argument("--events", type=Path, default=V2 / "events_v2.json")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "1_raw_data.json")
    ap.add_argument("--out-dir", type=Path, default=V2)
    args = ap.parse_args()

    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    events = {e["event_id"]: e for e in json.loads(args.events.read_text(encoding="utf-8"))}
    raw = {int(a["article_id"]): a for a in json.loads(args.raw.read_text(encoding="utf-8"))}

    g = nx.MultiDiGraph()
    g.graph.update(name="Vietnamese Legal Causal Knowledge Graph", version="5.0-v2-multi-literal",
                   input_schema="CausalRule v2 (conditions[], exceptions[], effect)")
    flat, kinds = [], Counter()
    for r in rules:
        rid = str(r["rule_id"])
        aid = step1.normalize_article_id(r["article_id"])
        art = raw.get(int(r["article_id"]), {})
        conds = [c["event_id"] for c in r["conditions"]]
        excs = [e["event_id"] for e in r["exceptions"]]
        eff = r["effect"]["event_id"]
        p = primary_condition(conds)
        name = lambda e: events.get(e, {}).get("event_name", e)  # noqa: E731
        mod = lambda e: events.get(e, {}).get("modality", "")  # noqa: E731
        cond_text = " ∧ ".join(r["condition_texts"])
        tags = r["metadata"]["transform_tags"]

        a_node = step1.add_or_update_article_node(graph=g, article_id=aid, article_title=r.get("article_title", ""),
                                                  content=art.get("content", ""))
        r_node = step1.add_or_update_rule_node(
            graph=g, rule_id=rid, article_id=aid, legal_subject=r["legal_subject"], condition=cond_text,
            effect=r["effect_text"], condition_event=conds[p], effect_event=eff, article_title=r.get("article_title", ""),
            causal_type=r.get("causal_type", ""), rule_text=r.get("rule_text", ""), quality_status=r["quality_status"],
            source_scope="", condition_event_original=conds[p], effect_event_original=eff,
            condition_event_modality=mod(conds[p]), effect_event_modality=r["effect_modality"],
            event_normalization_version=r["event_normalization_version"])
        g.nodes[r_node].update(condition_events="|".join(conds), exception_events="|".join(excs),
                               conjunct_count=len(conds), transform_tags="|".join(tags))
        e_node = step1.add_or_update_event_node(graph=g, event_id=eff, event_name=name(eff), event_text=r["effect_text"],
                                                role="EFFECT", rule_id=rid, article_id=aid, original_event_id=eff,
                                                modality=r["effect_modality"])
        g.nodes[e_node]["event_kind"] = events.get(eff, {}).get("kind", "")
        g.add_edge(a_node, r_node, key=f"HAS_RULE::{rid}", relation="HAS_RULE", rule_id=rid, article_id=aid)
        subj = step1.normalize_identifier(r["legal_subject"])
        if subj:
            s_node = step1.add_or_update_subject_node(graph=g, legal_subject=r["legal_subject"], subject_norm=subj,
                                                      rule_id=rid, article_id=aid)
            g.add_edge(r_node, s_node, key=f"HAS_SUBJECT::{rid}", relation="HAS_SUBJECT", rule_id=rid, article_id=aid)
        g.add_edge(r_node, e_node, key=f"HAS_EFFECT::{rid}", relation="HAS_EFFECT", rule_id=rid, article_id=aid)
        for i, c in enumerate(conds):
            c_node = step1.add_or_update_event_node(graph=g, event_id=c, event_name=name(c),
                                                    event_text=r["condition_texts"][i], role="CONDITION", rule_id=rid,
                                                    article_id=aid, original_event_id=c, modality=mod(c))
            g.nodes[c_node]["event_kind"] = events.get(c, {}).get("kind", "")
            g.add_edge(r_node, c_node, key=f"HAS_CONDITION::{rid}::{i}", relation="HAS_CONDITION", rule_id=rid,
                       article_id=aid, position=i, is_primary=(i == p))
            if c_node != e_node:
                g.add_edge(c_node, e_node, key=f"CAUSES::{rid}::{i}", relation="CAUSES", rule_id=rid, article_id=aid,
                           legal_subject=r["legal_subject"], condition=r["condition_texts"][i], effect=r["effect_text"],
                           causal_type=r.get("causal_type", ""), condition_event=c, condition_event_name=name(c),
                           effect_event=eff, effect_event_name=name(eff), condition_event_original=c,
                           effect_event_original=eff, condition_event_modality=mod(c),
                           effect_event_modality=r["effect_modality"],
                           event_normalization_version=r["event_normalization_version"],
                           quality_status=r["quality_status"], source_scope="", weight=1.0 / len(conds),
                           conjunct_count=len(conds), co_conditions="|".join(x for x in conds if x != c),
                           is_primary=(i == p))
        for x in excs:
            x_node = step1.add_or_update_event_node(graph=g, event_id=x, event_name=name(x), event_text=name(x),
                                                    role="CONDITION", rule_id=rid, article_id=aid,
                                                    original_event_id=x, modality=mod(x))
            g.add_edge(r_node, x_node, key=f"HAS_EXCEPTION::{rid}::{x}", relation="HAS_EXCEPTION", rule_id=rid,
                       article_id=aid)
        kinds[len(conds)] += 1
        flat.append({
            "index": rid, "article_id": int(r["article_id"]), "legal_subject": r["legal_subject"],
            "condition": cond_text, "effect": r["effect_text"],
            "condition_event": conds[p], "condition_event_name": name(conds[p]),
            "effect_event": eff, "effect_event_name": name(eff),
            "rule_text": r.get("rule_text", ""), "article_title": r.get("article_title", ""),
            "content": art.get("content", ""), "quality_status": r["quality_status"],
            "source_scope": "", "causal_type": r.get("causal_type", ""),
            "condition_event_original": conds[p], "effect_event_original": eff,
            "condition_event_modality": mod(conds[p]), "effect_event_modality": r["effect_modality"],
            "event_normalization_version": r["event_normalization_version"],
            "condition_events": conds, "condition_event_names": [name(c) for c in conds],
            "exception_events": excs, "transform_tags": tags,
            "source_v1_rule_ids": r["metadata"]["source_v1_rule_ids"],
        })

    causal = step1.extract_causal_event_graph(g)
    chains = step1.extract_two_hop_causal_chains(causal)
    stats = step1.calculate_graph_statistics(g, causal, {"input_rows": len(rules), "valid_rule_rows": len(rules),
                                                         "skipped_missing_norm": 0, "skipped_causal_self_loop": 0},
                                             len(chains))
    stats["v2"] = {"rules_by_condition_count": dict(sorted(kinds.items())),
                   "has_exception_edges": sum(1 for *_, d in g.edges(data=True) if d.get("relation") == "HAS_EXCEPTION")}
    out = args.out_dir
    nx.write_graphml(step1.sanitize_graph_for_export(g), out / "legal_causal_knowledge_graph_v2.graphml")
    chains.to_csv(out / "legal_causal_two_hop_chains_v2.csv", index=False, encoding="utf-8-sig")
    (out / "legal_causal_graph_stats_v2.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, default=str),
                                                          encoding="utf-8")
    (out / "blhs_rules_v2_flat.json").write_text(json.dumps(flat, ensure_ascii=False, indent=1), encoding="utf-8")
    rel = Counter(d.get("relation") for *_, d in g.edges(data=True))
    ntype = Counter(d.get("node_type") for _, d in g.nodes(data=True))
    print(json.dumps({"nodes": g.number_of_nodes(), "node_types": dict(ntype), "edges": g.number_of_edges(),
                      "edge_types": dict(rel), "two_hop_chains": len(chains),
                      "event_graph_is_dag": nx.is_directed_acyclic_graph(causal)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
