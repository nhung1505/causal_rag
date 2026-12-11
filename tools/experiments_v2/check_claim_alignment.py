#!/usr/bin/env python3
"""Kiểm tra QueryFactGrounder.claim_alignment (Bước 4) trên benchmark v2.

Với mỗi nhận định STATE_TRUE: (a) nhận định phải khớp sự kiện được nêu trong gold_spec;
(b) nhận định không được khớp các sự kiện "anh em" có kết luận khác (khung khác của cùng điều,
loại tội khác, "không áp dụng thời hiệu", bản "có thể" của cùng hệ quả).
Chạy: .venv-v2/bin/python tools/experiments_v2/check_claim_alignment.py [--split dev]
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

CLASSES = ["toi_pham_it_nghiem_trong", "toi_pham_nghiem_trong", "toi_pham_rat_nghiem_trong",
           "toi_pham_dac_biet_nghiem_trong"]


def siblings(scm: LegalSCM, event: str) -> list[str]:
    if event.endswith("_khung") and "__k" in event:
        article = event.split("__")[0]
        out = [e for e in scm.event_ids if e.startswith(article + "__k") and e.endswith("_khung")]
    elif event in CLASSES:
        out = list(CLASSES)
    elif event == "khong_bi_truy_cuu_trach_nhiem_hinh_su":
        out = ["khong_ap_dung_thoi_hieu_truy_cuu_trach_nhiem_hinh_su", "chiu_trach_nhiem_hinh_su"]
    elif event.endswith("__co_the"):
        out = [event[: -len("__co_the")]]
    else:
        out = [event + "__co_the"]
    return sorted(e for e in out if e != event and e in scm.event_ids)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("all", "dev", "test"), default="dev")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("step4", ROOT / "4_counterfactual_verification.py")
    step4 = importlib.util.module_from_spec(spec)
    sys.modules["step4"] = step4
    spec.loader.exec_module(step4)
    scm = LegalSCM.from_records(json.loads((ROOT / "data/v2/blhs_rules_v2.json").read_text(encoding="utf-8")))
    graph = nx.read_graphml(ROOT / "data/v2/legal_causal_knowledge_graph_v2.graphml")
    grounder = step4.get_fact_grounder(SimpleNamespace(legal_scm=scm, graph=graph, graph_path=Path("v2")))
    bench = ROOT / "data/v2/benchmark/blhs_benchmark_v2.json"
    questions = json.loads(bench.read_text(encoding="utf-8"))["questions"]
    if args.split != "all":
        keep = {q["id"] for q in json.loads(bench.with_name(f"blhs_benchmark_v2_{args.split}.json")
                                            .read_text(encoding="utf-8"))["questions"]}
        questions = [q for q in questions if q["id"] in keep]

    own, wrong, misses, false_hits = collections.Counter(), collections.Counter(), [], []
    for q in questions:
        claim = q["evaluation"]["gold_spec"]["claim"]
        if claim["type"] != "STATE_TRUE":  # câu mở, quan hệ trực tiếp và nhận định ghép (ALL_TRUE) được bỏ qua
            continue
        text = grounder.split_query(q["question"])["claim_text"]
        ok = grounder.claim_alignment(text, claim["event"])["aligned"]
        own[ok] += 1
        if not ok:
            misses.append((q["id"], claim["event"], text[:90]))
        for other in siblings(scm, claim["event"]):
            hit = grounder.claim_alignment(text, other)["aligned"]
            wrong[hit] += 1
            if hit:
                false_hits.append((q["id"], claim["event"], other))
    print(f"[{args.split}] khớp đúng sự kiện của nhận định: {own[True]}/{sum(own.values())}")
    print(f"[{args.split}] khớp nhầm sự kiện anh em: {wrong[True]}/{sum(wrong.values())}")
    for item in misses[:8]:
        print("  không khớp:", item)
    for item in false_hits[:8]:
        print("  khớp nhầm:", item)
    return 0 if not misses and not false_hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
