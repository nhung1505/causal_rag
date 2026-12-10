#!/usr/bin/env python3
"""So sánh benchmark cũ (250 câu) và benchmark v2 theo các tiêu chí của phần đánh giá dữ liệu."""
from __future__ import annotations

import collections
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "data" / "blhs_multihop_benchmark_250.json"
NEW = ROOT / "data" / "v2" / "benchmark" / "blhs_benchmark_v2.json"


LABEL = {"YES": "SUPPORTED", "SUPPORTED_BRANCH": "SUPPORTED", "SUPPORTED_CONVERGENCE": "SUPPORTED",
         "NO_DIRECT_EDGE": "REJECT_DIRECT_CLAIM"}


def norm(s):
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[“”\"'‘’()\[\]:;,.!?]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def stats(path: Path, given_key=None):
    qs = json.loads(path.read_text(encoding="utf-8"))["questions"]
    chains = collections.Counter()
    leak_any, leak_two, cross = 0, 0, 0
    for q in qs:
        ev = q.get("evaluation", {})
        p = ev.get("gold_path") or []
        sig = tuple((x["source_event_id"], x["target_event_id"]) for x in p) or tuple(e["event_id"] for e in q.get("supporting_event_chain", []))
        chains[sig] += 1
        names = [e["event_name"] for e in q.get("supporting_event_chain", [])]
        gs = ev.get("gold_spec") or {}
        given = set(gs.get("facts", [])) | set(gs.get("unknown", [])) | set(gs.get("do", {}))
        ids = [e["event_id"] for e in q.get("supporting_event_chain", [])]
        inner = [n for i, n in zip(ids[1:-1], names[1:-1]) if i not in given and len(n) > 12]
        text = norm(q["question"])
        if any(norm(n) in text for n in inner):
            leak_any += 1
        if sum(norm(n) in text for i, n in zip(ids, names) if i not in given and len(n) > 12) >= 2:
            leak_two += 1
        arts = {x["article_id"] for x in p} or set(q.get("supporting_article_ids", []))
        cross += len(arts) >= 2
    tmpl = collections.Counter(" ".join(re.sub(r"“[^”]*”", "X", q["question"]).split()[:7]) for q in qs)
    return {
        "questions": len(qs),
        "distinct_reasoning_chains": len(chains),
        "max_questions_per_chain": max(chains.values()),
        "labels": dict(collections.Counter(LABEL.get(q.get("expected_label"), q.get("expected_label")) for q in qs)),
        "articles_covered": len({a for q in qs for a in q.get("supporting_article_ids", [])}),
        "questions_spanning_2plus_articles": cross,
        "questions_naming_an_intermediate_gold_event": leak_any,
        "questions_naming_2plus_gold_events_not_given_as_facts": leak_two,
        "question_types": len({q["question_type"] for q in qs}),
        "intervention_questions": sum(1 for q in qs if (q.get("evaluation", {}).get("gold_spec") or {}).get("do")
                                      or "bỏ qua" in q["question"]),
        "distinct_opening_templates": len(tmpl),
    }


def main():
    rep = {"old_v1_250": stats(OLD), "new_v2": stats(NEW)}
    out = NEW.with_name("benchmark_v1_vs_v2.json")
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = list(rep["new_v2"])
    for k in keys:
        print(f"{k:55s} {str(rep['old_v1_250'][k]):>32s} {str(rep['new_v2'][k]):>40s}")


if __name__ == "__main__":
    main()
