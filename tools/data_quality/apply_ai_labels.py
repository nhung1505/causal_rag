#!/usr/bin/env python3
"""Ghi nhãn AI vào bản sao *_AI.csv (không sửa file gốc chờ người chấm)."""
import csv, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from ai_labels_rules import OVERRIDES, DEFAULT_PENALTY_POINT
from ai_labels_events import LABELS, DEFAULT
D = Path(__file__).resolve().parents[2] / "data_quality" / "review_v1"
RF = ["h_faithful","h_condition_correct","h_effect_correct","h_subject_correct","h_has_conjunction",
      "h_has_disjunction","h_has_exception","h_modality_effect","h_missing_info","h_notes"]
def rw(src, dst, fn):
    rows = list(csv.DictReader(open(D/src, encoding="utf-8-sig")))
    for r in rows: fn(r); r["reviewer"] = "AI-Kiro"
    with open(D/dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows
def rule(r):
    v = OVERRIDES.get(r["review_id"])
    if v is None:
        v = list(DEFAULT_PENALTY_POINT)
        v[5] = "1" if re.search(r"\bhoặc\b|;", r["condition"]) else "0"
    r.update(dict(zip(RF, v)))
def event(r):
    m, ml, sp, n = LABELS.get(r["review_id"], DEFAULT)
    r.update(h_mapping=m, h_modality_lost=ml, h_should_split=sp, h_notes=n)
a = rw("rules_review_sample.csv", "rules_review_sample_AI.csv", rule)
b = rw("events_review_sample.csv", "events_review_sample_AI.csv", event)
print(len(a), len(b), "missing overrides:", [r["review_id"] for r in a if r["review_id"] not in OVERRIDES and not r["h_notes"]])
