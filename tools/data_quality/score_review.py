#!/usr/bin/env python3
"""Tính số liệu chất lượng từ file rà soát đã chấm (Việc 4).

Ví dụ:
  python tools/data_quality/score_review.py
  # hai người chấm (tính thêm Cohen's kappa):
  python tools/data_quality/score_review.py \
      --rules data_quality/review_v1/rules_A.csv --rules-b data_quality/review_v1/rules_B.csv \
      --events data_quality/review_v1/events_A.csv --events-b data_quality/review_v1/events_B.csv

Độ chính xác toàn bộ được tính có trọng số theo kích thước tầng (strata_sizes trong
sample_manifest.json), vì phần chung của BLHS được lấy mẫu dày hơn tỉ lệ.
Dòng chưa chấm (ô h_* trống) bị bỏ qua và được đếm riêng.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data_quality" / "review_v1"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def stratified(rows: list[dict], col: str, pos: set[str], sizes: dict[str, int]) -> dict:
    """Tỉ lệ có trọng số theo tầng + khoảng tin cậy (xấp xỉ chuẩn cho ước lượng phân tầng)."""
    by = defaultdict(list)
    for r in rows:
        if r.get(col):
            by[r["stratum"]].append(1 if r[col].lower() in pos else 0)
    total = sum(sizes.get(s, 0) for s in by)
    est, var, per = 0.0, 0.0, {}
    for s, xs in by.items():
        n, k = len(xs), sum(xs)
        p = k / n
        w = sizes.get(s, 0) / total if total else 0
        est += w * p
        N = sizes.get(s, n)
        fpc = (N - n) / (N - 1) if N > 1 else 0  # hiệu chỉnh quần thể hữu hạn
        var += w * w * (p * (1 - p) / max(n - 1, 1)) * fpc
        lo, hi = wilson(k, n)
        per[s] = {"n": n, "k": k, "rate": round(p, 4), "wilson95": [round(lo, 4), round(hi, 4)]}
    se = math.sqrt(var)
    n_all = sum(len(v) for v in by.values())
    k_all = sum(sum(v) for v in by.values())
    return {
        "n_labeled": n_all,
        "unweighted_rate": round(k_all / n_all, 4) if n_all else None,
        "weighted_rate": round(est, 4) if n_all else None,
        "weighted_ci95": [round(max(0, est - 1.96 * se), 4), round(min(1, est + 1.96 * se), 4)] if n_all else None,
        "by_stratum": per,
    }


def simple(rows: list[dict], col: str, pos: set[str], group: str | None = None) -> dict:
    lab = [r for r in rows if r.get(col)]
    k = sum(1 for r in lab if r[col].lower() in pos)
    lo, hi = wilson(k, len(lab))
    out = {"n_labeled": len(lab), "k": k, "rate": round(k / len(lab), 4) if lab else None,
           "wilson95": [round(lo, 4), round(hi, 4)] if lab else None}
    if group:
        g = defaultdict(list)
        for r in lab:
            g[r[group]].append(r[col].lower() in pos)
        out["by_" + group] = {key: {"n": len(v), "rate": round(sum(v) / len(v), 4)} for key, v in sorted(g.items())}
    return out


def kappa(a: list[dict], b: list[dict], col: str) -> dict:
    bm = {r["review_id"]: r.get(col, "").lower() for r in b}
    pairs = [(r.get(col, "").lower(), bm.get(r["review_id"], "")) for r in a]
    pairs = [(x, y) for x, y in pairs if x and y]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "kappa": None}
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    k = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "observed_agreement": round(po, 4), "kappa": round(k, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", type=Path, default=DIR / "rules_review_sample.csv")
    ap.add_argument("--events", type=Path, default=DIR / "events_review_sample.csv")
    ap.add_argument("--rules-b", type=Path, help="Bản chấm của người thứ hai (quy tắc)")
    ap.add_argument("--events-b", type=Path, help="Bản chấm của người thứ hai (sự kiện)")
    ap.add_argument("--manifest", type=Path, default=DIR / "sample_manifest.json")
    ap.add_argument("--out", type=Path, default=DIR / "review_scores.json")
    args = ap.parse_args()

    sizes = json.loads(args.manifest.read_text(encoding="utf-8"))["rules_sample"]["strata_sizes"]
    rules, events = read(args.rules), read(args.events)

    yes = {"1"}
    rep = {
        "rules": {
            "n_rows": len(rules),
            "n_unlabeled_faithful": sum(1 for r in rules if not r.get("h_faithful")),
            "faithful": stratified(rules, "h_faithful", yes, sizes),
            "condition_fully_correct": stratified(rules, "h_condition_correct", yes, sizes),
            "effect_fully_correct": stratified(rules, "h_effect_correct", yes, sizes),
            "has_conjunction": stratified(rules, "h_has_conjunction", yes, sizes),
            "has_disjunction": stratified(rules, "h_has_disjunction", yes, sizes),
            "has_exception": stratified(rules, "h_has_exception", yes, sizes),
            "missing_info": stratified(rules, "h_missing_info", yes, sizes),
            "modality_effect_distribution": dict(Counter(r["h_modality_effect"].upper() for r in rules if r.get("h_modality_effect"))),
            # độ chính xác của bộ dò từ khóa so với nhãn người
            "auto_or_vs_human": dict(Counter(f"auto={r.get('auto_has_or_cond')},human={r.get('h_has_disjunction')}" for r in rules if r.get("h_has_disjunction"))),
            "auto_and_vs_human": dict(Counter(f"auto={r.get('auto_has_and_cond')},human={r.get('h_has_conjunction')}" for r in rules if r.get("h_has_conjunction"))),
        },
        "events": {
            "n_rows": len(events),
            "n_unlabeled": sum(1 for r in events if not r.get("h_mapping")),
            "mapping_correct": simple(events, "h_mapping", {"correct"}, group="tier"),
            "mapping_distribution": dict(Counter(r["h_mapping"].upper() for r in events if r.get("h_mapping"))),
            "modality_lost": simple(events, "h_modality_lost", yes, group="tier"),
            "should_split": simple(events, "h_should_split", yes, group="tier"),
        },
        "notes": [
            "rules.*.weighted_rate: có trọng số theo strata_sizes (dùng số này khi báo cáo cho toàn bộ 2.884 quy tắc).",
            "events.mapping_correct: KHÔNG có trọng số; tầng T1/T2 được lấy dày có chủ đích, nên chỉ báo cáo theo từng tầng.",
        ],
    }
    if args.rules_b:
        rb = read(args.rules_b)
        rep["agreement_rules"] = {c: kappa(rules, rb, c) for c in
                                  ("h_faithful", "h_condition_correct", "h_effect_correct",
                                   "h_has_conjunction", "h_has_disjunction", "h_modality_effect")}
    if args.events_b:
        eb = read(args.events_b)
        rep["agreement_events"] = {c: kappa(events, eb, c) for c in ("h_mapping", "h_modality_lost", "h_should_split")}

    args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    r = rep["rules"]["faithful"]
    print(f"Quy tắc đã chấm: {r['n_labeled']}/{len(rules)}")
    if r["n_labeled"]:
        print(f"  Độ trung thực (có trọng số): {r['weighted_rate']:.2%}  CI95 {r['weighted_ci95']}")
    e = rep["events"]["mapping_correct"]
    print(f"Sự kiện đã chấm: {e['n_labeled']}/{len(events)}")
    if e["n_labeled"]:
        print(f"  Ánh xạ đúng (không trọng số): {e['rate']:.2%}  theo tầng: {e['by_tier']}")
    print(f"Chi tiết: {args.out}")


if __name__ == "__main__":
    main()
