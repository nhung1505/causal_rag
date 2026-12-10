#!/usr/bin/env python3
"""Kiểm định theo cụm chuỗi suy luận cho kết quả so sánh hệ thống.

Benchmark 250 câu dựng trên ít chuỗi sự kiện; nhiều câu hỏi lại cùng một chuỗi nên
không độc lập. Script này gom câu hỏi thành cụm, rồi:
  - bootstrap theo cụm (lấy mẫu lại cụm, giữ nguyên mọi câu trong cụm) -> CI 95%;
  - đổi dấu ngẫu nhiên theo cụm (cluster sign-flip) trên tổng chênh lệch mỗi cụm -> p hai phía;
  - hiệu chỉnh Holm trên toàn bộ phép kiểm định.

Cụm mặc định: chuỗi sự kiện chuẩn (supporting_event_chain). Câu không có chuỗi tuyến tính
(rẽ nhánh/hội tụ) dùng tập supporting_rule_ids làm khóa cụm.
Tùy chọn --cluster bridge: gom theo sự kiện cầu nối (thô hơn, bảo thủ hơn).

Ví dụ:
  python tools/data_quality/cluster_bootstrap.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data" / "blhs_multihop_benchmark_250.json"
BY_SAMPLE = ROOT / "evaluation_results" / "system_level_comparison_v2" / "system_comparison_by_sample.csv"
OUT_DIR = ROOT / "evaluation_results" / "system_level_comparison_v2_cluster"
METRICS = ["decision_accuracy", "answer_token_f1", "answer_rouge_l_f1", "citation_f1"]


def cluster_keys(mode: str) -> dict[str, str]:
    qs = json.loads(BENCH.read_text(encoding="utf-8"))["questions"]
    keys = {}
    for q in qs:
        chain = [e["event_id"] for e in q.get("supporting_event_chain") or []]
        if mode == "bridge" and len(chain) >= 3:
            keys[q["id"]] = "bridge:" + "|".join(chain[1:-1])
        elif chain:
            keys[q["id"]] = "chain:" + "|".join(chain)
        else:
            keys[q["id"]] = "rules:" + "|".join(sorted(map(str, q["supporting_rule_ids"])))
    return keys


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster", choices=["chain", "bridge"], default="chain")
    ap.add_argument("--reference", default="full_legal_scm")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    keys = cluster_keys(args.cluster)
    vals: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with BY_SAMPLE.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            vals[r["method"]][r["id"]] = {m: float(r[m] or 0) for m in METRICS}
    ids = sorted(vals[args.reference])
    assert all(i in keys for i in ids), "id trong kết quả không có trong benchmark"

    clusters: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        clusters[keys[i]].append(i)
    cl = sorted(clusters)
    sizes = sorted((len(v) for v in clusters.values()), reverse=True)
    rng = random.Random(args.seed)

    rows = []
    for comp in [m for m in vals if m != args.reference]:
        for met in METRICS:
            # tổng chênh lệch và số câu của mỗi cụm
            d = {c: sum(vals[args.reference][i][met] - vals[comp][i][met] for i in clusters[c]) for c in cl}
            n = {c: len(clusters[c]) for c in cl}
            delta = sum(d.values()) / len(ids)
            boots = []
            for _ in range(args.n_boot):
                s = [cl[rng.randrange(len(cl))] for _ in cl]
                boots.append(sum(d[c] for c in s) / sum(n[c] for c in s))
            boots.sort()
            lo, hi = boots[int(0.025 * args.n_boot)], boots[int(0.975 * args.n_boot) - 1]
            obs = abs(sum(d.values()))
            nonzero = [d[c] for c in cl if d[c] != 0]
            ext = sum(1 for _ in range(args.n_perm)
                      if abs(sum(x if rng.random() < 0.5 else -x for x in nonzero)) >= obs - 1e-12)
            p = (ext + 1) / (args.n_perm + 1)
            rows.append({"comparator": comp, "metric": met, "delta": delta, "ci95_low": lo, "ci95_high": hi,
                         "p_cluster_signflip": p, "n_clusters_nonzero_diff": len(nonzero)})
    for r, a in zip(rows, holm([r["p_cluster_signflip"] for r in rows])):
        r["p_holm"] = a

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"cluster_{args.cluster}"
    with (OUT_DIR / f"{stem}_significance.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"cluster_mode": args.cluster, "n_questions": len(ids), "n_clusters": len(cl),
            "largest_clusters": sizes[:10], "singleton_clusters": sum(1 for s in sizes if s == 1),
            "reference": args.reference, "n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed,
            "min_attainable_p": round(1 / (args.n_perm + 1), 6)}
    (OUT_DIR / f"{stem}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(meta, ensure_ascii=False))
    print(f"{'so với':24s} {'chỉ số':18s} {'Δ':>7s}  {'CI95':>18s}  {'p':>7s} {'p Holm':>7s}")
    for r in rows:
        print(f"{r['comparator']:24s} {r['metric']:18s} {100*r['delta']:+7.2f}  "
              f"[{100*r['ci95_low']:+6.2f};{100*r['ci95_high']:+6.2f}]  {r['p_cluster_signflip']:7.4f} {r['p_holm']:7.4f}")


if __name__ == "__main__":
    main()
