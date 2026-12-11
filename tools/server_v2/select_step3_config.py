#!/usr/bin/env python3
"""Chọn cấu hình Bước 3 (max_hops, conjunction) từ kết quả trên dev của check_step10_v2_prepare.py.

Tiêu chí, theo thứ tự: (1) số câu Bước 4 commit đúng trừ số câu commit sai; (2) số câu mà đường 0
hoặc evidence chạm điều luật chuẩn; (3) ít hop hơn; (4) bật conjunction-aware. Chỉ dùng dev, không gọi
LLM. Cấu hình được chọn dùng chung cho causal_path_rag và full_legal_scm trên test.

Dùng: python tools/server_v2/select_step3_config.py --dir data_quality/step3_tuning_dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONFIGS = [(2, "on"), (2, "off"), (3, "on"), (3, "off")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    directory = Path(args.dir)

    table = []
    for hops, conjunction in CONFIGS:
        path = directory / f"h{hops}_{conjunction}.json"
        if not path.exists():
            raise SystemExit(f"Thiếu {path}; chạy bước tune trước.")
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        committed, correct = summary.get("committed", 0), summary.get("committed_correct", 0)
        table.append({
            "max_hops": hops,
            "conjunction": conjunction,
            "samples": summary.get("samples", 0),
            "committed": committed,
            "committed_correct": correct,
            "committed_wrong": committed - correct,
            "retrieved_gold_article": summary.get("retrieved_gold_article", 0),
            "path0_gold_event": summary.get("path0_gold_event", 0),
            "score": correct - (committed - correct),
        })
    best = max(table, key=lambda row: (row["score"], row["retrieved_gold_article"], -row["max_hops"],
                                       row["conjunction"] == "on"))
    print(f"{'max_hops':>8} {'conj':>5} {'n':>4} {'commit':>7} {'đúng':>5} {'sai':>4} {'điều chuẩn':>11} {'điểm':>5}")
    for row in table:
        mark = "  <- chọn" if row is best else ""
        print(f"{row['max_hops']:>8} {row['conjunction']:>5} {row['samples']:>4} {row['committed']:>7} "
              f"{row['committed_correct']:>5} {row['committed_wrong']:>4} {row['retrieved_gold_article']:>11} "
              f"{row['score']:>5}{mark}")
    choice = {
        "max_hops": best["max_hops"],
        "conjunction": best["conjunction"],
        "criterion": "max(commit đúng - commit sai), rồi điều luật chuẩn, rồi ít hop, rồi conjunction on; chỉ dev",
        "table": table,
    }
    output = Path(args.output) if args.output else directory / "choice.json"
    output.write_text(json.dumps(choice, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã ghi {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
