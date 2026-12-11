#!/usr/bin/env python3
"""Chạy Bước 3 + Bước 4 + cổng commit của Bước 10 (mode full_legal_scm, v2) mà không gọi LLM.

Dùng để (1) kiểm tra đường nối của Bước 10 và (2) chọn cấu hình Bước 3 trên dev trước khi chạy LLM:
mỗi câu gọi SystemBaselineRunner.prepare() và CommonPromptBuilder.build(), rồi đếm số câu Bước 4
được commit, số commit đúng nhãn, và đường 0 của Bước 3 có chạm điều luật / sự kiện chuẩn hay không.

Hai loại tài nguyên:
  --resources proxy (mặc định, chạy được trên máy không có faiss/BGE-M3): bộ nhớ v2 dựng lại bằng
      bản giả TF-IDF băm của lexical_proxy_pipeline.py. Số liệu chỉ để kiểm tra mã.
  --resources real (máy chủ): dùng bộ nhớ Bước 2 thật, ví dụ data/v2/causal_memory_v2.csv.

Ví dụ trên máy chủ, so bốn cấu hình trên dev:
  for h in 2 3; do for c in on off; do
    python tools/experiments_v2/check_step10_v2_prepare.py --resources real --max-hops $h --conjunction $c \
      --limit 0 --output data_quality/step3_tuning_dev_h${h}_${c}.json
  done; done
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "experiments_v2"))

import lexical_proxy_pipeline as proxy  # noqa: E402

BENCH_DEV = ROOT / "data/v2/benchmark/blhs_benchmark_v2_dev.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resources", choices=("proxy", "real"), default="proxy")
    parser.add_argument("--benchmark", default=str(BENCH_DEV))
    parser.add_argument("--memory", default=str(ROOT / "data/v2/causal_memory_v2.csv"))
    parser.add_argument("--causal-index", default=str(ROOT / "data/v2/causal_memory_v2.index"))
    parser.add_argument("--embeddings", default=str(ROOT / "data/v2/causal_memory_v2_embeddings.npy"))
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--conjunction", choices=("on", "off"), default="on")
    parser.add_argument("--limit", type=int, default=20, help="0: toàn bộ")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--output", default="")
    cli = parser.parse_args()

    started = time.time()
    if cli.resources == "proxy":
        proxy.install_stubs()
    step10 = proxy.load_module("step10_prep", ROOT / "10_generate_system_baselines.py")
    questions = {q["id"]: q for q in json.loads(Path(cli.benchmark).read_text(encoding="utf-8"))["questions"]}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if cli.resources == "proxy":
            step2 = proxy.load_module("step2_prep", ROOT / "2_build_causal_memory.py")
            memory = proxy.build_memory(step2, tmp_dir)
            paths = (memory["memory.csv"], memory["memory.index"], memory["embeddings.npy"])
            # TF-IDF băm cho cosine thấp hơn BGE-M3; bỏ ngưỡng để luôn có seed.
            thresholds = ["--min-event-score", "0", "--min-rule-score", "0"]
        else:
            paths = (cli.memory, cli.causal_index, cli.embeddings)
            thresholds = []
        sys.argv = [
            "10_generate_system_baselines.py", "--mode", "full_legal_scm", "--benchmark", cli.benchmark,
            "--graph", str(proxy.GRAPH), "--memory", paths[0], "--causal-index", paths[1],
            "--embeddings", paths[2], "--rules", str(proxy.RULES), "--scm-factual-context", "query_grounded",
            "--max-hops", str(cli.max_hops), *thresholds,
            *(["--conjunction-aware-retrieval"] if cli.conjunction == "on" else []),
            "--output", str(tmp_dir / "out" / "pred.json"), "--work-dir", str(tmp_dir / "work"),
        ]
        args = step10.parse_args()
        step10.resolve_input_paths(args)
        step10.resolve_label_semantics(args)
        step10.derive_output_paths(args)
        step10.validate_args(args)
        payload = step10.configuration_payload(args)
        print("label_semantics:", args.label_semantics, "| max_hops:", args.max_hops)
        print("khóa fingerprint của v2:", {k: payload[k] for k in ("label_semantics", "scm_factual_context",
                                                                     "conjunction_aware_retrieval") if k in payload})
        _, samples, _ = step10.load_samples(Path(args.benchmark), start_index=cli.start_index,
                                            limit=cli.limit or None)
        runner = step10.SystemBaselineRunner(args)

        stats = collections.Counter()
        statuses = collections.Counter()
        by_type = collections.defaultdict(collections.Counter)
        rows = []
        for index, sample in enumerate(samples, start=1):
            q = questions[sample.sample_id]
            with contextlib.redirect_stdout(io.StringIO()):
                prepared = runner.prepare(sample)
            _, user_prompt, _ = runner.prompt_builder.build(
                sample=sample, prepared=prepared, max_context_chars=args.max_context_chars)
            meta = prepared.preparation_metadata
            retrieval_config = prepared.retrieval_payload.get("configuration") or {}
            step4_config = prepared.verification_payload.get("configuration") or {}
            gold_events = {e["event_id"] for e in q.get("supporting_event_chain") or []}
            gold_articles = set(q.get("supporting_article_ids") or [])
            path_events = set(prepared.retrieval_payload.get("selected_path_event_ids") or [])
            path_articles = set(prepared.retrieval_payload.get("retrieved_article_ids") or [])
            committed = bool(meta.get("verifier_commit"))
            correct = committed and prepared.authoritative_decision == q["expected_label"]
            row = {
                "id": sample.sample_id, "question_type": q["question_type"], "expected_label": q["expected_label"],
                "committed": committed, "correct": correct, "decision": prepared.authoritative_decision,
                "guard_status": (meta.get("scm_guard") or {}).get("status"),
                "path0_gold_event": bool(path_events & gold_events),
                "path0_gold_outcome": bool(q.get("supporting_event_chain"))
                and q["supporting_event_chain"][-1]["event_id"] in path_events,
                "retrieved_gold_article": bool(path_articles & gold_articles),
            }
            rows.append(row)
            stats["samples"] += 1
            stats["step3_conjunction_aware"] += bool(retrieval_config.get("conjunction_aware"))
            stats["step4_query_grounded"] += step4_config.get("factual_context_mode") == "query_grounded"
            stats["committed"] += committed
            stats["committed_correct"] += correct
            stats["path0_gold_event"] += row["path0_gold_event"]
            stats["path0_gold_outcome"] += row["path0_gold_outcome"]
            stats["retrieved_gold_article"] += row["retrieved_gold_article"]
            stats["prompt_has_authoritative"] += "AUTHORITATIVE_DECISION: NONE" not in user_prompt
            stats["context_has_co_conditions"] += "co-conditions=" in user_prompt
            statuses[row["guard_status"]] += 1
            by_type[q["question_type"]]["n"] += 1
            by_type[q["question_type"]]["commit"] += committed
            by_type[q["question_type"]]["correct"] += correct
            if index % 20 == 0:
                print(f"  {index}/{len(samples)} ({time.time() - started:.0f}s)", flush=True)

    print(dict(stats))
    print("Trạng thái cổng:", dict(statuses.most_common()))
    for name in sorted(by_type):
        c = by_type[name]
        print(f"  {name:<20} n={c['n']:>3} commit={c['commit']:>3} đúng={c['correct']:>3}")
    print(f"Thời gian: {time.time() - started:.0f}s")
    expected_conj = stats["samples"] if cli.conjunction == "on" else 0
    ok = (stats["step3_conjunction_aware"] == expected_conj and stats["step4_query_grounded"] == stats["samples"]
          and stats["prompt_has_authoritative"] == stats["committed"])
    print("Kết quả:", "đường nối đúng" if ok else "có lỗi đường nối")
    if cli.output:
        Path(cli.output).parent.mkdir(parents=True, exist_ok=True)
        Path(cli.output).write_text(json.dumps({
            "resources": cli.resources, "max_hops": cli.max_hops, "conjunction": cli.conjunction,
            "summary": dict(stats), "guard_status": dict(statuses), "rows": rows,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
