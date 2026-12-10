#!/usr/bin/env python3
"""Kiểm tra Bước 4 (seed_only) cho output giống hệt bản đã commit trên 250 câu v1 đã lưu.

Với mỗi câu trong data/baselines/full_legal_scm_qwen3_8b_predictions.json:
  1. dựng lại retrieval result của Bước 3 từ trường `retrieval` đã lưu;
  2. chạy Bước 4 ở bản git (mặc định HEAD) và bản trong thư mục làm việc, cùng tham số như Bước 10;
  3. so sánh toàn bộ output (JSON) của hai bản;
  4. đếm số câu có quyết định trùng với quyết định Bước 4 đã lưu (verifier_original_*), để tham khảo.

Chạy: .venv-v2/bin/python tools/experiments_v2/check_step4_v1_regression.py [--limit N] [--rev HEAD]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PREDICTIONS = ROOT / "data" / "baselines" / "full_legal_scm_qwen3_8b_predictions.json"
GRAPH = ROOT / "data" / "legal_causal_knowledge_graph.graphml"
MEMORY = ROOT / "data" / "causal_memory.csv"
RULES = ROOT / "data" / "blhs_rules_final_all_normalized.json"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def reconstruct_retrieval(prediction: dict) -> dict:
    retrieval = prediction["retrieval"]
    return {
        "query": prediction["question"],
        "configuration": retrieval.get("configuration") or {},
        "retrieved_events": retrieval.get("retrieved_events") or [],
        "direct_rule_hits": retrieval.get("direct_rule_hits") or [],
        "causal_paths": retrieval.get("causal_paths") or [],
        "evidence": retrieval.get("retrieved_rules") or [],
        "statistics": retrieval.get("statistics") or {},
    }


class Step4Runner:
    def __init__(self, module, first_retrieval_path: Path, run_kwargs: dict) -> None:
        self.module = module
        with contextlib.redirect_stdout(io.StringIO()):
            self.store = module.CounterfactualResourceStore(
                graph_path=str(GRAPH),
                memory_path=str(MEMORY),
                retrieval_result_path=str(first_retrieval_path),
                rules_path=str(RULES),
                enable_semantic_mapping=False,
            )
        self.pipeline = module.CounterfactualVerificationPipeline(self.store)
        self.run_kwargs = run_kwargs

    def run(self, retrieval: dict) -> dict:
        self.store.retrieval_result = retrieval
        with contextlib.redirect_stdout(io.StringIO()):
            self.store._validate_retrieval_result()
            result = self.pipeline.run(**self.run_kwargs)
        return self.module.json_serializable(asdict(result))


def first_difference(a, b, path="") -> str:
    if type(a) is not type(b):
        return f"{path}: kiểu {type(a).__name__} khác {type(b).__name__}"
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}.{key}: chỉ có ở một bản"
            diff = first_difference(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: độ dài {len(a)} khác {len(b)}"
        for index, (x, y) in enumerate(zip(a, b)):
            diff = first_difference(x, y, f"{path}[{index}]")
            if diff:
                return diff
        return ""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return ""
    return "" if a == b else f"{path}: {a!r} khác {b!r}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rev", default="HEAD", help="Bản git dùng làm chuẩn")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    payload = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    config = payload["metadata"]["configuration"]
    predictions = [p for p in payload["predictions"] if not p.get("error")]
    if args.limit:
        predictions = predictions[: args.limit]
    run_kwargs = dict(
        counterfactual_mode="structural_scm",
        max_cf_hops=config["max_cf_hops"],
        max_cf_paths=config["max_cf_paths"],
        verified_top_k=config["verified_top_k"],
        keep_threshold=config["keep_threshold"],
        reject_threshold=config["reject_threshold"],
        allow_primary_path_switch=bool(config["allow_verified_context_rerank"]),
        factual_context_mode="seed_only",  # bản cũ bỏ qua tham số này qua **_
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        old_source = subprocess.run(
            ["git", "show", f"{args.rev}:4_counterfactual_verification.py"],
            cwd=ROOT, check=True, capture_output=True,
        ).stdout
        old_path = tmp_dir / "step4_reference.py"
        old_path.write_bytes(old_source)
        first_path = tmp_dir / "retrieval_0.json"
        first_path.write_text(json.dumps(reconstruct_retrieval(predictions[0]), ensure_ascii=False), encoding="utf-8")

        old = Step4Runner(load_module("step4_reference", old_path), first_path, run_kwargs)
        new = Step4Runner(load_module("step4_current", ROOT / "4_counterfactual_verification.py"), first_path, run_kwargs)

        identical, saved_match, rows = 0, 0, []
        started = time.time()
        for index, prediction in enumerate(predictions, start=1):
            retrieval = reconstruct_retrieval(prediction)
            out_old = old.run(json.loads(json.dumps(retrieval)))
            out_new = new.run(json.loads(json.dumps(retrieval)))
            diff = first_difference(out_old, out_new)
            identical += not diff
            saved = prediction.get("verification") or {}
            same_as_saved = (
                out_new["final_decision"] == saved.get("verifier_original_final_decision")
                and abs(float(out_new["decision_score"]) - float(saved.get("verifier_original_decision_score") or 0.0)) < 1e-9
            )
            saved_match += same_as_saved
            rows.append({"id": prediction["id"], "identical": not diff, "difference": diff,
                         "matches_saved_decision": same_as_saved})
            if index % 50 == 0:
                print(f"  {index}/{len(predictions)} ({time.time() - started:.0f}s)", flush=True)

    n = len(predictions)
    print(f"Câu kiểm tra: {n}")
    print(f"Output Bước 4 giống hệt bản {args.rev}: {identical}/{n}")
    print(f"Quyết định trùng quyết định đã lưu trên máy chủ: {saved_match}/{n}")
    for row in [r for r in rows if not r["identical"]][:5]:
        print("  khác:", row["id"], row["difference"][:200])
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"n": n, "identical": identical, "saved_match": saved_match,
                                                 "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if identical == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
