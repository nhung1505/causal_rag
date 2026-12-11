#!/usr/bin/env python3
"""Kiểm tra Bước 10 vẫn tái lập đúng các lần chạy v1 đã lưu.

So sánh với các file data/baselines/*_predictions.json:
  * mã băm prompt hệ thống v1 phải trùng system_prompt_sha256 đã lưu;
  * configuration_fingerprint tính lại từ cấu hình đã lưu phải trùng giá trị đã lưu;
  * prompt_version và generation_contract_version của v1 không đổi.

Chạy: .venv-v2/bin/python tools/experiments_v2/check_step10_v1_invariants.py
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_step10():
    spec = importlib.util.spec_from_file_location("step10", ROOT / "10_generate_system_baselines.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step10"] = module
    spec.loader.exec_module(module)
    return module


def guard_matches(step10, config: dict, predictions: list) -> bool:
    """Tính lại cổng commit từ output Bước 4 đã lưu; phải trùng runner_scm_guard đã lưu."""

    mismatches = 0
    for prediction in predictions:
        saved = prediction.get("verification") or {}
        if prediction.get("error") or "runner_scm_guard" not in saved:
            continue
        verification = dict(saved)
        # build_prediction ghi đè final_decision/decision_score bằng quyết định sau cổng.
        verification["final_decision"] = saved.get("verifier_original_final_decision")
        verification["decision_score"] = saved.get("verifier_original_decision_score")
        paths = (prediction.get("retrieval") or {}).get("causal_paths") or []
        guard = step10.detect_scm_guard(
            verification,
            allow_fallback=config["allow_scm_fallback"],
            allow_context_rerank=config["allow_verified_context_rerank"],
            valid_path_ids=[i for i, item in enumerate(paths) if isinstance(item, dict)],
            commit_threshold=config["scm_commit_threshold"],
            grounding_threshold=config["scm_grounding_threshold"],
        )
        if json.dumps(guard, sort_keys=True) != json.dumps(saved["runner_scm_guard"], sort_keys=True):
            mismatches += 1
    if mismatches:
        print(f"  cổng commit lệch ở {mismatches} câu")
    return not mismatches


def main() -> int:
    step10 = load_step10()
    v1_prompt = getattr(step10, "SYSTEM_PROMPTS", {}).get("v1", step10.COMMON_SYSTEM_PROMPT)
    v1_prompt_version = getattr(step10, "PROMPT_VERSIONS", {}).get("v1", step10.PROMPT_VERSION)
    v1_contract = getattr(step10, "GENERATION_CONTRACT_VERSIONS", {}).get("v1", step10.GENERATION_CONTRACT_VERSION)
    failures = 0
    files = sorted(glob.glob(str(ROOT / "data" / "baselines" / "*_predictions.json")))
    if not files:
        print("Không tìm thấy lần chạy v1 nào trong data/baselines/.")
        return 1
    for path in files:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        meta = payload["metadata"]
        first = payload["predictions"][0]
        saved_sha = first["generation"]["prompt_metadata"]["system_prompt_sha256"]
        args = argparse.Namespace(**meta["configuration"])
        if hasattr(step10, "LABEL_SEMANTICS_CHOICES"):
            args.label_semantics = "v1"
            args.scm_factual_context = "seed_only"
        checks = {
            "system_prompt_sha256": step10.sha256_text(v1_prompt) == saved_sha,
            "configuration_fingerprint": step10.configuration_fingerprint(args) == meta["configuration_fingerprint"],
            "prompt_version": v1_prompt_version == meta["prompt_version"],
            "generation_contract_version": v1_contract == meta["generation_contract_version"],
        }
        if meta["configuration"].get("mode") == "full_legal_scm":
            checks["scm_guard"] = guard_matches(step10, meta["configuration"], payload["predictions"])
        ok = all(checks.values())
        failures += not ok
        print(("OK  " if ok else "FAIL"), Path(path).name, {k: v for k, v in checks.items() if not v} or "")
    print("Kết quả:", "giữ nguyên v1" if not failures else f"{failures} file lệch")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
