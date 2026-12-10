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
        ok = all(checks.values())
        failures += not ok
        print(("OK  " if ok else "FAIL"), Path(path).name, {k: v for k, v in checks.items() if not v} or "")
    print("Kết quả:", "giữ nguyên v1" if not failures else f"{failures} file lệch")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
