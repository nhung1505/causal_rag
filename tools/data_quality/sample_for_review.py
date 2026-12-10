#!/usr/bin/env python3
"""Lấy mẫu quy tắc và cặp chuẩn hóa sự kiện để rà soát thủ công (Việc 4).

Tạo hai file CSV (UTF-8 có BOM để mở bằng Excel/Google Sheets):
  - rules_review_sample.csv : mẫu quy tắc, phân tầng theo nhóm điều luật
  - events_review_sample.csv: mẫu lần xuất hiện điều kiện/hệ quả -> sự kiện chuẩn hóa

Các cột auto_* là gợi ý máy tính sẵn; các cột h_* để người rà soát điền.
Hướng dẫn chấm: tools/data_quality/REVIEW_GUIDELINES.md

Ví dụ:
  python tools/data_quality/sample_for_review.py --n-rules 150 --n-events 100 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES = ROOT / "data" / "blhs_rules_final_all_normalized.json"
DEFAULT_OUT = ROOT / "data_quality" / "review_v1"

# Các nhóm điều luật dùng để phân tầng (theo cấu trúc BLHS)
STRATA = [
    ("P1_nguyen_tac_toi_pham", 1, 50),       # Phần chung: nguyên tắc, tội phạm, loại trừ TNHS
    ("P2_hinh_phat_quyet_dinh", 51, 89),     # Hình phạt, quyết định hình phạt, miễn, xóa án tích
    ("P3_phap_nhan_va_khac", 90, 107),       # (Chương XII, hiện thiếu dữ liệu)
    ("S1_toi_108_200", 108, 200),            # Phần các tội phạm
    ("S2_toi_201_300", 201, 300),
    ("S3_toi_301_426", 301, 426),
]

AND_RE = re.compile(r"\b(và|đồng thời|kèm theo)\b", re.IGNORECASE)
OR_RE = re.compile(r"\bhoặc\b", re.IGNORECASE)
LIST_RE = re.compile(r"[;:]|\b[a-đ]\)")
MODAL_RE = re.compile(r"\b(có thể|được|phải|bị|không được|không phải)\b", re.IGNORECASE)
POSSIBLE_RE = re.compile(r"\bcó thể\b", re.IGNORECASE)


def load_rules(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = next(v for v in data.values() if isinstance(v, list))
    return data


def stratum_of(article_id) -> str:
    try:
        a = int(article_id)
    except (TypeError, ValueError):
        return "UNKNOWN"
    for name, lo, hi in STRATA:
        if lo <= a <= hi:
            return name
    return "UNKNOWN"


def allocate(sizes: dict[str, int], n: int, min_per: int = 10) -> dict[str, int]:
    """Phân bổ n mẫu theo tỉ lệ, mỗi tầng tối thiểu min_per (nếu đủ phần tử)."""
    total = sum(sizes.values())
    alloc = {k: min(v, max(min_per, round(n * v / total))) for k, v in sizes.items() if v}
    # chỉnh cho tổng đúng bằng n
    keys = sorted(alloc, key=lambda k: sizes[k], reverse=True)
    i = 0
    while sum(alloc.values()) > n and i < 10_000:
        k = keys[i % len(keys)]
        if alloc[k] > min(min_per, sizes[k]):
            alloc[k] -= 1
        i += 1
    i = 0
    while sum(alloc.values()) < n and i < 10_000:
        k = keys[i % len(keys)]
        if alloc[k] < sizes[k]:
            alloc[k] += 1
        i += 1
    return alloc


def auto_flags(text: str) -> dict[str, str]:
    return {
        "auto_has_and": "1" if AND_RE.search(text) else "0",
        "auto_has_or": "1" if OR_RE.search(text) else "0",
        "auto_has_list": "1" if LIST_RE.search(text) else "0",
        "auto_possible_modal": "1" if POSSIBLE_RE.search(text) else "0",
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sample_rules(rules: list[dict], n: int, rng: random.Random, min_per: int) -> tuple[list[dict], dict]:
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for r in rules:
        by_stratum[stratum_of(r["article_id"])].append(r)
    sizes = {k: len(v) for k, v in by_stratum.items()}
    alloc = allocate(sizes, n, min_per)
    out = []
    for s in sorted(alloc):
        pool = sorted(by_stratum[s], key=lambda r: r["index"])
        for r in rng.sample(pool, alloc[s]):
            row = {
                "review_id": f"R{len(out) + 1:03d}",
                "stratum": s,
                "rule_index": r["index"],
                "article_id": r["article_id"],
                "article_title": r.get("article_title", ""),
                "article_content": r.get("content", ""),
                "quality_status": r.get("quality_status", ""),
                "legal_subject": r.get("legal_subject", ""),
                "condition": r["condition"],
                "effect": r["effect"],
                "rule_text": r.get("rule_text", ""),
                "condition_event_name": r.get("condition_event_name", ""),
                "effect_event_name": r.get("effect_event_name", ""),
                "condition_modality": r.get("condition_event_modality", ""),
                "effect_modality": r.get("effect_event_modality", ""),
            }
            row.update({f"{k}_cond": v for k, v in auto_flags(r["condition"]).items()})
            row["auto_possible_modal_effect"] = auto_flags(r["effect"])["auto_possible_modal"]
            out.append(row)
    rng.shuffle(out)  # tránh người chấm thấy theo thứ tự tầng
    for i, row in enumerate(out, 1):
        row["review_id"] = f"R{i:03d}"
    return out, {"strata_sizes": sizes, "allocation": alloc}


def sample_events(rules: list[dict], n: int, rng: random.Random) -> tuple[list[dict], dict]:
    # Mỗi lần xuất hiện = (quy tắc, vai trò, văn bản gốc, sự kiện chuẩn hóa)
    mentions = []
    variants: dict[str, set[str]] = defaultdict(set)
    for r in rules:
        for role, text_key, ev_key, name_key, orig_key, mod_key in (
            ("CONDITION", "condition", "condition_event", "condition_event_name",
             "condition_event_original", "condition_event_modality"),
            ("EFFECT", "effect", "effect_event", "effect_event_name",
             "effect_event_original", "effect_event_modality"),
        ):
            m = {
                "rule_index": r["index"],
                "article_id": r["article_id"],
                "role": role,
                "surface_text": r[text_key],
                "event_id": r[ev_key],
                "event_name": r.get(name_key, ""),
                "event_id_before_synonym_merge": r.get(orig_key, ""),
                "modality": r.get(mod_key, ""),
            }
            m["merged_by_synonym_step"] = "1" if m["event_id_before_synonym_merge"] not in ("", m["event_id"]) else "0"
            mentions.append(m)
            variants[m["event_id"]].add(m["surface_text"].strip().lower())

    # Ba tầng (không giao nhau), ưu tiên các ca dễ sai
    merged = [m for m in mentions if m["merged_by_synonym_step"] == "1"]
    multi = [m for m in mentions if m["merged_by_synonym_step"] == "0" and len(variants[m["event_id"]]) >= 3]
    rest = [m for m in mentions if m["merged_by_synonym_step"] == "0" and len(variants[m["event_id"]]) < 3]
    plan = {"T1_synonym_merged": (merged, round(n * 0.4)),
            "T2_event_with_3plus_variants": (multi, round(n * 0.3))}
    plan["T3_random_other"] = (rest, n - sum(k for _, k in plan.values()))

    out, used_keys = [], set()
    carry = 0
    for tier, (pool, k) in plan.items():
        k += carry  # bù phần thiếu của tầng trước
        # mỗi sự kiện tối đa 2 lần để mẫu đa dạng
        pool = sorted(pool, key=lambda m: (m["rule_index"], m["role"]))
        rng.shuffle(pool)
        per_event = Counter()
        for m in pool:
            if len([o for o in out if o["tier"] == tier]) >= k:
                break
            key = (m["rule_index"], m["role"])
            if key in used_keys or per_event[m["event_id"]] >= 2:
                continue
            used_keys.add(key)
            per_event[m["event_id"]] += 1
            others = sorted(variants[m["event_id"]] - {m["surface_text"].strip().lower()})
            rng.shuffle(others)
            row = dict(m)
            row.update({
                "tier": tier,
                "n_surface_variants": len(variants[m["event_id"]]),
                "other_variants_sample": " || ".join(others[:4]),
            })
            row.update(auto_flags(m["surface_text"]))
            out.append(row)
        carry = k - len([o for o in out if o["tier"] == tier])
    rng.shuffle(out)
    for i, row in enumerate(out, 1):
        row["review_id"] = f"E{i:03d}"
    return out, {tier: {"pool": len(p), "target": k} for tier, (p, k) in plan.items()}


RULE_FIELDS = [
    "review_id", "stratum", "rule_index", "article_id", "article_title", "quality_status",
    "legal_subject", "condition", "effect", "rule_text",
    "condition_event_name", "effect_event_name", "condition_modality", "effect_modality",
    "auto_has_and_cond", "auto_has_or_cond", "auto_has_list_cond", "auto_possible_modal_cond",
    "auto_possible_modal_effect",
    # cột người rà soát điền
    "h_faithful", "h_condition_correct", "h_effect_correct", "h_subject_correct",
    "h_has_conjunction", "h_has_disjunction", "h_has_exception",
    "h_modality_effect", "h_missing_info", "h_notes", "reviewer",
    "article_content",
]
EVENT_FIELDS = [
    "review_id", "tier", "rule_index", "article_id", "role", "surface_text",
    "event_name", "event_id", "event_id_before_synonym_merge", "merged_by_synonym_step",
    "modality", "n_surface_variants", "other_variants_sample",
    "auto_has_and", "auto_has_or", "auto_possible_modal",
    # cột người rà soát điền
    "h_mapping", "h_modality_lost", "h_should_split", "h_notes", "reviewer",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-rules", type=int, default=150)
    ap.add_argument("--n-events", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-per-stratum", type=int, default=25,
                    help="Số mẫu tối thiểu mỗi tầng; phần chung được lấy dày hơn tỉ lệ, khi báo cáo cần trọng số theo strata_sizes")
    ap.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè file mẫu đã có")
    args = ap.parse_args()

    rules_csv = args.out_dir / "rules_review_sample.csv"
    events_csv = args.out_dir / "events_review_sample.csv"
    for p in (rules_csv, events_csv):
        if p.exists() and not args.overwrite:
            raise SystemExit(f"{p} đã tồn tại (có thể đã có nhãn của người rà soát). Dùng --overwrite nếu chắc chắn.")

    raw = args.rules.read_bytes()
    rules = load_rules(args.rules)
    rng = random.Random(args.seed)
    rule_rows, rule_meta = sample_rules(rules, args.n_rules, rng, args.min_per_stratum)
    event_rows, event_meta = sample_events(rules, args.n_events, rng)

    write_csv(rules_csv, rule_rows, RULE_FIELDS)
    write_csv(events_csv, event_rows, EVENT_FIELDS)
    manifest = {
        "source_rules": str(args.rules.relative_to(ROOT)) if args.rules.is_relative_to(ROOT) else str(args.rules),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "n_rules_total": len(rules),
        "seed": args.seed,
        "rules_sample": {"n": len(rule_rows), "min_per_stratum": args.min_per_stratum, **rule_meta},
        "events_sample": {"n": len(event_rows), "tiers": event_meta},
        "guidelines": "tools/data_quality/REVIEW_GUIDELINES.md",
    }
    (args.out_dir / "sample_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\nĐã ghi:\n  {rules_csv}\n  {events_csv}")


if __name__ == "__main__":
    main()
