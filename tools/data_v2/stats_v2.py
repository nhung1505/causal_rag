#!/usr/bin/env python3
"""Thống kê v1 so với v2: lỗi cấu trúc còn lại, sự kiện cầu nối, chuỗi nhiều bước (không cần networkx)."""
import collections, json, re, sys
sys.setrecursionlimit(1000000)
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
v1 = json.loads((ROOT / "data/blhs_rules_final_all_normalized.json").read_text(encoding="utf-8"))
v1 = v1 if isinstance(v1, list) else next(v for v in v1.values() if isinstance(v, list))
v2 = json.loads((ROOT / "data/v2/blhs_rules_v2.json").read_text(encoding="utf-8"))
as_v2 = lambda r: {"conditions": [{"event_id": r["condition_event"]}], "effect": {"event_id": r["effect_event"]},
                   "condition_texts": [r["condition"]], "effect_text": r["effect"], "legal_subject": r["legal_subject"],
                   "rule_text": r.get("rule_text", ""), "article_id": int(r["article_id"])}
def graph_stats(rules):
    out = collections.defaultdict(set); cond, eff = set(), set()
    for r in rules:
        for c in r["conditions"]:
            out[c["event_id"]].add(r["effect"]["event_id"]); cond.add(c["event_id"])
        eff.add(r["effect"]["event_id"])
    bridges = cond & eff
    two = sum(1 for a in out for b in out[a] if b in out for c in out[b] if c != a)
    # chuỗi dài nhất (DAG; dừng nếu có chu trình)
    memo, cyc = {}, [False]
    def depth(u, stack=()):
        if u in memo: return memo[u]
        if u in stack: cyc[0] = True; return 0
        memo[u] = 1 + max((depth(v, stack + (u,)) for v in out.get(u, ())), default=0) - 1 + 1 if out.get(u) else 0
        memo[u] = max((1 + depth(v, stack + (u,)) for v in out.get(u, ())), default=0)
        return memo[u]
    longest = max(depth(u) for u in list(out))
    hist = collections.Counter(memo[u] for u in memo if u not in eff)  # độ dài chuỗi xuất phát từ sự kiện gốc
    return {"events": len(cond | eff), "edges": sum(len(v) for v in out.values()), "bridge_events": len(bridges),
            "two_hop_chains": two, "longest_chain_hops": longest, "cycle_detected": cyc[0],
            "root_events_by_max_chain_hops": dict(sorted(hist.items()))}
def residuals(rules):
    t = lambda r: " ".join(r["condition_texts"]).lower()
    return {
        "point_letter_prefix": sum(bool(re.match(r"^\s*[a-zđ]\)", x)) for r in rules for x in r["condition_texts"]),
        "local_reference_in_condition": sum(bool(re.search(r"(khoản|điểm)[^.]{0,40}điều này", t(r))) for r in rules),
        "unresolved_list_in_condition": sum(bool(re.search(r"(sau đây|như sau)", t(r))) for r in rules),
        "effect_header_only": sum(bool(re.search(r"như sau\s*:?$", r["effect_text"].strip().lower())) for r in rules),
        "phap_nhan_rule_wrong_subject": sum(1 for r in rules if "pháp nhân thương mại" in (t(r) + r.get("rule_text", "").lower())
                                            and "pháp nhân" not in r["legal_subject"].lower()),
        "multi_condition_rules": sum(len(r["conditions"]) > 1 for r in rules),
        "rules_with_exceptions": sum(bool(r.get("exceptions")) for r in rules),
    }
r1 = [as_v2(r) for r in v1]
rep = {"v1": {**graph_stats(r1), **residuals(r1), "rules": len(v1)},
       "v2": {**graph_stats(v2), **residuals(v2), "rules": len(v2)}}
# chuỗi liên điều thật: cạnh nối hai điều khác nhau
art_of = {}
for r in v2:
    art_of.setdefault(r["effect"]["event_id"], set()).add(r["article_id"])
cross = sum(1 for r in v2 for c in r["conditions"] if art_of.get(c["event_id"]) and r["article_id"] not in art_of[c["event_id"]])
rep["v2"]["cross_article_rule_links"] = cross


def cross_article_stats(rules):
    """Chuỗi hai bước mà hai quy tắc thuộc hai điều khác nhau, và số lần chuyển điều tối đa trên một đường."""
    out = collections.defaultdict(list)
    for r in rules:
        for c in r["conditions"]:
            if c.get("state", "TRUE") == "TRUE":
                out[c["event_id"]].append((r["effect"]["event_id"], r["article_id"]))
    two = len({(a, b, c) for a in out for b, x in out[a] for c, y in out.get(b, ()) if x != y and c != a})
    memo = {}
    def best(u, art):  # số lần chuyển điều lớn nhất khi đi tiếp từ u, quy tắc trước thuộc điều art
        key = (u, art)
        if key in memo:
            return memo[key]
        memo[key] = 0
        memo[key] = max((best(v, y) + (1 if art is not None and y != art else 0) for v, y in out.get(u, ())), default=0)
        return memo[key]
    switches = max(best(u, None) for u in list(out))
    return two, switches
for name, rules in (("v1", r1), ("v2", v2)):
    two, sw = cross_article_stats(rules)
    rep[name]["two_hop_chains_cross_article"] = two
    rep[name]["max_article_switches_on_a_path"] = sw
print(json.dumps(rep, ensure_ascii=False, indent=1))
(ROOT / "data/v2/stats_v1_vs_v2.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
