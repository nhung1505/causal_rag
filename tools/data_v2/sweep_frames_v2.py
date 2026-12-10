#!/usr/bin/env python3
"""Quét mọi điều tội phạm có >= 2 khung: với ngữ cảnh tối thiểu của khoản k, chỉ khung k được áp dụng."""
import collections, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_core.legal_scm import LegalSCM
from causal_core.schema import EventState as S
v2 = json.loads((ROOT / "data/v2/blhs_rules_v2.json").read_text(encoding="utf-8"))
scm = LegalSCM.from_records(v2)
by = collections.defaultdict(list)
for r in v2:
    by[r["article_id"]].append(r)
ok, fails, n_art = 0, [], 0
for X, rs in sorted(by.items()):
    frames = sorted({int(m.group(1)) for r in rs for m in [re.match(rf"d{X}__k(\d+)_khung$", r["effect"]["event_id"])] if m
                     and "PREPARATION" not in r["metadata"]["transform_tags"]})
    if len(frames) < 2:
        continue
    n_art += 1
    k1 = sorted([r for r in rs if r["effect"]["event_id"] == f"d{X}__k{frames[0]}_tinh_tiet"], key=lambda r: len(r["conditions"]))
    for k in frames:
        cand = sorted([r for r in rs if r["effect"]["event_id"] == f"d{X}__k{k}_tinh_tiet"],
                      key=lambda r: (len(r["conditions"]), len(r["exceptions"])))
        if not cand:
            continue
        c = {l["event_id"]: S.TRUE for l in cand[0]["conditions"]}
        if f"d{X}__cau_thanh" in c:
            c.pop(f"d{X}__cau_thanh")
            if k1:
                c.update({l["event_id"]: S.TRUE for l in k1[0]["conditions"]})
        res = scm.infer(c)
        on = [j for j in frames if res.state_of(f"d{X}__k{j}_khung") is S.TRUE]
        (ok := ok + 1) if on == [k] else fails.append({"article": X, "khoan": k, "frames_on": on, "rule": cand[0]["rule_id"]})
print(json.dumps({"articles": n_art, "checks": ok + len(fails), "pass": ok, "fail": len(fails), "fails": fails[:30]}, ensure_ascii=False, indent=1))
(ROOT / "data/v2/sweep_frames_report.json").write_text(json.dumps({"pass": ok, "fail": len(fails), "fails": fails}, ensure_ascii=False, indent=1), encoding="utf-8")
