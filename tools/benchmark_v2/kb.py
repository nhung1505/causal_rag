"""Truy cập bộ quy tắc v2 cho bộ sinh benchmark (Việc 3).

Mọi nhãn chuẩn được tính bằng LegalSCM trên data/v2/blhs_rules_v2.json, không suy từ tô-pô đồ thị.
"""
from __future__ import annotations

import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_core.legal_scm import LegalSCM  # noqa: E402
from causal_core.schema import EventState  # noqa: E402

T, F, U = EventState.TRUE, EventState.FALSE, EventState.UNKNOWN
V2 = ROOT / "data" / "v2"

CLASS_EVENT = {"IT_NGHIEM_TRONG": "toi_pham_it_nghiem_trong", "NGHIEM_TRONG": "toi_pham_nghiem_trong",
               "RAT_NGHIEM_TRONG": "toi_pham_rat_nghiem_trong",
               "DAC_BIET_NGHIEM_TRONG": "toi_pham_dac_biet_nghiem_trong"}
CLASS_VI = {"IT_NGHIEM_TRONG": "tội phạm ít nghiêm trọng", "NGHIEM_TRONG": "tội phạm nghiêm trọng",
            "RAT_NGHIEM_TRONG": "tội phạm rất nghiêm trọng", "DAC_BIET_NGHIEM_TRONG": "tội phạm đặc biệt nghiêm trọng"}
CLASS_RANK = {"IT_NGHIEM_TRONG": 1, "NGHIEM_TRONG": 2, "RAT_NGHIEM_TRONG": 3, "DAC_BIET_NGHIEM_TRONG": 4}
YEARS = {"IT_NGHIEM_TRONG": 5, "NGHIEM_TRONG": 10, "RAT_NGHIEM_TRONG": 15, "DAC_BIET_NGHIEM_TRONG": 20}
DIEU12_K2 = [123, 134, 141, 142, 143, 144, 150, 151, 168, 169, 170, 171, 173, 178, 248, 249, 250, 251, 252, 265,
             266, 286, 287, 289, 290, 299, 303, 304]
DIEU14_K2 = [108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 123, 134, 168, 169, 207, 299,
             300, 301, 302, 303, 324]
AGE_14_16 = "nguoi_tu_du_14_den_duoi_16_tuoi"
AGE_UNDER_14 = "nguoi_chua_du_14_tuoi"
AGE_UNDER_18 = "nguoi_duoi_18_tuoi_pham_toi"  # tình huống ghi "mới 17 tuổi" (đủ 16, dưới 18)
STRUCTURAL = ("__hanh_vi", "__cau_thanh", "__pham_toi")


def stv(state) -> str:
    return state.value.upper()


class KB:
    def __init__(self) -> None:
        self.rules = json.loads((V2 / "blhs_rules_v2.json").read_text(encoding="utf-8"))
        self.rule = {r["rule_id"]: r for r in self.rules}
        self.events = {e["event_id"]: e for e in json.loads((V2 / "events_v2.json").read_text(encoding="utf-8"))}
        # dữ liệu thô đã sửa lỗi tách điều (Điều 317), do build_rules_v2.py ghi ra
        raw = json.loads((V2 / "raw_articles_v2.json").read_text(encoding="utf-8"))
        self.raw = {int(a["article_id"]): {k: unicodedata.normalize("NFC", v) if isinstance(v, str) else v
                                           for k, v in a.items()} for a in raw}
        self.scm = LegalSCM.from_records(self.rules)
        self.by_effect = collections.defaultdict(list)
        self.by_cond = collections.defaultdict(list)
        self.by_article = collections.defaultdict(list)
        self.out = collections.defaultdict(set)
        for r in self.rules:
            e = r["effect"]["event_id"]
            self.by_effect[e].append(r)
            self.by_article[int(r["article_id"])].append(r)
            for c in r["conditions"]:
                if c.get("state", "TRUE") == "TRUE":
                    self.by_cond[c["event_id"]].append(r)
                    self.out[c["event_id"]].add(e)
        self.behavior_events = {r["conditions"][0]["event_id"] for r in self.rules
                                if "DISJ_BEHAVIOR_POINT" in r["metadata"]["transform_tags"]}
        self.chapter = self._chapters()
        self._memo: dict = {}
        self._cache: collections.OrderedDict = collections.OrderedDict()
        self.n_infer = 0

    # ------------------------------------------------------------------ cấu trúc
    def _chapters(self) -> dict[int, str]:
        cur, out = "I", {}
        for aid in sorted(self.raw):
            out[aid] = cur
            for m in re.finditer(r"(?m)^\s*Chương ([IVXLC]+)\b", self.raw[aid]["content"]):
                cur = m.group(1)
        return out

    def frames(self, X: int) -> dict[int, dict]:
        """Khung hình phạt của thể nhân (không gồm khung chuẩn bị phạm tội): {khoản: quy tắc}."""
        out = {}
        for r in self.by_article.get(X, ()):
            m = re.match(rf"v2_d{X}_k(\d+)_khung$", r["rule_id"])
            if m:
                out[int(m.group(1))] = r
        return out

    def frame_event(self, X: int, k: int) -> str:
        return f"d{X}__k{k}_khung"

    def penalty(self, X: int, k: int) -> dict:
        return self.events.get(self.frame_event(X, k), {}).get("metadata", {}).get("penalty", {})

    def crime_class(self, X: int, k: int) -> str | None:
        return self.penalty(X, k).get("crime_class_dieu9")

    def case_rules(self, X: int, k: int) -> list[dict]:
        return self.by_effect.get(f"d{X}__k{k}_tinh_tiet", [])

    def offense_articles(self) -> list[int]:
        return [X for X in sorted(self.raw) if f"d{X}__pham_toi" in self.events and self.frames(X)]

    # ------------------------------------------------------------------ suy luận
    def infer(self, ctx: dict, do: dict | None = None):
        key = (tuple(sorted((k, v.value) for k, v in ctx.items())),
               tuple(sorted((k, v.value) for k, v in (do or {}).items())))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        res = self.scm.infer(ctx, interventions=do or None)
        self.n_infer += 1
        self._cache[key] = res
        if len(self._cache) > 64:
            self._cache.popitem(last=False)
        return res

    def st(self, ctx: dict, e: str, do: dict | None = None) -> str:
        return stv(self.infer(ctx, do).state_of(e))

    def completions(self, ctx: dict, e: str, unknown: list[str], do: dict | None = None) -> dict[str, str]:
        """Trạng thái của e dưới mọi cách gán TRUE/FALSE cho các dữ kiện chưa biết."""
        out = {}
        n = len(unknown)
        for mask in range(2 ** n):
            c = dict(ctx)
            tag = []
            for i, u in enumerate(unknown):
                v = T if mask >> i & 1 else F
                c[u] = v
                tag.append(f"{u}={v.value.upper()}")
            out[",".join(tag)] = self.st(c, e, do)
        return out

    # ------------------------------------------------------------------ giải thích
    def explain(self, e: str, avoid: frozenset = frozenset(), depth: int = 0):
        """Tập dữ kiện gốc nhỏ nhất (theo heuristic) làm e được suy ra; None nếu không có."""
        key = (e, avoid)
        if key in self._memo:
            return self._memo[key]
        if e in avoid:
            return None
        if e not in self.by_effect:
            self._memo[key] = frozenset([e])
            return self._memo[key]
        if depth > 14:
            return None
        best = None
        for r in sorted(self.by_effect[e], key=lambda r: (len(r["conditions"]), bool(r["exceptions"]), r["rule_id"])):
            if any(c.get("state", "TRUE") != "TRUE" for c in r["conditions"]):
                continue
            parts: set = set()
            for c in r["conditions"]:
                s = self.explain(c["event_id"], avoid | {e}, depth + 1)
                if s is None:
                    break
                parts |= s
            else:
                if best is None or len(parts) < len(best):
                    best = frozenset(parts)
        self._memo[key] = best
        return best

    def proof(self, res, target: str) -> list[str]:
        """Các quy tắc đã kích hoạt làm target đúng (đóng ngược theo supporting_rule_ids)."""
        seen, order, stack, done = set(), [], [target], set()
        while stack:
            e = stack.pop()
            if e in done:
                continue
            done.add(e)
            for rid in res.supporting_rule_ids.get(e, ()):
                if rid in seen:
                    continue
                seen.add(rid)
                order.append(rid)
                for c in self.rule[rid]["conditions"]:
                    if c.get("state", "TRUE") == "TRUE":
                        stack.append(c["event_id"])
        return order

    def blockers(self, res, target: str) -> list[dict]:
        """Quy tắc sinh target nhưng không kích hoạt (có ít nhất một điều kiện được thỏa), kèm lý do."""
        evals = {x.rule_id: x for x in res.rule_evaluations if x.effect.event_id == target}
        out = []
        for r in self.by_effect.get(target, ()):
            x = evals.get(r["rule_id"])
            if x is None or x.status.value == "ACTIVATED":
                continue
            sat = [c["event_id"] for c in r["conditions"] if stv(res.state_of(c["event_id"])) == c.get("state", "TRUE")]
            if x.status.value == "UNSATISFIED" and not sat:
                continue
            out.append({"rule_id": r["rule_id"], "status": x.status.value, "satisfied": sat,
                        "unsatisfied": [l.event_id for l in x.unsatisfied_conditions],
                        "exceptions": [l.event_id for l in x.matched_exceptions]})
        return out

    def active_path(self, res, start: str, target: str) -> list[tuple[str, str, str]] | None:
        """Đường ngắn nhất từ start đến target chỉ qua các quy tắc đã kích hoạt: [(nguồn, đích, rule_id)]."""
        act = set(res.activated_rule_ids)
        prev = {start: None}
        q = collections.deque([start])
        while q:
            u = q.popleft()
            if u == target:
                break
            for r in self.by_cond.get(u, ()):
                if r["rule_id"] in act:
                    v = r["effect"]["event_id"]
                    if v not in prev:
                        prev[v] = (u, r["rule_id"])
                        q.append(v)
        if target not in prev:
            return None
        path, v = [], target
        while prev[v] is not None:
            u, rid = prev[v]
            path.append((u, v, rid))
            v = u
        return list(reversed(path))

    def reachable(self, src: str, dst: str, removed: frozenset = frozenset(), max_hops: int = 12) -> bool:
        """Tính đạt được tô-pô trên đồ thị sự kiện sau khi xóa các nút removed (chẩn đoán xóa nút)."""
        frontier, seen = {src}, {src}
        for _ in range(max_hops):
            nxt = set()
            for u in frontier:
                for v in self.out.get(u, ()):
                    if v in removed or v in seen:
                        continue
                    if v == dst:
                        return True
                    seen.add(v)
                    nxt.add(v)
            frontier = nxt
            if not frontier:
                break
        return False

    # ------------------------------------------------------------------ ngữ cảnh
    def conduct_facts(self, X: int, rng) -> set[str]:
        conduct = f"d{X}__hanh_vi"
        prods = [r for r in self.by_effect.get(conduct, ())
                 if len(r["conditions"]) == 1 and r["conditions"][0]["event_id"] not in self.by_effect]
        if prods:
            return {rng.choice(prods)["conditions"][0]["event_id"]}
        return {conduct}

    def is_simple_case(self, X: int, r: dict) -> bool:
        if any(c.get("state", "TRUE") != "TRUE" for c in r["conditions"]):
            return False
        if any(not re.match(r"d\d+__pham_toi$", x["event_id"]) for x in r["exceptions"]):
            return False  # chỉ chấp nhận ngoại lệ loại trừ "nếu không thuộc Điều N"
        tags = r["metadata"]["transform_tags"]
        return not any(t.startswith("REF_") for t in tags)

    def defining(self, X: int, r: dict) -> list[str]:
        """Điều kiện xác định khoản (tình tiết), bỏ các literal cấu trúc của điều."""
        return [c["event_id"] for c in r["conditions"]
                if not c["event_id"].startswith(f"d{X}__") or not c["event_id"].endswith(STRUCTURAL)]

    def base_facts(self, X: int, rng) -> tuple[set[str], dict] | None:
        """Dữ kiện làm tội X cấu thành ở khoản đầu tiên (khung cơ bản)."""
        fr = self.frames(X)
        if not fr:
            return None
        k1 = min(fr)
        cands = [r for r in self.case_rules(X, k1) if self.is_simple_case(X, r)]
        rng.shuffle(cands)
        for r in cands:
            facts: set[str] = set()
            ok = True
            for c in (x["event_id"] for x in r["conditions"]):
                if c == f"d{X}__hanh_vi":
                    facts |= self.conduct_facts(X, rng)
                elif c.startswith(f"d{X}__"):
                    ok = False
                    break
                else:
                    facts.add(c)
            if ok:
                return facts, r
        return None

    def khoan_facts(self, X: int, k: int, rng, *, prefer=None, exclude_defining=()) -> tuple[set[str], dict, list[str]] | None:
        """Dữ kiện tối thiểu làm khoản k Điều X được áp dụng: (facts, case_rule, defining)."""
        cands = [r for r in self.case_rules(X, k) if self.is_simple_case(X, r)]
        if prefer:
            cands = [r for r in cands if prefer(r)] or cands
        rng.shuffle(cands)
        kmin = min(self.frames(X) or [k])
        for r in cands:
            d = self.defining(X, r)
            if (not d and k != kmin) or any(x in exclude_defining for x in d):
                continue
            facts = set(d)
            ok = True
            for c in (x["event_id"] for x in r["conditions"]):
                if c == f"d{X}__hanh_vi":
                    facts |= self.conduct_facts(X, rng)
                elif c == f"d{X}__cau_thanh":
                    b = self.base_facts(X, rng)
                    if b is None:
                        ok = False
                        break
                    facts |= b[0]
                elif c.startswith(f"d{X}__") and c.endswith(STRUCTURAL):
                    ok = False
                    break
            if ok:
                return facts, r, d
        return None

    def pure_conduct(self, X: int, facts) -> bool:
        return all(f == f"d{X}__hanh_vi" or f in self.behavior_events for f in facts)

    def only_frame(self, ctx: dict, X: int, k: int) -> bool:
        res = self.infer(ctx)
        on = [j for j in self.frames(X) if stv(res.state_of(self.frame_event(X, j))) == "TRUE"]
        return on == [k]
